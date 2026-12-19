"""Document isolation and overhead of building packed visibility metadata."""

import argparse
import json
import statistics
import time
from itertools import accumulate
from pathlib import Path

import torch
from common import PROFILES, error, lengths_for

import qsa


def wall_ms(fn):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(11):
        start = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 100.0)
    return round(statistics.median(samples), 5)


def run(t, profile):
    sizes = lengths_for(t, profile)
    boundaries = [0, *accumulate(sizes)]
    cu = torch.tensor(boundaries, dtype=torch.int32, device="cuda")
    layout = qsa.PackedLayout(cu)
    seed = 683000 + t // 1024 * 10 + PROFILES.index(profile)
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    iq, ik = rand(t, 4, 128), rand(layout.offsets[-1], 128)
    xs = [rand(t, h, 256).requires_grad_() for h in (2, 1, 1)]
    grad = rand(t, 2, 256)
    scores, ids = qsa.qsa_indexer(iq, ik, layout.visible, cu_q=layout.bounds, cu_k=layout.offsets)
    bits = qsa.pack_bitmask(ids, layout)
    y = qsa.qsa_attention(*xs, bits, layout)
    packed = (y.detach(), *torch.autograd.grad(y, xs, grad))
    stats = {
        "tokens": t,
        "seed": seed,
        "profile": profile,
        "lengths": sizes,
        "lengths_cuda_ms": wall_ms(lambda: qsa.PackedLayout(cu)),
        "lengths_list_ms": wall_ms(lambda: qsa.PackedLayout(boundaries)),
        "q_nblocks_bytes": layout.visible.nbytes,
        "docs": [],
    }
    split = [torch.empty_like(x) for x in packed]
    for (a, b), lo, hi in zip(layout.spans, layout.offsets, layout.offsets[1:]):
        local = qsa.PackedLayout([0, b - a])
        count = torch.arange(1, b - a + 1, device="cuda", dtype=torch.int32) // 4
        v, j = qsa.qsa_indexer(iq[a:b], ik[lo:hi], count)
        mask = qsa.pack_bitmask(j, local)
        single = [x[a:b].detach().requires_grad_() for x in xs]
        out = qsa.qsa_attention(*single, mask, local)
        indiv = (out.detach(), *torch.autograd.grad(out, single, grad[a:b]))
        for target, part in zip(split, indiv):
            target[a:b].copy_(part)
        stats["docs"].append(
            {
                "start": a,
                "stop": b,
                "exact_scores": torch.equal(v, scores[a:b]),
                "exact_ids": torch.equal(j, ids[a:b]),
                "exact_mask": torch.equal(mask[:, : b - a], bits[: local.tiles, a:b]),
                "exact_out": torch.equal(out, y[a:b]),
            }
        )
    for key, u, x in zip(("out", "dq", "dk", "dv"), packed, split):
        stats[key] = dict(error(u, x), exact=torch.equal(u, x))
    assert all(d["exact_scores"] and d["exact_ids"] and d["exact_mask"] for d in stats["docs"])
    for name in ("out", "dq", "dk", "dv"):
        assert stats[name]["finite"] and stats[name]["rel_l2"] < 0.01, (profile, name, stats[name])
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cases = {}
    for length in (32, 64, 128):
        for name in PROFILES:
            case = f"{length}k_{name}"
            r = run(length * 1024, name)
            cases[case] = r
            print(
                case,
                r["lengths_cuda_ms"],
                sum(not d["exact_ids"] for d in r["docs"]),
                [r[k]["rel_l2"] for k in ("out", "dq", "dk", "dv")],
                flush=True,
            )
            args.out.write_text(json.dumps(cases, indent=2) + "\n")
