"""Packed QSA benchmark with an independent FP32 oracle, no training checkout required."""

import argparse
import json
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path

import torch
import triton
from common import bench, error, lengths_for

import qsa


@torch.no_grad()
def check_index(layout, iq, ik, values, ids):
    """Independently rank FP32 dot products for every row, including the causal boundary."""
    reference = torch.full_like(ids, -1)
    ref_scores = torch.full_like(values, -torch.inf)
    for (a, b), lo, hi in zip(layout.spans, layout.offsets, layout.offsets[1:]):
        if lo == hi:
            continue
        keys = ik[lo:hi].float().T
        columns = torch.arange(hi - lo, device=iq.device)
        for i in range(a, b, 512):
            j = min(i + 512, b)
            visible = torch.arange(i - a + 1, j - a + 1, device=iq.device) // 4
            dots = iq[i:j].float().reshape(-1, 128) @ keys
            logits = dots.view(j - i, 4, -1).relu().sum(1) / (128**0.5)
            logits.masked_fill_(columns[None, :] >= visible[:, None], -torch.inf)
            scores, idx = logits.sort(dim=1, descending=True, stable=True)
            k = min(512, hi - lo)
            ref_scores[i:j, :k] = scores[:, :k]
            reference[i:j, :k] = idx[:, :k].masked_fill(~scores[:, :k].isfinite(), -1).int()
    valid = reference >= 0
    assert torch.equal(valid, ids >= 0) and torch.isneginf(values[~valid]).all()
    diff = float((ref_scores[valid] - values[valid]).abs().max())
    assert diff < 1e-5, diff
    changed = (ids.sort(1).values != reference.sort(1).values).any(1)
    return {
        "max_score_abs": diff,
        "order_diff_rows": int((ids != reference).any(1).sum()),
        "selected_set_diff_rows": int(changed.sum()),
    }


def check_attention(layout, ids, xs, grad, actual):
    """Use selected IDs, never the packed bits. Chunk only the reference query rows."""
    ref = torch.empty_like(xs[0], dtype=torch.float32)
    ref_grads = [torch.empty_like(x, dtype=torch.float32) for x in xs]
    for a, b in layout.spans:
        n = b - a
        q, k, v = [x[a:b].detach().float().requires_grad_() for x in xs]
        keys = torch.arange(n, device=q.device)
        for i in range(0, n, 512):
            j = min(i + 512, n)
            pos = keys[i:j]
            # One extra column catches all -1 pads, then is dropped.
            blocks = (j + 3) // 4
            use = torch.zeros(j - i, blocks + 1, device=q.device, dtype=torch.bool)
            selected = ids[a + i : a + j].long()
            assert not (selected >= ((pos + 1) // 4)[:, None]).any()
            use.scatter_(1, selected.masked_fill(selected < 0, blocks), True)
            tail = pos[(pos + 1) % 4 != 0]
            use[tail - i, tail // 4] = True
            mask = use[:, :blocks].repeat_interleave(4, dim=1)[:, :j]
            mask &= keys[None, :j] <= pos[:, None]
            logits = q[i:j].transpose(0, 1) @ k[:j].permute(1, 2, 0) / 16
            probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
            out = (probs @ v[:j].transpose(0, 1)).transpose(0, 1)
            ref[a + i : a + j] = out.detach()
            out.backward(grad[a + i : a + j].float())
            del logits, probs, out
        for buf, x in zip(ref_grads, (q, k, v)):
            buf[a:b] = x.grad
    stats = {
        key: error(x, target)
        for key, x, target in zip(("out", "dq", "dk", "dv"), actual, (ref, *ref_grads))
    }
    for name, stat in stats.items():
        assert stat["finite"] and stat["rel_l2"] < 0.01, (name, stat)
    return stats


def run(t, repeat):
    # Generate identical BF16 samples on different GPU models.
    lengths = lengths_for(t, "mix")
    layout = qsa.PackedLayout(list(accumulate(lengths, initial=0)))
    seed = 683002 + t // 1024 * 10
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=gen, device="cpu").cuda()

    iq, ik = rand(t, 4, 128), rand(layout.offsets[-1], 128)
    xs = [rand(t, h, 256).requires_grad_() for h in (2, 1, 1)]
    grad = rand(t, 2, 256)

    def index():
        return qsa.qsa_indexer(iq, ik, layout.visible, cu_q=layout.bounds, cu_k=layout.offsets)

    values, ids = index()
    bits = qsa.pack_bitmask(ids, layout)

    def forward():
        return qsa.qsa_attention(*xs, bits, layout)

    def chain():
        mask = qsa.pack_bitmask(index()[1], layout)
        return torch.autograd.grad(qsa.qsa_attention(*xs, mask, layout), xs, grad)

    sample = forward()

    def backward():
        return torch.autograd.grad(sample, xs, grad, retain_graph=True)

    data = {"tokens": t, "seed": seed, "cu_seqlens": layout.bounds}
    for key, fn in (
        ("indexer", index),
        ("pack", lambda: qsa.pack_bitmask(ids, layout)),
        ("fwd", forward),
        ("bwd", backward),
        ("chain", chain),
    ):
        data[key] = bench(fn, repeat)
        print(t, key, data[key]["ms"], "ms", flush=True)
    specs = qsa._score._score_kernel.device_caches[torch.cuda.current_device()][0].values()
    data["score_mma"] = sorted(
        {
            line.split()[0]
            for x in specs
            for line in x.asm["ptx"].splitlines()
            if ".f32.bf16.bf16" in line and "mma" in line
        }
    )
    assert data["score_mma"]
    data["ranking"] = check_index(layout, iq, ik, values, ids)
    data["attention"] = check_attention(layout, ids, xs, grad, (sample, *backward()))
    print(t, data["ranking"], {k: v["rel_l2"] for k, v in data["attention"].items()}, flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sizes", nargs="+", type=int, choices=[32, 64, 128], default=[32, 64, 128]
    )
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "qsa": version("qsa"),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "warmup": 3,
        "repeat": args.repeat,
        "cases": {},
    }
    for size in args.sizes:
        result["cases"][str(size)] = run(size * 1024, args.repeat)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
