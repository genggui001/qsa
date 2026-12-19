"""Shared timing, reference metrics and packed document lengths."""

import itertools
import statistics

import torch


def bench(fn, repeat):
    if repeat <= 0:
        raise ValueError("repeat must be positive")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeat + 1)]
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events[0].record()
    for i in range(repeat):
        fn()
        events[i + 1].record()
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in itertools.pairwise(events)]
    peak = (torch.cuda.max_memory_allocated() - before) / 2**20
    return {
        "ms": round(statistics.median(times), 4),
        "samples_ms": [round(t, 4) for t in times],
        "extra_mib": round(peak, 2),
    }


@torch.no_grad()
def error(y, ref):
    y, ref = y.float(), ref.float()
    d = (y - ref).abs()
    return {
        "rel_l2": float(d.norm() / ref.norm()),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "finite": bool(y.isfinite().all()),
    }


PROFILES = ("many", "four", "mix", "two", "tail")


def lengths_for(t, profile):
    if profile == "many":
        # 16 varied segments averaging T/16. Keep unaligned starts at all sizes.
        weights = [10, 24, 7, 20, 11, 16, 29, 12, 17, 21, 6, 15, 9, 14, 19, 26]
        start = [t * w // sum(weights) + (i % 5) - 2 for i, w in enumerate(weights[:-1])]
        sizes = start + [t - sum(start)]
    elif profile == "four":
        sizes = [t // 4 + d for d in (-3, 5, -9, 7)]
    elif profile == "mix":
        # Exactly one short sequence below one block, plus budget boundaries.
        rest = [3, 67, 2047, 2048, 2049, t // 8 + 7, t // 5 - 3]
        sizes = rest[:3] + [t - sum(rest)] + rest[3:]
    elif profile == "two":
        sizes = [t // 2, t // 2]
    elif profile == "tail":
        # The longest document starts at a non-aligned offset and has a successor.
        sizes = [3, 5, 17, 1023, 1, t - 1062, 13]
    else:
        raise ValueError(profile)
    assert sum(sizes) == t and all(n > 0 for n in sizes)
    return sizes
