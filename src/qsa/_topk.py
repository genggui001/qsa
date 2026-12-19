"""Resolve selection-boundary ties and sort the 512 selected keys per row."""

import triton
import triton.language as tl


@triton.jit
def _resolve_ties(ids, logits, visible, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(visible + row)
    j = tl.arange(0, 512)
    if n <= 512:
        tl.store(ids + row * 512 + j, j)
    else:
        chosen = tl.load(ids + row * 512 + j)
        # FilteredTopK may pick any member of a tie at the decision boundary.
        chosen = tl.maximum(0, tl.minimum(chosen, n - 1))
        cut = tl.min(tl.load(logits + row * width + chosen), axis=0)
        col = tl.arange(0, BLOCK)
        scores = tl.load(logits + row * width + col, mask=col < n, other=-float("inf"))
        if tl.sum((scores >= cut).to(tl.int32), axis=0) > 512:
            greater = scores > cut
            same = scores == cut
            remaining = 512 - tl.sum(greater.to(tl.int32), axis=0)
            use = greater | (same & (tl.cumsum(same.to(tl.int32), axis=0) <= remaining))
            offset = tl.cumsum(use.to(tl.int32), axis=0) - 1
            tl.store(ids + row * 512 + offset, col, mask=use & (offset < 512))


@triton.jit
def _order(ids, logits, visible, values, width, WRITE_VALUES: tl.constexpr):
    # Only sort the 512 selected keys. ReLU scores are non-negative, so their
    # FP32 bit pattern preserves order. Lower column number wins equal scores.
    row = tl.program_id(0)
    j = tl.arange(0, 512)
    n = tl.load(visible + row)
    col = tl.load(ids + row * 512 + j)
    valid = (j < n) & (col >= 0) & (col < n)
    score = tl.load(logits + row * width + col, mask=valid, other=0.0)
    raw = score.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    key = (raw.to(tl.int64) << 16) | (65535 - col).to(tl.int64)
    ordered = tl.sort(tl.where(valid, key, -1), descending=True)
    idx = (65535 - (ordered & 65535)).to(tl.int32)
    tl.store(ids + row * 512 + j, tl.where(ordered >= 0, idx, -1))
    if WRITE_VALUES:
        s = (ordered >> 16).to(tl.int32).to(tl.float32, bitcast=True)
        tl.store(values + row * 512 + j, tl.where(ordered >= 0, s, -float("inf")))
