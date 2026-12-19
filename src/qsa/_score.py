"""SM80/SM90 BF16 Tensor Core scoring. All reductions and output scores are FP32."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_tile(q, keys, cols, limit, BQ: tl.constexpr, BK: tl.constexpr):
    d = tl.arange(0, 128)
    k = tl.load(keys + cols[:, None] * 128 + d[None, :], mask=cols[:, None] < limit, other=0.0)
    # [BK,128] @ [128,BQ*4] keeps all heads for a query adjacent.
    acc = tl.dot(k, q, out_dtype=tl.float32)
    heads = tl.reshape(acc, (BK, BQ, 4))
    return tl.sum(tl.maximum(heads, 0.0), axis=2) * 0.08838834764831845


@triton.jit
def _read_q(queries, start, m, BQ: tl.constexpr):
    d = tl.arange(0, 128)
    h = tl.arange(0, BQ * 4)
    return tl.load(
        queries + start * 512 + h[None, :] * 128 + d[:, None],
        mask=start + h[None, :] // 4 < m,
        other=0.0,
    )


@triton.jit
def _score_kernel(
    queries, keys, counts, logits, m, width, BQ: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr
):
    start = tl.program_id(0) * BQ
    rows = start + tl.arange(0, BQ)
    sizes = tl.load(counts + rows, rows < m, other=0)
    limit = tl.max(sizes, axis=0)
    tile = tl.program_id(1) * GROUP
    if tile * BK >= limit:
        return
    q = _read_q(queries, start, m, BQ)
    end = tl.minimum(tile + GROUP, tl.cdiv(limit, BK))
    for b in tl.range(tile, end, num_stages=2):
        cols = b * BK + tl.arange(0, BK)
        scores = _score_tile(q, keys, cols, limit, BQ, BK)
        # Invisible columns are never consumed by the length-aware filter.
        tl.store(
            logits + rows[None, :] * width + cols[:, None],
            scores,
            mask=cols[:, None] < sizes[None, :],
        )


def score_bf16(q, k, visible, spans, start, stop, width):
    """Avoid materializing a four-head score matrix. Use document-local columns."""
    logits = torch.empty((stop - start, width), device=q.device, dtype=torch.float32)
    lengths = torch.empty(stop - start, device=q.device, dtype=torch.int32)
    for a, b, lo, hi in spans:
        a, b = max(a, start), min(b, stop)
        if b <= a:
            continue
        n = hi - lo
        span = slice(a - start, b - start)
        count = lengths[span]
        if visible is None:
            count.fill_(n)
        else:
            count.copy_(visible[a:b].clamp(0, n))
        if n:
            _score_kernel[(triton.cdiv(b - a, 32), triton.cdiv(n, 1024))](
                q[a:b],
                k[lo:hi],
                count,
                logits[span],
                b - a,
                width,
                32,
                64,
                16,
                num_warps=4,
                num_stages=2,
            )
    return logits, lengths
