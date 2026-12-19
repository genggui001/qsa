import math

import torch
from torch.autograd.function import once_differentiable

from ._ffi import launch
from .layout import PackedLayout


def _aligned(x):
    x = x.contiguous()
    return x if x.data_ptr() % 16 == 0 else x.clone()


class _BitFlash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, cu, maxlen, scale):
        with torch.cuda.device(q.device):
            q, k, v = map(_aligned, (q, k, v))
            t, h, _ = q.shape
            out = torch.empty_like(q)
            lse = torch.empty((h, t), dtype=torch.float32, device=q.device)
            ctx.params = (cu.numel() - 1, t, maxlen, h, k.size(1), scale)
            tensors = (q, k, v, out, lse, cu, mask)
            launch("forward", tensors, *ctx.params)
            ctx.save_for_backward(*tensors)
            return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        q = saved[0]
        batch, t, _, h, kh, _scale = ctx.params
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("QSA uses non-deterministic FP32 atomic dQ accumulation")
        with torch.cuda.device(q.device):
            dq, dk, dv = (torch.empty_like(q) for _ in range(3))
            padded = t + 128 * batch
            accum = torch.empty((padded, h, 256), device=q.device, dtype=torch.float32)
            delta = torch.empty((h, padded), device=q.device, dtype=torch.float32)
            launch("backward", (*saved, _aligned(dout), dq, dk, dv, accum, delta), *ctx.params)
            if h != kh:
                dk = dk.view(t, kh, h // kh, 256).sum(2)
                dv = dv.view(t, kh, h // kh, 256).sum(2)
            return dq, dk, dv, None, None, None, None


def qsa_attention(q, k, v, mask, layout: PackedLayout, *, scale=0.0625):
    """Causal varlen BF16 attention with first-order gradients for Q, K, V.

    q: [T,Hq,256], k/v: [T,Hkv,256]. mask is the int16 tensor returned
    by pack_bitmask for the *same* PackedLayout.
    """
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("expected [token, head, 256]")
    h, kh = q.size(1), k.size(1)
    if not (0 < kh <= h <= 128) or h % kh:
        raise ValueError("expected 1 <= Hkv <= Hq <= 128 with Hq divisible by Hkv")
    for name, tensor, heads in (("q", q, h), ("k", k, kh), ("v", v, kh)):
        layout.check(tensor, (layout.tokens, heads, 256), torch.bfloat16, name)
    layout.check(mask, layout.mask_shape, torch.int16, "mask")
    if not math.isfinite(scale) or not 0 < scale <= 1e6:
        raise ValueError("scale must be positive and finite, up to 1e6")
    return _BitFlash.apply(q, k, v, mask.contiguous(), layout._cu, layout.maxlen, float(scale))
