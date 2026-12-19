"""Local, no-grad QSA score and top-512. All row ownership belongs to the caller."""

import itertools

import torch
import triton

from ._arch import check_device
from ._ffi import launch
from ._score import score_bf16
from ._topk import _order, _resolve_ties


def _offsets(cu, length, name):
    if torch.is_tensor(cu):
        if cu.ndim != 1 or cu.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a 1D integer array")
        cu = cu.tolist()
    cu = tuple(cu)
    if (
        len(cu) < 2
        or cu[0] != 0
        or cu[-1] != length
        or any(type(v) is not int for v in cu)
        or any(a > b for a, b in itertools.pairwise(cu))
    ):
        raise ValueError(f"{name} must be nondecreasing from 0 to {length}")
    return cu


def _spans(m, n, cu_q, cu_k):
    if cu_q is None and cu_k is None:
        return ((0, m, 0, n),)
    if cu_q is None or cu_k is None:
        raise ValueError("supply both cu_q and cu_k, or neither")
    qs = _offsets(cu_q, m, "cu_q")
    ks = _offsets(cu_k, n, "cu_k")
    if len(qs) != len(ks):
        raise ValueError("cu_q and cu_k must describe the same documents")
    return tuple(zip(qs, qs[1:], ks, ks[1:]))


@torch.no_grad()
def qsa_indexer(q, k, visible=None, *, cu_q=None, cu_k=None, return_full_scores=False):
    """Score ready-to-use BF16 Q [M,4,128] against compressed BF16 K [N,128].

    Uses BF16 Tensor Core GEMMs with FP32 accumulation.
    Each query can see the first visible[i] keys of its document. Omitting
    visible means all supplied keys in that document, with no implicit causal
    masking. cu_q and cu_k optionally delimit corresponding local Q and K
    segments. No assumption is made about how the caller chose the rows.

    Returns (scores, indices). Indices are document-local int32 [M,512], sorted
    by score descending then index ascending. Pads are (-inf, -1). Scores are
    FP32 [M,512] by default or [M,max_keys_per_doc] in original column order
    with return_full_scores=True. No projection, pooling or communication.
    """
    if (
        q.ndim != 3
        or q.shape[1:] != (4, 128)
        or k.ndim != 2
        or k.size(1) != 128
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or not q.is_cuda
        or q.device != k.device
        or q.layout != torch.strided
        or k.layout != torch.strided
    ):
        raise ValueError("expected CUDA BF16 q [M,4,128] and k [N,128] on the same device")
    check_device(q.device)
    m = q.size(0)
    if visible is not None and (
        not torch.is_tensor(visible)
        or visible.device != q.device
        or visible.shape != (m,)
        or visible.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("visible must be an integer tensor [M] on q.device")
    spans = _spans(m, k.size(0), cu_q, cu_k)
    max_keys = max(hi - lo for _, _, lo, hi in spans)
    if max_keys > 32768:
        raise ValueError("at most 32768 keys per document are supported")
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        ids = torch.empty((m, 512), device=q.device, dtype=torch.int32)
        values = torch.empty(
            (m, max_keys if return_full_scores else 512), device=q.device, dtype=torch.float32
        )
        if not m or not max_keys:
            return values.fill_(-torch.inf), ids.fill_(-1)
        q, k = q.contiguous(), k.contiguous()
        width = max(512, triton.cdiv(max_keys, 64) * 64)
        # Bound temporary scalar logits independently of the user-visible outputs.
        batch = (256 << 20) // (4 * width)
        columns = torch.arange(max_keys, device=q.device) if return_full_scores else None
        for start in range(0, m, batch):
            stop = min(m, start + batch)
            logits, lengths = score_bf16(q, k, visible, spans, start, stop, width)
            idx = ids[start:stop]
            vals = values[start:stop]
            if max_keys > 512:
                launch("filter", (logits, idx, lengths), stop - start, width)
                _resolve_ties[(stop - start,)](
                    idx, logits, lengths, width, triton.next_power_of_2(width), num_warps=8
                )
            else:
                idx.copy_(torch.arange(512, device=q.device, dtype=torch.int32))
            _order[(stop - start,)](idx, logits, lengths, vals, width, not return_full_scores)
            if return_full_scores:
                vals.copy_(logits[:, :max_keys])
                vals.masked_fill_(columns[None, :] >= lengths[:, None], -torch.inf)
            del logits
        return values, ids
