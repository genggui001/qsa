from itertools import accumulate, pairwise

import torch

from ._arch import check_device


class PackedLayout:
    """Prepare once per packed batch. cu_seqlens is cumulative, starting at 0.

    Empty documents use no storage and are dropped. Do not edit the internal
    tensors after construction. Both Q and K must cover the entire packed batch.
    """

    def __init__(self, cu_seqlens, device=None):
        if torch.is_tensor(cu_seqlens):
            if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
                raise ValueError("cu_seqlens must be a 1D integer tensor")
            if device is None and cu_seqlens.is_cuda:
                device = cu_seqlens.device
            cu_seqlens = cu_seqlens.tolist()
        cu = tuple(cu_seqlens)
        if (
            len(cu) < 2
            or any(type(i) is not int for i in cu)
            or cu[0] != 0
            or cu[-1] <= 0
            or any(a > b for a, b in pairwise(cu))
        ):
            raise ValueError(
                "cu_seqlens must be nondecreasing, start at 0 and have at least one token"
            )
        self.bounds = tuple(dict.fromkeys(cu))
        self.spans = tuple(zip(self.bounds, self.bounds[1:]))
        self.lengths = tuple(b - a for a, b in self.spans)
        self.tokens = cu[-1]
        self.maxlen = max(self.lengths)
        if self.tokens > 131072 or len(self.lengths) > 65535:
            raise ValueError(
                "supported packed size is <= 131072 tokens and <= 65535 nonempty documents"
            )
        self.tiles = (self.maxlen + 63) // 64
        self.mask_shape = (self.tiles, self.tokens + 128)
        self.offsets = tuple(accumulate((n // 4 for n in self.lengths), initial=0))
        self._cu = torch.tensor(
            self.bounds, device="cuda" if device is None else device, dtype=torch.int32
        )
        self.device = self._cu.device
        check_device(self.device)
        lengths = self._cu.diff()
        starts = torch.repeat_interleave(self._cu[:-1], lengths, output_size=self.tokens)
        self._pos = torch.arange(1, self.tokens + 1, device=self.device, dtype=torch.int32) - starts
        self.visible = self._pos // 4

    def check(self, x, shape, dtype, name):
        if (
            not torch.is_tensor(x)
            or x.device != self.device
            or x.layout != torch.strided
            or x.dtype != dtype
            or tuple(x.shape) != shape
        ):
            raise ValueError(f"{name} must be {dtype} {shape} on {self.device}")
