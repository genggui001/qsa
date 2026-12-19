"""Optional adapter between framework-assembled block IDs and bit-masked FA2."""

import torch

from ._ffi import launch
from .layout import PackedLayout


@torch.no_grad()
def pack_bitmask(indices, layout: PackedLayout):
    """Pack document-local IDs [T,512] in the final packed token order.

    A caller working with partial rows must restore the full order first.
    The current incomplete four-token group is added here, never in top-k.
    """
    layout.check(indices, (layout.tokens, 512), torch.int32, "indices")
    with torch.cuda.device(indices.device):
        bits = torch.zeros(layout.mask_shape, device=indices.device, dtype=torch.int16)
        launch("pack_rows", (indices.contiguous(), layout._pos, bits), layout.tokens, layout.tiles)
        return bits
