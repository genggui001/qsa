"""Independent masked FP32 attention, including the GQA gradients."""

import unittest

import torch

from qsa.attention import qsa_attention
from qsa.layout import PackedLayout


def dense(q, k, v, visible, group, scale):
    k, v = (x.float().repeat_interleave(group, dim=1) for x in (k, v))
    scores = q.float().transpose(0, 1) @ k.permute(1, 2, 0) * scale
    prob = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    return (prob @ v.transpose(0, 1)).transpose(0, 1)


@torch.no_grad()
def rel(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-8))


class TestFlash(unittest.TestCase):
    def test_packed_mask_grad(self):
        torch.manual_seed(141)
        torch.set_float32_matmul_precision("highest")
        for h, kv, scale in [(2, 1, 0.0625), (4, 2, 0.05), (1, 1, 0.0625)]:
            layout = PackedLayout([0, 1, 4, 4, 69, 196, 325, 711])
            t = layout.tokens
            xs = [
                torch.randn(t, n, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                for n in (h, kv, kv)
            ]
            grad = torch.randn_like(xs[0])
            bits = torch.zeros(layout.mask_shape, device="cuda", dtype=torch.int16)
            outs = []
            for a, b in layout.spans:
                n = b - a
                grouped = torch.rand(n, layout.tiles * 16, device="cuda") < 0.3
                grouped[:, 0] = True
                # Exercise several all-masked tiles before any contributing score.
                grouped[::3, 1:] = False
                shifts = torch.arange(16, device="cuda")
                bits[:, a:b] = (grouped.view(n, -1, 16).long() << shifts).sum(-1).T.short()
                visible = grouped.repeat_interleave(4, 1)[:, :n].tril()
                outs.append(dense(*(x[a:b] for x in xs), visible, h // kv, scale))
            ref = torch.cat(outs)
            expected = torch.autograd.grad(ref, xs, grad.float())
            out = qsa_attention(*xs, bits, layout, scale=scale)
            actual = torch.autograd.grad(out, xs, grad)
            for name, x, y in zip(("out", "dq", "dk", "dv"), (out, *actual), (ref, *expected)):
                err = rel(x, y)
                print(
                    f"FP32 H={h}/{kv} {name} relL2={err:.6g} max={float((x.detach().float() - y.detach().float()).abs().max()):.6g}"
                )
                self.assertLess(err, 0.01)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            PackedLayout([0, 8, 3])
        layout = PackedLayout([0, 4])
        x = torch.zeros(4, 1, 256, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            qsa_attention(x, x, x, x, layout)


if __name__ == "__main__":
    unittest.main()
