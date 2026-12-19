"""Runtime dispatch policy and a packed, end-to-end GPU regression."""

import unittest
from unittest.mock import patch

import torch

import qsa
from qsa._arch import check_device


class TestDevices(unittest.TestCase):
    @patch("torch.cuda.get_device_capability")
    def test_target_device(self, capability):
        device = torch.device("cuda:3")
        for cc in ((8, 0), (9, 0)):
            capability.return_value = cc
            check_device(device)
            capability.assert_called_with(device)
        for cc in ((7, 5), (8, 6), (8, 9), (10, 0)):
            capability.return_value = cc
            with self.assertRaisesRegex(ValueError, f"got SM{cc[0]}{cc[1]}"):
                check_device(device)

    @patch("torch.cuda.get_device_capability")
    def test_cpu(self, capability):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            qsa.PackedLayout([0, 4], device="cpu")
        capability.assert_not_called()

    def test_packed_pipeline(self):
        # Cross the 512-key threshold and include a partial block and an empty doc.
        torch.manual_seed(45)
        torch.set_float32_matmul_precision("highest")
        layout = qsa.PackedLayout([0, 33, 33, 2276])
        device = layout.device
        print("GPU", torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))

        def rand(*shape):
            return torch.randn(*shape, device=device, dtype=torch.bfloat16)

        iq, ik = rand(layout.tokens, 4, 128), rand(layout.offsets[-1], 128)
        scores, ids = qsa.qsa_indexer(
            iq, ik, layout.visible, cu_q=layout.bounds, cu_k=layout.offsets
        )
        self.assertTrue(torch.equal(scores.isfinite(), ids >= 0))
        bits = qsa.pack_bitmask(ids, layout)
        xs = [rand(layout.tokens, h, 256).requires_grad_() for h in (2, 1, 1)]
        grad = rand(*xs[0].shape)
        out = qsa.qsa_attention(*xs, bits, layout)
        grads = torch.autograd.grad(out, xs, grad)

        # Independent FP32 reference from the selected IDs, without the bitmask.
        targets = []
        for a, b in layout.spans:
            n = b - a
            groups = torch.zeros(n, (n + 3) // 4, dtype=torch.bool, device=device)
            i, j = torch.where(ids[a:b] >= 0)
            groups[i, ids[a:b][i, j].long()] = True
            row = torch.arange(n, device=device)
            tail = row[(row + 1) % 4 != 0]
            groups[tail, tail // 4] = True
            mask = groups.repeat_interleave(4, dim=1)[:, :n].tril()
            q, k, v = (x[a:b].float().transpose(0, 1) for x in xs)
            logits = q @ k.transpose(1, 2) / 16
            probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
            targets.append((probs @ v).transpose(0, 1))
        ref = torch.cat(targets)
        expected = torch.autograd.grad(ref, xs, grad.float())
        for name, got, want in zip(("out", "dq", "dk", "dv"), (out, *grads), (ref, *expected)):
            err = (
                got.detach().float() - want.detach().float()
            ).norm() / want.detach().float().norm()
            print(f"packed pipeline {name} relL2={err.item():.6g}")
            self.assertLess(err.item(), 0.01, name)
