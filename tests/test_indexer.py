import unittest

import torch

import qsa


def inputs(m, n):
    return (
        torch.randn(m, 4, 128, device="cuda", dtype=torch.bfloat16),
        torch.randn(n, 128, device="cuda", dtype=torch.bfloat16),
    )


@torch.no_grad()
def reference(q, k, visible):
    x = torch.einsum("thd,kd->thk", q.float(), k.float()).relu().sum(1) / (128**0.5)
    if visible is not None:
        x.masked_fill_(torch.arange(len(k), device=k.device)[None] >= visible[:, None], -torch.inf)
    return x


def stable_topk(x):
    padded = torch.nn.functional.pad(x, (0, max(0, 512 - x.size(1))), value=-torch.inf)
    values, ids = padded.sort(dim=1, stable=True, descending=True)
    return values[:, :512], ids[:, :512].masked_fill(~values[:, :512].isfinite(), -1).int()


class TestIndexer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_float32_matmul_precision("highest")

    def same(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_ready_qk(self):
        for n in (0, 1, 511, 512, 513, 1171, 10017):
            q, k = inputs(41, n)
            q[::4] = 0
            k[1::2] = k[: 2 * (n // 2) : 2]
            q.requires_grad_()
            for visible in (None, torch.arange(41, device="cuda") * 101 - 1):
                ref = reference(q, k, visible)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v, i = qsa.qsa_indexer(q, k, visible)
                    full, j = qsa.qsa_indexer(q, k, visible, return_full_scores=True)
                self.assertFalse(v.requires_grad)
                torch.testing.assert_close(full, ref, atol=1e-5, rtol=1e-5)
                vals, ids = stable_topk(full)
                self.same(v, vals)
                self.same(i, ids)
                self.same(j, ids)

    def test_framework_row_order(self):
        q, k = inputs(1031, 1172)
        visible = torch.arange(1031, device="cuda", dtype=torch.int32) + 500
        vals, ids = qsa.qsa_indexer(q, k, visible)
        # Choice of local rows and restoration are entirely outside qsa.
        for rows in (
            slice(51, 525),
            slice(3, None, 8),
            torch.randperm(len(q), device=q.device)[:133],
        ):
            v, i = qsa.qsa_indexer(q[rows], k, visible[rows])
            self.same(v, vals[rows])
            self.same(i, ids[rows])

    def test_packed_rows(self):
        q, k = inputs(19, 1223)
        qs, ks = [0, 0, 2, 7, 19], [0, 3, 3, 11, 1223]
        visible = torch.arange(19, device="cuda", dtype=torch.int32) * 100
        full, idx = qsa.qsa_indexer(q, k, visible, cu_q=qs, cu_k=ks, return_full_scores=True)
        values, ids = qsa.qsa_indexer(q, k, visible, cu_q=qs, cu_k=ks)
        self.same(idx, ids)
        for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
            mat = reference(q[a:b], k[c:d], visible[a:b])
            torch.testing.assert_close(full[a:b, : d - c], mat, atol=1e-5, rtol=1e-5)
            v, i = stable_topk(full[a:b, : d - c])
            self.assertTrue(torch.isneginf(full[a:b, d - c :]).all())
            self.same(values[a:b], v)
            self.same(ids[a:b], i)

    def test_bitmask_adapter(self):
        for lens in ([1, 2, 3], [3, 4, 5, 67, 2048, 2051, 2052, 3019]):
            layout = qsa.PackedLayout(torch.tensor([0, *lens]).cumsum(0))
            q, k = inputs(layout.tokens, layout.offsets[-1])
            full, ids = qsa.qsa_indexer(
                q,
                k,
                layout.visible,
                cu_q=layout.bounds,
                cu_k=layout.offsets,
                return_full_scores=True,
            )
            bits = qsa.pack_bitmask(ids, layout)
            for (a, b), lo, hi in zip(layout.spans, layout.offsets, layout.offsets[1:]):
                pos = torch.arange(1, b - a + 1, device=q.device)
                _, cols = stable_topk(full[a:b, : hi - lo])
                self.same(ids[a:b], cols)
                ref = torch.zeros((b - a, layout.tiles * 16), dtype=torch.bool, device=q.device)
                rows, j = torch.where(cols >= 0)
                ref[rows, cols[rows, j].long()] = True
                tail = pos % 4 != 0
                ref[pos[tail] - 1, pos[tail] // 4] = True
                shifts = torch.arange(16, device=q.device)
                packed = (ref.view(b - a, -1, 16).long() << shifts).sum(-1).T.short()
                self.same(bits[:, a:b], packed)
            self.assertFalse(bits[:, layout.tokens :].any())

    def test_tie_at_boundary(self):
        q = torch.ones(3, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.ones(2048, 128, device=q.device, dtype=q.dtype)
        k[-1] = 2
        v, ids = qsa.qsa_indexer(q, k)
        expected = torch.tensor([2047, *range(511)], device=q.device, dtype=torch.int32)
        self.same(ids, expected.expand_as(ids))
        self.assertTrue((v[:, 0] > v[:, 1]).all())

    def test_bf16_packed_partial_rows(self):
        q, k = inputs(76, 1321)
        q = q[::2]
        visible = torch.arange(76, device=q.device, dtype=torch.int32)[::2] * 21
        qs, ks = [0, 1, 1, 13, 38], [0, 0, 4, 59, 1321]
        vals, ids = qsa.qsa_indexer(q, k, visible, cu_q=qs, cu_k=ks)
        for a, b, lo, hi in zip(qs, qs[1:], ks, ks[1:]):
            v, i = qsa.qsa_indexer(q[a:b], k[lo:hi], visible[a:b])
            self.same(v, vals[a:b])
            self.same(i, ids[a:b])

    def test_empty_and_invalid(self):
        q, k = inputs(0, 3)
        self.assertEqual(qsa.qsa_indexer(q, k)[0].shape, (0, 512))
        with self.assertRaises(ValueError):
            qsa.qsa_indexer(q, k, cu_q=[0, 0])
        with self.assertRaises(ValueError):
            qsa.qsa_indexer(q, k, cu_q=[0, 0], cu_k=[0, 4])
        with self.assertRaises(ValueError):
            qsa.qsa_indexer(q.float(), k)


if __name__ == "__main__":
    unittest.main()
