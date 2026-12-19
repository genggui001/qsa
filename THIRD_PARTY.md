# Source provenance

The CUDA build uses vendored headers in this source distribution. No adjacent checkout is needed to compile or run the package.

| Component | Upstream revision | Local copy | Terms |
|---|---|---|---|
| FlashAttention 2.8.3 | [060c9188](https://github.com/Dao-AILab/flash-attention/tree/060c9188beec3a8b62b33a3bfa6d5d2d44975fab) | `third_party/fa2` | [BSD-3-Clause](licenses/flash-attention.txt), [authors](licenses/flash-attention-AUTHORS.txt) |
| CUTLASS headers | [dc481792](https://github.com/NVIDIA/cutlass/tree/dc4817921edda44a549197ff3a9dcf5df0636e7b) | `third_party/cutlass/include` | [BSD-3-Clause](licenses/cutlass.txt) and per-file notices |
| vLLM 0.35.0 TopK | [4cc0dd4c](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | `third_party/vllm` | [Apache-2.0](licenses/vllm.txt) and per-file notices |

The two modified FA2 headers mark the QSA changes inline. The forward kernel applies the bitmap in both loops and checks for fully masked intermediate tiles. Backward masks the recomputed scores using the warp-contiguous key order. The specialized launchers target SM80 and SM90 with the same FA2 tile shapes. The remaining vendored headers are unchanged.
