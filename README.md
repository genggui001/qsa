# QSA

QSA 提供两个可独立调用的 PyTorch 算子。Indexer 对压缩后的 K 块评分并返回每行的 Top 512，Attention 使用位掩码执行因果 FlashAttention-2，支持 Q、K、V 的一阶反向。两者都支持按文档拼接的变长输入。

适用于 Linux 上的 NVIDIA SM80 和 SM90。已在 A100 和 H20 上验证，使用 BF16 输入和 FP32 累加。详见 [测试方法和性能数据](docs/benchmarks.md)。

## 安装

先安装匹配的 CUDA 版 PyTorch 和 Triton。实测组合为 Python 3.12、PyTorch 2.13.0+cu132、Triton 3.7.1、CUDA 13.2。预编译 wheel 面向这套环境和 Linux x86-64，其他 PyTorch 或 CUDA 组合建议从源码构建。

```bash
python -m pip install ./qsa-0.5.0-cp312-cp312-linux_x86_64.whl
```

在仓库或解压后的源码包根目录构建时，需要能编译 SM80 和 SM90 的 CUDA Toolkit、兼容的 C++ 编译器、setuptools 77+ 和 wheel。构建使用当前 Python 环境的 PyTorch 头文件。若 nvcc 未加入 PATH，请将 CUDA_HOME 设为 Toolkit 根目录。

```bash
python -m pip install 'setuptools>=77' wheel
MAX_JOBS=3 python -m pip install --no-build-isolation .
```

同一个扩展包含两种架构的机器码。运行时不需要额外安装 flash-attn、vLLM 或训练框架。Triton 内核首次运行时会编译。

## 快速开始

以下示例将两个文档打包，在文档内选择完整的四 token 块，补入当前尾块，然后执行因果注意力和反向传播。

```python
import torch
import qsa

layout = qsa.PackedLayout([0, 35, 4097], device="cuda")
t = layout.tokens


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


iq = rand(t, 4, 128)
ik = rand(layout.offsets[-1], 128)
scores, ids = qsa.qsa_indexer(iq, ik, layout.visible, cu_q=layout.bounds, cu_k=layout.offsets)
bits = qsa.pack_bitmask(ids, layout)

q, k, v = [rand(t, heads, 256).requires_grad_() for heads in (2, 1, 1)]
out = qsa.qsa_attention(q, k, v, bits, layout)
dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
```

## 接口约定

### `qsa_indexer(q, k, visible=None, *, cu_q=None, cu_k=None, return_full_scores=False)`

输入是已投影的 BF16 索引 Q 和已压缩的 BF16 索引 K，两者位于同一张 CUDA 卡。每个 K 块代表连续 4 个 token。每行分数为 `sum_h relu(dot(q[i,h], k[j])) / sqrt(128)`。Indexer 不记录梯度。

| 参数 | 形状与含义 |
|---|---|
| `q` | `[M, 4, 128]`，M 为本次传入的查询行数，允许空输入和非连续行 |
| `k` | `[N, 128]`，每个文档最多 32,768 个完整块 |
| `visible` | 同设备的 int32 或 int64 向量 `[M]`，每行可见的文档内前缀块数，裁剪到该文档范围 |
| `cu_q`、`cu_k` | 同时传入或同时省略。分别是查询行与压缩块的累积边界，从 0 开始，末项为 M、N，文档数相同，允许空段 |

**省略 visible 会使每行看到当前文档的全部 K 块。** 因果训练应传 `layout.visible`。若只传部分 Q 行，请用行在原文档内从零开始的位置计算 `(position + 1) // 4`。

默认返回 `(scores, ids)`，均为 `[M, 512]`。分数为 FP32，块号为文档内从零开始的 int32，按分数降序，同分时小块号优先。不足 512 项时填充 `(-inf, -1)`。近似同分项可能因浮点累加顺序改变排名或边界选块。

设置 `return_full_scores=True` 后，分数改为按原始列顺序返回的 `[M, 每段最大块数]`，不可见列填负无穷。块号仍为 Top 512。临时标量分数按行分批，每批至多 256 MiB，完整分数输出所需显存另计。

### `PackedLayout(cu_seqlens, device=None)` 和 `pack_bitmask(indices, layout)`

整包 token 边界必须从 0 开始且非递减，自动跳过空文档。整包最多 131,072 个 token、65,535 个非空文档。布局可跨层复用。边界传入 CUDA 张量时会同步读取。

- `layout.bounds` 表示 token 累积边界，`layout.offsets` 表示每段分别整除 4 后的完整块累积边界。
- `layout.visible` 是每个 token 可见的完整块数。打包器会补入当前未满 4 个 token 的尾块。
- 输入块号必须已恢复为整包顺序 `[T, 512]`。输出为 int16 位掩码 `[ceil(最长段长度 / 64), T + 128]`。

### `qsa_attention(q, k, v, mask, layout, *, scale=0.0625)`

主注意力 Q 为 BF16 `[T, Hq, 256]`，K、V 为 BF16 `[T, Hkv, 256]`。要求 `1 ≤ Hkv ≤ Hq ≤ 128` 且 Hq 能被 Hkv 整除。输出与 Q 同形状。请使用与打包时相同的文档布局。

支持因果自注意力，无 dropout。dQ 使用 FP32 原子累加，启用 PyTorch 确定性算法时反向会报错。投影、归一化、位置编码、池化、行分片和跨卡通信由调用方处理。Attention 要求 Q、K、V 覆盖整个包。

## 测试与开发

从安装好 qsa 的环境中，在仓库根目录运行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python benchmarks/portable.py --sizes 32 --output results/32k.json
```

[测试方法](docs/benchmarks.md) 包含 64K、128K 和文档隔离检查。[开发与发布说明](docs/development.md) 介绍目录结构、源码构建和发布前验证。

## 许可证

QSA 自有代码采用 [Apache-2.0](LICENSE)。随包分发的 FlashAttention、CUTLASS 和 vLLM 组件保留各自的许可证，见 [第三方来源与修改说明](THIRD_PARTY.md) 和 [NOTICE](NOTICE)。
