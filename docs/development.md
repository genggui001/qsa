# 开发与发布

| 目录 | 内容 |
|---|---|
| `src/qsa/` | PyTorch 接口、布局、Triton 评分与排序内核、CUDA 调用封装 |
| `csrc/` | CUDA 入口、位掩码打包、FA2 前向与反向分派 |
| `third_party/` | 编译所需的上游头文件，修订号和修改说明见 [第三方来源](../THIRD_PARTY.md) |
| `tests/` | FP32 对照、设备检查、文档边界、同分排序和梯度 |
| `benchmarks/` | 合成数据测速、文档隔离与机器码检查 |

## 从工作区验证改动

在安装好 CUDA 版 PyTorch、Triton、setuptools 77+ 和 wheel 的环境中运行。使用可写的独立虚拟环境，修改 CUDA 源码后重新构建扩展。

```bash
python -m pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v
python benchmarks/verify_arch.py
```

`verify_arch.py` 需要 CUDA Toolkit 的 cuobjdump。它检查两个架构的 CUDA 内核和 Triton 离线编译结果，实卡精度另由单测与基准覆盖。

## 从 Git 提交打包

在干净的 Git 仓库根目录执行。需要 Git 和 binutils 的 readelf。脚本克隆当前提交，先生成源码包，再仅用该源码包构建 wheel，检查源码完整性、许可证、扩展文件及运行时搜索路径。不会推送仓库或上传制品。

```bash
python scripts/build_release.py
cd release/0.5.0
sha256sum -c SHA256SUMS
```

输出目录已存在时，可通过 `--out` 指向新的父目录。若 Conda 编译器自动嵌入本机的绝对 RPATH，可选择兼容的系统主机编译器，并在构建子进程中取消设置注入编译器的 `NVCC_PREPEND_FLAGS`。

在兼容的独立环境中安装构建好的 wheel，分别在 SM80、SM90 上运行单测和 [长序列基准](benchmarks.md)。发布时请注明 Python、PyTorch、CUDA 和平台版本。此处构建的是 Linux 本机 wheel，未做 manylinux 兼容性认证。
