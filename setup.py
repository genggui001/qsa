"""Use pip with --no-build-isolation to build against the active CUDA PyTorch."""

import os
import runpy
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildCUDA(build_ext):
    def build_extension(self, ext):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Install a CUDA build of PyTorch and run pip with --no-build-isolation."
            ) from exc

        root = Path(__file__).resolve().parent
        torch_dir = Path(torch.__file__).resolve().parent
        cuda_home = os.getenv("CUDA_HOME")
        nvcc = shutil.which(str(Path(cuda_home) / "bin/nvcc") if cuda_home else "nvcc")
        if not nvcc:
            raise RuntimeError("Set CUDA_HOME to a CUDA Toolkit with nvcc for SM80 and SM90.")
        jobs = int(os.getenv("MAX_JOBS", "3"))
        if jobs < 1:
            raise ValueError("MAX_JOBS must be positive")
        work = Path(self.build_temp)
        work.mkdir(parents=True, exist_ok=True)
        includes = [
            "third_party/fa2",
            "third_party/cutlass/include",
            "third_party/vllm",
            torch_dir / "include",
            torch_dir / "include/torch/csrc/api/include",
        ]
        # Always include both native targets, even when building on a single A100.
        archs = runpy.run_path(str(root / "src/qsa/_arch.py"))["SUPPORTED_CAPABILITIES"]
        arch_flags = [f"-gencode=arch=compute_{m}{n},code=sm_{m}{n}" for m, n in archs]
        flags = [
            "-O3",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-std=c++17",
            *arch_flags,
            "-Xcompiler=-fPIC",
            "-DFLASH_NAMESPACE=qsa_flash",
            *(f"-I{root / path}" for path in includes),
        ]

        def compile_cuda(source):
            obj = work / (Path(source).stem + ".o")
            math_flags = [] if source.endswith("index.cu") else ["--use_fast_math"]
            subprocess.run([nvcc, *flags, *math_flags, "-c", source, "-o", obj], check=True)
            return obj

        # index.cu uses precise math for the TopK decision boundary.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            objects = list(pool.map(compile_cuda, ext.sources))
        out = Path(self.get_ext_fullpath(ext.name))
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                nvcc,
                "-shared",
                # Each .cu is self-contained. A redundant device link embeds build paths.
                "--no-device-link",
                *arch_flags,
                *objects,
                f"-L{torch_dir / 'lib'}",
                "-lc10",
                "-ltorch_cpu",
                "-lc10_cuda",
                "-o",
                out,
            ],
            check=True,
        )


setup(
    ext_modules=[
        Extension("qsa._native", ["csrc/forward.cu", "csrc/backward.cu", "csrc/index.cu"])
    ],
    cmdclass={"build_ext": BuildCUDA},
)
