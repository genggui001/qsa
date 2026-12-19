"""Inspect the installed extension and cross-compile Triton. No GPU kernels run here."""

import re
import subprocess
from importlib.metadata import version

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from qsa._arch import SUPPORTED_CAPABILITIES
from qsa._ffi import _path
from qsa._score import _score_kernel
from qsa._topk import _order, _resolve_ties


def native(sm):
    sass = subprocess.check_output(
        ["cuobjdump", "--dump-sass", "--gpu-architecture", f"sm_{sm}", str(_path)],
        text=True,
    )
    funcs = re.split(r"Function\s*:\s*", sass)[1:]
    for name in (
        "qsa_fwd_kernel",
        "qsa_bwd_kernel",
        "qsa_delta_kernel",
        "qsa_convert_kernel",
        "pack_kernel",
        "FilteredTopKUnifiedKernel",
    ):
        matches = [s for s in funcs if name in s.splitlines()[0]]
        if not matches:
            raise RuntimeError(f"sm_{sm} lacks {name}")
        op = ""
        if name == "qsa_bwd_kernel" and len(matches) < 2:
            raise RuntimeError(f"missing backward specialization on sm_{sm}")
        if name in ("qsa_fwd_kernel", "qsa_bwd_kernel"):
            for body in matches:
                mma = re.search(r"\bH(?:G)?MMA\.\w+\.F32\.BF16\b", body)
                if not mma:
                    raise RuntimeError(f"no BF16 MMA found in {name} on sm_{sm}")
                op = mma[0]
        print(f"sm_{sm} CUDA {name} x{len(matches)} {op}".strip())


def compile_triton(sm, fn, types, constants, warps, aligned, **options):
    signature = dict(zip(fn.arg_names, types.split() + ["constexpr"] * len(constants), strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i in aligned}
    src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
    kernel = triton.compile(
        src, target=GPUTarget("cuda", sm, 32), options=dict(num_warps=warps, **options)
    )
    cubin = kernel.asm["cubin"]
    ptx = kernel.asm["ptx"]
    target = re.search(r"\.target\s+(sm_\w+)", ptx)[1]
    if not cubin.startswith(b"\x7fELF") or target not in (f"sm_{sm}", f"sm_{sm}a"):
        raise RuntimeError(f"invalid compilation for sm_{sm}: {target}")
    if kernel.metadata.shared > {80: 163, 90: 227}[sm] * 1024:
        raise RuntimeError(f"excessive shared memory on sm_{sm}")
    op = ""
    if fn is _score_kernel:
        mma = re.search(r"(?:wgmma\.mma_async|mma\.sync)[.\w]*\.f32\.bf16\.bf16", ptx)
        if not mma:
            raise RuntimeError(f"no BF16 MMA for {target}")
        op = mma[0]
    print(
        f"{target} Triton {fn.__name__} {constants} cubin={len(cubin)} "
        f"shared={kernel.metadata.shared} {op}".strip()
    )


def main():
    print(f"qsa {version('qsa')}   Triton {triton.__version__}   {_path.name}")
    for major, minor in SUPPORTED_CAPABILITIES:
        sm = 10 * major + minor
        native(sm)
        compile_triton(
            sm,
            _score_kernel,
            "*bf16 *bf16 *i32 *fp32 i32 i32",
            {"BQ": 32, "BK": 64, "GROUP": 16},
            4,
            (0, 1, 2, 3, 5),
            num_stages=2,
        )
        for block in (1024, 2048, 4096, 8192, 16384, 32768):
            compile_triton(
                sm, _resolve_ties, "*i32 *fp32 *i32 i32", {"BLOCK": block}, 8, (0, 1, 2, 3)
            )
        for write in (False, True):
            compile_triton(
                sm,
                _order,
                "*i32 *fp32 *i32 *fp32 i32",
                {"WRITE_VALUES": write},
                4,
                (0, 1, 2, 3, 4),
            )
    print("PASS: offline checks only")


if __name__ == "__main__":
    main()
