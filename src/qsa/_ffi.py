"""Internal CUDA ABI. Public wrappers validate all metadata and enter a device guard."""

import ctypes as c
import sysconfig
from pathlib import Path

import torch

_path = Path(__file__).with_name("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
_lib = c.CDLL(str(_path))
_ptr, _int = c.c_void_p, c.c_int
_lib.qsa_error.argtypes = [_int]
_lib.qsa_error.restype = c.c_char_p
_lib.qsa_filter.argtypes = [_ptr] * 3 + [_int] * 2 + [_ptr]
_lib.qsa_pack_rows.argtypes = [_ptr] * 3 + [_int] * 2 + [_ptr]
_lib.qsa_forward.argtypes = [_ptr] * 7 + [_int] * 5 + [c.c_float, _ptr]
_lib.qsa_backward.argtypes = [_ptr] * 13 + [_int] * 5 + [c.c_float, _ptr]


def launch(name, tensors, *params):
    stream = torch.cuda.current_stream()
    fn = getattr(_lib, "qsa_" + name)
    err = fn(*(t.data_ptr() for t in tensors), *params, stream.cuda_stream)
    if err:
        raise RuntimeError(f"QSA {name} CUDA error {err}: {_lib.qsa_error(err).decode()}")
