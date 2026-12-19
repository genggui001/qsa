"""CUDA architectures shipped in the QSA extension. Also read by setup.py."""

SUPPORTED_CAPABILITIES = ((8, 0), (9, 0))


def check_device(device):
    import torch

    if device.type != "cuda":
        raise ValueError(f"QSA requires a CUDA device, got {device}")
    cc = torch.cuda.get_device_capability(device)
    if cc not in SUPPORTED_CAPABILITIES:
        supported = ", ".join(f"SM{major}{minor}" for major, minor in SUPPORTED_CAPABILITIES)
        raise ValueError(f"QSA supports {supported}, got SM{cc[0]}{cc[1]} on {device}")
