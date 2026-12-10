import torch


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(name)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Check the PyTorch build and NVIDIA driver.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is not visible to PyTorch.")
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable. Check the PyTorch build and Apple GPU access.")
        if device.index not in (None, 0):
            raise ValueError("MPS supports only device index 0.")
    elif device.type != "cpu":
        raise ValueError("Select auto, cpu, mps, cuda or cuda:N.")
    return device
