from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from legged_gym import LEGGED_GYM_ROOT_DIR


def infer_training_mode(env_or_cfg: Any) -> str:
    cfg = getattr(env_or_cfg, "cfg", env_or_cfg)
    sonic_cfg = getattr(cfg, "sonic", None)
    if sonic_cfg is None or not getattr(sonic_cfg, "enabled", False):
        return "baseline"

    backend = str(getattr(sonic_cfg, "backend", "onnx")).lower()
    if backend == "onnx":
        return "sonic"
    return f"sonic_{backend}"


def build_sonic_log_dir(env_or_cfg: Any, num_envs: int, max_iterations: int, root_dir: str | None = None) -> str:
    if root_dir is None:
        root_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", "sonic")
    os.makedirs(root_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    mode = infer_training_mode(env_or_cfg)
    run_name = f"{timestamp}_{mode}_env{num_envs}_iteration_{max_iterations}"
    return os.path.join(root_dir, run_name)


def _resolve_cuda_device(device):
    import torch

    if not torch.cuda.is_available():
        return None

    if device is None:
        return torch.device("cuda:0")

    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        return None
    return torch_device


def get_gpu_memory_snapshot(device):
    import torch

    cuda_device = _resolve_cuda_device(device)
    if cuda_device is None:
        return None

    free_bytes, total_bytes = torch.cuda.mem_get_info(cuda_device)
    allocated_bytes = torch.cuda.memory_allocated(cuda_device)
    reserved_bytes = torch.cuda.memory_reserved(cuda_device)
    device_index = cuda_device.index if cuda_device.index is not None else torch.cuda.current_device()

    return {
        "device": str(cuda_device),
        "device_name": torch.cuda.get_device_name(device_index),
        "total_gib": total_bytes / (1024 ** 3),
        "free_gib": free_bytes / (1024 ** 3),
        "allocated_gib": allocated_bytes / (1024 ** 3),
        "reserved_gib": reserved_bytes / (1024 ** 3),
    }


def format_gpu_memory_snapshot(snapshot: dict[str, float | int | str] | None) -> list[str]:
    if snapshot is None:
        return ["GPU memory before training: unavailable (CUDA not enabled on the RL device)."]

    return [
        "GPU memory before training:",
        (
            f"  device={snapshot['device']} ({snapshot['device_name']}) "
            f"total={snapshot['total_gib']:.2f} GiB free={snapshot['free_gib']:.2f} GiB"
        ),
        (
            f"  allocated={snapshot['allocated_gib']:.2f} GiB "
            f"reserved={snapshot['reserved_gib']:.2f} GiB"
        ),
    ]
