from __future__ import annotations

import os
from pathlib import Path
import shutil


def estimate_parameter_count(config) -> int:
    d = config.d_model
    total = config.vocab_size * d + config.max_seq_len * d
    total += config.n_layer * (4 * d * d + 2 * d * config.d_ff + 2 * d)
    total += d  # final RMSNorm
    if not config.tie_embeddings:
        total += config.vocab_size * d
    return total


def inspect_resources(config, batch_size: int, output_dir: str | Path) -> dict:
    import torch

    parameter_count = estimate_parameter_count(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_bytes = None
    gpu_name = None
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu_bytes = int(props.total_memory)
        gpu_name = props.name
    try:
        import psutil
        ram_available = int(psutil.virtual_memory().available)
        ram_total = int(psutil.virtual_memory().total)
    except ImportError:
        ram_available = ram_total = None
    output_path = Path(output_dir).expanduser()
    disk_path = output_path if output_path.exists() else output_path.parent
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    disk_free = shutil.disk_usage(disk_path).free if disk_path.exists() else None
    # fp32 model + gradients + AdamW moments. Activation term is a conservative
    # rough estimate and excludes fragmentation/workspace allocations.
    optimizer_and_parameter_bytes = parameter_count * 16
    checkpoint_bytes = parameter_count * 12
    atomic_checkpoint_space_bytes = checkpoint_bytes * 3
    activation_bytes = batch_size * config.max_seq_len * config.d_model * config.n_layer * 12 * 4
    estimated_peak_bytes = int((optimizer_and_parameter_bytes + activation_bytes) * 1.25)
    return {
        "device": device,
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_bytes,
        "ram_available_bytes": ram_available,
        "ram_total_bytes": ram_total,
        "cpu_logical_cores": os.cpu_count(),
        "disk_free_bytes": disk_free,
        "parameters": parameter_count,
        "parameter_optimizer_bytes": optimizer_and_parameter_bytes,
        "activation_estimate_bytes": activation_bytes,
        "estimated_peak_bytes_with_headroom": estimated_peak_bytes,
        "estimated_checkpoint_bytes": checkpoint_bytes,
        "estimated_atomic_checkpoint_space_bytes": atomic_checkpoint_space_bytes,
        "estimated_tokens_per_second": None,
        "estimated_duration": "unmeasured; run a device benchmark before full training",
        "fits_gpu_memory_estimate": None if gpu_bytes is None else estimated_peak_bytes < gpu_bytes,
        "fits_checkpoint_disk_estimate": None if disk_free is None else atomic_checkpoint_space_bytes < disk_free,
    }


def enforce_resource_estimate(report: dict, require_gpu: bool = False) -> None:
    if require_gpu and report["device"] != "cuda":
        raise RuntimeError("this run requires a CUDA GPU; none is available")
    if report["device"] == "cuda" and report["fits_gpu_memory_estimate"] is False:
        needed = report["estimated_peak_bytes_with_headroom"] / 1024**3
        available = report["gpu_memory_bytes"] / 1024**3
        raise RuntimeError(
            f"estimated training memory {needed:.1f} GiB exceeds GPU memory {available:.1f} GiB; "
            "select a smaller preset or lower the micro-batch size"
        )
    if report["fits_checkpoint_disk_estimate"] is False:
        needed = report["estimated_atomic_checkpoint_space_bytes"] / 1024**3
        available = report["disk_free_bytes"] / 1024**3
        raise OSError(
            f"estimated atomic checkpoint space {needed:.1f} GiB exceeds available disk {available:.1f} GiB; "
            "select a smaller model or point the output directory at persistent storage with more space"
        )
