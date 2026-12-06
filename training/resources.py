from __future__ import annotations

import os
from pathlib import Path
import shutil

GIB = 1024 ** 3


def estimate_parameter_count(config) -> int:
    """Count unique model parameters, respecting the tied token/output weights."""
    d = config.d_model
    total = config.vocab_size * d + config.max_seq_len * d
    total += config.n_layer * (4 * d * d + 2 * d * config.d_ff + 2 * d)
    total += d  # final RMSNorm
    if not config.tie_embeddings:
        total += config.vocab_size * d
    return total


def _disk_report(path: str | Path) -> dict:
    requested = Path(path).expanduser()
    actual = requested
    while not actual.exists() and actual != actual.parent:
        actual = actual.parent
    if not actual.exists():
        return {"requested_path": str(requested), "measured_path": None,
                "free_bytes": None, "total_bytes": None}
    usage = shutil.disk_usage(actual)
    return {"requested_path": str(requested), "measured_path": str(actual),
            "free_bytes": int(usage.free), "total_bytes": int(usage.total)}


def _ram_report() -> dict:
    try:
        import psutil
        memory = psutil.virtual_memory()
        return {"total_bytes": int(memory.total), "available_bytes": int(memory.available),
                "source": "psutil"}
    except ImportError:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            return {"total_bytes": int(page_size * total_pages),
                    "available_bytes": int(page_size * available_pages), "source": "sysconf"}
        except (AttributeError, OSError, ValueError):
            return {"total_bytes": None, "available_bytes": None, "source": None}


def _kaggle_report() -> dict:
    # Only report safe runtime identifiers and presence checks. Never return Kaggle tokens.
    safe_keys = ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_KERNEL_INTEGRATION", "KAGGLE_URL_BASE")
    signals = ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_KERNEL_INTEGRATION", "KAGGLE_DATA_PROXY_TOKEN")
    return {
        "detected": any(key in os.environ for key in signals)
                    or Path("/kaggle").is_dir(),
        "run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "integration": os.environ.get("KAGGLE_KERNEL_INTEGRATION"),
        "url_base": os.environ.get("KAGGLE_URL_BASE"),
        "data_proxy_token_present": "KAGGLE_DATA_PROXY_TOKEN" in os.environ,
        "input_directory_present": Path("/kaggle/input").is_dir(),
        "working_directory_present": Path("/kaggle/working").is_dir(),
        "safe_environment_keys_present": [key for key in safe_keys if key in os.environ],
    }


def _gpu_report(torch) -> list[dict]:
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        free_bytes = total_bytes = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            free_bytes, total_bytes = int(free_bytes), int(total_bytes)
        except (RuntimeError, TypeError):
            total_bytes = int(properties.total_memory)
        try:
            with torch.cuda.device(index):
                bf16_supported = bool(torch.cuda.is_bf16_supported())
        except (AttributeError, RuntimeError):
            bf16_supported = False
        devices.append({
            "index": index,
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "free_memory_bytes": free_bytes,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "multiprocessors": int(properties.multi_processor_count),
            "bf16_supported": bf16_supported,
        })
    return devices


def inspect_resources(config, batch_size: int, output_dir: str | Path) -> dict:
    import torch

    parameter_count = estimate_parameter_count(config)
    cuda_available = bool(torch.cuda.is_available())
    devices = _gpu_report(torch) if cuda_available else []
    selected_gpu = devices[0] if devices else None
    device = "cuda" if selected_gpu else "cpu"
    output_path = Path(output_dir).expanduser()
    project_disk = _disk_report(output_path)
    kaggle_working_disk = _disk_report("/kaggle/working") if Path("/kaggle/working").exists() else None
    root_disk = _disk_report("/")
    ram = _ram_report()

    # FP32 parameter, gradient, and AdamW moments; conservative activation estimate.
    optimizer_and_parameter_bytes = parameter_count * 16
    checkpoint_bytes = parameter_count * 12
    atomic_checkpoint_space_bytes = checkpoint_bytes * 3
    activation_bytes = batch_size * config.max_seq_len * config.d_model * config.n_layer * 12 * 4
    estimated_peak_bytes = int((optimizer_and_parameter_bytes + activation_bytes) * 1.25)
    gpu_free_bytes = selected_gpu["free_memory_bytes"] if selected_gpu else None
    gpu_total_bytes = selected_gpu["total_memory_bytes"] if selected_gpu else None
    disk_free_bytes = project_disk["free_bytes"]
    try:
        cudnn_version = torch.backends.cudnn.version()
    except (AttributeError, RuntimeError):
        cudnn_version = None

    return {
        "device": device,
        "selected_device": "cuda:0" if selected_gpu else "cpu",
        "cuda_available": cuda_available,
        "torch_version": str(torch.__version__),
        "torch_cuda_runtime_version": torch.version.cuda,
        "cudnn_version": cudnn_version,
        "gpu_count": len(devices),
        "gpus": devices,
        "gpu_name": selected_gpu["name"] if selected_gpu else None,
        "gpu_memory_bytes": gpu_total_bytes,
        "gpu_free_memory_bytes": gpu_free_bytes,
        "gpu_memory_is_aggregated": False,
        "trainer_uses_single_gpu": True,
        "ram": ram,
        "ram_available_bytes": ram["available_bytes"],
        "ram_total_bytes": ram["total_bytes"],
        "cpu_logical_cores": os.cpu_count(),
        "disks": {"output": project_disk, "kaggle_working": kaggle_working_disk,
                  "root": root_disk},
        "disk_free_bytes": disk_free_bytes,
        "kaggle_environment": _kaggle_report(),
        "parameters": parameter_count,
        "parameter_optimizer_bytes": optimizer_and_parameter_bytes,
        "activation_estimate_bytes": activation_bytes,
        "estimated_peak_bytes_with_headroom": estimated_peak_bytes,
        "estimated_checkpoint_bytes": checkpoint_bytes,
        "estimated_atomic_checkpoint_space_bytes": atomic_checkpoint_space_bytes,
        "estimated_tokens_per_second": None,
        "estimated_duration": "unmeasured; run scripts/benchmark.py on the selected GPU",
        "fits_gpu_memory_estimate": None if gpu_free_bytes is None else estimated_peak_bytes < gpu_free_bytes,
        "fits_checkpoint_disk_estimate": None if disk_free_bytes is None else atomic_checkpoint_space_bytes < disk_free_bytes,
        "multi_gpu_note": "GPU VRAM is reported per device; this trainer uses cuda:0 and does not pool GPU memory.",
    }


def enforce_resource_estimate(report: dict, require_gpu: bool = False) -> None:
    if require_gpu and not report["cuda_available"]:
        raise RuntimeError("this run requires a CUDA GPU; none is available")
    if report["cuda_available"] and report["fits_gpu_memory_estimate"] is False:
        needed = report["estimated_peak_bytes_with_headroom"] / GIB
        available = report["gpu_free_memory_bytes"] / GIB
        raise RuntimeError(
            f"estimated training memory {needed:.1f} GiB exceeds free memory on cuda:0 "
            f"({available:.1f} GiB); select a smaller preset or lower the micro-batch size"
        )
    if report["fits_checkpoint_disk_estimate"] is False:
        needed = report["estimated_atomic_checkpoint_space_bytes"] / GIB
        available = report["disk_free_bytes"] / GIB
        raise OSError(
            f"estimated atomic checkpoint space {needed:.1f} GiB exceeds available disk {available:.1f} GiB; "
            "select a smaller model or point the output directory at persistent storage with more space"
        )
