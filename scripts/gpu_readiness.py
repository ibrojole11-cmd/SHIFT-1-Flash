from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import ModelConfig
from training.resources import inspect_resources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report CUDA devices, per-GPU VRAM, RAM, disk, Kaggle runtime, and model fit"
    )
    parser.add_argument("--config", default=str(ROOT / "configs/full.json"),
                        help="configuration JSON (defaults to the 345M preset)")
    parser.add_argument("--out", default="/kaggle/working/shift1-checkpoints",
                        help="checkpoint path used for the disk-space check")
    parser.add_argument("--batch-size", type=int,
                        help="override micro-batch size for the per-GPU memory estimate")
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config = ModelConfig(**payload["model"])
    batch_size = args.batch_size or int(payload["training"]["batch_size"])
    report = inspect_resources(config, batch_size, args.out)
    training = payload["training"]
    report["configured_training_steps"] = int(training["max_steps"])
    report["configured_gradient_accumulation"] = int(training.get("gradient_accumulation", 1))
    report["configured_precision"] = str(training.get("precision", "auto"))
    selected_gpu = report["gpus"][0] if report["gpus"] else None
    bf16_ok = bool(selected_gpu and selected_gpu["bf16_supported"])
    needs_bf16 = report["configured_precision"] == "bf16"
    report["readiness"] = {
        "cuda_detected": report["cuda_available"],
        "model_memory_estimate_fits_selected_gpu": report["fits_gpu_memory_estimate"],
        "checkpoint_space_estimate_fits_output_disk": report["fits_checkpoint_disk_estimate"],
        "configured_precision_supported": not needs_bf16 or bf16_ok,
        "ready_for_configured_gpu_run": bool(
            report["cuda_available"] and report["fits_gpu_memory_estimate"]
            and report["fits_checkpoint_disk_estimate"]
            and (not needs_bf16 or bf16_ok)
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
