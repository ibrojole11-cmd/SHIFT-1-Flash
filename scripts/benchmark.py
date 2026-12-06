from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from model import ModelConfig, SHIFT1Flash, count_parameters
from training.resources import enforce_resource_estimate, inspect_resources


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure synthetic optimizer-step throughput without saving weights")
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-steps", type=int, default=5)
    args = parser.parse_args()
    if args.warmup_steps < 0 or args.measure_steps < 1:
        raise ValueError("warmup steps must be non-negative and measure steps positive")
    config_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_config = ModelConfig(**config_data["model"])
    training = config_data["training"]
    batch_size = args.batch_size or int(training["batch_size"])
    device_report = inspect_resources(model_config, batch_size, "./checkpoints")
    enforce_resource_estimate(device_report, bool(training.get("require_gpu", False)))
    device = torch.device(device_report["device"])
    model = SHIFT1Flash(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]), fused=device.type == "cuda")
    precision = training.get("precision", "auto")
    if device.type == "cuda" and precision in {"auto", "bf16"} and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif device.type == "cuda" and precision == "fp16":
        amp_dtype = torch.float16
    elif precision == "bf16":
        raise RuntimeError("bf16 benchmark requires a CUDA device with bfloat16 support")
    elif precision == "fp16":
        raise RuntimeError("fp16 benchmark is only enabled on CUDA")
    else:
        amp_dtype = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    accumulation = int(training.get("gradient_accumulation", 1))
    batch_tokens = batch_size * model_config.max_seq_len * accumulation
    measured_seconds = 0.0
    initial_allocated_bytes = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        initial_allocated_bytes = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    for index in range(args.warmup_steps + args.measure_steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            inputs = torch.randint(0, model_config.vocab_size, (batch_size, model_config.max_seq_len), device=device)
            context = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else nullcontext()
            with context:
                _, loss = model(inputs, inputs)
                loss = loss / accumulation
                scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("max_grad_norm", 1.0)))
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if index >= args.warmup_steps:
            measured_seconds += elapsed
    tokens_per_second = batch_tokens * args.measure_steps / measured_seconds
    planned_tokens = int(training["max_steps"]) * batch_tokens
    compute_only_hours = planned_tokens / tokens_per_second / 3600
    duration_scenarios = {
        f"with_{int(overhead * 100)}_percent_non_step_overhead": {
            "hours": compute_only_hours * (1.0 + overhead),
            "days": compute_only_hours * (1.0 + overhead) / 24.0,
        }
        for overhead in (0.10, 0.25, 0.50)
    }
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    report = {
        "device": device_report,
        "benchmark_device": str(device),
        "gpu_memory_is_aggregated": False,
        "model_parameters": count_parameters(model),
        "batch_size": batch_size,
        "sequence_length": model_config.max_seq_len,
        "gradient_accumulation": accumulation,
        "tokens_per_optimizer_step": batch_tokens,
        "measured_tokens_per_second": tokens_per_second,
        "warmup_steps": args.warmup_steps,
        "measured_optimizer_steps": args.measure_steps,
        "measured_wall_seconds": measured_seconds,
        "gpu_memory": None if device.type != "cuda" else {
            "selected_device": str(device),
            "initial_allocated_bytes": initial_allocated_bytes,
            "peak_allocated_bytes": peak_allocated_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "peak_allocated_delta_bytes": max(0, peak_allocated_bytes - initial_allocated_bytes),
            "selected_gpu_total_bytes": device_report["gpu_memory_bytes"],
            "selected_gpu_free_before_benchmark_bytes": device_report["gpu_free_memory_bytes"],
        },
        "configured_steps": int(training["max_steps"]),
        "configured_tokens_per_step": batch_tokens,
        "configured_total_training_tokens": planned_tokens,
        "compute_only_duration_hours": compute_only_hours,
        "duration_scenarios": duration_scenarios,
        "duration_note": "Duration scenarios start from measured synthetic-batch throughput. The 10/25/50% additions are planning allowances, not measured validation/checkpoint overhead; session limits, throttling, interruptions, and data preparation are excluded.",
        "training_updates_saved": False,
        "optimizer_updates_saved": False,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
