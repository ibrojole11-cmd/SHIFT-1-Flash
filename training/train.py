from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import ModelConfig, SHIFT1Flash, count_parameters
from training.checkpoint import load_checkpoint, prune_step_checkpoints, save_checkpoint
from training.resources import enforce_resource_estimate, inspect_resources
from tokenizer import ByteBPETokenizer


def _batch(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device,
           labels: torch.Tensor | None = None, rows: int | None = None):
    if labels is not None:
        if rows is None or rows <= 0:
            raise ValueError("supervised fine-tuning data must declare a positive row count")
        row_ids = torch.randint(rows, (batch_size,))
        offsets = row_ids[:, None] * seq_len + torch.arange(seq_len)[None, :]
        x = tokens[offsets].long()
        y = labels[offsets].long()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    max_start = tokens.numel() - seq_len + 1
    if max_start <= 0:
        raise ValueError(f"token file needs at least {seq_len} tokens; got {tokens.numel()}")
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([tokens[start:start + seq_len] for start in starts.tolist()]).long()
    return x.to(device, non_blocking=True), x.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, tokens: torch.Tensor, batch_size: int, seq_len: int, batches: int,
             device: torch.device, autocast_context, labels=None, rows=None):
    if labels is None and tokens.numel() < seq_len:
        return None
    if labels is not None and not rows:
        return None
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = _batch(tokens, batch_size, seq_len, device, labels, rows)
        with autocast_context():
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SHIFT-1-Flash from random initialization")
    parser.add_argument("--config", required=True, help="model/training JSON, such as configs/smoke.json")
    parser.add_argument("--tokens", required=True, help="prepared token data directory")
    parser.add_argument("--out", required=True, help="persistent checkpoint/output directory")
    parser.add_argument("--resume", help="checkpoint file to resume")
    parser.add_argument("--init-from", help="pretraining checkpoint whose weights initialize a fresh SFT stage")
    parser.add_argument("--dry-run", action="store_true", help="inspect configuration/resources without training")
    parser.add_argument("--require-gpu", action="store_true", help="refuse to start without CUDA")
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from cannot be used together")

    config_payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_config_data = config_payload["model"]
    train_config = config_payload["training"]
    data_dir, output_dir = Path(args.tokens), Path(args.out)
    tokenizer = ByteBPETokenizer.load(data_dir / "tokenizer.json")
    if model_config_data["vocab_size"] != tokenizer.vocab_size:
        model_config_data["vocab_size"] = tokenizer.vocab_size
    model_config = ModelConfig(**model_config_data)
    resource_report = inspect_resources(model_config, int(train_config["batch_size"]), output_dir)
    print(json.dumps(resource_report, indent=2))
    enforce_resource_estimate(resource_report, args.require_gpu or bool(train_config.get("require_gpu", False)))
    if args.dry_run:
        print("Dry run complete; no model was trained.")
        return

    train_meta = json.loads((data_dir / "train.bin.json").read_text(encoding="utf-8"))
    val_meta = json.loads((data_dir / "val.bin.json").read_text(encoding="utf-8"))
    for meta in (train_meta, val_meta):
        if meta["tokenizer_vocab_size"] != tokenizer.vocab_size:
            raise ValueError("token file and tokenizer vocabulary sizes do not match")
    report_file = data_dir / "preparation_report.json"
    if not report_file.is_file() or not json.loads(report_file.read_text(encoding="utf-8")).get("sources"):
        raise ValueError("prepared data has no license provenance report; rerun training/prepare.py")
    provenance = json.loads(report_file.read_text(encoding="utf-8"))
    objective = str(train_config.get("objective", "pretrain"))
    if objective not in {"pretrain", "sft"}:
        raise ValueError("training objective must be pretrain or sft")
    train_tokens = torch.from_file(str(data_dir / "train.bin"), shared=False, size=train_meta["count"], dtype=torch.int32)
    val_tokens = torch.from_file(str(data_dir / "val.bin"), shared=False, size=val_meta["count"], dtype=torch.int32)
    train_labels = val_labels = None
    train_rows = val_rows = None
    if objective == "sft":
        if train_meta.get("row_width") != model_config.max_seq_len or val_meta.get("row_width") != model_config.max_seq_len:
            raise ValueError("SFT token files were prepared for a different context length")
        train_labels = torch.from_file(str(data_dir / "train.labels.bin"), shared=False, size=train_meta["count"], dtype=torch.int32)
        val_labels = torch.from_file(str(data_dir / "val.labels.bin"), shared=False, size=val_meta["count"], dtype=torch.int32)
        train_rows, val_rows = int(train_meta["rows"]), int(val_meta["rows"])
    elif train_tokens.numel() < model_config.max_seq_len:
        raise ValueError("training token file is shorter than max_seq_len")

    seed = int(train_config.get("seed", 17))
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(resource_report["device"])
    model = SHIFT1Flash(model_config).to(device)
    print(f"model_parameters={count_parameters(model):,}")
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config.get("weight_decay", 0.1)), fused=fused,
    )
    total_steps = int(train_config["max_steps"])
    warmup_steps = int(train_config.get("warmup_steps", 0))
    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step, tokens_seen, best_val_loss = 0, 0, None
    if args.init_from:
        initial = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if initial.get("format") != "shift1-checkpoint-v1":
            raise ValueError("unsupported initialization checkpoint format")
        if initial.get("model_config") != model_config.__dict__:
            raise ValueError("pretraining checkpoint architecture differs from the requested SFT model")
        model.load_state_dict(initial["model"])
    if args.resume:
        metadata = load_checkpoint(args.resume, model, optimizer, scheduler, map_location=device)
        step = int(metadata["step"])
        tokens_seen = int(metadata["tokens_seen"])
        best_val_loss = metadata.get("best_val_loss")
    if step >= total_steps:
        raise ValueError(f"checkpoint step {step} has already reached max_steps={total_steps}")

    precision = str(train_config.get("precision", "auto"))
    if device.type == "cuda" and precision in {"auto", "bf16"} and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif device.type == "cuda" and precision == "fp16":
        amp_dtype = torch.float16
    elif precision == "bf16":
        raise RuntimeError("bf16 precision requested but this device does not support CUDA bfloat16")
    elif precision == "fp16":
        raise RuntimeError("fp16 training is only enabled on CUDA")
    else:
        amp_dtype = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    def autocast_context():
        if amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_dir / "tokenizer.json")
    model_config.save(output_dir / "model_config.json")
    (output_dir / "training_config.json").write_text(
        json.dumps({"model": model_config.__dict__, "training": train_config}, indent=2) + "\n",
        encoding="utf-8",
    )
    previous_provenance_path = output_dir / "dataset_provenance.json"
    if args.resume and previous_provenance_path.is_file():
        previous_provenance = json.loads(previous_provenance_path.read_text(encoding="utf-8"))
        identity_keys = ("sources", "unique_documents", "train_documents", "validation_documents", "train_tokens", "validation_tokens", "unique_conversations", "train_conversations", "validation_conversations")
        if any(previous_provenance.get(key) != provenance.get(key) for key in identity_keys if key in previous_provenance or key in provenance):
            raise ValueError("resume data provenance does not match the checkpoint's dataset provenance")
    shutil.copy2(report_file, previous_provenance_path)
    log_path = output_dir / "training_metrics.jsonl"
    batch_size = int(train_config["batch_size"])
    seq_len = model_config.max_seq_len
    accumulation = int(train_config.get("gradient_accumulation", 1))
    eval_interval = int(train_config.get("eval_interval", 0))
    eval_batches = int(train_config.get("eval_batches", 1))
    save_interval = int(train_config.get("save_interval", 0))
    max_grad_norm = float(train_config.get("max_grad_norm", 1.0))
    started = time.monotonic()
    last_report = started
    model.train()
    while step < total_steps:
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(accumulation):
            x, y = _batch(train_tokens, batch_size, seq_len, device, train_labels, train_rows)
            with autocast_context():
                _, loss = model(x, y)
                loss = loss / accumulation
            scaler.scale(loss).backward()
            accumulated_loss += float(loss.detach().item())
            tokens_seen += batch_size * seq_len
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1
        now = time.monotonic()
        if eval_interval and (step % eval_interval == 0 or step == total_steps):
            val_loss = evaluate(model, val_tokens, batch_size, seq_len, eval_batches, device,
                                autocast_context, val_labels, val_rows)
            if val_loss is not None and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
        else:
            val_loss = None
        elapsed = max(now - last_report, 1e-9)
        metric = {
            "step": step, "train_loss": accumulated_loss, "validation_loss": val_loss,
            "validation_perplexity": None if val_loss is None else math.exp(min(val_loss, 80)),
            "tokens_seen": tokens_seen, "tokens_per_second": batch_size * seq_len * accumulation / elapsed,
            "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": now - started,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metric) + "\n")
        print(json.dumps(metric))
        last_report = now
        if save_interval and step % save_interval == 0:
            prune_step_checkpoints(output_dir, keep=0)
            save_checkpoint(output_dir / f"checkpoint-step-{step:08d}.pt", model, optimizer, scheduler,
                            model_config.__dict__, step, tokens_seen, best_val_loss)
            save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler,
                            model_config.__dict__, step, tokens_seen, best_val_loss)
            prune_step_checkpoints(output_dir, keep=1)
    save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler,
                    model_config.__dict__, step, tokens_seen, best_val_loss)
    print(json.dumps({"status": "completed", "step": step, "tokens_seen": tokens_seen,
                      "best_validation_loss": best_val_loss, "checkpoint": str(output_dir / "latest.pt")}))


if __name__ == "__main__":
    main()
