from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from inference import GenerationSettings, InferenceEngine
from model import ModelConfig, SHIFT1Flash, count_parameters
from tokenizer import ByteBPETokenizer
from training.checkpoint import load_checkpoint


def _run(command: list[str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _write_fixture(work_dir: Path) -> tuple[Path, Path, str]:
    data_dir = work_dir / "synthetic-smoke-data"
    data_dir.mkdir(parents=True)
    data_path = data_dir / "smoke.jsonl"
    sample_text = "SHIFT-1 Flash synthetic smoke document 00: " + "the quick bronze fox predicts local tokens. " * 12
    with data_path.open("w", encoding="utf-8") as handle:
        for index in range(32):
            record = {"text": sample_text.replace("document 00", f"document {index:02d}")}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest_path = data_dir / "manifest.json"
    manifest = {
        "data_path": str(data_path.resolve()),
        "text_field": "text",
        "use_scope": "educational pipeline smoke test only",
        "commercial_training_authorized": False,
        "sources": [{
            "name": "SHIFT-1-Flash internally generated synthetic smoke fixture",
            "url": "generated://shift-1-flash/synthetic-smoke-fixture-v1",
            "license": "Original synthetic test fixture; no third-party dataset license",
            "permitted_use": "Pipeline validation only; exclude from production and commercial training corpora",
            "commercial_training_authorized": False,
        }],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return data_path, manifest_path, sample_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a 4-step random-init pipeline smoke test, then test resume, checkpoint reload, and generation"
    )
    parser.add_argument("--work-dir", help="new/empty directory for generated fixture and checkpoints")
    parser.add_argument("--require-gpu", action="store_true",
                        help="refuse to run unless CUDA is available")
    args = parser.parse_args()
    if args.work_dir:
        work_dir = Path(args.work_dir).expanduser().resolve()
        if work_dir.exists() and any(work_dir.iterdir()):
            raise FileExistsError(f"smoke output directory must be empty: {work_dir}")
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="shift1-flash-smoke-"))
    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("--require-gpu was set, but this runtime has no CUDA GPU")

    source_config = json.loads((ROOT / "configs/smoke.json").read_text(encoding="utf-8"))
    if source_config["training"].get("objective") != "pretrain":
        raise ValueError("pipeline smoke must use the random-initialized pretraining objective")
    source_config["training"]["max_steps"] = 4
    config_path = work_dir / "smoke-config.json"
    config_path.write_text(json.dumps(source_config, indent=2) + "\n", encoding="utf-8")

    data_path, manifest_path, sample_text = _write_fixture(work_dir)
    prepared_dir = work_dir / "prepared"
    checkpoint_dir = work_dir / "checkpoints"
    _run([
        sys.executable, "training/prepare.py", "--data", str(data_path),
        "--manifest", str(manifest_path), "--out", str(prepared_dir),
        "--vocab-size", str(source_config["model"]["vocab_size"]),
        "--validation-fraction", "0.2", "--max-train-chars", "100000",
    ])
    train_command = [sys.executable, "training/train.py", "--config", str(config_path),
                     "--tokens", str(prepared_dir), "--out", str(checkpoint_dir)]
    if args.require_gpu:
        train_command.append("--require-gpu")
    _run(train_command)

    report_path = prepared_dir / "preparation_report.json"
    prep_report = json.loads(report_path.read_text(encoding="utf-8"))
    if not prep_report.get("sources") or prep_report["sources"][0].get("commercial_training_authorized") is not False:
        raise RuntimeError("synthetic fixture provenance scope was not preserved")
    tokenizer = ByteBPETokenizer.load(prepared_dir / "tokenizer.json")
    if tokenizer.decode(tokenizer.encode(sample_text)) != sample_text:
        raise RuntimeError("smoke fixture did not round-trip through the trained tokenizer")

    checkpoint_path = checkpoint_dir / "latest.pt"
    step_checkpoint = checkpoint_dir / "checkpoint-step-00000004.pt"
    if not checkpoint_path.is_file() or not step_checkpoint.is_file():
        raise RuntimeError("training did not write both the latest and step checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("step") != 4 or checkpoint.get("model_config") is None:
        raise RuntimeError("initial saved checkpoint metadata is incomplete")
    losses = [json.loads(line) for line in (checkpoint_dir / "training_metrics.jsonl").read_text().splitlines()]
    if len(losses) != 4 or not all(math.isfinite(float(item["train_loss"])) for item in losses):
        raise RuntimeError("smoke training must produce four finite training losses")
    for item in losses:
        value = item.get("validation_loss")
        if value is not None and not math.isfinite(float(value)):
            raise RuntimeError("smoke training produced a non-finite validation loss")

    # Resume one step from the saved state to exercise optimizer/scheduler restoration.
    resumed_config = copy.deepcopy(source_config)
    resumed_config["training"]["max_steps"] = 5
    resume_config_path = work_dir / "resume-config.json"
    resume_config_path.write_text(json.dumps(resumed_config, indent=2) + "\n", encoding="utf-8")
    _run([
        sys.executable, "training/train.py", "--config", str(resume_config_path),
        "--tokens", str(prepared_dir), "--out", str(checkpoint_dir),
        "--resume", str(checkpoint_path),
    ] + (["--require-gpu"] if args.require_gpu else []))

    model_config = ModelConfig.load(checkpoint_dir / "model_config.json")
    if model_config.vocab_size != tokenizer.vocab_size:
        raise RuntimeError("checkpoint model vocabulary is incompatible with the prepared tokenizer")
    restored = SHIFT1Flash(model_config)
    metadata = load_checkpoint(checkpoint_path, restored, map_location="cpu")
    if metadata.get("step") != 5 or count_parameters(restored) != count_parameters(
            SHIFT1Flash(model_config)):
        raise RuntimeError("resumed checkpoint metadata or architecture did not reload correctly")
    engine = InferenceEngine(checkpoint_path)
    status = engine.load()
    if not status["available"] or status["training_step"] != 5:
        raise RuntimeError("inference engine could not load the resumed checkpoint")
    generated = ""
    for seed in range(5):
        torch.manual_seed(seed + 100)
        generated = engine.generate(
            "SHIFT-1 Flash",
            GenerationSettings(temperature=0.8, top_p=1.0, top_k=0,
                               repetition_penalty=1.0, max_new_tokens=16),
        )
        if generated:
            break

    final_losses = [json.loads(line) for line in (checkpoint_dir / "training_metrics.jsonl").read_text().splitlines()]
    if len(final_losses) != 5 or not all(math.isfinite(float(item["train_loss"])) for item in final_losses):
        raise RuntimeError("resumed smoke run must finish five updates with finite loss")
    if not generated:
        raise RuntimeError("reloaded checkpoint did not emit any text after five generation attempts")
    report = {
        "status": "passed",
        "device": status["device"],
        "gpu_required": args.require_gpu,
        "synthetic_fixture_only": True,
        "commercial_training_authorized": False,
        "prepared_tokenizer_vocab_size": tokenizer.vocab_size,
        "checkpoint_model_vocab_size": model_config.vocab_size,
        "train_updates": len(final_losses),
        "finite_training_losses": all(math.isfinite(float(item["train_loss"])) for item in final_losses),
        "last_training_loss": final_losses[-1]["train_loss"],
        "checkpoint_reloaded": True,
        "resumed_step": metadata["step"],
        "generation_call_completed": isinstance(generated, str),
        "generated_character_count": len(generated),
        "checkpoint_directory": str(checkpoint_dir),
    }
    (work_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
