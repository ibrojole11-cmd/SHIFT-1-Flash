from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from inference import GenerationSettings, InferenceEngine
from training.data import validate_license_manifest

CATEGORIES = {
    "general_knowledge", "english_communication", "essay_writing", "coding",
    "mathematics", "reasoning", "instruction_following",
}


def normalize(value: str) -> list[str]:
    return re.findall(r"\w+", value.casefold(), flags=re.UNICODE)


def overlap_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction), normalize(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall) if common else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure held-out text loss and reference overlap for a SHIFT-1 checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", help="defaults to tokenizer.json alongside the checkpoint")
    parser.add_argument("--benchmark", required=True, help="licensed held-out JSONL with category, prompt, reference")
    parser.add_argument("--manifest", required=True, help="license manifest for held-out benchmark data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    validate_license_manifest(args.manifest, args.benchmark)
    records = []
    with Path(args.benchmark).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            category = row.get("category")
            if category not in CATEGORIES:
                raise ValueError(f"line {line_number}: category must be one of {sorted(CATEGORIES)}")
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "reference")):
                raise ValueError(f"line {line_number}: prompt and reference must be non-empty strings")
            records.append(row)
    if not records:
        raise ValueError("benchmark file contains no held-out examples")

    engine = InferenceEngine(args.checkpoint, args.tokenizer)
    engine.load()
    if engine.model is None or engine.tokenizer is None:
        raise RuntimeError("checkpoint failed to load")
    by_category: dict[str, list[dict]] = defaultdict(list)
    outputs = []
    prompt_losses = []
    settings = GenerationSettings(temperature=0.05, top_p=1.0, top_k=1,
                                  repetition_penalty=1.0, max_new_tokens=args.max_new_tokens)
    for record in records:
        prompt_ids = engine.tokenizer.encode(record["prompt"])
        context_ids = prompt_ids[-engine.model.config.max_seq_len:]
        input_ids = torch.tensor([context_ids], dtype=torch.long, device=engine.device)
        if input_ids.size(1) > 1:
            with torch.inference_mode():
                _, loss = engine.model(input_ids, input_ids)
            prompt_losses.append(float(loss.item()))
        generated = engine.generate(record["prompt"], settings)
        exact = float(" ".join(normalize(generated)) == " ".join(normalize(record["reference"])))
        f1 = overlap_f1(generated, record["reference"])
        item = {"category": record["category"], "exact_match": exact, "token_f1": f1}
        outputs.append({**item, "prompt": record["prompt"], "reference": record["reference"], "generated": generated})
        by_category[record["category"]].append(item)

    categories = {}
    for category, items in sorted(by_category.items()):
        categories[category] = {
            "examples": len(items),
            "exact_match": sum(item["exact_match"] for item in items) / len(items),
            "mean_token_f1": sum(item["token_f1"] for item in items) / len(items),
        }
    benchmark_path = Path(args.benchmark)
    report = {
        "model": "SHIFT-1-Flash",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "training_step": engine.metadata.get("step"),
        "tokens_seen": engine.metadata.get("tokens_seen"),
        "benchmark_file_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "examples": len(records),
        "mean_prompt_loss": sum(prompt_losses) / len(prompt_losses) if prompt_losses else None,
        "prompt_perplexity": None if not prompt_losses else math.exp(min(sum(prompt_losses) / len(prompt_losses), 80)),
        "metric_note": "Exact match and normalized unigram token F1 compare generations to references; these are measured overlap metrics, not semantic or safety scores.",
        "categories": categories,
        "outputs": outputs,
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("model", "training_step", "tokens_seen", "examples", "categories")}, indent=2))


if __name__ == "__main__":
    main()
