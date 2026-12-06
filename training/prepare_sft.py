from __future__ import annotations

import argparse
from array import array
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import ByteBPETokenizer
from training.data import clean_text, validate_license_manifest


def read_conversations(path: Path, messages_field: str = "messages") -> list[list[dict[str, str]]]:
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    conversations: list[list[dict[str, str]]] = []
    seen: set[str] = set()
    for file_path in files:
        if file_path.suffix.lower() != ".jsonl":
            raise ValueError("instruction fine-tuning data must be JSONL with role-based messages")
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {file_path}:{line_number}: {exc}") from exc
                messages = record.get(messages_field)
                if not isinstance(messages, list):
                    raise ValueError(f"{file_path}:{line_number} must contain a messages array")
                normalized = []
                for message in messages:
                    if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
                        raise ValueError(f"{file_path}:{line_number} contains an unsupported message")
                    content = message.get("content")
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(f"{file_path}:{line_number} has an empty message")
                    normalized.append({"role": message["role"], "content": clean_text(content)})
                if not any(item["role"] == "assistant" for item in normalized):
                    raise ValueError(f"{file_path}:{line_number} has no assistant response")
                digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode("utf-8")).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    conversations.append(normalized)
    return conversations


def make_rows(conversations, tokenizer: ByteBPETokenizer, seq_len: int) -> tuple[array, array, int]:
    token_data, label_data = array("I"), array("i")
    row_count = 0
    for conversation in conversations:
        context = [tokenizer.BOS]
        for message in conversation:
            marker = tokenizer.encode(f"<|{message['role']}|>\n")
            if message["role"] != "assistant":
                context.extend(marker)
                context.extend(tokenizer.encode(message["content"]))
                context.append(tokenizer.EOS)
                continue
            answer = tokenizer.encode(message["content"]) + [tokenizer.EOS]
            answer_cursor = 0
            while answer_cursor < len(answer):
                prefix = context + marker + answer[:answer_cursor]
                target_count = min(len(answer) - answer_cursor, seq_len - 1)
                prefix = prefix[-(seq_len - target_count):]
                target = answer[answer_cursor:answer_cursor + target_count]
                row_tokens = prefix + target
                row_labels = [-100] * len(prefix) + target
                padding = seq_len - len(row_tokens)
                row_tokens += [tokenizer.PAD] * padding
                row_labels += [-100] * padding
                token_data.extend(row_tokens)
                label_data.extend(row_labels)
                row_count += 1
                answer_cursor += len(target)
            context.extend(marker)
            context.extend(answer)
    return token_data, label_data, row_count


def save_split(name: str, conversations, tokenizer: ByteBPETokenizer, seq_len: int, output: Path) -> dict:
    tokens, labels, rows = make_rows(conversations, tokenizer, seq_len)
    if rows == 0:
        raise ValueError(f"{name} split produced no assistant target rows")
    with (output / f"{name}.bin").open("wb") as handle:
        tokens.tofile(handle)
    with (output / f"{name}.labels.bin").open("wb") as handle:
        labels.tofile(handle)
    metadata = {"dtype": "uint32", "labels_dtype": "int32", "count": len(tokens),
                "rows": rows, "row_width": seq_len, "tokenizer_vocab_size": tokenizer.vocab_size}
    (output / f"{name}.bin.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare separately masked assistant targets for SFT")
    parser.add_argument("--data", required=True, help="role-based JSONL or directory")
    parser.add_argument("--manifest", required=True, help="license manifest for instruction data")
    parser.add_argument("--tokenizer", required=True, help="pretraining tokenizer.json")
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.context_length < 2:
        raise ValueError("context length must be at least 2")
    manifest = validate_license_manifest(args.manifest, args.data)
    conversations = read_conversations(Path(args.data), manifest.get("messages_field", "messages"))
    if len(conversations) < 2:
        raise ValueError("at least two unique conversations are required for train/validation split")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    random.Random(args.seed).shuffle(conversations)
    validation_count = max(1, round(len(conversations) * args.validation_fraction))
    validation_count = min(validation_count, len(conversations) - 1)
    validation, training = conversations[:validation_count], conversations[validation_count:]
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    train_meta = save_split("train", training, tokenizer, args.context_length, output)
    val_meta = save_split("val", validation, tokenizer, args.context_length, output)
    report = {"objective": "sft", "unique_conversations": len(conversations),
              "train_conversations": len(training), "validation_conversations": len(validation),
              "train_rows": train_meta["rows"], "validation_rows": val_meta["rows"],
              "context_length": args.context_length, "tokenizer_vocab_size": tokenizer.vocab_size,
              "sources": manifest["sources"]}
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
