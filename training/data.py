from __future__ import annotations

from array import array
import hashlib
import json
import re
from pathlib import Path
import random
from typing import Iterable, Iterator
from contextlib import ExitStack

from tokenizer import ByteBPETokenizer


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[\t\f\v ]+", " ", text).strip()


def _extract_record_text(record: dict, text_field: str) -> str:
    value = record.get(text_field)
    if isinstance(value, str):
        return value
    messages = record.get("messages")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                role = str(message.get("role", "user")).strip().lower()
                parts.append(f"<|{role}|>\n{message['content'].strip()}")
        return "\n".join(parts)
    raise ValueError(f"record must contain a string field {text_field!r} or messages array")


def iter_documents(path: str | Path, text_field: str = "text") -> Iterator[str]:
    source = Path(path)
    if source.is_dir():
        for file_path in sorted(source.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".jsonl"}:
                yield from iter_documents(file_path, text_field)
        return
    if source.suffix.lower() == ".txt":
        with source.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = clean_text(line)
                if text:
                    yield text
        return
    if source.suffix.lower() == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {source}:{line_number}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"expected a JSON object at {source}:{line_number}")
                text = clean_text(_extract_record_text(record, text_field))
                if text:
                    yield text
        return
    raise ValueError(f"unsupported dataset file {source}; expected .txt, .jsonl, or a directory")


def deduplicated_documents(path: str | Path, text_field: str = "text") -> Iterator[str]:
    seen: set[str] = set()
    for document in iter_documents(path, text_field):
        digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            yield document


def validate_license_manifest(manifest_path: str | Path, data_path: str | Path) -> dict:
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(
            f"dataset manifest is required before training: {manifest_file}. "
            "Document each source, source URL, license, and permitted use."
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("dataset manifest must contain a non-empty sources list")
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("each dataset source must be a JSON object")
        if not all(isinstance(source.get(key), str) and source[key].strip()
                   for key in ("name", "url", "license", "permitted_use")):
            raise ValueError("each source needs name, url, license, and permitted_use fields")
        fields = " ".join(source[key].strip().lower()
                           for key in ("name", "url", "license", "permitted_use"))
        if ("replace with" in fields or "example.org" in fields
                or any(term in fields for term in ("todo", "tbd", "your dataset"))):
            raise ValueError(f"source {source['name']!r} still contains placeholder provenance")
        if source["license"].strip().lower() in {"unknown", "unspecified", "none"}:
            raise ValueError(f"source {source['name']!r} has no verified license")
    declared_path = manifest.get("data_path")
    requested = Path(data_path).expanduser()
    if isinstance(declared_path, str) and declared_path.strip() and Path(declared_path).expanduser() != requested:
        expected = Path(declared_path).expanduser()
        raise ValueError(f"manifest data_path {expected} does not match requested path {requested}")
    return manifest


def split_documents(documents: list[str], validation_fraction: float = 0.02, seed: int = 17) -> tuple[list[str], list[str]]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    ordered = list(documents)
    random.Random(seed).shuffle(ordered)
    if len(ordered) < 2 or validation_fraction == 0:
        return ordered, []
    validation_count = max(1, round(len(ordered) * validation_fraction))
    validation_count = min(validation_count, len(ordered) - 1)
    return ordered[validation_count:], ordered[:validation_count]


def write_token_file(documents: Iterable[str], tokenizer: ByteBPETokenizer, path: str | Path) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("wb") as handle:
        tokens = array("I")
        for document in documents:
            encoded = tokenizer.encode(document, add_eos=True)
            tokens.extend(encoded)
            count += len(encoded)
            if len(tokens) >= 1_000_000:
                tokens.tofile(handle)
                tokens = array("I")
        if tokens:
            tokens.tofile(handle)
    metadata = {"dtype": "uint32", "count": count, "tokenizer_vocab_size": tokenizer.vocab_size}
    destination.with_suffix(destination.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return count


def write_split_token_files(
    documents: Iterable[tuple[int, str]], tokenizer: ByteBPETokenizer,
    train_path: str | Path, validation_path: str | Path,
) -> tuple[int, int]:
    destinations = [Path(train_path), Path(validation_path)]
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
    counts = [0, 0]
    buffers = [array("I"), array("I")]
    with ExitStack() as stack:
        handles = [stack.enter_context(path.open("wb")) for path in destinations]
        for split, document in documents:
            if split not in (0, 1):
                raise ValueError("split id must be 0 (train) or 1 (validation)")
            encoded = tokenizer.encode(document, add_eos=True)
            buffers[split].extend(encoded)
            counts[split] += len(encoded)
            if len(buffers[split]) >= 1_000_000:
                buffers[split].tofile(handles[split])
                buffers[split] = array("I")
        for split, buffer in enumerate(buffers):
            if buffer:
                buffer.tofile(handles[split])
    for path, count in zip(destinations, counts):
        metadata = {"dtype": "uint32", "count": count, "tokenizer_vocab_size": tokenizer.vocab_size}
        path.with_suffix(path.suffix + ".json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    return counts[0], counts[1]
