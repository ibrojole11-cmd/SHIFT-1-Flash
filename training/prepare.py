from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import ByteBPETokenizer
from training.data import iter_documents, validate_license_manifest, write_split_token_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate licensed text and build SHIFT-1 token files")
    parser.add_argument("--data", required=True, help=".txt/.jsonl file or a directory containing them")
    parser.add_argument("--manifest", required=True, help="JSON manifest documenting source licenses and permitted use")
    parser.add_argument("--out", required=True, help="directory for tokenizer.json and train/val token files")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-train-chars", type=int, default=2_000_000,
                        help="maximum characters used to learn BPE merges; 0 uses all training text")
    args = parser.parse_args()

    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if args.max_train_chars < 0:
        raise ValueError("max_train_chars must be non-negative")
    manifest = validate_license_manifest(args.manifest, args.data)
    text_field = manifest.get("text_field", "text")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="shift1-dedup-") as temporary_directory:
        database = sqlite3.connect(Path(temporary_directory) / "document-hashes.sqlite3")
        database.execute("PRAGMA journal_mode=OFF")
        database.execute("PRAGMA synchronous=OFF")
        database.execute("CREATE TABLE documents (digest BLOB PRIMARY KEY, split_score BLOB NOT NULL, split INTEGER NOT NULL, sampled INTEGER NOT NULL DEFAULT 0, emitted INTEGER NOT NULL DEFAULT 0)")
        unique_documents = 0
        for document in iter_documents(args.data, text_field):
            digest = hashlib.sha256(document.encode("utf-8")).digest()
            score = hashlib.sha256(f"{args.seed}:".encode("ascii") + digest).digest()[:8]
            split = int(int.from_bytes(score, "big") / 2**64 < args.validation_fraction)
            cursor = database.execute("INSERT OR IGNORE INTO documents(digest,split_score,split) VALUES(?,?,?)", (digest, score, split))
            if cursor.rowcount:
                unique_documents += 1
                if unique_documents % 10_000 == 0:
                    database.commit()
        database.commit()
        if unique_documents < 2:
            database.close()
            raise SystemExit("at least two unique documents are required for a train/validation split")

        train_documents = database.execute("SELECT COUNT(*) FROM documents WHERE split=0").fetchone()[0]
        validation_documents = database.execute("SELECT COUNT(*) FROM documents WHERE split=1").fetchone()[0]
        if validation_documents == 0:
            digest = database.execute("SELECT digest FROM documents ORDER BY split_score,digest LIMIT 1").fetchone()[0]
            database.execute("UPDATE documents SET split=1 WHERE digest=?", (digest,))
        elif train_documents == 0:
            digest = database.execute("SELECT digest FROM documents ORDER BY split_score DESC,digest DESC LIMIT 1").fetchone()[0]
            database.execute("UPDATE documents SET split=0 WHERE digest=?", (digest,))
        database.commit()
        train_documents = database.execute("SELECT COUNT(*) FROM documents WHERE split=0").fetchone()[0]
        validation_documents = database.execute("SELECT COUNT(*) FROM documents WHERE split=1").fetchone()[0]

        def unique_assigned_documents(split_number: int, marker: str):
            if marker not in {"sampled", "emitted"}:
                raise ValueError("invalid streaming document marker")
            for document in iter_documents(args.data, text_field):
                digest = hashlib.sha256(document.encode("utf-8")).digest()
                cursor = database.execute(
                    f"UPDATE documents SET {marker}=1 WHERE digest=? AND split=? AND {marker}=0",
                    (digest, split_number),
                )
                if cursor.rowcount:
                    yield document

        def unique_documents_with_split():
            for document in iter_documents(args.data, text_field):
                digest = hashlib.sha256(document.encode("utf-8")).digest()
                cursor = database.execute(
                    "UPDATE documents SET emitted=1 WHERE digest=? AND emitted=0", (digest,)
                )
                if cursor.rowcount:
                    split_number = database.execute(
                        "SELECT split FROM documents WHERE digest=?", (digest,)
                    ).fetchone()[0]
                    yield split_number, document

        consumed = 0
        def tokenizer_samples():
            nonlocal consumed
            for document in unique_assigned_documents(0, "sampled"):
                if args.max_train_chars and consumed >= args.max_train_chars:
                    break
                consumed += len(document)
                yield document

        tokenizer = ByteBPETokenizer().fit(tokenizer_samples(), vocab_size=args.vocab_size)
        tokenizer.save(output / "tokenizer.json")
        train_count, val_count = write_split_token_files(
            unique_documents_with_split(), tokenizer, output / "train.bin", output / "val.bin"
        )
        database.close()
    report = {
        "unique_documents": unique_documents, "train_documents": train_documents,
        "validation_documents": validation_documents, "tokenizer_training_characters": consumed,
        "vocab_size": tokenizer.vocab_size, "train_tokens": train_count,
        "validation_tokens": val_count, "sources": manifest["sources"],
    }
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
