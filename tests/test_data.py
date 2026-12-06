import json

import pytest

from tokenizer import ByteBPETokenizer
from training.data import deduplicated_documents, split_documents, validate_license_manifest, write_split_token_files, write_token_file
from training.prepare_sft import make_rows


def test_license_provenance_is_required(tmp_path):
    data = tmp_path / "train.txt"
    data.write_text("one\ntwo\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        validate_license_manifest(tmp_path / "missing.json", data)


def test_license_manifest_rejects_example_placeholders(tmp_path):
    data = tmp_path / "train.txt"
    data.write_text("one\ntwo\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "data_path": str(data),
        "sources": [{
            "name": "Replace with the dataset name",
            "url": "https://example.org/dataset",
            "license": "Replace with the exact license identifier",
            "permitted_use": "Document the license terms",
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder provenance"):
        validate_license_manifest(manifest, data)


def test_dedup_split_and_token_file(tmp_path):
    data = tmp_path / "train.txt"
    data.write_text("repeat\nrepeat\nsecond unique document\n", encoding="utf-8")
    docs = list(deduplicated_documents(data))
    assert docs == ["repeat", "second unique document"]
    training, validation = split_documents(docs, 0.5, seed=2)
    assert len(training) == len(validation) == 1
    tokenizer = ByteBPETokenizer()
    count = write_token_file(docs, tokenizer, tmp_path / "tiny.bin")
    metadata = json.loads((tmp_path / "tiny.bin.json").read_text(encoding="utf-8"))
    assert metadata["count"] == count
    assert count == sum(len(tokenizer.encode(document, add_eos=True)) for document in docs)


def test_sft_rows_mask_prompts_and_supervise_assistant_tokens():
    tokenizer = ByteBPETokenizer()
    conversations = [[
        {"role": "user", "content": "private question"},
        {"role": "assistant", "content": "answer"},
    ]]
    tokens, labels, rows = make_rows(conversations, tokenizer, seq_len=32)
    assert rows == 1
    assert len(tokens) == len(labels) == 32
    assert -100 in labels
    supervised = [token for token in labels if token != -100]
    assert supervised
    assert tokenizer.decode(supervised) == "answer"


def test_streaming_split_writer_keeps_documents_in_their_split(tmp_path):
    tokenizer = ByteBPETokenizer()
    docs = [(0, "training text"), (1, "held out text")]
    train_count, val_count = write_split_token_files(docs, tokenizer, tmp_path / "train.bin", tmp_path / "val.bin")
    assert train_count == len(tokenizer.encode("training text", add_eos=True))
    assert val_count == len(tokenizer.encode("held out text", add_eos=True))
    assert json.loads((tmp_path / "train.bin.json").read_text())["count"] == train_count
    assert json.loads((tmp_path / "val.bin.json").read_text())["count"] == val_count
