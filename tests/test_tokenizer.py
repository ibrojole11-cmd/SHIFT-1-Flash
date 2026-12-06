from tokenizer import ByteBPETokenizer


def test_utf8_round_trip_and_special_tokens():
    tokenizer = ByteBPETokenizer()
    text = "SHIFT-1 Flash — café 🛰️"
    encoded = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert encoded[0] == tokenizer.BOS and encoded[-1] == tokenizer.EOS
    assert tokenizer.decode(encoded) == text
    assert tokenizer.decode([tokenizer.BOS, tokenizer.UNK, tokenizer.EOS], skip_special_tokens=False) == "<bos><unk><eos>"


def test_bpe_fit_round_trip_and_reload(tmp_path):
    texts = ["to be or not to be", "to be, or to be", "café and code"]
    tokenizer = ByteBPETokenizer().fit(texts, vocab_size=280, min_pair_frequency=2)
    original = "to be — café"
    ids = tokenizer.encode(original)
    assert tokenizer.decode(ids) == original
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    assert restored.decode(restored.encode(original)) == original
    assert restored.vocab_size == tokenizer.vocab_size
