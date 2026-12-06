import torch

from model import ModelConfig, SHIFT1Flash
from training.train import _batch


def test_smoke_training_step_updates_weights():
    torch.manual_seed(11)
    config = ModelConfig(vocab_size=300, max_seq_len=8, n_layer=1, n_head=2, d_model=16, d_ff=32)
    model = SHIFT1Flash(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    before = model.token_embedding.weight.detach().clone()
    _, loss = model(tokens, tokens)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.token_embedding.weight.detach())


def test_sft_batch_uses_separate_assistant_target_labels():
    tokens = torch.arange(32, dtype=torch.int32)
    labels = torch.full((32,), -100, dtype=torch.int32)
    for row in range(4):
        labels[row * 8 + 4:row * 8 + 8] = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    x, y = _batch(tokens, batch_size=1, seq_len=8, device=torch.device("cpu"), labels=labels, rows=4)
    assert x.shape == y.shape == (1, 8)
    assert (y == -100).any()
    assert ((y >= 10) & (y <= 13)).any()
