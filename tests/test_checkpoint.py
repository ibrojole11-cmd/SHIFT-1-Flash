import torch

from model import ModelConfig, SHIFT1Flash, count_parameters
from training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_weights_and_training_step(tmp_path):
    config = ModelConfig(vocab_size=300, max_seq_len=8, n_layer=1, n_head=2, d_model=16, d_ff=32)
    model = SHIFT1Flash(config)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    _, loss = model(tokens, tokens)
    loss.backward()
    optimizer.step()
    path = tmp_path / "latest.pt"
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    save_checkpoint(path, model, optimizer, scheduler, config.__dict__, 3, 48, 5.2)
    restored = SHIFT1Flash(config)
    metadata = load_checkpoint(path, restored)
    assert metadata["step"] == 3
    assert metadata["tokens_seen"] == 48
    assert count_parameters(restored) == count_parameters(model)
    for name, value in restored.state_dict().items():
        assert torch.equal(value, expected[name])
