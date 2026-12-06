import torch

from model import ModelConfig, SHIFT1Flash, count_parameters
from training.resources import estimate_parameter_count


def small_config():
    return ModelConfig(vocab_size=300, max_seq_len=16, n_layer=2, n_head=2, d_model=16, d_ff=32)


def test_forward_shape_and_parameter_count():
    config = small_config()
    model = SHIFT1Flash(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert count_parameters(model) == estimate_parameter_count(config)


def test_full_345m_configuration_has_exact_unique_parameter_count():
    config = ModelConfig()
    assert estimate_parameter_count(config) == 344_642_560


def test_backward_pass_produces_gradients():
    model = SHIFT1Flash(small_config())
    tokens = torch.randint(0, model.config.vocab_size, (2, 8))
    _, loss = model(tokens, tokens)
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)


def test_causal_attention_does_not_expose_future_tokens():
    model = SHIFT1Flash(small_config()).eval()
    first = torch.tensor([[10, 11, 12, 13]])
    second = torch.tensor([[10, 11, 12, 22]])
    with torch.no_grad():
        logits_a, _ = model(first)
        logits_b, _ = model(second)
    assert torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-6)
