import pytest
import torch


def test_load_model_returns_model_and_tokenizer():
    from kvopt.model import load_model

    model, tokenizer = load_model(name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    assert model is not None
    assert tokenizer is not None
    assert hasattr(model, "generate")
    assert hasattr(tokenizer, "encode")


def test_load_model_picks_mps_when_available():
    from kvopt.model import load_model

    model, _ = load_model(name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    expected = "mps" if torch.backends.mps.is_available() else "cpu"
    assert str(next(model.parameters()).device).startswith(expected)


def test_generate_returns_text_and_kv_cache():
    from kvopt.model import generate, load_model

    model, tokenizer = load_model()
    result = generate(model, tokenizer, "Hello", max_new_tokens=4, return_kv=True)
    assert isinstance(result.text, str)
    assert len(result.text) > 0
    assert result.past_key_values is not None
    assert result.wall_seconds > 0.0


def test_generate_is_deterministic_under_greedy():
    from kvopt.model import generate, load_model

    model, tokenizer = load_model()
    out1 = generate(model, tokenizer, "The capital of France is", max_new_tokens=8)
    out2 = generate(model, tokenizer, "The capital of France is", max_new_tokens=8)
    assert out1.text == out2.text
