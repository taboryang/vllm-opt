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
