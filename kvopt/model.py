"""Model loading + simple generation wrapper for study notebooks."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    print("[kvopt.model] MPS unavailable; falling back to CPU.", file=sys.stderr)
    return "cpu"


def load_model(
    name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device: str | None = None,
    dtype: torch.dtype = torch.float16,
) -> tuple[Any, Any]:
    device = device or _pick_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


@dataclass
class GenerateResult:
    text: str
    output_ids: torch.Tensor
    past_key_values: Any | None
    wall_seconds: float
    prompt_tokens: int
    generated_tokens: int


@torch.inference_mode()
def generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    past_key_values: Any | None = None,
    return_kv: bool = False,
) -> GenerateResult:
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_tokens = int(input_ids.shape[1])

    t0 = time.perf_counter()
    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        past_key_values=past_key_values,
        return_dict_in_generate=True,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    wall = time.perf_counter() - t0

    full_ids = out.sequences[0]
    new_ids = full_ids[prompt_tokens:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    pkv = out.past_key_values if return_kv else None
    return GenerateResult(
        text=text,
        output_ids=full_ids,
        past_key_values=pkv,
        wall_seconds=wall,
        prompt_tokens=prompt_tokens,
        generated_tokens=int(new_ids.shape[0]),
    )
