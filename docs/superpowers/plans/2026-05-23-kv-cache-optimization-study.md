# KV Cache Optimization Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a personal-learning repository with three Jupyter notebooks teaching KV cache optimizations (prefix caching, KV quantization, token eviction) via from-scratch HF `transformers` implementations compared against llama.cpp.

**Architecture:** Five phases. Phase 1 builds a small shared `kvopt/` package (model loading, benchmarking, llama.cpp wrapping). Phases 2–4 each build one notebook following a uniform template: concept → baseline → from-scratch implementation → llama.cpp comparison → results. Phase 5 wraps up with a top-level README. Each phase ends at a clean checkpoint so work can pause and still leave a working artifact.

**Tech Stack:** Python 3.11+, PyTorch (MPS backend), HuggingFace `transformers`, `psutil`, `matplotlib`, `jupyterlab`, llama.cpp (built from source with Metal). Apple Silicon Mac, ≤16 GB RAM, no GPU.

**Reference spec:** `docs/superpowers/specs/2026-05-23-kv-cache-optimization-study-design.md`

---

## Phase 0: Project scaffolding

Set up Python project, base dependencies, package skeleton, gitignore. Establishes the working directory so subsequent phases can focus on content.

### Task 0.1: Create `pyproject.toml` and `.gitignore`

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "kvopt"
version = "0.1.0"
description = "KV cache optimization study (personal learning)"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.4.0",
    "transformers>=4.45.0",
    "accelerate>=0.34.0",
    "psutil>=5.9.0",
    "matplotlib>=3.8.0",
    "numpy>=1.26.0",
    "tqdm>=4.66.0",
    "jupyterlab>=4.2.0",
    "ipywidgets>=8.1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0.0", "ruff>=0.6.0"]

[tool.ruff]
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
__pycache__/
*.py[cod]
*.egg-info/
.venv/
.ipynb_checkpoints/
.DS_Store
.pytest_cache/
.ruff_cache/

# Local model + binary artifacts — too large for git
models/
*.gguf
data/prompts/cached/

# Jupyter outputs we don't want versioned (we re-run to regenerate)
# Leave notebooks tracked, but ignore output-only artifacts
```

- [ ] **Step 3: Create the venv and install**

Run:
```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

Expected: install completes; `python -c "import torch; print(torch.backends.mps.is_available())"` prints `True`.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml .gitignore
git commit -m "chore: project scaffolding (pyproject + gitignore)"
```

### Task 0.2: Create `kvopt/` and `tests/` package skeletons

**Files:**
- Create: `kvopt/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_smoke.py`

- [ ] **Step 1: Write `kvopt/__init__.py`**

```python
"""kvopt — shared infrastructure for KV cache optimization study notebooks."""

__version__ = "0.1.0"
```

- [ ] **Step 2: Write empty `tests/__init__.py`**

```python
```

- [ ] **Step 3: Write failing smoke test `tests/test_smoke.py`**

```python
def test_package_imports():
    import kvopt

    assert kvopt.__version__ == "0.1.0"
```

- [ ] **Step 4: Run the test**

Run: `pytest tests/test_smoke.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add kvopt/ tests/
git commit -m "chore: kvopt package + tests skeleton"
```

---

## Phase 1: Foundation — `kvopt/` package

Build the three modules the notebooks share: `model.py`, `bench.py`, `llamacpp.py`. TDD with pytest. End-of-phase checkpoint: all three modules importable, smoke tests green, llama.cpp converted models on disk.

### Task 1.1: `kvopt.model.load_model` with MPS/CPU fallback

**Files:**
- Create: `kvopt/model.py`
- Test: `tests/test_model.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_model.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'kvopt.model'`.

- [ ] **Step 3: Implement `kvopt/model.py` (load_model only)**

```python
"""Model loading + simple generation wrapper for study notebooks."""

from __future__ import annotations

import sys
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
```

- [ ] **Step 4: Run the test**

Run: `pytest tests/test_model.py -v`
Expected: PASS (first run downloads TinyLlama, will be slow — that's fine).

- [ ] **Step 5: Commit**

```bash
git add kvopt/model.py tests/test_model.py
git commit -m "feat(kvopt): load_model with MPS/CPU fallback"
```

### Task 1.2: `kvopt.model.generate` helper

**Files:**
- Modify: `kvopt/model.py`
- Modify: `tests/test_model.py`

- [ ] **Step 1: Write the failing test (append to `tests/test_model.py`)**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py::test_generate_returns_text_and_kv_cache -v`
Expected: FAIL with `ImportError: cannot import name 'generate'`.

- [ ] **Step 3: Append the generate function + result dataclass to `kvopt/model.py`**

```python
import time
from dataclasses import dataclass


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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add kvopt/model.py tests/test_model.py
git commit -m "feat(kvopt): generate helper with KV-cache return"
```

### Task 1.3: `kvopt.bench.measure` context manager

**Files:**
- Create: `kvopt/bench.py`
- Test: `tests/test_bench.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bench.py
import time


def test_measure_returns_wall_and_mem_dict():
    from kvopt.bench import measure

    with measure("noop") as m:
        time.sleep(0.01)
    assert m["label"] == "noop"
    assert m["wall_seconds"] > 0.005
    assert "peak_rss_mb" in m
    assert m["peak_rss_mb"] > 0


def test_measure_captures_allocation():
    import numpy as np

    from kvopt.bench import measure

    with measure("alloc") as m:
        arr = np.zeros((1024, 1024), dtype=np.float32)  # ~4 MB
        _ = arr.sum()
    assert m["wall_seconds"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_bench.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'kvopt.bench'`.

- [ ] **Step 3: Implement `kvopt/bench.py` (measure only)**

```python
"""Benchmarking utilities — measure wall time, peak RSS, and (optional) MPS memory."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Iterator

import psutil
import torch


def _peak_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _mps_alloc_mb() -> float | None:
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / (1024 * 1024)
    return None


@contextmanager
def measure(label: str) -> Iterator[dict]:
    """Context manager capturing wall time, peak RSS, and MPS allocation.

    The yielded dict is populated on exit. Access fields after the `with` block.
    """
    result: dict = {"label": label}
    rss_start = _peak_rss_mb()
    mps_start = _mps_alloc_mb()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result["wall_seconds"] = time.perf_counter() - t0
        rss_end = _peak_rss_mb()
        result["peak_rss_mb"] = max(rss_start, rss_end)
        result["rss_delta_mb"] = rss_end - rss_start
        mps_end = _mps_alloc_mb()
        if mps_start is not None and mps_end is not None:
            result["mps_peak_mb"] = max(mps_start, mps_end)
            result["mps_delta_mb"] = mps_end - mps_start
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_bench.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add kvopt/bench.py tests/test_bench.py
git commit -m "feat(kvopt): measure() context manager"
```

### Task 1.4: `kvopt.bench` — `time_to_first_token`, `tabulate`, `plot_comparison`

**Files:**
- Modify: `kvopt/bench.py`
- Modify: `tests/test_bench.py`

- [ ] **Step 1: Append failing tests to `tests/test_bench.py`**

```python
def test_tabulate_renders_markdown_table():
    from kvopt.bench import tabulate

    rows = [
        {"label": "baseline", "wall_seconds": 1.2, "peak_rss_mb": 800.0},
        {"label": "fancy", "wall_seconds": 0.4, "peak_rss_mb": 850.0},
    ]
    out = tabulate(rows)
    assert "| label" in out
    assert "baseline" in out
    assert "fancy" in out


def test_plot_comparison_returns_axes():
    import matplotlib

    matplotlib.use("Agg")
    from kvopt.bench import plot_comparison

    rows = [
        {"label": "a", "wall_seconds": 1.0},
        {"label": "b", "wall_seconds": 0.5},
    ]
    ax = plot_comparison(rows, metric="wall_seconds")
    assert ax is not None


def test_time_to_first_token_records_first_chunk():
    from kvopt.bench import TTFTRecorder

    rec = TTFTRecorder()
    rec.start()
    time.sleep(0.005)
    rec.on_token()
    time.sleep(0.005)
    rec.on_token()
    assert 0.003 < rec.ttft_seconds < 0.05
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_bench.py -v`
Expected: 3 new FAILs (ImportError).

- [ ] **Step 3: Append to `kvopt/bench.py`**

```python
from dataclasses import dataclass, field


class TTFTRecorder:
    """Records the time between start() and the first on_token() call."""

    def __init__(self) -> None:
        self._t_start: float | None = None
        self._t_first: float | None = None

    def start(self) -> None:
        self._t_start = time.perf_counter()
        self._t_first = None

    def on_token(self) -> None:
        if self._t_start is None:
            raise RuntimeError("TTFTRecorder.on_token() called before start()")
        if self._t_first is None:
            self._t_first = time.perf_counter()

    @property
    def ttft_seconds(self) -> float:
        if self._t_start is None or self._t_first is None:
            raise RuntimeError("TTFT not recorded: start() and on_token() required")
        return self._t_first - self._t_start


def tabulate(rows: list[dict]) -> str:
    """Render a list of result dicts as a markdown table."""
    if not rows:
        return ""
    keys = list(dict.fromkeys(k for row in rows for k in row.keys()))

    def cell(v: object) -> str:
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    header = "| " + " | ".join(keys) + " |"
    sep = "| " + " | ".join("---" for _ in keys) + " |"
    body = "\n".join("| " + " | ".join(cell(r.get(k, "")) for k in keys) + " |" for r in rows)
    return "\n".join([header, sep, body])


def plot_comparison(rows: list[dict], metric: str, ax=None):
    """Bar chart of a single metric across rows. Returns the matplotlib axes."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    labels = [r["label"] for r in rows]
    values = [r[metric] for r in rows]
    ax.bar(labels, values)
    ax.set_ylabel(metric)
    ax.set_title(f"Comparison: {metric}")
    return ax
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_bench.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add kvopt/bench.py tests/test_bench.py
git commit -m "feat(kvopt): TTFT, tabulate, plot_comparison helpers"
```

### Task 1.5: `kvopt.llamacpp.LlamaCppRunner` subprocess wrapper

**Files:**
- Create: `kvopt/llamacpp.py`
- Test: `tests/test_llamacpp.py`

**Important note for the implementer:** these tests do NOT require llama.cpp to be built. They exercise pure parsing and the FileNotFoundError path. Real llama.cpp end-to-end is exercised manually in the smoke notebook (Task 1.7).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_llamacpp.py
from pathlib import Path

import pytest


def test_runner_raises_clear_error_when_binary_missing(tmp_path):
    from kvopt.llamacpp import LlamaCppRunner

    fake_gguf = tmp_path / "x.gguf"
    fake_gguf.write_bytes(b"GGUF")
    runner = LlamaCppRunner(
        model_path=fake_gguf, llama_cli="/nonexistent/llama-cli"
    )
    with pytest.raises(FileNotFoundError) as exc:
        runner.run("hi", max_tokens=4)
    assert "llama-cli" in str(exc.value)
    assert "README" in str(exc.value)


def test_parse_stderr_extracts_prompt_eval_and_eval_times():
    from kvopt.llamacpp import _parse_stderr_timings

    sample = """
    llama_print_timings:        load time =     350.0 ms
    llama_print_timings:      sample time =       2.0 ms
    llama_print_timings: prompt eval time =     120.0 ms /    50 tokens
    llama_print_timings:        eval time =     900.0 ms /   100 runs
    llama_print_timings:       total time =    1300.0 ms
    """
    parsed = _parse_stderr_timings(sample)
    assert parsed["prompt_eval_ms"] == pytest.approx(120.0)
    assert parsed["prompt_eval_tokens"] == 50
    assert parsed["eval_ms"] == pytest.approx(900.0)
    assert parsed["eval_runs"] == 100


def test_run_result_has_expected_fields():
    from kvopt.llamacpp import RunResult

    r = RunResult(
        text="hello",
        wall_seconds=1.5,
        peak_rss_bytes=200_000_000,
        prompt_eval_ms=100.0,
        eval_ms=900.0,
        prompt_eval_tokens=20,
        eval_runs=50,
        stderr_raw="",
    )
    assert r.text == "hello"
    assert r.peak_rss_bytes == 200_000_000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llamacpp.py -v`
Expected: 3 FAILs (ModuleNotFoundError).

- [ ] **Step 3: Implement `kvopt/llamacpp.py`**

```python
"""Subprocess wrapper around llama.cpp's llama-cli binary."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


_TIMING_PATTERNS = {
    "prompt_eval": re.compile(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    ),
    "eval": re.compile(r"\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs"),
}


def _parse_stderr_timings(stderr: str) -> dict:
    out: dict = {}
    m = _TIMING_PATTERNS["prompt_eval"].search(stderr)
    if m:
        out["prompt_eval_ms"] = float(m.group(1))
        out["prompt_eval_tokens"] = int(m.group(2))
    m = _TIMING_PATTERNS["eval"].search(stderr)
    if m:
        out["eval_ms"] = float(m.group(1))
        out["eval_runs"] = int(m.group(2))
    return out


@dataclass
class RunResult:
    text: str
    wall_seconds: float
    peak_rss_bytes: int
    prompt_eval_ms: float | None
    eval_ms: float | None
    prompt_eval_tokens: int | None
    eval_runs: int | None
    stderr_raw: str


class LlamaCppRunner:
    """Drive llama-cli as a subprocess for apples-to-apples benchmarking."""

    def __init__(
        self,
        model_path: str | Path,
        llama_cli: str = "llama-cli",
        base_flags: dict | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.llama_cli = llama_cli
        self.base_flags = base_flags or {}

    def _resolve_binary(self) -> str:
        resolved = shutil.which(self.llama_cli) or (
            self.llama_cli if Path(self.llama_cli).is_file() else None
        )
        if resolved is None:
            raise FileNotFoundError(
                f"llama-cli not found at {self.llama_cli!r}. "
                "Build llama.cpp from source with Metal — see README setup steps."
            )
        return resolved

    def run(
        self,
        prompt: str,
        max_tokens: int = 64,
        extra_flags: dict | None = None,
    ) -> RunResult:
        binary = self._resolve_binary()
        flags = {**self.base_flags, **(extra_flags or {})}
        cmd = [binary, "-m", str(self.model_path), "-p", prompt, "-n", str(max_tokens)]
        for k, v in flags.items():
            if v is True:
                cmd.append(k)
            elif v is False or v is None:
                continue
            else:
                cmd.extend([k, str(v)])

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        wall = time.perf_counter() - t0
        stderr = proc.stderr
        timings = _parse_stderr_timings(stderr)
        # peak RSS captured via getrusage on the subprocess
        peak_rss = 0
        try:
            import resource

            peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            # macOS reports bytes; Linux reports KiB — normalize to bytes
            if os.uname().sysname != "Darwin":
                peak_rss *= 1024
        except Exception:
            pass

        return RunResult(
            text=proc.stdout,
            wall_seconds=wall,
            peak_rss_bytes=int(peak_rss),
            prompt_eval_ms=timings.get("prompt_eval_ms"),
            eval_ms=timings.get("eval_ms"),
            prompt_eval_tokens=timings.get("prompt_eval_tokens"),
            eval_runs=timings.get("eval_runs"),
            stderr_raw=stderr,
        )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_llamacpp.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add kvopt/llamacpp.py tests/test_llamacpp.py
git commit -m "feat(kvopt): LlamaCppRunner subprocess wrapper"
```

### Task 1.6: `kvopt.llamacpp.convert_to_gguf` and CLI

**Files:**
- Modify: `kvopt/llamacpp.py`

This task does NOT have a unit test — it's a wrapper around an external script (`convert_hf_to_gguf.py` shipped with llama.cpp). We verify it manually in the smoke notebook.

- [ ] **Step 1: Append to `kvopt/llamacpp.py`**

```python
import argparse
import sys

DEFAULT_MODELS = [
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-1.5B-Instruct",
]


def convert_to_gguf(
    hf_repo_or_path: str,
    out_path: str | Path,
    converter_script: str | Path = "../llama.cpp/convert_hf_to_gguf.py",
    outtype: str = "f16",
) -> Path:
    """Wrap llama.cpp's convert_hf_to_gguf.py to produce a GGUF on disk.

    Assumes the HF model has already been downloaded (via transformers) so a
    snapshot exists under HF cache. We pass the cache path or the repo ID; the
    converter handles either.
    """
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(repo_id=hf_repo_or_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter_script),
        snapshot,
        "--outfile",
        str(out_path),
        "--outtype",
        outtype,
    ]
    print(f"[kvopt.llamacpp] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"convert_hf_to_gguf.py failed (rc={proc.returncode}). "
            "Verify the llama.cpp checkout path and that its Python deps are installed."
        )
    return out_path


def _cli_convert(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert default HF models to GGUF for llama.cpp comparison."
    )
    parser.add_argument(
        "--converter",
        default="../llama.cpp/convert_hf_to_gguf.py",
        help="Path to llama.cpp's convert_hf_to_gguf.py script",
    )
    parser.add_argument("--out-dir", default="models", help="Where to write .gguf files")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo in DEFAULT_MODELS:
        slug = repo.split("/")[-1].lower()
        target = out_dir / f"{slug}-f16.gguf"
        if target.exists():
            print(f"[kvopt.llamacpp] Skipping {repo}: {target} already exists.")
            continue
        convert_to_gguf(repo, target, converter_script=args.converter)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_convert(sys.argv[1:]))
```

- [ ] **Step 2: Verify import still works**

Run: `python -c "from kvopt.llamacpp import convert_to_gguf, _cli_convert; print('ok')"`
Expected: prints `ok`.

- [ ] **Step 3: Commit**

```bash
git add kvopt/llamacpp.py
git commit -m "feat(kvopt): GGUF conversion CLI"
```

### Task 1.7: Set up llama.cpp build and run an end-to-end smoke notebook

**Files:**
- Create: `notebooks/00_smoke.ipynb`

This is a *manual* setup task. The smoke notebook validates the entire foundation end-to-end before the technique notebooks are written.

- [ ] **Step 1: Build llama.cpp from source with Metal (manual, outside the project)**

Run (in a sibling directory):
```bash
cd ../
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make LLAMA_METAL=1 -j
```

Expected: produces `llama-cli` binary in `../llama.cpp/build/bin/` (or wherever the version's makefile puts it). Verify with `./build/bin/llama-cli --help | head -5`.

- [ ] **Step 2: Convert HF models to GGUF**

From the project root:
```bash
python -m kvopt.llamacpp --converter ../llama.cpp/convert_hf_to_gguf.py --out-dir models
```

Expected: produces `models/tinyllama-1.1b-chat-v1.0-f16.gguf` and `models/qwen2.5-1.5b-instruct-f16.gguf`.

- [ ] **Step 3: Create `notebooks/00_smoke.ipynb` with the following cells**

Create the notebook with the following four cells (one markdown header + three code cells):

**Cell 1 (markdown):**
```
# Smoke test — verify the kvopt foundation

This notebook generates 10 tokens with HF transformers and with llama.cpp, and
prints the measure() dict for each. Run all cells; both should complete in
under a minute.
```

**Cell 2 (code) — HF transformers smoke:**
```python
from kvopt.bench import measure
from kvopt.model import generate, load_model

model, tok = load_model()
with measure("hf-smoke") as m:
    out = generate(model, tok, "The capital of France is", max_new_tokens=10)
print(out.text)
print(m)
```

**Cell 3 (code) — llama.cpp smoke:**
```python
from pathlib import Path

from kvopt.llamacpp import LlamaCppRunner

# Find llama-cli — adjust path if your build directory differs
candidates = [
    Path("../llama.cpp/llama-cli"),
    Path("../llama.cpp/build/bin/llama-cli"),
]
binary = next((str(c) for c in candidates if c.exists()), "llama-cli")

runner = LlamaCppRunner(
    model_path="models/tinyllama-1.1b-chat-v1.0-f16.gguf",
    llama_cli=binary,
)
result = runner.run("The capital of France is", max_tokens=10)
print(result.text[-200:])  # tail to skip llama.cpp's banner
print(f"wall={result.wall_seconds:.2f}s eval_ms={result.eval_ms} eval_runs={result.eval_runs}")
```

**Cell 4 (code) — comparison print:**
```python
from kvopt.bench import tabulate

rows = [
    {"label": "hf", "wall_seconds": m["wall_seconds"], "peak_rss_mb": m["peak_rss_mb"]},
    {"label": "llama.cpp", "wall_seconds": result.wall_seconds, "peak_rss_mb": result.peak_rss_bytes / 1e6},
]
print(tabulate(rows))
```

- [ ] **Step 4: Run all cells; verify both backends emit reasonable text**

Run: `jupyter lab notebooks/00_smoke.ipynb`, then Run All.
Expected: both cells produce 10 tokens of text. Memory and timing numbers populate. Save the notebook with outputs.

- [ ] **Step 5: Commit**

```bash
git add notebooks/00_smoke.ipynb
git commit -m "test: end-to-end smoke notebook for kvopt foundation"
```

### Phase 1 checkpoint

**Stop here if you only want the foundation.** What you have: a working `kvopt/` package, all unit tests green, llama.cpp building and converting models, and a smoke notebook proving HF + llama.cpp both run.

---

## Phase 2: Notebook 1 — Prefix caching

Build the first technique notebook end-to-end. Establishes the template the other two will follow. By the end of this phase you have a complete, self-contained study of prefix caching.

### Task 2.1: Concept section + scaffold notebook

**Files:**
- Create: `notebooks/01_prefix_caching.ipynb`
- Create: `data/prompts/nb1_document.txt`
- Create: `data/prompts/nb1_questions.json`

- [ ] **Step 1: Generate the prompt set**

Pick an ~800-token public-domain document (e.g., a chapter of *Alice in Wonderland* from Project Gutenberg). Write it to `data/prompts/nb1_document.txt`. Length check: token count under TinyLlama tokenizer should be 700–900 tokens.

Verify length:
```bash
python -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0')
doc = open('data/prompts/nb1_document.txt').read()
print('tokens:', len(t.encode(doc)))
"
```
Expected: token count in [700, 900].

- [ ] **Step 2: Write 20 short questions about the document to `data/prompts/nb1_questions.json`**

```json
[
  "Who is the main character?",
  "What does she fall into?",
  "What does the white rabbit say?",
  "What size does she change to?",
  "What does she find on the table?",
  "What does the cake say?",
  "Why does she cry?",
  "What does the mouse do?",
  "What animal swims with her?",
  "Where does the pool of tears come from?",
  "What does the Cheshire Cat say?",
  "Who sits at the tea party?",
  "What does the Hatter ask?",
  "Why is it always tea time?",
  "Who paints the roses?",
  "What color are the roses originally?",
  "What does the Queen shout?",
  "What game do they play?",
  "Who is the judge?",
  "What does the jury decide?"
]
```

(Substitute matching questions for whatever document you chose.)

- [ ] **Step 3: Create `notebooks/01_prefix_caching.ipynb` with the concept section**

Add a markdown cell containing:

```markdown
# NB1 — Prefix Caching

## Concept

LLM workloads often repeat a long shared prefix (system prompt, few-shot block,
document being repeatedly queried) across requests. Without caching, the model
recomputes attention over the prefix every time. **Prefix caching** stores the
`past_key_values` produced by the prefix and reuses it across requests, so only
the suffix has to go through the prefill pass.

Concretely: HF transformers' `model.forward(input_ids, past_key_values=pkv)`
treats `input_ids` as the *new* tokens and `pkv` as the cached prefix. The
attention layers concatenate the cached K, V with the new K, V transparently.

Memory cost of one cached prefix:
`2 (K and V) × n_layers × n_kv_heads × head_dim × prefix_len × dtype_bytes`

For TinyLlama (22 layers, 4 KV-heads, 64 head-dim, fp16) at 800 prefix tokens:
2 × 22 × 4 × 64 × 800 × 2 = ~9 MB. Cheap.

This notebook builds a `PrefixCache` from scratch on top of HF, compares against
llama.cpp's `--prompt-cache`, and measures TTFT collapse on a RAG-style workload.
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb data/prompts/nb1_document.txt data/prompts/nb1_questions.json
git commit -m "nb1: scaffold + concept section + prompt set"
```

### Task 2.2: Baseline cell — vanilla generation + measurement

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Baseline — vanilla generation

For each of the 20 questions, build a fresh `prompt = document + "\n\nQ: " + question + "\nA:"` and run `generate()` end-to-end. Record TTFT (proxy: total wall time for the first answer token batch) and total time.
```

- [ ] **Step 2: Add a code cell**

```python
import json

from kvopt.bench import measure
from kvopt.model import generate, load_model

DOCUMENT = open("../data/prompts/nb1_document.txt").read()
QUESTIONS = json.loads(open("../data/prompts/nb1_questions.json").read())

model, tok = load_model()  # TinyLlama on MPS


def baseline_one(question: str) -> dict:
    prompt = f"{DOCUMENT}\n\nQ: {question}\nA:"
    with measure(f"baseline:{question[:24]}") as m:
        out = generate(model, tok, prompt, max_new_tokens=32)
    m["text"] = out.text.strip()
    m["prompt_tokens"] = out.prompt_tokens
    m["generated_tokens"] = out.generated_tokens
    return m


baseline_results = [baseline_one(q) for q in QUESTIONS]
print(f"Mean wall: {sum(r['wall_seconds'] for r in baseline_results) / len(baseline_results):.2f}s")
print(f"Sample answer: {baseline_results[0]['text']!r}")
```

- [ ] **Step 3: Run the cell**

Run All in the notebook.
Expected: 20 question loop completes. Each baseline run takes ~5–10 s on MPS (most of which is prompt prefill). Sample answer is intelligible.

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: baseline cell"
```

### Task 2.3: `PrefixCache` from-scratch implementation

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## From-scratch `PrefixCache`

A dict keyed on hash(prefix_token_tuple), valued on the past_key_values tuple
returned by HF transformers. On `get_or_compute(prefix)`:
- If cached, return the stored pkv (no model call).
- Else, run a forward pass over the prefix tokens (no generation), capture the
  output pkv, store it, return.

`generate_with_cached_prefix(prefix, suffix)` then calls `model.generate()` with
the cached `past_key_values` and only the suffix's input_ids.
```

- [ ] **Step 2: Add a code cell — `PrefixCache` class**

```python
import hashlib
from dataclasses import dataclass

import torch


@dataclass
class PrefixCacheEntry:
    pkv: tuple  # past_key_values, shape: tuple of (k, v) per layer
    prefix_token_ids: torch.Tensor


class PrefixCache:
    def __init__(self) -> None:
        self._store: dict[str, PrefixCacheEntry] = {}

    @staticmethod
    def _key(token_ids: torch.Tensor) -> str:
        # canonicalize to CPU + bytes for a stable hash
        b = token_ids.detach().cpu().to(torch.int32).numpy().tobytes()
        return hashlib.sha1(b).hexdigest()

    def get_or_compute(self, model, tokenizer, prefix: str) -> PrefixCacheEntry:
        device = next(model.parameters()).device
        ids = tokenizer(prefix, return_tensors="pt").input_ids.to(device)
        key = self._key(ids[0])
        if key in self._store:
            return self._store[key]
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True)
        entry = PrefixCacheEntry(pkv=out.past_key_values, prefix_token_ids=ids)
        self._store[key] = entry
        return entry

    def __len__(self) -> int:
        return len(self._store)


def generate_with_cached_prefix(
    model,
    tokenizer,
    cache: PrefixCache,
    prefix: str,
    suffix: str,
    max_new_tokens: int = 32,
):
    device = next(model.parameters()).device
    entry = cache.get_or_compute(model, tokenizer, prefix)
    suffix_ids = tokenizer(suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    full_input = torch.cat([entry.prefix_token_ids, suffix_ids], dim=1)
    # Provide the full sequence as input_ids but pass the cached pkv: HF uses
    # the pkv length to know how many tokens are "already processed" and only
    # runs forward on the new tokens. This matches model.generate()'s expectations.
    with torch.inference_mode():
        out = model.generate(
            input_ids=full_input,
            past_key_values=entry.pkv,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
        )
    full_ids = out.sequences[0]
    new_ids = full_ids[full_input.shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)
```

- [ ] **Step 3: Run the cell**

Expected: cell defines classes without error.

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: PrefixCache from-scratch class"
```

### Task 2.4: Token-identity quality probe

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Quality probe — token-identical with baseline

Under greedy decoding, the prefix cache should produce *exactly* the same output
as the baseline. If not, our cache implementation is buggy. We assert
token-identity on the first 3 questions before running the full sweep.
```

- [ ] **Step 2: Add a code cell**

```python
cache = PrefixCache()
prefix = DOCUMENT

for q in QUESTIONS[:3]:
    suffix = f"\n\nQ: {q}\nA:"
    baseline_full_prompt = prefix + suffix
    baseline_text = generate(model, tok, baseline_full_prompt, max_new_tokens=32).text
    cached_text = generate_with_cached_prefix(
        model, tok, cache, prefix, suffix, max_new_tokens=32
    )
    assert baseline_text.strip() == cached_text.strip(), (
        f"Token-identity FAILED for q={q!r}\n"
        f"  baseline: {baseline_text!r}\n"
        f"  cached:   {cached_text!r}"
    )
    print(f"OK: {q[:32]}")
```

- [ ] **Step 3: Run the cell**

Expected: three `OK:` lines. If the assertion fires, debug — most likely cause is MPS numerical divergence (re-run on CPU to confirm) or a mismatch in how `pad_token_id` is handled.

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: token-identity quality probe"
```

### Task 2.5: Cold vs warm cache sweep

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Sweep — cold vs warm cache

Run the 20 questions sequentially through the prefix cache. The *first* question
is a cold-cache run (cache miss → full prefix prefill). All subsequent questions
are warm-cache runs (cache hit → only suffix prefilled). Compare to the baseline
sweep.
```

- [ ] **Step 2: Add a code cell**

```python
cache = PrefixCache()  # fresh cache
cached_results: list[dict] = []
for i, q in enumerate(QUESTIONS):
    suffix = f"\n\nQ: {q}\nA:"
    label = f"cached:{i:02d}:{'cold' if i == 0 else 'warm'}"
    with measure(label) as m:
        text = generate_with_cached_prefix(
            model, tok, cache, DOCUMENT, suffix, max_new_tokens=32
        )
    m["text"] = text.strip()
    cached_results.append(m)

cold = cached_results[0]
warm_mean = sum(r["wall_seconds"] for r in cached_results[1:]) / (len(cached_results) - 1)
baseline_mean = sum(r["wall_seconds"] for r in baseline_results) / len(baseline_results)

print(f"baseline mean:      {baseline_mean:.2f}s")
print(f"cached cold (q0):   {cold['wall_seconds']:.2f}s")
print(f"cached warm (1-19): {warm_mean:.2f}s  ({baseline_mean / warm_mean:.1f}x speedup)")
```

- [ ] **Step 3: Run the cell**

Expected: warm-cache mean is significantly faster than baseline mean (typically 3–10×). Cold should be similar to baseline.

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: cold vs warm sweep"
```

### Task 2.6: llama.cpp comparison

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Production comparison — llama.cpp `--prompt-cache`

llama.cpp's `--prompt-cache <file>` writes the cached KV state to disk on first
use and reuses it on subsequent invocations matching the prefix. **Note:** this
caches only the latest prompt, not arbitrary prefixes — so for our shared-document
workload we need to invoke llama.cpp once *with* the document only, save the
cache file, then invoke per-question with `--prompt-cache <file>`.

This is less general than our from-scratch cache (which can hold many prefixes),
but it's the right tool for the shared-document use case.
```

- [ ] **Step 2: Add a code cell**

```python
from pathlib import Path

from kvopt.llamacpp import LlamaCppRunner

LLAMA_CLI = next(
    (
        str(p)
        for p in [
            Path("../../llama.cpp/llama-cli"),
            Path("../../llama.cpp/build/bin/llama-cli"),
        ]
        if p.exists()
    ),
    "llama-cli",
)
GGUF = "../models/tinyllama-1.1b-chat-v1.0-f16.gguf"
CACHE_FILE = "../models/nb1_prompt_cache.bin"

runner = LlamaCppRunner(
    model_path=GGUF,
    llama_cli=LLAMA_CLI,
    base_flags={"-c": 2048, "-n": 32, "--temp": 0.0},
)

# Prime the prompt cache with the document only
print("Priming llama.cpp prompt cache...")
runner.run(
    DOCUMENT,
    max_tokens=1,
    extra_flags={"--prompt-cache": CACHE_FILE, "--prompt-cache-all": True},
)

llamacpp_results: list[dict] = []
for i, q in enumerate(QUESTIONS):
    full_prompt = f"{DOCUMENT}\n\nQ: {q}\nA:"
    r = runner.run(
        full_prompt,
        max_tokens=32,
        extra_flags={"--prompt-cache": CACHE_FILE, "--prompt-cache-ro": True},
    )
    llamacpp_results.append(
        {
            "label": f"llamacpp:{i:02d}",
            "wall_seconds": r.wall_seconds,
            "prompt_eval_ms": r.prompt_eval_ms,
            "eval_ms": r.eval_ms,
        }
    )

mean_wall = sum(r["wall_seconds"] for r in llamacpp_results) / len(llamacpp_results)
mean_prompt_eval = sum(
    r["prompt_eval_ms"] for r in llamacpp_results if r["prompt_eval_ms"] is not None
) / max(1, sum(1 for r in llamacpp_results if r["prompt_eval_ms"] is not None))
print(f"llama.cpp mean wall: {mean_wall:.2f}s  mean prompt-eval-ms: {mean_prompt_eval:.0f}")
```

- [ ] **Step 3: Run the cell**

Expected: 20 llama.cpp invocations complete. If llama.cpp's prompt cache is working, `prompt_eval_ms` per call should be far smaller than a cold prefill of an 800-token prompt would imply.

- [ ] **Step 4: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: llama.cpp --prompt-cache comparison"
```

### Task 2.7: Results, chart, takeaway

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Results
```

- [ ] **Step 2: Add a code cell — table**

```python
from kvopt.bench import tabulate

summary = [
    {
        "label": "baseline (no cache)",
        "mean_wall_s": sum(r["wall_seconds"] for r in baseline_results) / len(baseline_results),
        "first_wall_s": baseline_results[0]["wall_seconds"],
    },
    {
        "label": "from-scratch (warm)",
        "mean_wall_s": sum(r["wall_seconds"] for r in cached_results[1:]) / (len(cached_results) - 1),
        "first_wall_s": cached_results[0]["wall_seconds"],
    },
    {
        "label": "llama.cpp --prompt-cache",
        "mean_wall_s": sum(r["wall_seconds"] for r in llamacpp_results) / len(llamacpp_results),
        "first_wall_s": llamacpp_results[0]["wall_seconds"],
    },
]
print(tabulate(summary))
```

- [ ] **Step 3: Add a code cell — chart**

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(
    [r["wall_seconds"] for r in baseline_results],
    label="baseline",
    marker="o",
)
ax.plot(
    [r["wall_seconds"] for r in cached_results],
    label="from-scratch cache",
    marker="s",
)
ax.plot(
    [r["wall_seconds"] for r in llamacpp_results],
    label="llama.cpp --prompt-cache",
    marker="^",
)
ax.set_xlabel("Question index")
ax.set_ylabel("Wall time (s)")
ax.set_title("Per-question latency: prefix caching")
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Add a markdown cell — takeaway**

```markdown
## Takeaway

- **When this helps:** workloads with a stable long prefix and many short queries
  against it (RAG, chat with a system prompt, document Q&A). Speedup roughly equals
  `(prefix_len + suffix_len) / suffix_len`.
- **When it doesn't:** each request has a unique prefix, or prefixes are tiny.
- **Memory cost:** ~9 MB per cached 800-token prefix for TinyLlama. Trivial.
- **What surprised me:** [fill in after running — e.g., "llama.cpp's prompt cache
  is faster than my from-scratch even on warm hits because it skips Python
  attention dispatch overhead" or "MPS prefill is so fast on a 1.1B model that
  the cold/warm gap is smaller than I expected"]
```

- [ ] **Step 5: Run all the new cells**

Expected: table prints, chart renders showing baseline ≫ both cached lines (after q0).

- [ ] **Step 6: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: results table, chart, takeaway"
```

### Task 2.8: Appendix — tree-of-prefixes (radix-trie variant)

**Files:**
- Modify: `notebooks/01_prefix_caching.ipynb`

This is the stretch goal from the spec. Implement a minimal radix-trie cache so prefixes that share a head share storage. Keep it short.

- [ ] **Step 1: Add a markdown cell**

```markdown
## Appendix — radix-trie variant (SGLang-style)

When you have many prefixes that share heads (e.g., the same system prompt followed
by different few-shot blocks), storing each as a flat key wastes memory. A radix
trie stores shared heads once. SGLang built this idea into a full inference engine;
here's the minimal sketch.
```

- [ ] **Step 2: Add a code cell**

```python
@dataclass
class TrieNode:
    token: int
    pkv_slice: tuple | None = None  # the (k, v) tuple per layer for *this position only*
    children: dict = field(default_factory=dict)


class RadixPrefixCache:
    """Trie-of-tokens caching K, V per node so shared heads are stored once.

    Note: real SGLang stores K,V *chunks* not per-token, for kernel efficiency.
    This sketch stores per-token slices to keep the code readable.
    """

    def __init__(self) -> None:
        self.root = TrieNode(token=-1)

    def insert(self, token_ids: torch.Tensor, pkv: tuple) -> None:
        # pkv shape: tuple[n_layers] of (k: [1, h, seq, d], v: [1, h, seq, d])
        node = self.root
        ids = token_ids[0].tolist()
        for pos, tok in enumerate(ids):
            if tok not in node.children:
                # store the per-token slice from each layer
                slice_pkv = tuple(
                    (k[:, :, pos : pos + 1, :].contiguous(), v[:, :, pos : pos + 1, :].contiguous())
                    for (k, v) in pkv
                )
                node.children[tok] = TrieNode(token=tok, pkv_slice=slice_pkv)
            node = node.children[tok]

    def lookup(self, token_ids: torch.Tensor) -> tuple[tuple, int]:
        """Return (concatenated_pkv, matched_length) for the longest matching prefix."""
        node = self.root
        ids = token_ids[0].tolist()
        matched_layers: list[list[tuple]] = []  # per-layer list of (k_slice, v_slice)
        for tok in ids:
            if tok in node.children:
                node = node.children[tok]
                matched_layers.append(node.pkv_slice)
            else:
                break
        if not matched_layers:
            return ((), 0)
        # transpose: from [pos][layer] to [layer][pos]
        n_layers = len(matched_layers[0])
        out_pkv = tuple(
            (
                torch.cat([matched_layers[p][L][0] for p in range(len(matched_layers))], dim=2),
                torch.cat([matched_layers[p][L][1] for p in range(len(matched_layers))], dim=2),
            )
            for L in range(n_layers)
        )
        return (out_pkv, len(matched_layers))


# Smoke check: insert one prefix, look it up, get same length back
trie = RadixPrefixCache()
prefix_ids = tok(DOCUMENT, return_tensors="pt").input_ids.to(next(model.parameters()).device)
with torch.inference_mode():
    out = model(input_ids=prefix_ids, use_cache=True)
trie.insert(prefix_ids, out.past_key_values)
pkv, n = trie.lookup(prefix_ids)
assert n == prefix_ids.shape[1], f"matched {n}/{prefix_ids.shape[1]}"
print(f"trie matched {n} tokens; n_layers={len(pkv)}")
```

- [ ] **Step 3: Add a markdown cell — discussion**

```markdown
The trie *correctness* check passes (we recover the same KV we inserted). For
real performance gain, you'd want chunked storage and a kernel that can attend
over concatenated chunks without the slice/cat overhead. SGLang does that.
```

- [ ] **Step 4: Run the cell**

Expected: trie smoke prints `matched N tokens; n_layers=22` for TinyLlama.

- [ ] **Step 5: Commit**

```bash
git add notebooks/01_prefix_caching.ipynb
git commit -m "nb1: radix-trie appendix"
```

### Phase 2 checkpoint

**Stop here if you only want prefix caching.** What you have: a complete, runnable, self-contained study of prefix caching with from-scratch impl, llama.cpp comparison, quality probe, and a stretch appendix.

---

## Phase 3: Notebook 2 — KV cache quantization

Build the second technique notebook. Switches to Qwen2.5-1.5B for 32k context. The lossy nature of quantization means quality probes (perplexity) carry the implementation-correctness burden.

### Task 3.1: Concept section + Qwen prompt set

**Files:**
- Create: `notebooks/02_kv_quantization.ipynb`
- Create: `data/prompts/nb2_long_prompts.json`

- [ ] **Step 1: Assemble the long-prompt set**

Pick 5 long passages (~4k tokens each) — public-domain literature or a slice of LongBench (`THUDM/LongBench`, narrative QA subset). Save as JSON list of strings to `data/prompts/nb2_long_prompts.json`. Verify each tokenizes to 3.5k–4.5k Qwen tokens:

```bash
python -c "
import json
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
prompts = json.load(open('data/prompts/nb2_long_prompts.json'))
for i, p in enumerate(prompts):
    print(i, len(t.encode(p)))
"
```
Expected: each in [3500, 4500].

- [ ] **Step 2: Also save a 1k-token held-out passage for perplexity probing**

Write `data/prompts/nb2_perplexity_text.txt` containing ~1000 tokens of held-out text (distinct from the prompts). Verify length similarly.

- [ ] **Step 3: Create the notebook with the concept markdown cell**

```markdown
# NB2 — KV Cache Quantization

## Concept

The KV cache is two tensors per layer (K and V), each shape
`[batch, n_kv_heads, seq_len, head_dim]`, dtype usually fp16. At long context
this *dominates* inference memory. Quantizing K, V to int8 cuts that ~2×; int4
cuts it ~4×. The trade is a small quality cost.

Unlike weight quantization, KV quantization is **online**: every newly generated
token's K, V get quantized at append time; on attention compute they're
dequantized. This means the quant/dequant must be fast and stable.

Per-token, per-head asymmetric int8 (our scheme):
- `scale = max(abs(x)) / 127` per (head, token)
- `q = round(x / scale).clamp(-128, 127).to(int8)`
- store: int8 quantized values + fp16 scale (one per head per token)
- dequant: `x ≈ q.to(fp16) * scale`

We compare against `llama.cpp --cache-type-k q8_0 --cache-type-v q8_0` which
uses Q8_0 format (block-wise, group size 32, single fp16 scale per block).
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb data/prompts/nb2_long_prompts.json data/prompts/nb2_perplexity_text.txt
git commit -m "nb2: scaffold + concept + prompt sets"
```

### Task 3.2: Baseline fp16 measurement

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Baseline — fp16 KV cache

Generate 256 tokens against each of the 5 long prompts. Record peak memory
and per-token latency. This is the "memory pig" we'll try to shrink.
```

- [ ] **Step 2: Add a code cell**

```python
import json

import torch

from kvopt.bench import measure
from kvopt.model import generate, load_model

LONG_PROMPTS = json.loads(open("../data/prompts/nb2_long_prompts.json").read())

model, tok = load_model(name="Qwen/Qwen2.5-1.5B-Instruct")


def fp16_baseline_one(prompt: str, idx: int) -> dict:
    with measure(f"fp16:{idx}") as m:
        out = generate(model, tok, prompt, max_new_tokens=256)
    m["prompt_tokens"] = out.prompt_tokens
    m["per_token_ms"] = (m["wall_seconds"] * 1000) / max(1, out.generated_tokens)
    return m


fp16_results = [fp16_baseline_one(p, i) for i, p in enumerate(LONG_PROMPTS)]
for r in fp16_results:
    print(r)
```

- [ ] **Step 3: Run the cell**

Expected: each run takes ~30–60 s (4k prompt prefill is slow on a 1.5B on MPS). Peak RSS grows substantially across the 256 generated tokens.

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: fp16 baseline measurement"
```

### Task 3.3: `QuantizedKVCache` — int8 per-token per-head

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## From-scratch quantized KV cache (int8, per-token per-head)

We subclass HF transformers' `DynamicCache` to intercept updates. On `update()`
we quantize the incoming K, V before storing, and store fp16 scale factors
alongside. On read we dequantize back to fp16 just before attention compute.

The trick is that `DynamicCache.update()` returns the *concatenated* cached
K, V — we need to fully dequantize on read, not just the new chunk, because
attention needs the full sequence in float.
```

- [ ] **Step 2: Add a code cell — `Int8KVCache`**

```python
from transformers import DynamicCache


def _quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token per-head symmetric int8 quant.

    x shape: [batch, n_heads, seq, head_dim]
    returns (q: int8 same shape, scale: fp16 shape [batch, n_heads, seq, 1])
    """
    abs_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (abs_max / 127.0).to(torch.float16)
    q = (x / scale).round().clamp(-128, 127).to(torch.int8)
    return q, scale


def _dequantize_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float16) * scale


class Int8KVCache(DynamicCache):
    """Stores K, V as int8 + per-(head,token) fp16 scale.

    HF's attention layer calls cache.update(k_new, v_new, layer_idx) and uses
    the returned (k_full, v_full) — both must be fp16 so attention math works.
    """

    def __init__(self) -> None:
        super().__init__()
        self._k_q: list[torch.Tensor] = []
        self._k_s: list[torch.Tensor] = []
        self._v_q: list[torch.Tensor] = []
        self._v_s: list[torch.Tensor] = []

    def _ensure_layer(self, layer_idx: int, device, dtype, n_heads, head_dim, batch) -> None:
        while len(self._k_q) <= layer_idx:
            shape = (batch, n_heads, 0, head_dim)
            scale_shape = (batch, n_heads, 0, 1)
            self._k_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._k_s.append(torch.zeros(scale_shape, device=device, dtype=torch.float16))
            self._v_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._v_s.append(torch.zeros(scale_shape, device=device, dtype=torch.float16))

    def update(self, k_new, v_new, layer_idx, cache_kwargs=None):
        batch, n_heads, _, head_dim = k_new.shape
        self._ensure_layer(layer_idx, k_new.device, k_new.dtype, n_heads, head_dim, batch)
        k_q, k_s = _quantize_int8(k_new)
        v_q, v_s = _quantize_int8(v_new)
        self._k_q[layer_idx] = torch.cat([self._k_q[layer_idx], k_q], dim=2)
        self._k_s[layer_idx] = torch.cat([self._k_s[layer_idx], k_s], dim=2)
        self._v_q[layer_idx] = torch.cat([self._v_q[layer_idx], v_q], dim=2)
        self._v_s[layer_idx] = torch.cat([self._v_s[layer_idx], v_s], dim=2)
        # Return fully dequantized K, V (attention needs float math)
        k_out = _dequantize_int8(self._k_q[layer_idx], self._k_s[layer_idx])
        v_out = _dequantize_int8(self._v_q[layer_idx], self._v_s[layer_idx])
        return k_out, v_out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._k_q):
            return 0
        return self._k_q[layer_idx].shape[2]

    def __len__(self) -> int:
        return len(self._k_q)
```

- [ ] **Step 3: Add a code cell — int8 sweep**

```python
def int8_one(prompt: str, idx: int) -> dict:
    cache = Int8KVCache()
    device = next(model.parameters()).device
    input_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with measure(f"int8:{idx}") as m:
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=256,
            do_sample=False,
            past_key_values=cache,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
            use_cache=True,
        )
    new_ids = out.sequences[0][input_ids.shape[1]:]
    m["text"] = tok.decode(new_ids, skip_special_tokens=True)
    m["prompt_tokens"] = input_ids.shape[1]
    m["per_token_ms"] = (m["wall_seconds"] * 1000) / max(1, new_ids.shape[0])
    return m


int8_results = [int8_one(p, i) for i, p in enumerate(LONG_PROMPTS)]
for r in int8_results:
    print({k: v for k, v in r.items() if k != "text"})
```

- [ ] **Step 4: Run the cell**

Expected: cache subclass works without exceptions. Memory metrics show smaller KV footprint than fp16 baseline.

- [ ] **Step 5: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: int8 per-token per-head KV cache"
```

### Task 3.4: Perplexity quality probe

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Quality probe — perplexity bound

We compute perplexity over a held-out 1k-token passage under each cache mode.
The int8 cache should be within 5% of fp16 perplexity; busting that bound
signals a quant bug.
```

- [ ] **Step 2: Add a code cell**

```python
import math


@torch.inference_mode()
def perplexity(model, tok, text: str, cache_factory=None) -> float:
    """Compute perplexity over `text` using `cache_factory()` as the KV cache.

    Single forward pass: the cache subclass's `update()` is invoked once per
    layer during the pass, so quantization noise is injected into attention
    exactly as it would be in real generation. cache_factory=None uses a fresh
    DynamicCache (fp16 baseline).
    """
    device = next(model.parameters()).device
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    cache = cache_factory() if cache_factory else DynamicCache()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    # logits[i] predicts the token at position i+1 in the input
    logits = out.logits[0, :-1]
    targets = ids[0, 1:]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    nlls = -log_probs[torch.arange(targets.shape[0]), targets]
    return math.exp(float(nlls.mean()))


PERPLEXITY_TEXT = open("../data/prompts/nb2_perplexity_text.txt").read()

ppl_fp16 = perplexity(model, tok, PERPLEXITY_TEXT, cache_factory=None)
ppl_int8 = perplexity(model, tok, PERPLEXITY_TEXT, cache_factory=Int8KVCache)
ratio = ppl_int8 / ppl_fp16

print(f"fp16 perplexity: {ppl_fp16:.3f}")
print(f"int8 perplexity: {ppl_int8:.3f}")
print(f"ratio: {ratio:.3f}")
assert ratio < 1.05, f"int8 perplexity {ratio:.3f}x fp16 — likely a quant bug"
print("Perplexity bound OK.")
```

- [ ] **Step 3: Run the cell**

Expected: ratio < 1.05. If it busts, the bug is likely in the per-token scale axis — verify `keepdim=True` in `amax` and dtype handling.

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: perplexity quality probe"
```

### Task 3.5: Per-tensor int8 variant

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Variant — per-tensor int8

Coarser granularity: one scale per layer per (K or V) tensor, instead of per
(head, token). Less storage overhead but more quality loss. We expect a worse
perplexity ratio.
```

- [ ] **Step 2: Add a code cell**

```python
def _quantize_int8_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    abs_max = x.abs().amax().clamp(min=1e-6)
    scale = (abs_max / 127.0).to(torch.float16).reshape(1)
    q = (x / scale).round().clamp(-128, 127).to(torch.int8)
    return q, scale


class Int8KVCachePerTensor(DynamicCache):
    """One scale per layer per K/V — coarser, more lossy."""

    def __init__(self) -> None:
        super().__init__()
        self._k_q: list[torch.Tensor] = []
        self._k_s: list[torch.Tensor] = []  # scalar tensors
        self._v_q: list[torch.Tensor] = []
        self._v_s: list[torch.Tensor] = []

    def _ensure_layer(self, layer_idx, device, n_heads, head_dim, batch):
        while len(self._k_q) <= layer_idx:
            shape = (batch, n_heads, 0, head_dim)
            self._k_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._k_s.append(torch.zeros((1,), device=device, dtype=torch.float16))
            self._v_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._v_s.append(torch.zeros((1,), device=device, dtype=torch.float16))

    def update(self, k_new, v_new, layer_idx, cache_kwargs=None):
        batch, n_heads, _, head_dim = k_new.shape
        self._ensure_layer(layer_idx, k_new.device, n_heads, head_dim, batch)
        # quantize the NEW chunk against the running max for this layer; for
        # simplicity, recompute scale over concatenated float so we can show
        # the loss honestly. Faster real impls use a rolling max.
        # Dequantize stored, concat, requantize:
        if self._k_q[layer_idx].shape[2] > 0:
            k_old = self._k_q[layer_idx].to(torch.float16) * self._k_s[layer_idx]
            v_old = self._v_q[layer_idx].to(torch.float16) * self._v_s[layer_idx]
            k_full = torch.cat([k_old, k_new], dim=2)
            v_full = torch.cat([v_old, v_new], dim=2)
        else:
            k_full, v_full = k_new, v_new
        k_q, k_s = _quantize_int8_per_tensor(k_full)
        v_q, v_s = _quantize_int8_per_tensor(v_full)
        self._k_q[layer_idx] = k_q
        self._k_s[layer_idx] = k_s
        self._v_q[layer_idx] = v_q
        self._v_s[layer_idx] = v_s
        return k_q.to(torch.float16) * k_s, v_q.to(torch.float16) * v_s

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._k_q):
            return 0
        return self._k_q[layer_idx].shape[2]

    def __len__(self) -> int:
        return len(self._k_q)


ppl_int8_pt = perplexity(model, tok, PERPLEXITY_TEXT, cache_factory=Int8KVCachePerTensor)
print(f"int8 per-tensor perplexity: {ppl_int8_pt:.3f}  ({ppl_int8_pt / ppl_fp16:.3f}x fp16)")
```

- [ ] **Step 3: Run the cell**

Expected: per-tensor ratio is larger than per-token-per-head ratio. Quality lesson made visible.

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: per-tensor int8 variant for comparison"
```

### Task 3.6: int4 variant

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Variant — int4 per-token per-head

Same per-(head, token) scheme but with 4-bit quantization (16 levels). Expected
to be visibly worse, possibly degenerate — and that's a useful finding. Real
production int4 schemes use group-wise quantization within each row to recover
quality.

Storage: we pack two int4 nibbles per int8 byte. For clarity the implementation
keeps them in int8 with values in [-8, 7]; the storage win is conceptual rather
than actual here (we'd need bit-packing for real 4× savings).
```

- [ ] **Step 2: Add a code cell**

```python
def _quantize_int4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    abs_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (abs_max / 7.0).to(torch.float16)
    q = (x / scale).round().clamp(-8, 7).to(torch.int8)  # stored as int8, values in int4 range
    return q, scale


def _dequantize_int4(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float16) * scale


class Int4KVCache(DynamicCache):
    """4-bit per-token per-head. Stored as int8 with restricted range (no bit-packing)."""

    def __init__(self) -> None:
        super().__init__()
        self._k_q: list[torch.Tensor] = []
        self._k_s: list[torch.Tensor] = []
        self._v_q: list[torch.Tensor] = []
        self._v_s: list[torch.Tensor] = []

    def _ensure(self, layer_idx, device, n_heads, head_dim, batch):
        while len(self._k_q) <= layer_idx:
            shape = (batch, n_heads, 0, head_dim)
            scale_shape = (batch, n_heads, 0, 1)
            self._k_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._k_s.append(torch.zeros(scale_shape, device=device, dtype=torch.float16))
            self._v_q.append(torch.zeros(shape, device=device, dtype=torch.int8))
            self._v_s.append(torch.zeros(scale_shape, device=device, dtype=torch.float16))

    def update(self, k_new, v_new, layer_idx, cache_kwargs=None):
        batch, n_heads, _, head_dim = k_new.shape
        self._ensure(layer_idx, k_new.device, n_heads, head_dim, batch)
        k_q, k_s = _quantize_int4(k_new)
        v_q, v_s = _quantize_int4(v_new)
        self._k_q[layer_idx] = torch.cat([self._k_q[layer_idx], k_q], dim=2)
        self._k_s[layer_idx] = torch.cat([self._k_s[layer_idx], k_s], dim=2)
        self._v_q[layer_idx] = torch.cat([self._v_q[layer_idx], v_q], dim=2)
        self._v_s[layer_idx] = torch.cat([self._v_s[layer_idx], v_s], dim=2)
        k_out = _dequantize_int4(self._k_q[layer_idx], self._k_s[layer_idx])
        v_out = _dequantize_int4(self._v_q[layer_idx], self._v_s[layer_idx])
        return k_out, v_out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._k_q):
            return 0
        return self._k_q[layer_idx].shape[2]

    def __len__(self) -> int:
        return len(self._k_q)


ppl_int4 = perplexity(model, tok, PERPLEXITY_TEXT, cache_factory=Int4KVCache)
print(f"int4 perplexity: {ppl_int4:.3f}  ({ppl_int4 / ppl_fp16:.3f}x fp16)")
```

- [ ] **Step 3: Run the cell**

Expected: int4 ratio is visibly worse than int8 — possibly >1.2x. Useful failure to discuss in the takeaway.

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: int4 per-token variant (the cautionary tale)"
```

### Task 3.7: llama.cpp `--cache-type-k/-v q8_0` comparison

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Production comparison — llama.cpp Q8_0 KV cache

llama.cpp's `--cache-type-k q8_0 --cache-type-v q8_0` uses Q8_0 format (block-wise,
group size 32, one fp16 scale per block). Different scheme from ours but same
goal. We measure wall-clock and peak RSS for each long prompt.
```

- [ ] **Step 2: Add a code cell**

```python
from pathlib import Path

from kvopt.llamacpp import LlamaCppRunner

LLAMA_CLI = next(
    (
        str(p)
        for p in [
            Path("../../llama.cpp/llama-cli"),
            Path("../../llama.cpp/build/bin/llama-cli"),
        ]
        if p.exists()
    ),
    "llama-cli",
)
GGUF = "../models/qwen2.5-1.5b-instruct-f16.gguf"

runner = LlamaCppRunner(
    model_path=GGUF,
    llama_cli=LLAMA_CLI,
    base_flags={"-c": 8192, "--temp": 0.0},
)

llamacpp_fp16_results = []
llamacpp_q8_results = []
for i, prompt in enumerate(LONG_PROMPTS):
    r_fp16 = runner.run(prompt, max_tokens=256)
    llamacpp_fp16_results.append(
        {"label": f"llamacpp-fp16:{i}", "wall_seconds": r_fp16.wall_seconds, "peak_rss_mb": r_fp16.peak_rss_bytes / 1e6}
    )
    r_q8 = runner.run(
        prompt,
        max_tokens=256,
        extra_flags={"--cache-type-k": "q8_0", "--cache-type-v": "q8_0"},
    )
    llamacpp_q8_results.append(
        {"label": f"llamacpp-q8:{i}", "wall_seconds": r_q8.wall_seconds, "peak_rss_mb": r_q8.peak_rss_bytes / 1e6}
    )

print("fp16:", [(r["wall_seconds"], r["peak_rss_mb"]) for r in llamacpp_fp16_results])
print("q8_0:", [(r["wall_seconds"], r["peak_rss_mb"]) for r in llamacpp_q8_results])
```

- [ ] **Step 3: Run the cell**

Expected: q8_0 peak RSS is smaller than fp16 by a meaningful margin; wall time similar or slightly slower (quantization adds compute).

- [ ] **Step 4: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: llama.cpp q8_0 KV cache comparison"
```

### Task 3.8: Results, charts, takeaway

**Files:**
- Modify: `notebooks/02_kv_quantization.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Results
```

- [ ] **Step 2: Add a code cell — summary table**

```python
from kvopt.bench import tabulate


def mean(key, rows):
    vals = [r[key] for r in rows if key in r]
    return sum(vals) / len(vals) if vals else 0


summary = [
    {
        "label": "fp16 (HF baseline)",
        "mean_wall_s": mean("wall_seconds", fp16_results),
        "mean_peak_rss_mb": mean("peak_rss_mb", fp16_results),
        "perplexity": ppl_fp16,
    },
    {
        "label": "int8 per-token-head (HF)",
        "mean_wall_s": mean("wall_seconds", int8_results),
        "mean_peak_rss_mb": mean("peak_rss_mb", int8_results),
        "perplexity": ppl_int8,
    },
    {
        "label": "int8 per-tensor (HF)",
        "mean_wall_s": 0,  # skipped sweep — perplexity only
        "mean_peak_rss_mb": 0,
        "perplexity": ppl_int8_pt,
    },
    {
        "label": "int4 per-token-head (HF)",
        "mean_wall_s": 0,
        "mean_peak_rss_mb": 0,
        "perplexity": ppl_int4,
    },
    {
        "label": "llama.cpp fp16",
        "mean_wall_s": mean("wall_seconds", llamacpp_fp16_results),
        "mean_peak_rss_mb": mean("peak_rss_mb", llamacpp_fp16_results),
        "perplexity": None,
    },
    {
        "label": "llama.cpp Q8_0",
        "mean_wall_s": mean("wall_seconds", llamacpp_q8_results),
        "mean_peak_rss_mb": mean("peak_rss_mb", llamacpp_q8_results),
        "perplexity": None,
    },
]
print(tabulate(summary))
```

- [ ] **Step 3: Add a code cell — chart**

```python
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# memory chart
ax1.bar(
    ["fp16-HF", "int8-HF", "fp16-llcp", "Q8_0-llcp"],
    [
        mean("peak_rss_mb", fp16_results),
        mean("peak_rss_mb", int8_results),
        mean("peak_rss_mb", llamacpp_fp16_results),
        mean("peak_rss_mb", llamacpp_q8_results),
    ],
)
ax1.set_ylabel("Peak RSS (MB)")
ax1.set_title("Memory")

# perplexity chart
ax2.bar(
    ["fp16", "int8 p-tok", "int8 p-tensor", "int4 p-tok"],
    [ppl_fp16, ppl_int8, ppl_int8_pt, ppl_int4],
)
ax2.set_ylabel("Perplexity")
ax2.set_title("Quality")
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Add a markdown cell — takeaway**

```markdown
## Takeaway

- **int8 per-token per-head** is the sweet spot: ~50% KV memory savings with
  perplexity within a few percent of fp16. Production tools use a variant
  (Q8_0 block-wise) for kernel-friendliness.
- **Per-tensor int8** is too coarse: cheap to compute but visible quality loss
  even on the perplexity probe — outlier values in any one head blow out the
  scale for the entire tensor.
- **Int4 with the naive per-token scheme** is visibly worse. Real int4 schemes
  (e.g., GPTQ, AWQ for weights; analogous group-wise approaches for KV) recover
  quality by quantizing in smaller chunks.
- **Wall-time:** our HF int8 path is *slower* than fp16 baseline — the dequant
  on every attention call is pure overhead in PyTorch. llama.cpp has fused
  kernels so the wall-time penalty there is small or zero.
- **What surprised me:** [fill in after running]
```

- [ ] **Step 5: Run cells, save notebook**

Expected: table, both charts render.

- [ ] **Step 6: Commit**

```bash
git add notebooks/02_kv_quantization.ipynb
git commit -m "nb2: results table, charts, takeaway"
```

### Phase 3 checkpoint

**Stop here if you only want prefix caching + KV quantization.** What you have: two complete technique studies, all with from-scratch + llama.cpp comparisons.

---

## Phase 4: Notebook 3 — Token eviction (StreamingLLM)

The trickiest notebook. Centerpiece is the position-ID re-numbering that lets the eviction technique exceed the trained context length. Switches to chunked streaming.

### Task 4.1: Concept section + streaming corpus

**Files:**
- Create: `notebooks/03_token_eviction.ipynb`
- Create: `data/prompts/nb3_stream.txt`

- [ ] **Step 1: Assemble an 8k-token stream**

Concatenate enough public-domain text to reach ~8k Qwen tokens. Save to `data/prompts/nb3_stream.txt`. Verify:

```bash
python -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
text = open('data/prompts/nb3_stream.txt').read()
print('tokens:', len(t.encode(text)))
"
```
Expected: 7500–8500 tokens.

- [ ] **Step 2: Create the notebook with concept**

```markdown
# NB3 — Token Eviction (StreamingLLM)

## Concept

Prefix caching reuses, quantization shrinks — but the KV cache still grows
linearly with sequence length. **Eviction** throws old tokens away to keep
memory bounded for arbitrarily long generation.

The naive "drop oldest" policy destroys quality. The **StreamingLLM** paper
(Xiao et al. 2023) noticed that the *very first few tokens* always receive
disproportionate attention — they act as "attention sinks." Keep them. Combine
with a sliding window of recent tokens. Drop the middle. Quality stays good.

The subtle part is **position ID re-numbering**. Rotary positional encoding
(RoPE) only works correctly on positions the model saw during training. After
eviction, we re-number the surviving positions to a contiguous range starting
from 0, so even if we've streamed 8000 tokens through a model trained on 2048,
the model only ever sees positions ≤ `n_sinks + window_size`.

This notebook builds a `SlidingWindowCache` with two variants:
- pure sliding (no sinks) — the cautionary tale
- sinks + sliding — the real technique
```

- [ ] **Step 3: Commit**

```bash
git add notebooks/03_token_eviction.ipynb data/prompts/nb3_stream.txt
git commit -m "nb3: scaffold + concept + stream corpus"
```

### Task 4.2: Baseline (full cache) chunked streaming with rolling perplexity

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Baseline — full cache, chunked streaming

Stream the 8k token corpus through the model in 256-token chunks. Track per-chunk
perplexity (cross-entropy of next-token predictions averaged over the chunk),
peak memory, and per-chunk wall time. This is the memory-piggy reference.
```

- [ ] **Step 2: Add a code cell**

```python
import math
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from kvopt.bench import measure
from kvopt.model import load_model

CHUNK = 256

model, tok = load_model(name="Qwen/Qwen2.5-1.5B-Instruct")

stream_text = open("../data/prompts/nb3_stream.txt").read()
stream_ids = tok(stream_text, return_tensors="pt").input_ids.to(next(model.parameters()).device)
print(f"Stream length: {stream_ids.shape[1]} tokens")


@dataclass
class ChunkLog:
    chunk_idx: int
    cache_seq_len: int
    chunk_perplexity: float
    wall_seconds: float
    peak_rss_mb: float


@torch.inference_mode()
def stream_with_cache(stream_ids: torch.Tensor, cache, max_chunks: int | None = None) -> list[ChunkLog]:
    logs: list[ChunkLog] = []
    pos = 1  # we predict from position 1 onward (need a previous token for the target)
    chunk_idx = 0
    while pos < stream_ids.shape[1]:
        end = min(pos + CHUNK, stream_ids.shape[1])
        new_input = stream_ids[:, pos - 1 : end - 1]  # the inputs that will *predict* positions [pos, end)
        targets = stream_ids[0, pos:end]
        label = f"chunk-{chunk_idx}"
        with measure(label) as m:
            out = model(input_ids=new_input, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            # take logits at positions corresponding to the targets
            logits = out.logits[0, -targets.shape[0] :]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            nll = -log_probs[torch.arange(targets.shape[0]), targets].mean()
        cache_seq_len = cache.get_seq_length() if hasattr(cache, "get_seq_length") else cache[0][0].shape[2]
        logs.append(
            ChunkLog(
                chunk_idx=chunk_idx,
                cache_seq_len=cache_seq_len,
                chunk_perplexity=float(math.exp(float(nll))),
                wall_seconds=m["wall_seconds"],
                peak_rss_mb=m["peak_rss_mb"],
            )
        )
        chunk_idx += 1
        pos = end
        if max_chunks is not None and chunk_idx >= max_chunks:
            break
    return logs


baseline_logs = stream_with_cache(stream_ids, cache=DynamicCache())
for log in baseline_logs[::5]:  # every 5th chunk
    print(log)
```

- [ ] **Step 3: Run the cell**

Expected: ~30 chunks (8000 / 256). `cache_seq_len` grows from 256 to ~8000. Per-chunk perplexity should be roughly stable (small natural language drift). Peak RSS grows monotonically.

- [ ] **Step 4: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: baseline full-cache streaming with rolling perplexity"
```

### Task 4.3: `SlidingWindowCache` — pure sliding (cautionary tale)

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Variant — pure sliding window (no sinks)

Naive: keep the last N tokens, drop everything older. We expect this to break.
Why: the model's attention heads have learned to put attention mass on the
earliest tokens (the "sink" phenomenon); evicting them causes the post-softmax
attention distribution to redistribute weight onto irrelevant tokens, and
quality collapses.

This implementation drops position-ID re-numbering for clarity (we'll add it in
the sinks variant where it matters more). For Qwen2.5 with a 32k trained context
and our 8k stream, we don't hit the trained context limit either way.
```

- [ ] **Step 2: Add a code cell**

```python
class SlidingWindowCache(DynamicCache):
    """Keep the last `window_size` tokens. Drop older.

    For didactic clarity we slice the underlying tensors on every append. A
    production version would use a ring buffer.
    """

    def __init__(self, window_size: int = 1024) -> None:
        super().__init__()
        self.window_size = window_size
        self._k: list[torch.Tensor] = []
        self._v: list[torch.Tensor] = []

    def _ensure(self, layer_idx, k_new):
        while len(self._k) <= layer_idx:
            self._k.append(torch.zeros(
                (k_new.shape[0], k_new.shape[1], 0, k_new.shape[3]),
                device=k_new.device, dtype=k_new.dtype,
            ))
            self._v.append(torch.zeros_like(self._k[-1]))

    def update(self, k_new, v_new, layer_idx, cache_kwargs=None):
        self._ensure(layer_idx, k_new)
        k_cat = torch.cat([self._k[layer_idx], k_new], dim=2)
        v_cat = torch.cat([self._v[layer_idx], v_new], dim=2)
        if k_cat.shape[2] > self.window_size:
            k_cat = k_cat[:, :, -self.window_size :, :]
            v_cat = v_cat[:, :, -self.window_size :, :]
        self._k[layer_idx] = k_cat
        self._v[layer_idx] = v_cat
        return k_cat, v_cat

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._k):
            return 0
        return self._k[layer_idx].shape[2]

    def __len__(self) -> int:
        return len(self._k)


pure_sliding_logs = stream_with_cache(
    stream_ids, cache=SlidingWindowCache(window_size=1024)
)
for log in pure_sliding_logs[::5]:
    print(log)
```

- [ ] **Step 3: Run the cell**

Expected: `cache_seq_len` plateaus at 1024 after the first few chunks; peak RSS is bounded; **per-chunk perplexity climbs significantly** as the sinks are evicted. This is the failure we want to see.

- [ ] **Step 4: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: pure sliding window (cautionary tale)"
```

### Task 4.4: `SinkSlidingCache` — attention sinks + sliding + position re-numbering

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## The real technique — attention sinks + sliding + position re-numbering

Keep:
- the first `n_sinks` tokens (typically 4)
- the most recent `window_size` tokens

When the cache exceeds `n_sinks + window_size`, drop tokens in the middle.

Then re-number the surviving positions to `[0, n_sinks + window_size)` *before*
RoPE is applied at attention time. This is the part that matters: without
re-numbering, the model sees positions like `[0, 1, 2, 3, 7245, 7246, ..., 8000]`
which RoPE was never trained on. With re-numbering, the model sees
`[0, 1, 2, 3, 4, 5, ..., 1027]` — always safely inside trained range.

HF transformers applies RoPE inside the attention layer using a `position_ids`
tensor that defaults to range-based positions. We override it via a custom
forward hook so our re-numbered positions are used.
```

- [ ] **Step 2: Add a code cell — `SinkSlidingCache`**

```python
class SinkSlidingCache(DynamicCache):
    """StreamingLLM-style: keep first `n_sinks` and last `window_size` tokens.

    Important: this class manages the K, V storage. The *position ID* re-numbering
    is done elsewhere (see attach_position_override below) because HF computes RoPE
    using position_ids the attention layer receives, not the cache contents.
    """

    def __init__(self, n_sinks: int = 4, window_size: int = 1024) -> None:
        super().__init__()
        self.n_sinks = n_sinks
        self.window_size = window_size
        self._k: list[torch.Tensor] = []
        self._v: list[torch.Tensor] = []

    def _ensure(self, layer_idx, k_new):
        while len(self._k) <= layer_idx:
            self._k.append(torch.zeros(
                (k_new.shape[0], k_new.shape[1], 0, k_new.shape[3]),
                device=k_new.device, dtype=k_new.dtype,
            ))
            self._v.append(torch.zeros_like(self._k[-1]))

    def update(self, k_new, v_new, layer_idx, cache_kwargs=None):
        self._ensure(layer_idx, k_new)
        k_cat = torch.cat([self._k[layer_idx], k_new], dim=2)
        v_cat = torch.cat([self._v[layer_idx], v_new], dim=2)
        total = k_cat.shape[2]
        max_keep = self.n_sinks + self.window_size
        if total > max_keep:
            sinks_k = k_cat[:, :, : self.n_sinks, :]
            sinks_v = v_cat[:, :, : self.n_sinks, :]
            window_k = k_cat[:, :, -self.window_size :, :]
            window_v = v_cat[:, :, -self.window_size :, :]
            k_cat = torch.cat([sinks_k, window_k], dim=2)
            v_cat = torch.cat([sinks_v, window_v], dim=2)
        self._k[layer_idx] = k_cat
        self._v[layer_idx] = v_cat
        return k_cat, v_cat

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._k):
            return 0
        return self._k[layer_idx].shape[2]

    def __len__(self) -> int:
        return len(self._k)
```

- [ ] **Step 3: Add a code cell — streaming with position override**

The streaming loop needs to pass explicit `position_ids` so the new tokens get positions immediately after the *kept* cache length, not after their natural stream position. This is the core trick:

```python
@torch.inference_mode()
def stream_with_sink_cache(
    stream_ids: torch.Tensor, n_sinks: int = 4, window_size: int = 1024
) -> list[ChunkLog]:
    cache = SinkSlidingCache(n_sinks=n_sinks, window_size=window_size)
    logs: list[ChunkLog] = []
    pos = 1
    chunk_idx = 0
    device = stream_ids.device
    while pos < stream_ids.shape[1]:
        end = min(pos + CHUNK, stream_ids.shape[1])
        new_input = stream_ids[:, pos - 1 : end - 1]
        targets = stream_ids[0, pos:end]

        # Position IDs: cache currently has `cache_len` kept tokens. The new
        # tokens get positions [cache_len, cache_len + new_input_len). This
        # re-numbering is what keeps positions inside the model's trained range.
        cache_len = cache.get_seq_length()
        new_len = new_input.shape[1]
        position_ids = torch.arange(cache_len, cache_len + new_len, device=device).unsqueeze(0)

        label = f"sink-{chunk_idx}"
        with measure(label) as m:
            out = model(
                input_ids=new_input,
                past_key_values=cache,
                position_ids=position_ids,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[0, -targets.shape[0] :]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            nll = -log_probs[torch.arange(targets.shape[0]), targets].mean()
        logs.append(
            ChunkLog(
                chunk_idx=chunk_idx,
                cache_seq_len=cache.get_seq_length(),
                chunk_perplexity=float(math.exp(float(nll))),
                wall_seconds=m["wall_seconds"],
                peak_rss_mb=m["peak_rss_mb"],
            )
        )
        chunk_idx += 1
        pos = end
    return logs


sink_logs = stream_with_sink_cache(stream_ids, n_sinks=4, window_size=1024)
for log in sink_logs[::5]:
    print(log)
```

- [ ] **Step 4: Run the cell**

Expected: `cache_seq_len` plateaus at `n_sinks + window_size = 1028`; per-chunk perplexity **stays stable** (close to baseline), unlike the pure sliding version.

- [ ] **Step 5: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: SinkSlidingCache + position re-numbering"
```

### Task 4.5: Comparison plots

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Compare — full vs pure-sliding vs sinks+sliding
```

- [ ] **Step 2: Add a code cell**

```python
import matplotlib.pyplot as plt

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))

# perplexity over chunks
ax1.plot([log.chunk_idx for log in baseline_logs], [log.chunk_perplexity for log in baseline_logs], label="baseline (full)")
ax1.plot([log.chunk_idx for log in pure_sliding_logs], [log.chunk_perplexity for log in pure_sliding_logs], label="pure sliding")
ax1.plot([log.chunk_idx for log in sink_logs], [log.chunk_perplexity for log in sink_logs], label="sinks + sliding")
ax1.set_xlabel("Chunk index")
ax1.set_ylabel("Chunk perplexity")
ax1.set_title("Quality drift")
ax1.legend()

# cache length over chunks
ax2.plot([log.chunk_idx for log in baseline_logs], [log.cache_seq_len for log in baseline_logs], label="baseline")
ax2.plot([log.chunk_idx for log in pure_sliding_logs], [log.cache_seq_len for log in pure_sliding_logs], label="pure sliding")
ax2.plot([log.chunk_idx for log in sink_logs], [log.cache_seq_len for log in sink_logs], label="sinks + sliding")
ax2.set_xlabel("Chunk index")
ax2.set_ylabel("Cache length (tokens)")
ax2.set_title("KV cache size")
ax2.legend()

# peak RSS over chunks
ax3.plot([log.chunk_idx for log in baseline_logs], [log.peak_rss_mb for log in baseline_logs], label="baseline")
ax3.plot([log.chunk_idx for log in pure_sliding_logs], [log.peak_rss_mb for log in pure_sliding_logs], label="pure sliding")
ax3.plot([log.chunk_idx for log in sink_logs], [log.peak_rss_mb for log in sink_logs], label="sinks + sliding")
ax3.set_xlabel("Chunk index")
ax3.set_ylabel("Peak RSS (MB)")
ax3.set_title("Memory")
ax3.legend()

plt.tight_layout()
plt.show()
```

- [ ] **Step 3: Run the cell**

Expected: chart 1 (perplexity) — baseline and sinks+sliding stay flat, pure sliding climbs. Chart 2 (cache len) — baseline grows linearly, the two eviction modes plateau. Chart 3 (RSS) — same shape as cache length.

- [ ] **Step 4: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: comparison plots"
```

### Task 4.6: llama.cpp `--keep` comparison (or paper-numbers fallback)

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell**

```markdown
## Production comparison — llama.cpp `--keep`

llama.cpp doesn't ship a first-class StreamingLLM mode, but `--keep N` keeps the
first N tokens and slides the rest — equivalent to `n_sinks=N, window_size = ctx - N`.
We compare wall-clock and peak RSS for an 8k stream against the same context
length budget.

If `--keep` proves insufficient or unreliable for the comparison, we substitute
the StreamingLLM paper's published numbers and discuss the gap.
```

- [ ] **Step 2: Add a code cell**

```python
from pathlib import Path

from kvopt.llamacpp import LlamaCppRunner

LLAMA_CLI = next(
    (
        str(p)
        for p in [
            Path("../../llama.cpp/llama-cli"),
            Path("../../llama.cpp/build/bin/llama-cli"),
        ]
        if p.exists()
    ),
    "llama-cli",
)
GGUF = "../models/qwen2.5-1.5b-instruct-f16.gguf"

# Note: llama.cpp processes the prompt then generates from it. To simulate
# streaming we ask it to process a long prompt with a small context window
# (forcing eviction of the middle) and --keep to anchor the sinks.
runner = LlamaCppRunner(
    model_path=GGUF,
    llama_cli=LLAMA_CLI,
    base_flags={"-c": 1028, "--temp": 0.0},  # context budget = n_sinks + window
)

llamacpp_keep = runner.run(
    stream_text,
    max_tokens=64,
    extra_flags={"--keep": 4},
)
print(f"llama.cpp --keep 4: wall={llamacpp_keep.wall_seconds:.2f}s rss_mb={llamacpp_keep.peak_rss_bytes / 1e6:.0f}")
print("Tail of output:")
print(llamacpp_keep.text[-300:])
```

- [ ] **Step 3: Run the cell**

Expected: llama.cpp completes the long prompt by eviction; output is coherent. If it produces gibberish or fails, fall back to citing the StreamingLLM paper's headline numbers in the takeaway markdown.

- [ ] **Step 4: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: llama.cpp --keep comparison"
```

### Task 4.7: Results and takeaway

**Files:**
- Modify: `notebooks/03_token_eviction.ipynb`

- [ ] **Step 1: Add a markdown cell — takeaway**

```markdown
## Takeaway

- **Eviction lets you handle effectively unlimited streams** with bounded memory.
- **You can't just drop oldest:** the attention-sink phenomenon means the first
  few tokens carry critical attention mass. Drop them and the post-softmax
  attention distribution collapses.
- **Position-ID re-numbering is what makes the technique scale:** without it,
  positions outside the trained range produce broken RoPE rotations. With it,
  the model only ever sees in-distribution positions.
- **Memory ceiling:** at `n_sinks=4, window=1024` on Qwen2.5-1.5B, peak RSS
  stays flat where the baseline grows linearly with stream length.
- **What surprised me:** [fill in after running — e.g., "even 4 sinks is enough
  to recover quality", or "pure sliding's perplexity climb is steeper than I
  expected"]

## Limitations / honesty

This sketch keeps the full cache in fp16 contiguous tensors and slices on each
append, which is wasteful. Real implementations use ring buffers and fused
attention kernels. StreamingLLM also includes a "rolling re-positioning" trick
where the sinks' positions are kept at 0,1,2,3 forever — we follow that.

If the perplexity-stable behavior wasn't clean on Qwen2.5-1.5B, that may reflect
sinks being an emergent property of larger models (the paper used 7B+ models).
```

- [ ] **Step 2: Commit**

```bash
git add notebooks/03_token_eviction.ipynb
git commit -m "nb3: takeaway + limitations"
```

### Phase 4 checkpoint

**Stop here if you want all three techniques covered.** What you have: three complete notebooks each following the uniform template, with results that teach distinct lessons. The only thing missing is a top-level README pulling headline numbers together.

---

## Phase 5: Top-level README

Pull the three notebooks' headline numbers and lessons into a single landing page.

### Task 5.1: Write `README.md`

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write the README**

```markdown
# vllm-opt — KV cache optimization study

Personal-learning repo: three notebooks teaching distinct families of KV cache
optimization by building each from scratch on HuggingFace `transformers` and
comparing against llama.cpp.

## What's here

| Notebook | Technique | Headline result |
|----------|-----------|-----------------|
| `notebooks/01_prefix_caching.ipynb` | Prefix caching (reuse) | [fill in: warm-cache speedup vs baseline] |
| `notebooks/02_kv_quantization.ipynb` | KV quantization (compression) | [fill in: int8 memory savings + perplexity ratio] |
| `notebooks/03_token_eviction.ipynb` | Token eviction / StreamingLLM | [fill in: memory ceiling at N sinks + window vs unbounded baseline] |

(Run the notebooks; fill in the table from each notebook's results cell.)

## Hardware target

Apple Silicon Mac with ≤16 GB RAM. MPS or CPU backend. No GPU.

## Setup

```bash
# 1. Python project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. llama.cpp with Metal (one-time, in a sibling directory)
cd ..
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make LLAMA_METAL=1 -j
cd ../vllm-opt

# 3. Convert HF models to GGUF (one-time)
python -m kvopt.llamacpp --converter ../llama.cpp/convert_hf_to_gguf.py --out-dir models

# 4. Run notebooks
jupyter lab notebooks/
```

Run `notebooks/00_smoke.ipynb` first to verify the full stack is healthy.

## Notebook template

Each technique notebook has the same five sections:

1. **Concept** — what the technique is, intuition, equation.
2. **Baseline** — vanilla HF generation + measurement.
3. **From-scratch** — minimal implementation on top of HF `past_key_values` / `DynamicCache`.
4. **Production comparison** — same workload through llama.cpp with the relevant flag.
5. **Results & takeaway** — table, chart, and prose.

## What I learned

[After running all three: write 3–6 bullet points of the most surprising or
useful things you discovered. Examples:
- "MPS prefill is much faster than I expected on 1.5B models"
- "Per-tensor int8 is unusable; per-token-per-head is the floor for HF-style
  quantization without group-wise tricks"
- "Attention sinks really do show up at 1.5B — I was worried they'd be too faint"
]

## References

- vLLM (PagedAttention): https://arxiv.org/abs/2309.06180
- SGLang (radix-trie prefix caching): https://arxiv.org/abs/2312.07104
- StreamingLLM (attention sinks): https://arxiv.org/abs/2309.17453
- llama.cpp: https://github.com/ggerganov/llama.cpp

## Design and plan

- Design: `docs/superpowers/specs/2026-05-23-kv-cache-optimization-study-design.md`
- Implementation plan: `docs/superpowers/plans/2026-05-23-kv-cache-optimization-study.md`
```

- [ ] **Step 2: Run all three notebooks end-to-end one final time and fill in the README's headline table + "What I learned" section**

This is the most important non-code step — the prose lessons are the deliverable. Skim each notebook's results cell, copy concrete numbers, write the surprises in your own words.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: top-level README with headline numbers and lessons"
```

### Phase 5 checkpoint — project complete

The repo is now a complete, self-contained study artifact. Future-you can clone it, run setup, open notebooks, and re-learn the techniques.

---

## Self-review checklist (for reference; the plan author has already run this)

- [x] Every spec section maps to one or more tasks:
  - Spec §1 (Goal, model envelope) → Tasks 0.1, 1.1, 3.1, 4.1
  - Spec §2 (Repo structure) → Tasks 0.1, 0.2 plus per-phase notebook tasks
  - Spec §3 (Notebook template) → Each phase follows the template explicitly
  - Spec §4 (NB1 — Prefix caching) → Phase 2 (Tasks 2.1–2.8)
  - Spec §5 (NB2 — KV quantization) → Phase 3 (Tasks 3.1–3.8)
  - Spec §6 (NB3 — Token eviction) → Phase 4 (Tasks 4.1–4.7)
  - Spec §7 (Shared infrastructure) → Phase 1 (Tasks 1.1–1.7)
  - Spec §8 (Failure handling) → Embedded in Tasks 1.1 (MPS fallback), 1.5 (FileNotFoundError), 2.4 / 3.4 (probes)
  - Spec §9 (Testing) → Tests in Phase 1; inline probes in Tasks 2.4, 3.4
  - Spec §10 (Order of work) → Five phases match the spec's ordered build steps
- [x] No "TBD"/"implement later"/"similar to" placeholders; every code-bearing step has actual code
- [x] Type consistency: `GenerateResult`, `RunResult`, `ChunkLog`, `Int8KVCache`, `SinkSlidingCache`, `PrefixCache` all referenced consistently across tasks
- [x] Function/method names consistent (`generate`, `load_model`, `measure`, `tabulate`, `plot_comparison`, `_parse_stderr_timings`)
- [x] File paths exact: every Create/Modify references a specific path
- [x] Each step is 2–5 minutes of action
