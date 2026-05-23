# KV Cache Optimization Study — Design

**Status:** Design approved, awaiting final review before implementation planning.
**Date:** 2026-05-23
**Owner:** tabor

## 1. Goal & non-goals

### Goal

A personal-learning repository that teaches the author how three families of KV cache optimizations actually work, by building each one twice: once from scratch on top of HuggingFace `transformers`, and once via a production tool's flag. The deliverable is three Jupyter notebooks the author can revisit in six months and re-learn from.

Insight is the optimization target. Code polish, packaging, and reusable APIs are not.

### Techniques covered

One technique per notebook, each from a distinct family of KV cache optimization:

1. **Prefix caching** — the *reuse* family
2. **KV cache quantization** — the *compression* family
3. **Token eviction (StreamingLLM-style)** — the *eviction* family

These three were chosen because (a) they cover three different ways to attack KV cache cost, (b) they are tractable on a 16 GB Apple Silicon Mac running a 1–2 B parameter model, and (c) each has a clear production counterpart we can compare against.

### Non-goals

- **PagedAttention implementation.** Covered conceptually in NB1's appendix (diagram + reading vLLM source) but not built. The GPU memory-layout win it delivers cannot be demonstrated on a Mac.
- **Architectural KV cache changes** (MQA, GQA, MLA). These change the model, not the runtime — different project.
- **Speculative decoding.** Related but distinct concern.
- **Production-grade code, packaging, CLI, public tests, or library APIs.** This is a study artifact.
- **Beating production tools' numbers.** From-scratch implementations exist to teach mechanics, not to compete on throughput.

### Hardware envelope

- Apple Silicon Mac, ≤16 GB RAM, MPS or CPU backend. No GPU.
- Default model: TinyLlama-1.1B-Chat-v1.0 for NB1 (small, fast on MPS, has GQA so the KV cache shape is structurally realistic; 2048-token trained context). Qwen2.5-1.5B-Instruct for NB2 and NB3 (32k trained context — required for the longer-prompt and streaming workloads in those notebooks). Notebook 1 also runs with Qwen if the user has already downloaded it; the technique is model-agnostic.
- Production-comparison tool: **llama.cpp** with Metal acceleration. Chosen because it (a) runs well on Apple Silicon, (b) ships flags for both prefix caching (`--prompt-cache`) and KV quantization (`--cache-type-k/-v`), and (c) is the most production-realistic engine that runs on this hardware.

## 2. Repo structure

```
vllm-opt/
├── README.md                  # overview, setup, results summary
├── pyproject.toml             # uv/pip dependencies
├── kvopt/                     # shared helpers (small, infrastructure only)
│   ├── __init__.py
│   ├── model.py               # load TinyLlama on MPS, tokenizer, generate helper
│   ├── bench.py               # latency/memory measurement utilities
│   └── llamacpp.py            # subprocess wrapper around llama-cli
├── notebooks/
│   ├── 01_prefix_caching.ipynb
│   ├── 02_kv_quantization.ipynb
│   └── 03_token_eviction.ipynb
├── data/
│   └── prompts/               # fixed prompt sets for reproducible benchmarks
└── docs/
    └── superpowers/specs/     # this design doc
```

The `kvopt/` package exists so the three notebooks can share infrastructure (model loading, timing, llama.cpp invocation) without duplicating boilerplate. It is deliberately small — anything technique-specific lives inside its own notebook so the notebook reads as a self-contained lesson.

## 3. Uniform notebook template

Every notebook follows the same five-step shape:

1. **Concept** (markdown, ~1 page) — what the technique is, the intuition, a small diagram, the equation or algorithm. Written for the author six months from now.
2. **Baseline** — generate with vanilla HF `transformers`; measure TTFT (time to first token), total latency, peak memory, plus a quality probe.
3. **From-scratch implementation** — minimal version of the technique built on top of HF `past_key_values` / `DynamicCache`. Code shown inline. Same measurements re-run.
4. **Production comparison** — same prompts driven through llama.cpp with the relevant flag. Same measurements re-run.
5. **Results & takeaway** — three-row comparison table (baseline / from-scratch / production), one matplotlib chart, and a short prose takeaway: when does this help, when doesn't it, what surprised me.

The uniformity is load-bearing — for survey-style learning the eye knows where to look in each notebook, and step 5 forces every notebook to actually land an insight rather than trailing off.

## 4. Notebook 1 — Prefix caching

### Concept

Many real LLM workloads reuse a long shared prefix (system prompt, few-shot block, a document being repeatedly queried). Without caching, the model recomputes attention for the prefix on every request. Prefix caching stores the `past_key_values` produced by the prefix and reuses it across requests that share it, so generation only processes the *suffix* (the user's new question).

### From-scratch implementation (~80 lines)

- A `PrefixCache` dict keyed on a hash of the prefix's token IDs, valued on the tuple of `(key, value)` tensors per layer.
- A generation wrapper that tokenizes prefix + suffix separately, looks up the prefix in the cache, and on hit feeds only the suffix's `input_ids` to `model.forward()` along with the cached `past_key_values`. On miss, run the full prefix once and store the result.
- Appendix: tree-of-prefixes (radix-trie style, SGLang's idea) where prefixes sharing a head share storage. Kept short — stretch goal, not load-bearing.

### Production comparison

llama.cpp's `--prompt-cache <file>` flag with `--prompt-cache-all` on the first run, then reuse. Same TinyLlama model converted to GGUF.

**Note:** llama.cpp's `--prompt-cache` caches only the latest prompt, not arbitrary prefixes. This semantic discrepancy is itself an interesting finding (production tools cut corners) and is called out explicitly in the notebook.

### Benchmark design

- **Prompt set:** one ~800-token "document" + 20 short questions referencing the document. Simulates a RAG-style "ask the doc" workload.
- **Measurements per question:** TTFT, total time to N tokens, peak memory.
- **Sweep:** cold cache (first question) vs warm cache (subsequent questions). Expect dramatic TTFT win on warm, none on cold.
- **Quality probe:** assert from-scratch outputs are token-identical to baseline under greedy decoding. If not, the cache is buggy — the assertion catches it.

### Expected takeaway

TTFT collapses on warm cache; total latency improves proportional to prefix/suffix ratio; memory rises by roughly `2 (K and V) × n_layers × n_kv_heads × head_dim × prefix_len × sizeof(fp16)`. For TinyLlama (22 layers, 4 KV-heads, 64 head-dim) at 800 prefix tokens that is ≈ 9 MB per cached prefix. Cheap; the math makes it obvious why production systems do this.

## 5. Notebook 2 — KV cache quantization

### Concept

The KV cache is two tensors per layer (K and V), each shape `[batch, n_kv_heads, seq_len, head_dim]`, dtype usually fp16. For long contexts this dominates inference memory. Quantizing K and V to int8 cuts that memory ~2× (int4 ~4×) at a small quality cost. Unlike weight quantization this is *online*: every newly generated token's K and V get quantized as they are appended; on use they are dequantized inside attention.

### From-scratch implementation (~120 lines)

- A `QuantizedKVCache` class storing K and V as int8 tensors plus per-token, per-head fp16 scale factors (asymmetric per-token per-head quantization — the standard scheme).
- Quant: `q = round(x / scale).clamp(-128, 127).to(int8)` with `scale = max(abs(x)) / 127` computed per (head, token) on append.
- Dequant: `x ≈ q.to(fp16) * scale`, materialized just before the attention matmul.
- Implementation route: subclass HF transformers' `DynamicCache` and override its append/read hooks. This keeps the change scoped and inspectable.
- Two variants compared in step 5: per-token per-head (more accurate, slightly more overhead) vs per-tensor (lossier, faster).

### Production comparison

llama.cpp's `--cache-type-k q8_0 --cache-type-v q8_0`. Q8_0 is llama.cpp's standard 8-bit format (block-wise, group size 32, one fp16 scale per block) — a slightly different scheme from ours. The notebook discusses the difference.

### Benchmark design

- **Model:** Qwen2.5-1.5B-Instruct (32k context — gives room for long prompts plus 256 generated tokens without bumping the trained context limit).
- **Prompt set:** 5 long prompts (~4k tokens each), drawn from a long-context eval slice (e.g., LongBench narrative QA), with target generation length 256 tokens. Long enough for the KV cache to dominate memory and the compression delta to be clearly measurable.
- **Measurements:** peak memory during generation, per-token latency, *quality*.
- **Quality probe:** perplexity on a held-out 1k-token text under each cache mode, plus exact-match sanity on a few short factual queries. Not running MMLU.
- **Sweep:** fp16 (baseline) vs int8 vs int4. Expect ~50% / ~75% memory drop and a small perplexity rise.

A perplexity *bound* (e.g., int8 within 5% of fp16) acts as the implementation correctness check — busting the bound signals a quant bug rather than a quantization-quality finding.

### Expected risks and how they teach

int4 with the naive per-token scheme may be visibly bad. That is a *useful* result — it teaches why production quantization schemes are group-wise and often mixed-precision. The notebook frames the failure mode as a finding, not a bug.

## 6. Notebook 3 — Token eviction (StreamingLLM-style)

### Concept

Prefix caching reuses; quantization shrinks; but the KV cache still grows linearly with sequence length. Eviction throws tokens away when the cache fills, keeping memory bounded for arbitrarily long generation. The naive policy (drop oldest) destroys quality. StreamingLLM's insight: keep the very first few tokens as "attention sinks" (they receive disproportionate attention regardless of content) plus a sliding window of recent tokens; drop the middle. Quality stays surprisingly good on streaming workloads.

### From-scratch implementation (~100 lines)

- A `SlidingWindowCache` class with two parameters: `n_sinks` (e.g., 4) and `window_size` (e.g., 1024).
- A streaming feeder that processes the long input in chunks (e.g., 256 tokens at a time). After each chunk:
  1. Append the chunk's K/V to the cache.
  2. If total cached tokens exceed `n_sinks + window_size`, drop tokens at positions `n_sinks .. (total - window_size)` from K, V, and the position-IDs array.
  3. Re-number the surviving position IDs so they form a contiguous range `[0, kept_total)`. This re-numbering is what keeps positions inside the model's trained range (RoPE only works correctly on positions seen during training) and is the trick that lets the technique exceed the trained context length.
- This re-numbering is the subtle, instructive part of the technique and the centerpiece of the lesson. Rotary positional encoding is applied at attention-compute time using position IDs we control, so we can simply lie to the model about where each kept token lives.
- Bonus: pure sliding window (no sinks) as the cautionary tale — implement it and show it break.

### Production comparison

llama.cpp does not ship a first-class StreamingLLM mode. We try in order:

1. llama.cpp's `--keep N` flag (keeps first N tokens, slides the rest) — closest production analog; equivalent to sinks + sliding window with a fixed sink count.
2. If `--keep` proves insufficient as a comparison, drop the production-comparison step for this notebook and substitute a comparison against the StreamingLLM paper's published numbers on the same task family (perplexity over very long sequences).

This deviation from the template is itself a lesson: finding the right production comparison is part of studying a technique.

### Benchmark design

- **Model:** Qwen2.5-1.5B-Instruct (32k trained context — gives headroom and matches the StreamingLLM paper's setting more closely than TinyLlama).
- **Workload:** one very long stream (~8k tokens of concatenated text) fed into the model in 256-token chunks; after streaming the input we generate 512 tokens. Measure rolling perplexity over the streamed input (predicted-vs-actual next token per chunk) and over the generated suffix.
- **Measurements:** memory ceiling vs the full-cache baseline (expect flat for sinks+window where baseline grows linearly), latency per chunk (expect stable for sinks+window, growing for baseline), rolling perplexity curve.
- **Sweep:** full cache (baseline) vs pure sliding (degrades) vs sinks + sliding (stays good). At 8k tokens against Qwen2.5-1.5B the baseline fits comfortably in 16 GB — we use it to *contrast* memory growth, not to OOM.

### Expected risks

If Qwen2.5-1.5B does not exhibit clean attention-sink behavior (the original StreamingLLM paper tested Llama-2-7B and Mistral-7B), the demonstration may be muddier. Sinks are an emergent property and may be weaker at 1.5B. If the effect is too faint, the notebook still teaches the *mechanism* via the position-ID re-numbering; the muddied quality result becomes its own discussion point about emergence.

## 7. Shared infrastructure (`kvopt/`)

### `kvopt/model.py` (~60 lines)

- `load_model(name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device="mps") -> (model, tokenizer)`. Handles MPS/CPU fallback automatically with a printed warning when falling back.
- `generate(model, tokenizer, prompt, max_new_tokens, past_key_values=None, ...) -> (text, past_key_values, timing)`. Wrapper around `model.generate()` used as the vanilla baseline in each notebook.

### `kvopt/bench.py` (~80 lines)

- `@contextmanager measure(label)` — captures wall time, peak Python-process memory (`psutil`), peak MPS memory (`torch.mps.current_allocated_memory()` when applicable), and torch tensor memory delta. Returns a dict.
- `time_to_first_token(generate_fn)` — uses a streamer to capture the moment the first non-prompt token arrives.
- `tabulate(results: list[dict]) -> str` — pretty-prints the comparison table at the end of each notebook (markdown for Jupyter rendering).
- `plot_comparison(results, metric, ax=None)` — one-line matplotlib helper for the standard bar/line chart.

### `kvopt/llamacpp.py` (~70 lines)

- `LlamaCppRunner` class wrapping a `llama-cli` subprocess. Constructor takes the GGUF model path and base flags dict.
- `.run(prompt, max_tokens, extra_flags=None) -> RunResult` where `RunResult` has `text`, `wall_seconds`, `peak_rss_bytes` (via `/usr/bin/time -l` or equivalent), and parsed timings from llama-cli's stderr (prompt-eval ms, eval ms — useful for TTFT).
- `convert_to_gguf(hf_model_path, out_path)` — wraps `llama.cpp/convert_hf_to_gguf.py`. Run once at setup, documented in the README, not invoked per-notebook.

### Why subprocess, not `llama-cpp-python` bindings

The bindings change the runtime semantics (Python process holds the model, GIL effects, no separate process memory accounting). Driving the `llama-cli` binary directly gives apples-to-apples comparison: same OS-level memory accounting as a real deployment, all flags accessible, no Python translation layer.

### Dependencies

`pyproject.toml`:
- `torch` (with MPS), `transformers`, `accelerate`, `psutil`, `matplotlib`, `jupyterlab`, `numpy`, `tqdm`
- Optional dev: `ruff` for formatting (no test framework — this is a study repo)

External (README, not pip-installable):
- `llama.cpp` built from source with Metal support (`make LLAMA_METAL=1`)

### Setup story (README)

1. `uv sync` (or `pip install -e .`)
2. `git clone llama.cpp && cd llama.cpp && make LLAMA_METAL=1`
3. `python -m kvopt.llamacpp convert` — downloads TinyLlama-1.1B-Chat and Qwen2.5-1.5B-Instruct from HF and converts each to GGUF
4. `jupyter lab notebooks/`

## 8. Failure handling

This is a study repo, not a library. Error handling is intentionally minimal:

- **MPS unavailable / OOM** — `load_model` falls back to CPU with a printed warning. CPU is slow but won't crash.
- **llama.cpp binary not found** — `LlamaCppRunner` raises a clear `FileNotFoundError` referencing the README setup. Each notebook's production-comparison cell catches this and prints "skipping; see setup." Baseline + from-scratch cells still produce a complete (if smaller) lesson.
- **HF download failures** — propagate the upstream error.
- **MPS numerical quirks on Apple Silicon** — the baseline-vs-from-scratch token-identity check in NB1 catches this; if it fires, document the platform delta and move on.

No retry logic. No graceful degradation beyond the above. When something breaks the right move is to read the error and learn from it.

## 9. "Testing"

No test suite. The notebooks have built-in quality probes that play the role of tests:

- **NB1** — token-identical assertion against baseline under greedy decoding. If the from-scratch prefix cache is wrong, the assertion fires.
- **NB2** — perplexity-delta probe with a bound (e.g., int8 within 5% of fp16). Busting the bound signals a quant bug, not a quantization-quality finding.
- **NB3** — rolling perplexity curve. Visual rather than asserted, because the *shape* of the curve is the lesson.

Re-running each notebook end-to-end serves as the regression check.

## 10. Order of work

1. **Foundation** — shared `kvopt/` package + setup story working end-to-end on the target Mac. No notebook content yet, just `load_model`, `generate`, `measure`, `LlamaCppRunner`, GGUF conversion. Validated by a smoke-test cell that generates ~10 tokens with each.
2. **NB1: Prefix caching** — simplest technique, simplest from-scratch code, sets the template. Build fully before starting NB2.
3. **NB2: KV quantization** — the lossy one; quality-probe machinery built here.
4. **NB3: Token eviction** — the trickiest (position re-alignment) and the one with the messiest production comparison; do last when the rhythm is established.
5. **README pass** — summary table of headline numbers from all three notebooks, "what surprised me" notes.

Each step is small and independently runnable. If work pauses after step 2, a complete artifact for prefix caching still exists.
