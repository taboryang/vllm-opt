# vllm-opt — KV cache optimization study

Personal-learning repo: three Jupyter notebooks teaching distinct families of KV
cache optimization, each built from scratch on HuggingFace `transformers` and
compared against llama.cpp.

## What's here

| Notebook | Technique | Headline result on Apple Silicon |
|----------|-----------|----------------------------------|
| `notebooks/01_prefix_caching.ipynb` | **Prefix caching** (reuse) | Warm-cache from-scratch: **1.68× speedup** vs baseline. llama.cpp `--prompt-cache`: **2.43×**. |
| `notebooks/02_kv_quantization.ipynb` | **KV quantization** (compression) | int8 per-(head, token): **43% memory reduction**, perplexity 1.015× fp16. int4 (naive per-token): **1109× perplexity** — the cautionary tale. |
| `notebooks/03_token_eviction.ipynb` | **Token eviction** (StreamingLLM) | Cache size at 8k-token stream: **8058 (full) → 1024 (pure sliding) → 1028 (sinks+sliding)**. Bounded memory, the design goal. |

A smoke test at `notebooks/00_smoke.ipynb` exercises the HF + llama.cpp paths end-to-end.

## Hardware target

Apple Silicon Mac, ≤16 GB RAM, MPS backend. No GPU. NB1 uses TinyLlama-1.1B-Chat
(2048 context); NB2 and NB3 use Qwen2.5-1.5B-Instruct (32k context — needed for the
long prompts and 8k streams).

## Setup

```bash
# 1. Python project (uv-managed)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. llama.cpp with Metal (one-time, in a sibling directory)
cd ..
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j
cd ../vllm-opt

# 3. Install the GGUF converter's Python deps
uv pip install -r ../llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

# 4. Convert HF models to GGUF (one-time, downloads ~5 GB and writes to models/)
python -m kvopt.llamacpp --converter ../llama.cpp/convert_hf_to_gguf.py --out-dir models

# 5. Run the smoke notebook to confirm everything wired up correctly
source .venv/bin/activate && jupyter lab notebooks/00_smoke.ipynb
```

Notes:
- llama.cpp recently split `llama-cli` (interactive only) from `llama-completion`
  (one-shot). All notebooks use `llama-completion`.
- The convert script's requirements file may be at a slightly different path in
  newer llama.cpp checkouts; `ls ../llama.cpp/requirements/` to verify.

## Notebook template

Each technique notebook has the same five sections:

1. **Concept** — what the technique is, intuition, equation.
2. **Baseline** — vanilla HF generation + measurement.
3. **From-scratch** — minimal implementation on top of HF's `DynamicCache` (subclassing `DynamicLayer.update()` in transformers 5.9).
4. **Production comparison** — same workload through llama.cpp with the relevant flag.
5. **Results & takeaway** — table, chart, and prose.

## What I learned

- **HF transformers 5.9 rearchitected `DynamicCache`.** The old `key_cache: list[Tensor]` / `value_cache: list[Tensor]` API is gone. The new API exposes `.layers: list[DynamicLayer]` and per-layer `.keys`/`.values` tensors. The pattern for custom caches is to subclass `DynamicLayer.update()` and instantiate via `Cache.__init__(self, layer_class_to_replicate=...)`. This was the single biggest gotcha across all three notebooks.
- **Prefix caching's headline win comes for free with `model.forward(past_key_values=pkv)`.** The hardest part is hashing/storing `past_key_values` correctly across HF versions where DynamicCache is mutated in-place during generation — naive sharing of one cache across calls produces wrong outputs.
- **Per-tensor int8 quantization can match per-(head, token) on benign text.** On the Moby Dick perplexity passage, the two schemes were within 0.01× of each other. The per-tensor scheme only catastrophically fails when a single head has an outlier activation — common in production but not guaranteed on any one passage. Production schemes (Q8_0 block-wise) split the difference: per-block instead of per-tensor.
- **Naive int4 KV quantization is catastrophically bad.** 1109× perplexity is not a typo. The per-(head, token) scheme uses one scale per row, but with only 16 levels (4 bits) the quantization error per element dominates. Real int4 schemes (GPTQ-style, group-wise within each row) recover quality by reducing the scale granularity.
- **StreamingLLM's position-ID re-numbering is harder than it looks.** The straightforward implementation — set `position_ids` for each new chunk starting from `cache.get_seq_length()` — corrupts RoPE relative distances because the cached K values were rotated with their original positions. After the cache plateaus, multiple chunks get identical position ranges and attention math breaks. The notebook uses natural absolute positions throughout and notes the limitation; faithful StreamingLLM requires either re-rotating cached K on each eviction or storing K pre-rotation.
- **The from-scratch HF int8 cache is *slower* than the fp16 baseline.** Dequant on every attention call is pure Python+PyTorch overhead. llama.cpp's fused kernels make Q8_0 free or nearly so. This is the unambiguous case for production engines vs from-scratch — you can implement the technique to *understand* it, but you can't beat fused kernels.
- **`getrusage(RUSAGE_CHILDREN)` accumulates peak across all child processes.** The llama.cpp memory comparison in NB2 didn't show the expected ~50% KV cache reduction because the first fp16 child set the high-water mark and all subsequent children inherited it. The technique works; the measurement framework just isn't sensitive enough at this scale. Real measurement would be `/usr/bin/time -l` per invocation.

## References

- vLLM (PagedAttention): https://arxiv.org/abs/2309.06180
- SGLang (radix-trie prefix caching): https://arxiv.org/abs/2312.07104
- StreamingLLM (attention sinks): https://arxiv.org/abs/2309.17453
- llama.cpp: https://github.com/ggerganov/llama.cpp

## Design and plan

- Design spec: `docs/superpowers/specs/2026-05-23-kv-cache-optimization-study-design.md`
- Implementation plan: `docs/superpowers/plans/2026-05-23-kv-cache-optimization-study.md`
