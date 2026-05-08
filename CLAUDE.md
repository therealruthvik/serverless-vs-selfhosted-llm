# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# One-time setup
pip install modal
modal setup                          # authenticate
modal secret create huggingface HF_TOKEN=hf_your_token_here

# One-time model download (runs in Modal cloud, ~30 min)
modal run serve.py::download_model

# Dev (ephemeral endpoint, live-reloads on file change)
modal serve serve.py

# Production deploy (persistent endpoint)
modal deploy serve.py

# Smoke test against live endpoint
modal run serve.py                   # calls main() → LLMServer.generate.remote()

# Benchmark against deployed endpoint
python benchmark.py --url https://YOUR-WORKSPACE--llm-inference-bench-llmserver-generate.modal.run
python benchmark.py --url <URL> --max-tokens 256 --runs 10
```

## Architecture

Two files, one Modal app (`llm-inference-bench`):

**[serve.py](serve.py)** — Modal app definition:
- `download_model()` — one-shot `@app.function` that pulls Llama-3.1-8B from HuggingFace into a `modal.Volume` (`llm-weights`). Run once before first deploy.
- `LLMServer` — `@app.cls` with `@modal.concurrent(max_inputs=32)`. Model loaded once per container via `@modal.enter()`, reused across all requests. Two endpoints:
  - `POST /generate` — single inference, returns text + latency + tok/s
  - `POST /benchmark` — N sequential runs, returns p50/p95/min/max latency stats

**[benchmark.py](benchmark.py)** — local HTTP client:
- Hits live Modal endpoints (not Modal SDK). Measures cold start e2e, warm p50/p95, and cost/1k tokens.
- Saves results to `benchmark_results.json`.
- Cost calc uses `A10G_COST_PER_SEC = 0.000306` (Modal A10G pricing as of May 2025).

**Key design decisions:**
- `modal.Volume` (`llm-weights`) caches weights at `/vol/models` — eliminates re-download on cold start
- `LLMServer.load_model()` falls back to HF hub if volume miss (guards against deploying before `download_model` runs)
- `enforce_eager=False` enables CUDA graphs for throughput; `gpu_memory_utilization=0.90` leaves headroom for KV cache
- `scaledown_window=300` keeps container warm 5 min, scales to zero after — optimizes for bursty traffic

**Endpoint URL pattern:**
`https://YOUR-WORKSPACE--llm-inference-bench-llmserver-{generate|benchmark}.modal.run`

Replace `generate` with `benchmark` in the URL to hit the benchmark endpoint (benchmark.py does this automatically).
