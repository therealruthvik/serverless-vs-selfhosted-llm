"""
Benchmark client — runs against live Modal endpoint.
Measures: cold start, p50/p95 latency, throughput, cost/1k tokens.

Usage:
    python benchmark.py --url https://YOUR-WORKSPACE--llm-inference-bench-llmserver-generate.modal.run
"""

import argparse
import json
import time
import statistics
import requests

# A10G on-demand price (as of 2025-05): $0.000306 / GPU-second
# Source: https://modal.com/pricing
A10G_COST_PER_SEC = 0.000306

PROMPTS = [
    "Explain Kubernetes in 3 sentences.",
    "What is the difference between SLO and SLA?",
    "Write a Python function to reverse a linked list.",
    "Summarize the CAP theorem briefly.",
    "What is vLLM and how does it improve LLM throughput?",
]


def run_benchmark(base_url: str, max_tokens: int = 128, n_runs: int = 5):
    gen_url = base_url.rstrip("/")
    bench_url = gen_url.replace("generate", "benchmark")

    print(f"\n{'='*60}")
    print(f"Modal LLM Inference Benchmark")
    print(f"Endpoint : {gen_url}")
    print(f"Max tokens: {max_tokens} | Runs per prompt: {n_runs}")
    print(f"{'='*60}\n")

    # ── 1. Cold start test ────────────────────────────────────────
    print("[ 1/3 ] Cold start latency (first request)...")
    t0 = time.perf_counter()
    r = requests.post(gen_url, json={
        "prompt": PROMPTS[0],
        "max_tokens": max_tokens,
    }, timeout=300)
    cold_start_ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    first = r.json()
    print(f"  Cold start e2e : {cold_start_ms:.0f}ms")
    print(f"  Inference only : {first['latency_ms']}ms")
    print(f"  Output         : {first['text'][:80]}...\n")

    # ── 2. Warm latency benchmark ────────────────────────────────
    print("[ 2/3 ] Warm latency benchmark...")
    r2 = requests.post(bench_url, json={
        "prompt": PROMPTS[1],
        "max_tokens": max_tokens,
        "n_runs": n_runs,
    }, timeout=300)
    r2.raise_for_status()
    bench = r2.json()
    lat = bench["latency_ms"]
    print(f"  p50  : {lat['p50']}ms")
    print(f"  p95  : {lat['p95']}ms")
    print(f"  min  : {lat['min']}ms")
    print(f"  max  : {lat['max']}ms")
    print(f"  Throughput: {bench['avg_tokens_per_sec']} tok/s\n")

    # ── 3. Cost estimate ─────────────────────────────────────────
    print("[ 3/3 ] Cost estimate...")
    avg_sec = lat["p50"] / 1000
    cost_per_req = avg_sec * A10G_COST_PER_SEC
    cost_per_1k = cost_per_req * (1000 / max_tokens)
    print(f"  GPU time/req   : {avg_sec*1000:.0f}ms (p50)")
    print(f"  Cost/req       : ${cost_per_req:.6f}")
    print(f"  Cost/1k tokens : ${cost_per_1k:.4f}")
    print(f"  GPU            : A10G @ ${A10G_COST_PER_SEC}/s")

    print(f"\n{'='*60}")
    print("✅ Benchmark complete")
    print(f"{'='*60}\n")

    # ── Save results ─────────────────────────────────────────────
    results = {
        "endpoint": gen_url,
        "model": bench.get("model"),
        "gpu": bench.get("gpu"),
        "cold_start_e2e_ms": round(cold_start_ms, 2),
        "cold_start_inference_ms": first["latency_ms"],
        "warm_latency_ms": lat,
        "throughput_tok_per_sec": bench["avg_tokens_per_sec"],
        "cost_per_1k_tokens_usd": round(cost_per_1k, 4),
    }
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved → benchmark_results.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Modal generate endpoint URL")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(args.url, args.max_tokens, args.runs)
