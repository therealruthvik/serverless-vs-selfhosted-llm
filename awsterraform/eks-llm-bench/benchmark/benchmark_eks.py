"""
EKS vLLM Benchmark — mirrors Modal benchmark for apples-to-apples comparison.
Hits the OpenAI-compatible /v1/completions endpoint exposed by vLLM.

Usage:
    # Get LoadBalancer external IP first:
    # kubectl get svc vllm-vllm -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'

    python3 benchmark_eks.py --url http://YOUR-ELB-HOSTNAME:8000
"""

import argparse
import json
import time
import statistics
import requests

# g4dn.xlarge on-demand price us-west-2 (May 2025)
G4DN_XLARGE_COST_PER_SEC = 0.526 / 3600  # $0.526/hr

MODEL_ID = "solidrust/Mistral-7B-Instruct-v0.3-AWQ"

PROMPTS = [
    "Explain Kubernetes in 3 sentences.",
    "What is the difference between SLO and SLA?",
    "Write a Python function to reverse a linked list.",
    "Summarize the CAP theorem briefly.",
    "What is vLLM and how does it improve LLM throughput?",
]


def generate(base_url: str, prompt: str, max_tokens: int) -> dict:
    """Hit vLLM OpenAI-compatible completions endpoint."""
    t0 = time.perf_counter()
    r = requests.post(
        f"{base_url}/v1/completions",
        json={
            "model": MODEL_ID,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        },
        timeout=300,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["text"]
    tokens = data["usage"]["completion_tokens"]
    return {"text": text, "tokens": tokens, "latency_ms": latency_ms}


def run_benchmark(base_url: str, max_tokens: int = 128, n_runs: int = 5):
    base_url = base_url.rstrip("/")

    print(f"\n{'='*60}")
    print(f"EKS vLLM Benchmark")
    print(f"Endpoint  : {base_url}")
    print(f"Max tokens: {max_tokens} | Runs: {n_runs}")
    print(f"{'='*60}\n")

    # ── 1. Warm latency ───────────────────────────────────────────
    print("[ 1/2 ] Warm latency benchmark (pod already running)...")
    latencies = []
    for i in range(n_runs):
        r = generate(base_url, PROMPTS[i % len(PROMPTS)], max_tokens)
        latencies.append(r["latency_ms"])
        print(f"  Run {i+1}: {r['latency_ms']:.0f}ms | {r['tokens']} tokens")

    tokens_last = r["tokens"]
    avg_latency = statistics.mean(latencies)

    print(f"\n  p50 : {statistics.median(latencies):.2f}ms")
    print(f"  p95 : {sorted(latencies)[int(0.95*n_runs)]:.2f}ms")
    print(f"  min : {min(latencies):.2f}ms")
    print(f"  max : {max(latencies):.2f}ms")

    # ── 2. Cost estimate ─────────────────────────────────────────
    print("\n[ 2/2 ] Cost estimate...")
    # EKS cost = always-on node (whether serving or idle)
    cost_per_req_active = (avg_latency / 1000) * G4DN_XLARGE_COST_PER_SEC
    cost_per_1k_active = cost_per_req_active * (1000 / max_tokens)

    # Idle cost — node runs 24/7 regardless of traffic
    idle_cost_per_hr = 0.526
    print(f"  g4dn.xlarge on-demand : ${idle_cost_per_hr}/hr (always running)")
    print(f"  Cost/req (active GPU) : ${cost_per_req_active:.6f}")
    print(f"  Cost/1k tokens        : ${cost_per_1k_active:.4f} (active only)")
    print(f"  True cost/1k tokens   : higher — idle node cost amortized over actual requests")

    # ── Save results ─────────────────────────────────────────────
    results = {
        "endpoint": base_url,
        "model": MODEL_ID,
        "instance": "g4dn.xlarge",
        "gpu": "NVIDIA T4 16GB",
        "warm_latency_ms": {
            "p50": round(statistics.median(latencies), 2),
            "p95": round(sorted(latencies)[int(0.95 * n_runs)], 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "avg_tokens_per_sec": round(tokens_last / (avg_latency / 1000), 1),
        "node_cost_per_hr_usd": idle_cost_per_hr,
        "cost_per_1k_tokens_active_usd": round(cost_per_1k_active, 4),
    }

    with open("benchmark_eks_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("✅ Done. Results → benchmark_eks_results.json")
    print(f"{'='*60}\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="EKS LoadBalancer URL e.g. http://xxx.us-west-2.elb.amazonaws.com:8000")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(args.url, args.max_tokens, args.runs)