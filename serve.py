"""
Modal LLM Inference Server
- Model: Mistral-7B-Instruct-v0.3
- GPU: A10G
- Endpoints: /generate, /benchmark
- Image: debian_slim + pip_install (proven working pattern June 2025)
"""

import time
import modal

# ── App + Image ──────────────────────────────────────────────────────────────
app = modal.App("llm-inference-bench")

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm==0.9.1",
        "huggingface_hub[hf_transfer]==0.32.0",
        "flashinfer-python==0.2.6.post1",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install("fastapi[standard]")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": HF_CACHE_DIR,
        "NCCL_CUMEM_ENABLE": "1",
        "VLLM_USE_V1": "1",
    })
)


# ── Inference class ───────────────────────────────────────────────────────────
@app.cls(
    image=vllm_image,
    gpu="A10G",
    scaledown_window=300,
    volumes={
        HF_CACHE_DIR: hf_cache_vol,
        VLLM_CACHE_DIR: vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name("huggingface")],
)
@modal.concurrent(max_inputs=32)
class LLMServer:
    @modal.enter()
    def load_model(self):
        from vllm import LLM, SamplingParams  # noqa: F401

        self.cold_start_t = time.time()

        self.llm = LLM(
            model=MODEL_ID,       # downloads on first cold start, cached in volume after
            dtype="auto",
            max_model_len=4096,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
        )
        self.load_time_ms = (time.time() - self.cold_start_t) * 1000
        print(f"🚀 Model loaded in {self.load_time_ms:.0f}ms")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def generate(self, request: dict) -> dict:
        from vllm import SamplingParams

        prompt = request.get("prompt", "Hello!")
        max_tokens = request.get("max_tokens", 256)
        temperature = request.get("temperature", 0.7)

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

        t0 = time.perf_counter()
        outputs = self.llm.generate([prompt], params)
        latency_ms = (time.perf_counter() - t0) * 1000

        text = outputs[0].outputs[0].text
        tokens_generated = len(outputs[0].outputs[0].token_ids)

        return {
            "text": text,
            "tokens_generated": tokens_generated,
            "latency_ms": round(latency_ms, 2),
            "tokens_per_sec": round(tokens_generated / (latency_ms / 1000), 1),
        }

    @modal.fastapi_endpoint(method="POST", docs=True)
    def benchmark(self, request: dict) -> dict:
        from vllm import SamplingParams
        import statistics

        prompt = request.get("prompt", "Explain Kubernetes in 3 sentences.")
        max_tokens = request.get("max_tokens", 128)
        n_runs = min(request.get("n_runs", 5), 20)

        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        latencies = []

        for _ in range(n_runs):
            t0 = time.perf_counter()
            out = self.llm.generate([prompt], params)
            latencies.append((time.perf_counter() - t0) * 1000)

        tokens = len(out[0].outputs[0].token_ids)

        return {
            "model": MODEL_ID,
            "gpu": "A10G",
            "n_runs": n_runs,
            "max_tokens": max_tokens,
            "latency_ms": {
                "p50": round(statistics.median(latencies), 2),
                "p95": round(sorted(latencies)[int(0.95 * n_runs)], 2),
                "min": round(min(latencies), 2),
                "max": round(max(latencies), 2),
            },
            "avg_tokens_per_sec": round(tokens / (statistics.mean(latencies) / 1000), 1),
        }


@app.local_entrypoint()
def main():
    server = LLMServer()
    result = server.generate.remote({"prompt": "What is vLLM?", "max_tokens": 64})
    print(result)