# LLM Inference Benchmark: Modal Serverless vs Self-Hosted EKS

> Benchmarked Mistral-7B-Instruct inference on Modal (A10G) vs AWS EKS (g4dn.xlarge/T4) — measuring latency, cost, and operational overhead to determine the better platform for enterprise LLM serving.

---

## TL;DR

**Modal wins for most real-world workloads.** EKS has lower cost-per-token at sustained high traffic, but Modal's zero idle cost, 10x faster cold starts, and near-zero ops overhead make it the better choice for 95% of teams.

---

## Benchmark Setup

| | Modal | EKS |
|---|---|---|
| GPU | A10G (24GB) | NVIDIA T4 (16GB) |
| Model | Mistral-7B-Instruct-v0.3 (float16) | Mistral-7B-Instruct-v0.3-AWQ (4-bit) |
| Serving | vLLM 0.9.1 | vLLM 0.6.4 |
| Infra | Modal serverless | EKS managed node group |
| Setup time | ~30 min | ~4 hours |

---

## Results

| Metric | Modal (A10G) | EKS (T4, AWQ) | Winner |
|---|---|---|---|
| Cold start | **4.9s** | ~60–90s | ✅ Modal |
| p50 warm latency | 4.29s | **3.92s** | EKS |
| p95 warm latency | 4.35s | **4.17s** | EKS |
| Throughput | 29.7 tok/s | **32.7 tok/s** | EKS |
| Cost/1k tokens (active) | $0.0102 | **$0.0045** | EKS |
| Idle cost | **$0** | $0.526/hr | ✅ Modal |
| Annual cost (always-on) | $9,636 | **$4,607** | EKS |
| Annual cost (bursty <15 req/min) | **~$200–800** | $4,607 | ✅ Modal |
| Setup time | **30 min** | 4+ hours | ✅ Modal |
| Ops overhead | **~80 lines Python** | Terraform + Helm + EBS CSI + NVIDIA plugin | ✅ Modal |

---

## Why Modal Wins for Most Teams

### 1. Idle cost is the real killer
EKS charges $0.526/hr whether you serve 1 request or 10,000. At enterprise scale with unpredictable traffic, teams routinely pay for GPUs that sit idle 60–70% of the time. Modal bills per millisecond of actual compute.

**Break-even point: ~15 req/min sustained.** Below that, Modal is cheaper. Above that, EKS wins on raw compute cost.

### 2. Cold start: 4.9s vs 90s
Modal cold starts in under 5 seconds. EKS node scale-up takes 60–90 seconds minimum — making autoscaling to zero impractical. Most EKS teams keep nodes running 24/7 to avoid this, compounding idle costs.

### 3. Setup: 30 min vs 4+ hours
Getting EKS GPU inference working required: VPC, EKS cluster, GPU node group, EBS CSI driver, NVIDIA device plugin, IAM roles, Helm chart, PVC, LoadBalancer. Modal required: ~80 lines of Python and `modal deploy`.

For a 5-person startup, that's 4 hours of senior engineering time every time you touch infra.

### 4. Total Cost of Ownership favors Modal
At $150/hr engineering cost, EKS requires ~200+ hrs/yr of DevOps maintenance (upgrades, incident response, capacity planning). That's $30,000/yr in eng cost — more than wiping out EKS's $5,000/yr compute savings.

| | EKS | Modal |
|---|---|---|
| Annual compute | $4,607 | $9,636 |
| Eng overhead (est.) | $30,000 | $2,000 |
| **True TCO** | **~$35,000** | **~$12,000** |

### 5. When EKS is the right choice
- Sustained traffic >15 req/min continuously
- Data residency / VPC requirements
- Need full control (custom CUDA kernels, FlashInfer tuning)
- Already have dedicated MLOps team

---

## Architecture

```
Modal                          EKS
──────                         ───
Python decorator               Terraform (VPC + EKS + node group)
     │                              │
Modal A10G container           g4dn.xlarge (T4 GPU)
     │                              │
vLLM 0.9.1                    vLLM 0.6.4 (Helm)
     │                              │
Modal web endpoint             AWS LoadBalancer
     │                              │
scales to zero ←──────────────── always running
```

---

## Reproduce

### Modal
```bash
pip install modal
modal setup
modal secret create huggingface HF_TOKEN=hf_xxx
modal deploy serve.py
python3 benchmark.py --url YOUR_MODAL_URL
```

### EKS
```bash
cd terraform/ && terraform apply   # ~15 min
aws eks update-kubeconfig --region us-west-2 --name llm-bench --profile mlops
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.16.0/deployments/static/nvidia-device-plugin.yml
kubectl create secret generic hf-secret --from-literal=HF_TOKEN=hf_xxx
helm install vllm ./helm/vllm
python3 benchmark/benchmark_eks.py --url YOUR_ELB_URL
```

---

## Files

```
modal-llm-bench/
├── serve.py          # Modal inference server (vLLM + A10G)
├── benchmark.py      # Latency + cost benchmark client
└── README.md

eks-llm-bench/
├── terraform/        # VPC + EKS + GPU node group
├── helm/vllm/        # vLLM Helm chart
└── benchmark/        # EKS benchmark client
```

---

## Resume Bullets

```
• Benchmarked Mistral-7B serverless inference (Modal A10G) vs self-hosted vLLM
  on EKS (g4dn.xlarge/T4) — measured cold start, p50/p95 latency, throughput,
  and cost/1k tokens; quantified Modal's 10x faster cold start (4.9s vs 90s)
  and 3x lower TCO for bursty workloads despite 2.3x higher active compute cost

• Provisioned GPU inference infrastructure end-to-end: Modal serverless (vLLM,
  A10G, persistent volumes) and EKS (Terraform, Helm, EBS CSI, NVIDIA device
  plugin, AWQ quantization for T4 memory constraints)

• Identified break-even threshold (~15 req/min) between serverless and
  self-hosted GPU inference, enabling data-driven platform selection for
  enterprise LLM deployment
```