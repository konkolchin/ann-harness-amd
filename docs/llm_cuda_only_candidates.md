# CUDA-only LLM inference candidates (no first-class HIP)

**Audience:** AMD / DXC port planning  
**Date:** 2026-08  
**Harness:** [ann-harness-amd](https://github.com/konkolchin/ann-harness-amd)  
**Related:** [`porting_exllamav3_hip.md`](porting_exllamav3_hip.md)

## Scope filters

**In scope:** open-source LLM *inference* engines / kernel libs whose GPU path is
NVIDIA CUDA (custom kernels and/or TensorRT), with **no first-class HIP/ROCm
product backend**.

**Out of scope (already have meaningful ROCm/HIP):**

| Stack | Why excluded from greenfield CUDA→HIP |
|-------|----------------------------------------|
| vLLM | First-class ROCm backends in production use |
| SGLang | ROCm paths exist |
| llama.cpp | ROCm / Vulkan / Metal |
| Ollama | Via llama.cpp |
| Hugging Face TGI | ROCm paths exist |
| MLC-LLM | Cross-backend by design |

Porting those is “gap-fill / consumer RDNA3”, not a greenfield CUDA→HIP PoC.

**Popularity ranking** below is **customer demand** (enterprise serving + local
NVIDIA power users), not GitHub stars alone. Stars are a secondary signal.

Also exclude pure product wrappers (e.g. NIM containers) that are not open
portable runtimes.

---

## Ranked list (CUDA-locked / no first-class HIP) — descending popularity

| Rank | Project | Why customers care | HIP reality | Portability note |
|-----:|---------|--------------------|-------------|------------------|
| 1 | **[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)** | Default enterprise NVIDIA peak-throughput stack; Triton/NIM adjacent | **CUDA + TensorRT only** | Highest demand, **worst** full HIP port (proprietary TensorRT graph compiler + SM-specific engines) |
| 2 | **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** | Attention / GEMM / MoE kernels behind vLLM / SGLang / TRT-LLM | CUDA-first (CUTLASS / cuDNN backends) | High leverage as a *kernel library* HIP port; benefits many stacks |
| 3 | **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (V2 archived) | Fastest local EXL2/EXL3 path on consumer NVIDIA; text-gen-webui / TabbyAPI ecosystem | CUDA kernels; upstream lists **ROCm support as missing** | Strong PoC: open kernels, clear customer niche AMD lacks |
| 4 | **Marlin** (GPTQ/AWQ CUDA kernels) | Production INT4 path inside vLLM / SGLang / TRT stacks | CUDA AOT kernels | Port = kernel + layout work; high serving impact |
| 5 | **[LightLLM](https://github.com/ModelTC/lightllm)** | Lightweight Python/Triton serving (esp. CN cloud) | CUDA/Triton-centric | Feasible if Triton-AMD path is acceptable; less Western enterprise pull than TRT-LLM |
| 6 | **DeepSpeed-MII / FastGen** | Microsoft serving / splitfuse lineage | CUDA-centric | Useful but overlapping with vLLM ROCm already covering many customers |
| 7 | **NVIDIA FasterTransformer** | Legacy precursor still in some frozen deploys | CUDA only | Low future demand; historical only |
| 8 | **Aphrodite Engine** | Niche vLLM-family CUDA fork | CUDA | Small customer base vs upstream vLLM+ROCm |
| 9 | **TabbyAPI / EXL loaders** | Thin servers on ExLlama | Inherit ExLlama CUDA | Port after ExLlama kernels, not before |
| 10 | **bitsandbytes** (inference quant ops) | Ubiquitous 4/8-bit ops | Weak/partial ROCm | Kernel/library port; not a full “inference engine” |

---

## Recommendation

**Do not start with a full TensorRT-LLM → HIP rewrite** despite #1 popularity:
success requires replacing TensorRT itself, not HIPIFYing a few `.cu` files.
AMD customers already get production serving via **vLLM / SGLang on ROCm**.

**Primary PoC target: ExLlamaV3 (CUDA→HIP).**

| Reason | Detail |
|--------|--------|
| Demand gap | Clear “CUDA-only, customers want it” niche on AMD consumer/prosumer GPUs (lab: **RX 7900 XTX / gfx1100**) |
| Feasibility | Open custom CUDA kernels + EXL quant formats — HIPIFY + rocBLAS / hipBLASLt / attention kernels mirrors the Milvus / hipVS layered approach |
| Complementarity | Local low-latency EXL path vs production continuous-batching already covered by ROCm vLLM |

**Secondary track (parallel research spike, not full product):** FlashInfer HIP
backends and/or Marlin-on-HIP — higher upstream leverage, more kernel-engineering
depth.

### Management one-liner

> **TRT-LLM = demand leader but strategically non-portable; ExLlamaV3 = feasible
> CUDA→HIP PoC; vLLM already covers AMD serving.**

---

## HIP feasibility summary (PoC lens)

| Project | Feasibility for full HIP product | Best next action |
|---------|----------------------------------|------------------|
| TensorRT-LLM | Very low (TensorRT lock-in) | Track demand; do **not** greenfield-port |
| FlashInfer | Medium–high as kernel lib | Research spike / shared kernels |
| **ExLlamaV3** | **High for PoC** | **Execute Layers 0–4** ([runbook](porting_exllamav3_hip.md)) |
| Marlin | Medium (layout + kernels) | Spike after or beside ExLlama |
| LightLLM | Medium if Triton-AMD OK | Defer unless CN demand spikes |
| Others (6–10) | Low priority | Watch / inherit from ExLlama or vLLM |

---

## Lab peer hardware (same class as Milvus PoC)

| Role | GPU | Arch |
|------|-----|------|
| AMD | RX 7900 XTX | `gfx1100` |
| NVIDIA peer | RTX 4080 | Ada |

Metrics for Layer 4: tok/s (prefill + decode), TTFT, VRAM, quality (perplexity /
token-ID match rate).
