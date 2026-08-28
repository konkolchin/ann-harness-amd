# One-pager: CUDA→HIP LLM inference PoC (ExLlamaV3)

**Audience:** DXC / AMD stakeholders  
**Date:** 2026-08  
**Status:** Ranked candidates + Layer 0–4 harness landed; execute on `amd-rx7900xtx`

## Ask

Approve a **consumer gfx1100 ExLlamaV3 HIP PoC** (not a TensorRT-LLM rewrite),
using the same layered gate style as the Milvus → HIP work.

## Why not TensorRT-LLM first?

| Rank | Stack | Demand | HIP portability |
|-----:|-------|--------|-----------------|
| 1 | TensorRT-LLM | Highest (enterprise NVIDIA) | **Worst** — TensorRT graph compiler + SM engines |
| 3 | ExLlamaV3 | Strong local / EXL niche | **Feasible** — open CUDA kernels |

AMD customers already get production serving via **vLLM / SGLang on ROCm**.
The gap is the **local EXL / TabbyAPI** path that NVIDIA power users expect.

## Recommendation (one line)

> **TRT-LLM = demand leader but non-portable; ExLlamaV3 = feasible CUDA→HIP PoC;
> vLLM already covers AMD serving.**

## Layers (pass/fail)

0. ROCm host sanity (`gfx1100`)  
1. HIPIFY / build `exllamav3_ext`  
2. FP16/BF16 greedy correctness vs NVIDIA  
3. EXL quant path + VRAM + one loader  
4. Fair tok/s / TTFT / VRAM vs RTX 4080  

## Evidence package (repo)

- Ranked list: `docs/llm_cuda_only_candidates.md`
- Runbook: `docs/porting_exllamav3_hip.md`
- Scripts: `scripts/llm_exllama/`
- Results: `results/llm_exllama/`

## Success looks like

- Extension imports and generates on RX 7900 XTX.
- Token-ID / bounded-logit match on a tiny model vs 4080 reference.
- EXL3 (or EXL2) path loads with recorded VRAM.
- Layer-4 JSON compares AMD vs CUDA peer without claiming TRT-LLM parity.
