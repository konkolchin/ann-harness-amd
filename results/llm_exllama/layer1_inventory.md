# ExLlamaV3 upstream inventory (Layer 1 prep)

**Source:** https://github.com/turboderp-org/exllamav3  
**Commit:** `0c49587` (shallow clone 2026-08-28)  
**Full `.cu` list:** [`layer1_inventory_cu_list.txt`](layer1_inventory_cu_list.txt)

## Counts

| Kind | Approx |
|------|--------|
| `.cu` files | **107** |
| HIP awareness today | `setup.py` / `ext.py` add `-DHIPBLAS_USE_HIP_HALF` only |
| Upstream ROCm product | **Missing** (README “What’s missing?”) |

## Hard HIP port hotspots

| Area | Path hint | Why hard |
|------|-----------|----------|
| Inline PTX / MMA | `exllamav3_ext/ptx.cuh`, `quant/exl3_gemm_inner.cuh` | SM-specific `ptx_mma_*`; needs CK / hipBLASLt / handwritten HIP |
| `dp4a` asm | `quant/exl3_gemv_int8_kernel.cuh` | NVIDIA PTX opcode |
| cuBLAS includes | `util.cuh`, many `quant/*` | Map to hipBLAS; check half typedefs |
| Flash / FLA deps | `flash-linear-attention` in install_requires | May need ROCm-compatible wheel or gate |

## Layer 1 expected first failures on gfx1100

1. hipcc rejects NVCC-only flags (`-Xcudafe`, `--use_fast_math` variants).  
2. PTX headers fail to compile under HIP.  
3. Optional: flash-linear-attention / attention path import errors (gate for smoke).

Mitigation order: apply `patches/exllamav3/0001-hip-gfx1100-build-flags.patch`, inventory-gate PTX TUs behind `#ifndef __HIP_PLATFORM_AMD__` stubs that return “not implemented” for first import smoke, then replace GEMM path with hipBLASLt.

## Lab next command

```bash
cd ~/ann-harness-amd
git pull --ff-only
bash scripts/llm_exllama/run_all_layers.sh
```
