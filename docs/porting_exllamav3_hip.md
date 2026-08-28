# Porting ExLlamaV3 to HIP (gfx1100) — Layer 0–4 runbook

**Audience:** AMD lab engineers on `amd-rx7900xtx`  
**Date:** 2026-08  
**Upstream:** [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)  
**Candidates appendix:** [`llm_cuda_only_candidates.md`](llm_cuda_only_candidates.md)  
**Harness scripts:** `scripts/llm_exllama/`  
**Results dir:** `results/llm_exllama/`  
**Lab paste sheet:** [`../results/llm_exllama/LAB_COMMANDS.md`](../results/llm_exllama/LAB_COMMANDS.md)  
**Upstream inventory (107 `.cu`):** [`../results/llm_exllama/layer1_inventory.md`](../results/llm_exllama/layer1_inventory.md)

Upstream currently lists **ROCm support as missing** (README “What’s missing?”).
Build stubs may detect `torch.version.hip` (`-DHIPBLAS_USE_HIP_HALF`) but that is
**not** a product HIP backend.

Mirror the Milvus / hipVS layered gates:

```text
L0 ROCm host sanity (gfx1100)
  → L1 HIPIFY / build ExLlamaV3 CUDA ext
  → L2 Kernel correctness (small models, FP16/BF16)
  → L3 Quant EXL path + memory
  → L4 Fair NVIDIA vs AMD benches
```

---

## Explicit non-goals for v1

- Matching TensorRT-LLM datacenter throughput.
- Full FlashAttention-3 / FP8 transformer-engine parity on day one.
- Instinct-only kernels without gfx1100 validation (consumer RDNA3 is the gate).

---

## Layer 0 — Host / ROCm sanity

**Pass criterion:** ROCm sees discrete GPU as `gfx1100`; PyTorch ROCm can allocate
a tensor; `hipcc` present.

### Recipe (same lab pattern as Milvus)

```bash
# Prefer discrete GPU; hide iGPU if present
export ROCR_VISIBLE_DEVICES=0
# Optional: export HIP_VISIBLE_DEVICES=0

/opt/rocm/bin/rocminfo | grep -E 'Name:|Marketing|gfx'
/opt/rocm/bin/hipcc --version
/opt/rocm/bin/rocm-smi

# Or harness wrapper:
bash scripts/llm_exllama/layer0_rocm_sanity.sh
```

### PyTorch ROCm

Install a matching ROCm wheel (document exact versions in
`results/llm_exllama/ENV.md` when measured). Smoke:

```python
import torch
assert torch.cuda.is_available()  # HIP maps as cuda API in PyTorch ROCm
print(torch.version.hip, torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
y = x @ x
print(y.shape, float(y.sum()))
```

### Arch flags

```bash
export GPU_TARGETS=gfx1100
export PYTORCH_ROCM_ARCH=gfx1100
export HIP_ARCHITECTURES=gfx1100
```

---

## Layer 1 — Build isolation (HIPIFY / ROCm extension)

**Pass criterion:** `exllamav3_ext` imports on ROCm; CPU-side / import smoke OK
(no full model load required yet).

### Inventory (fork checklist)

1. Fork upstream ExLlamaV3 (suggested public name: `exllamav3-hip`).
2. Inventory under `exllamav3/exllamav3_ext/`:
   - `.cu` / `.cpp` sources
   - CUTLASS / inline PTX / warp assumptions (`warpSize`, `__shfl_*`)
   - cuBLAS / FlashAttention deps
3. Prefer PyTorch `CUDAExtension` on ROCm (hipcc hipifies `.cu` when Torch is HIP).
4. Set `HIP_PLATFORM_AMD`, `GPU_TARGETS=gfx1100`, `MAX_JOBS=4` (or similar) to
   avoid OOM during ninja.

### Build (lab)

```bash
export WORKDIR="${HOME}/exllamav3_hip"
bash scripts/llm_exllama/layer1_build_exllamav3.sh
```

Script clones (or reuses) the tree, applies optional patches from
`patches/exllamav3/`, installs into a dedicated venv, and writes
`results/llm_exllama/layer1_build.json`.

### Known ROCm pitfalls (from ExLlamaV2 community + V3 stubs)

| Issue | Mitigation |
|-------|------------|
| `warpSize` not a compile-time constant on some arches | Use `MAX_NUM_WARPS` / fixed shared-array bounds (see ExLlamaV2 RDNA PRs) |
| Flash-attn CUDA wheels | Use ROCm flash-attn / aiter fallback or gate attention path |
| Inline PTX | Manual HIP rewrite; flag in inventory |
| Host vs device link flags | Strip `-x hip` / offload flags from host CXX (same lesson as Knowhere) |

---

## Layer 2 — Correctness (FP16 / BF16)

**Pass criterion:** tiny models (1–3B) greedy decode vs NVIDIA reference (same
prompts, temperature 0): token-ID match **or** bounded logit drift; **no NaNs**.

```bash
bash scripts/llm_exllama/layer2_correctness.sh \
  --model /path/to/tiny-hf-or-exl3 \
  --ref-json results/llm_exllama/ref_nvidia_greedy.json
```

Harness helper: `scripts/llm_exllama/bench_greedy_match.py`

Compare:

- Token IDs for fixed `max_new_tokens`
- Optional last-step logit max-abs / cosine vs saved NVIDIA tensors
- Abort on any NaN / Inf in logits

---

## Layer 3 — Quant / product path (EXL)

**Pass criterion:** EXL3 (or EXL2 if needed) weight kernels run on HIP; VRAM
footprint recorded vs NVIDIA; one customer-facing loader wired (TabbyAPI *or*
text-generation-webui backend) on AMD.

```bash
bash scripts/llm_exllama/layer3_exl_quant.sh \
  --model /path/to/model-exl3 \
  --bpw 4.0
```

Record in `results/llm_exllama/layer3_vram.json`:

- Resident VRAM after load
- Successful generate smoke (short prompt)
- Loader used (`tabbyapi` / `tgw` / `examples/chat.py`)

---

## Layer 4 — Fair compare science

**Peer GPUs:** RX 7900 XTX vs RTX 4080 (same class as Milvus PoC).

| Metric | Notes |
|--------|-------|
| tok/s prefill | Fixed prompt length |
| tok/s decode | Steady-state generate |
| TTFT | Time to first token |
| VRAM | Peak / after load |
| Quality | Perplexity and/or Layer-2 match rate |

```bash
# On AMD lab
bash scripts/llm_exllama/layer4_bench.sh --device amd --out results/llm_exllama/amd_7900xtx.json

# On CUDA peer (RTX 4080)
bash scripts/llm_exllama/layer4_bench.sh --device cuda --out results/llm_exllama/cuda_4080.json

python3 scripts/llm_exllama/compare_layer4_json.py \
  results/llm_exllama/amd_7900xtx.json \
  results/llm_exllama/cuda_4080.json \
  --out results/llm_exllama/layer4_compare.md
```

Deliverable: short Porting-style note (optional `.tex`) + JSON under
`results/llm_exllama/`.

---

## Suggested lab session order

1. `layer0_rocm_sanity.sh` → fill `ENV.md`
2. `layer1_build_exllamav3.sh` → import smoke
3. FP16 tiny model greedy match (Layer 2)
4. EXL3 load + VRAM (Layer 3)
5. Matched tok/s vs 4080 (Layer 4)

Keep all commands logged under `~/exllamav3_hip/logs/` and copy summaries into
`results/llm_exllama/`.

---

## Status template

Update `results/llm_exllama/STATUS.md` after each layer:

| Layer | Status | Date | Notes |
|------:|--------|------|-------|
| 0 | PENDING | | |
| 1 | PENDING | | |
| 2 | PENDING | | |
| 3 | PENDING | | |
| 4 | PENDING | | |
