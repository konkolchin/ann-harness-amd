# ExLlamaV3 HIP patches

`layer1_build_exllamav3.sh` applies `*.patch` here in lexicographic order via `git apply`.

| Patch | Purpose |
|-------|---------|
| `0001-hip-gfx1100-build-flags.patch` | Drop NVCC-only `-Xcudafe` on HIP; add `--offload-arch` from `PYTORCH_ROCM_ARCH` / `GPU_TARGETS` (default `gfx1100`); optional `-fhip-allow-unsupported` |

Regenerate 0001 after upstream moves:

```bash
# from a tree that has exllamav3_upstream next to ann-harness-amd
python scripts/llm_exllama/_gen_0001_hip_flags_patch.py
```

Expected follow-on patches (create on lab as builds fail):

2. Stub or replace `ptx.cuh` MMA for HIP (largest effort).  
3. hipBLAS typedef / include shims for `cublas_v2.h` sites.  
4. Gate `flash-linear-attention` when ROCm wheel missing.

