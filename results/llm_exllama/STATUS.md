# ExLlamaV3 HIP PoC — layer status

| Layer | Status | Date | Notes |
|------:|--------|------|-------|
| 0 | HARNESS_READY | 2026-08-28 | `scripts/llm_exllama/layer0_rocm_sanity.sh` — run on `amd-rx7900xtx` (no SSH from Windows agent) |
| 1 | HARNESS_READY + INVENTORY | 2026-08-28 | 107 `.cu`; PTX/MMA hotspot doc; patch `0001-hip-gfx1100-build-flags.patch`; build script ready |
| 2 | HARNESS_READY | 2026-08-28 | `layer2_correctness.sh` + `bench_greedy_match.py` |
| 3 | HARNESS_READY | 2026-08-28 | `layer3_exl_quant.sh` |
| 4 | HARNESS_READY | 2026-08-28 | `layer4_bench.sh` + `compare_layer4_json.py` |

Paste sheet: [`LAB_COMMANDS.md`](LAB_COMMANDS.md)  
Inventory: [`layer1_inventory.md`](layer1_inventory.md)

When a layer passes on lab hardware, set status to `PASS` and attach log paths under `~/exllamav3_hip/logs/`.
