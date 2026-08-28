# Lab paste sheet — ExLlamaV3 HIP (gfx1100)

Run on **`amd-rx7900xtx`** inside **tmux**. This host cannot SSH from the Windows
agent workspace; paste these after pulling the harness.

## 0–1 bring-up

```bash
cd ~/ann-harness-amd
git pull --ff-only origin master

export ROCR_VISIBLE_DEVICES=0
export ARCH=gfx1100
export PYTORCH_ROCM_ARCH=gfx1100
export GPU_TARGETS=gfx1100
export MAX_JOBS=4

# Layer 0
bash scripts/llm_exllama/layer0_rocm_sanity.sh

# Install ROCm Torch into Layer-1 venv if missing, then:
bash scripts/llm_exllama/layer1_build_exllamav3.sh
# Expect: first full compile may FAIL on PTX MMA (see results/llm_exllama/layer1_inventory.md).
# Iterate patches under patches/exllamav3/ until import/ext smoke is PASS or PARTIAL.
```

## 2 correctness (needs tiny model + NVIDIA ref)

```bash
# On RTX 4080 peer first:
python scripts/llm_exllama/bench_greedy_match.py generate \
  --model /path/to/1-3B --device-label cuda_4080 \
  --out results/llm_exllama/ref_nvidia_greedy.json

# On AMD:
export MODEL=/path/to/1-3B
bash scripts/llm_exllama/layer2_correctness.sh --model "$MODEL"
```

## 3 EXL quant path

```bash
bash scripts/llm_exllama/layer3_exl_quant.sh --model /path/to/model-exl3 --bpw 4.0
```

## 4 fair benches

```bash
# AMD
bash scripts/llm_exllama/layer4_bench.sh --model "$MODEL" --device amd

# CUDA peer → copy cuda_4080.json into results/llm_exllama/
python scripts/llm_exllama/compare_layer4_json.py \
  results/llm_exllama/amd_7900xtx.json \
  results/llm_exllama/cuda_4080.json \
  --out results/llm_exllama/layer4_compare.md
```

Or: `MODEL=... bash scripts/llm_exllama/run_all_layers.sh --with-l2-l4`
