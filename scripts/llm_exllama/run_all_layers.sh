#!/usr/bin/env bash
# End-to-end lab driver: Layer 0 → 1, then optional 2–4 if MODEL is set.
# Usage on amd-rx7900xtx:
#   cd ~/ann-harness-amd   # or wherever this repo lives
#   bash scripts/llm_exllama/run_all_layers.sh
#   MODEL=/path/to/model REF_JSON=... bash scripts/llm_exllama/run_all_layers.sh --with-l2-l4
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WITH_L2_L4=0
for a in "$@"; do
  case "$a" in
    --with-l2-l4) WITH_L2_L4=1 ;;
  esac
done

export ARCH="${ARCH:-gfx1100}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
mkdir -p "$OUT_DIR"

bash "${REPO_ROOT}/scripts/llm_exllama/layer0_rocm_sanity.sh"
bash "${REPO_ROOT}/scripts/llm_exllama/layer1_build_exllamav3.sh"

# Prefer venv python from Layer 1
if [ -x "${HOME}/exllamav3_hip/venv/bin/python" ]; then
  export PYTHON="${HOME}/exllamav3_hip/venv/bin/python"
fi

if [ "$WITH_L2_L4" -eq 1 ]; then
  if [ -z "${MODEL:-}" ]; then
    echo "MODEL must be set for --with-l2-l4"
    exit 2
  fi
  bash "${REPO_ROOT}/scripts/llm_exllama/layer2_correctness.sh" --model "$MODEL"
  bash "${REPO_ROOT}/scripts/llm_exllama/layer3_exl_quant.sh" --model "$MODEL"
  bash "${REPO_ROOT}/scripts/llm_exllama/layer4_bench.sh" --model "$MODEL" --device amd
  if [ -f "${OUT_DIR}/cuda_4080.json" ]; then
    "$PYTHON" "${REPO_ROOT}/scripts/llm_exllama/compare_layer4_json.py" \
      "${OUT_DIR}/amd_7900xtx.json" \
      "${OUT_DIR}/cuda_4080.json" \
      --out "${OUT_DIR}/layer4_compare.md"
  else
    echo "Skip compare: copy cuda_4080.json from RTX 4080 peer into ${OUT_DIR}/"
  fi
fi

echo "Done. See ${OUT_DIR}/STATUS.md"
