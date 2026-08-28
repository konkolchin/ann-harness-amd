#!/usr/bin/env bash
# Layer 2: greedy correctness vs NVIDIA reference JSON.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-}"
REF_JSON="${REF_JSON:-${OUT_DIR}/ref_nvidia_greedy.json}"
CAND_JSON="${OUT_DIR}/amd_greedy.json"
REPORT="${OUT_DIR}/layer2_correctness.json"
PROMPT="${PROMPT:-The capital of France is}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
MIN_MATCH="${MIN_MATCH:-1.0}"
DTYPE="${DTYPE:-fp16}"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --ref-json) REF_JSON="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --min-match) MIN_MATCH="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"

if [ -z "$MODEL" ]; then
  echo "Usage: $0 --model /path/to/model [--ref-json path]"
  exit 2
fi

if [ ! -f "$REF_JSON" ]; then
  echo "Missing NVIDIA reference JSON: ${REF_JSON}"
  echo "On RTX 4080 peer, run:"
  echo "  ${PYTHON} ${REPO_ROOT}/scripts/llm_exllama/bench_greedy_match.py generate \\"
  echo "    --model ${MODEL} --device-label cuda_4080 --out ${REF_JSON}"
  exit 1
fi

export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"

"$PYTHON" "${REPO_ROOT}/scripts/llm_exllama/bench_greedy_match.py" generate \
  --model "$MODEL" \
  --prompt "$PROMPT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --dtype "$DTYPE" \
  --device-label amd_7900xtx \
  --out "$CAND_JSON"

"$PYTHON" "${REPO_ROOT}/scripts/llm_exllama/bench_greedy_match.py" compare \
  --ref "$REF_JSON" \
  --cand "$CAND_JSON" \
  --out "$REPORT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --min-match "$MIN_MATCH"
