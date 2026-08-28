#!/usr/bin/env bash
# Layer 4: fair tok/s / TTFT / VRAM bench (AMD or CUDA peer).
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-}"
DEVICE="amd"
OUT=""
PROMPT="${PROMPT:-Write a short paragraph about vector databases.}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
DTYPE="${DTYPE:-fp16}"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"

if [ -z "$MODEL" ]; then
  echo "Usage: $0 --model /path/to/model --device amd|cuda [--out path.json]"
  exit 2
fi

case "$DEVICE" in
  amd) LABEL="amd_7900xtx"; OUT="${OUT:-${OUT_DIR}/amd_7900xtx.json}"
       export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" ;;
  cuda) LABEL="cuda_4080"; OUT="${OUT:-${OUT_DIR}/cuda_4080.json}" ;;
  *) echo "device must be amd or cuda"; exit 2 ;;
esac

# Warm + measure (two generates; second used for steady metrics if first succeeds)
"$PYTHON" "${REPO_ROOT}/scripts/llm_exllama/bench_greedy_match.py" generate \
  --model "$MODEL" \
  --prompt "$PROMPT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --dtype "$DTYPE" \
  --device-label "$LABEL" \
  --out "$OUT"

# Stamp peer metadata
"$PYTHON" - <<PY
import json
from pathlib import Path
p = Path(r"""${OUT}""")
d = json.loads(p.read_text(encoding="utf-8"))
d["layer"] = 4
d["peer_class"] = "7900XTX_vs_4080"
d["prompt_chars"] = len(r"""${PROMPT}""")
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print("wrote", p)
PY
