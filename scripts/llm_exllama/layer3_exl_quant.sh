#!/usr/bin/env bash
# Layer 3: EXL quant path smoke + VRAM footprint.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-}"
BPW="${BPW:-}"
LOADER="${LOADER:-examples_chat}"  # examples_chat | tabbyapi | tgw
PROMPT="${PROMPT:-Hello}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --bpw) BPW="$2"; shift 2 ;;
    --loader) LOADER="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
OUT_JSON="${OUT_DIR}/layer3_vram.json"

if [ -z "$MODEL" ]; then
  echo "Usage: $0 --model /path/to/exl3-model [--bpw 4.0] [--loader examples_chat|tabbyapi|tgw]"
  exit 2
fi

export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"

"$PYTHON" - <<PY
import json, time, traceback
from pathlib import Path

out = {
  "model": r"""${MODEL}""",
  "bpw": """${BPW}""" or None,
  "loader": """${LOADER}""",
  "prompt": r"""${PROMPT}""",
  "max_new_tokens": int("""${MAX_NEW_TOKENS}"""),
  "vram_alloc_gb": None,
  "vram_reserved_gb": None,
  "decode_tok_s": None,
  "text": None,
  "status": "FAIL",
  "error": None,
}

try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    from exllamav3 import Config, Model, Cache, Tokenizer, Generator

    config = Config.from_directory(out["model"])
    model = Model.from_config(config)
    model.load()
    tokenizer = Tokenizer.from_config(config)
    cache = Cache(model, max_seq_len=getattr(config, "max_seq_len", 4096))
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer)

    t0 = time.perf_counter()
    text = gen.generate(prompt=out["prompt"], max_new_tokens=out["max_new_tokens"], temperature=0.0)
    t1 = time.perf_counter()
    out["text"] = text if isinstance(text, str) else str(text)
    out["decode_tok_s"] = out["max_new_tokens"] / max(t1 - t0, 1e-9)
    if torch.cuda.is_available():
        out["vram_alloc_gb"] = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out["vram_reserved_gb"] = torch.cuda.max_memory_reserved() / (1024 ** 3)
        out["device_name"] = torch.cuda.get_device_name(0)
    out["status"] = "PASS"
    out["loader_note"] = (
        "examples_chat path via Generator; wire TabbyAPI/TGW after kernels are green"
        if out["loader"] == "examples_chat"
        else f"loader tag={out['loader']} — start that server separately after PASS"
    )
except Exception as e:
    out["error"] = f"{e}\n{traceback.format_exc()}"

Path(r"""${OUT_JSON}""").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("status", "vram_alloc_gb", "decode_tok_s", "error")}, indent=2))
raise SystemExit(0 if out["status"] == "PASS" else 1)
PY
