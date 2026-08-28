#!/usr/bin/env bash
# Layer 0: ROCm / gfx1100 host sanity for ExLlamaV3 HIP PoC.
# Run on amd-rx7900xtx (or any ROCm host). Safe to re-run.
set -u

ARCH="${ARCH:-gfx1100}"
ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export ROCR_VISIBLE_DEVICES
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HIP_VISIBLE_DEVICES

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
LOGDIR="${LOGDIR:-${HOME}/exllamav3_hip/logs}"
mkdir -p "$OUT_DIR" "$LOGDIR"

SUMMARY="${OUT_DIR}/layer0_sanity.txt"
ENV_MD="${OUT_DIR}/ENV.md"
: > "$SUMMARY"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }

pass=0
fail=0

check() {
  local name="$1"; shift
  local logfile="${LOGDIR}/layer0_${name}.log"
  echo "### CMD: $*" > "$logfile"
  if "$@" >> "$logfile" 2>&1; then
    log "PASS: ${name}"
    pass=$((pass + 1))
    return 0
  fi
  log "FAIL: ${name} (see ${logfile})"
  fail=$((fail + 1))
  return 1
}

log "=== Layer 0 ROCm sanity (ARCH=${ARCH}) ==="
log "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES}"

check rocminfo bash -lc '/opt/rocm/bin/rocminfo 2>/dev/null | grep -E "Name:|Marketing|gfx" || rocminfo | grep -E "Name:|Marketing|gfx"'
check hipcc_version bash -lc '/opt/rocm/bin/hipcc --version || hipcc --version'
check rocm_smi bash -lc '/opt/rocm/bin/rocm-smi || rocm-smi'

# Prefer python from active venv if present
PYTHON="${PYTHON:-python3}"
check torch_hip "$PYTHON" - <<'PY'
import sys, json
out = {"cuda_available": False, "hip": None, "device": None, "matmul_ok": False}
try:
    import torch
    out["hip"] = getattr(torch.version, "hip", None)
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["device"] = torch.cuda.get_device_name(0)
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        y = x @ x
        s = float(y.float().sum().item())
        out["matmul_ok"] = (s == s)  # not NaN
    print(json.dumps(out, indent=2))
    if not out["cuda_available"] or not out["matmul_ok"]:
        sys.exit(1)
except Exception as e:
    print(json.dumps({"error": str(e)}))
    sys.exit(1)
PY

# Soft check: arch string present in rocminfo log
if grep -q "${ARCH}" "${LOGDIR}/layer0_rocminfo.log" 2>/dev/null; then
  log "PASS: rocminfo mentions ${ARCH}"
  pass=$((pass + 1))
else
  log "WARN: ${ARCH} not found in rocminfo log (check iGPU / ROCR_VISIBLE_DEVICES)"
fi

{
  echo "# ExLlamaV3 HIP — lab environment"
  echo
  echo "- Date: $(date -Iseconds 2>/dev/null || date)"
  echo "- Host: $(hostname 2>/dev/null || echo unknown)"
  echo "- ARCH target: \`${ARCH}\`"
  echo "- ROCR_VISIBLE_DEVICES: \`${ROCR_VISIBLE_DEVICES}\`"
  echo "- Layer0 summary: \`results/llm_exllama/layer0_sanity.txt\`"
  echo "- PASS/FAIL: ${pass} pass, ${fail} fail"
  echo
  echo "Fill Torch / ROCm package versions after Layer 1 install."
} > "$ENV_MD"

log "=== Layer 0 done: ${pass} pass, ${fail} fail ==="
if [ "$fail" -gt 0 ]; then
  exit 1
fi
exit 0
