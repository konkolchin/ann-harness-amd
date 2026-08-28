#!/usr/bin/env bash
# Layer 1: clone / HIP-aware build of ExLlamaV3 on ROCm (gfx1100).
# Pass: import exllamav3 + load exllamav3_ext (or JIT path) without CUDA toolkit.
set -u

ARCH="${ARCH:-gfx1100}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES}}"
export GPU_TARGETS="${GPU_TARGETS:-${ARCH}}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-${ARCH}}"
export HIP_ARCHITECTURES="${HIP_ARCHITECTURES:-${ARCH}}"
export MAX_JOBS="${MAX_JOBS:-4}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"  # unused on ROCm; clear if set wrongly

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKDIR="${WORKDIR:-${HOME}/exllamav3_hip}"
SRC="${SRC:-${WORKDIR}/exllamav3}"
VENV="${VENV:-${WORKDIR}/venv}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/llm_exllama}"
LOGDIR="${WORKDIR}/logs"
PATCH_DIR="${PATCH_DIR:-${REPO_ROOT}/patches/exllamav3}"
UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/turboderp-org/exllamav3.git}"
UPSTREAM_REF="${UPSTREAM_REF:-master}"

mkdir -p "$WORKDIR" "$LOGDIR" "$OUT_DIR"
SUMMARY="${OUT_DIR}/layer1_build.json"
BUILD_LOG="${LOGDIR}/layer1_build.log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOGDIR}/layer1_summary.txt"; }

log "=== Layer 1 ExLlamaV3 HIP build (ARCH=${ARCH}) ==="
log "WORKDIR=${WORKDIR}"
log "SRC=${SRC}"

# --- clone ---
if [ ! -d "${SRC}/.git" ]; then
  log "Cloning ${UPSTREAM_URL} @ ${UPSTREAM_REF}"
  git clone --depth 1 --branch "${UPSTREAM_REF}" "${UPSTREAM_URL}" "${SRC}" \
    >> "${LOGDIR}/layer1_clone.log" 2>&1 || {
      # some repos use main
      git clone --depth 1 "${UPSTREAM_URL}" "${SRC}" >> "${LOGDIR}/layer1_clone.log" 2>&1
      git -C "${SRC}" checkout "${UPSTREAM_REF}" >> "${LOGDIR}/layer1_clone.log" 2>&1 || true
    }
else
  log "Reusing existing clone at ${SRC}"
fi

# --- optional patches ---
if [ -d "$PATCH_DIR" ]; then
  shopt -s nullglob
  for p in "${PATCH_DIR}"/*.patch; do
    log "Applying patch $(basename "$p")"
    git -C "$SRC" apply --check "$p" >> "${LOGDIR}/layer1_patches.log" 2>&1 \
      && git -C "$SRC" apply "$p" >> "${LOGDIR}/layer1_patches.log" 2>&1 \
      || log "WARN: patch $(basename "$p") did not apply cleanly (see layer1_patches.log)"
  done
  shopt -u nullglob
fi

# --- inventory ---
INV="${OUT_DIR}/layer1_inventory.txt"
{
  echo "# ExLlamaV3 extension inventory"
  echo "commit: $(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo
  echo "## .cu files"
  find "${SRC}" -name '*.cu' 2>/dev/null | sort
  echo
  echo "## asm / PTX hints"
  grep -RIn --include='*.cu' --include='*.cuh' --include='*.cpp' -E 'asm\s*\(|__asm__|ptx' "${SRC}/exllamav3" 2>/dev/null | head -n 80 || true
  echo
  echo "## setup / hip hints"
  grep -RIn --include='setup.py' --include='*.py' -E 'hip|HIP|rocm|ROCm' "${SRC}" 2>/dev/null | head -n 40 || true
} > "$INV"
log "Wrote inventory ${INV}"

# --- venv ---
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
PYTHON="${VENV}/bin/python"
PIP="${VENV}/bin/pip"

log "Python: $($PYTHON -V)"
# Torch must already be a ROCm build; do not pip install CUDA torch here.
if ! "$PYTHON" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  log "FAIL: install a PyTorch ROCm wheel into ${VENV} before Layer 1"
  cat > "$SUMMARY" <<EOF
{"layer":1,"status":"FAIL","reason":"torch_rocm_missing","arch":"${ARCH}","src":"${SRC}"}
EOF
  exit 1
fi

"$PIP" install -U pip setuptools wheel ninja >> "${LOGDIR}/layer1_pip.log" 2>&1 || true
if [ -f "${SRC}/requirements.txt" ]; then
  # Best-effort; flash-attn may fail on ROCm — continue and gate in Layer 2/3.
  "$PIP" install -r "${SRC}/requirements.txt" >> "${LOGDIR}/layer1_pip.log" 2>&1 || \
    log "WARN: requirements.txt install had errors (often flash-attn); see layer1_pip.log"
fi

log "Building extension (MAX_JOBS=${MAX_JOBS}) ..."
cd "$SRC" || exit 1
set +e
MAX_JOBS="${MAX_JOBS}" "$PIP" install --no-build-isolation -e . > "$BUILD_LOG" 2>&1
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
  log "pip install -e . failed (rc=${rc}); trying EXLLAMA_NOCOMPILE=1 for import-only path"
  EXLLAMA_NOCOMPILE=1 "$PIP" install --no-build-isolation -e . >> "$BUILD_LOG" 2>&1 || true
fi

# --- import smoke ---
set +e
"$PYTHON" - <<'PY' > "${LOGDIR}/layer1_import.json" 2> "${LOGDIR}/layer1_import.err"
import json, traceback
out = {"import_exllamav3": False, "ext": None, "error": None, "hip": None, "device": None}
try:
    import torch
    out["hip"] = getattr(torch.version, "hip", None)
    out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    import exllamav3
    out["import_exllamav3"] = True
    try:
        from exllamav3 import ext as ext_mod
        out["ext"] = "exllamav3.ext"
    except Exception:
        try:
            import exllamav3.exllamav3_ext as _
            out["ext"] = "exllamav3_ext"
        except Exception as e2:
            out["ext"] = None
            out["error"] = f"ext: {e2}"
except Exception as e:
    out["error"] = f"{e}\n{traceback.format_exc()}"
print(json.dumps(out, indent=2))
raise SystemExit(0 if out["import_exllamav3"] else 1)
PY
imp_rc=$?
set -e

status="FAIL"
if [ "$imp_rc" -eq 0 ]; then
  if grep -q '"ext": null' "${LOGDIR}/layer1_import.json" 2>/dev/null; then
    status="PARTIAL"  # package imports; extension not yet HIP-clean
  else
    status="PASS"
  fi
fi

COMMIT="$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
cat > "$SUMMARY" <<EOF
{
  "layer": 1,
  "status": "${status}",
  "arch": "${ARCH}",
  "commit": "${COMMIT}",
  "src": "${SRC}",
  "venv": "${VENV}",
  "build_log": "${BUILD_LOG}",
  "import_json": "${LOGDIR}/layer1_import.json",
  "inventory": "${INV}"
}
EOF

log "=== Layer 1 ${status} (summary ${SUMMARY}) ==="
[ "$status" != "FAIL" ]
