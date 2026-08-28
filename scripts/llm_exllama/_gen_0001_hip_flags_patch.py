"""Generate 0001 HIP build-flags patch from a clean ExLlamaV3 tree."""
from __future__ import annotations

import subprocess
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2]
# Clone lives next to the harness checkout by default (Windows workspace layout).
ROOT = Path(__file__).resolve().parents[3] / "exllamav3_upstream"
if not (ROOT / "setup.py").is_file():
    ROOT = HARNESS / "exllamav3_upstream"
OUT = HARNESS / "patches" / "exllamav3" / "0001-hip-gfx1100-build-flags.patch"


def patch_setup(text: str) -> str:
    old = """extra_cuda_cflags = [
    "-lineinfo", "-O3", "--use_fast_math",
    "-Xcudafe", "--diag_suppress=177",
    "-Xcudafe", "--diag_suppress=20012",
]
"""
    new = """extra_cuda_cflags = [
    "-O3",
]

_is_hip = bool(torch and getattr(torch_version, "hip", None))
if not _is_hip:
    extra_cuda_cflags += [
        "-lineinfo", "--use_fast_math",
        "-Xcudafe", "--diag_suppress=177",
        "-Xcudafe", "--diag_suppress=20012",
    ]
"""
    if old not in text:
        raise SystemExit("setup.py cuda flags block not found")
    text = text.replace(old, new, 1)
    old2 = """if torch and torch_version.hip:
    extra_cuda_cflags += ["-DHIPBLAS_USE_HIP_HALF"]
"""
    new2 = """if _is_hip:
    extra_cuda_cflags += ["-DHIPBLAS_USE_HIP_HALF"]
    arch = (
        os.environ.get("PYTORCH_ROCM_ARCH")
        or os.environ.get("GPU_TARGETS")
        or os.environ.get("HIP_ARCHITECTURES")
        or "gfx1100"
    )
    for a in arch.replace(";", ",").split(","):
        a = a.strip()
        if a:
            extra_cuda_cflags += [f"--offload-arch={a}"]
    if os.environ.get("EXLLAMA_HIP_ALLOW_UNSUPPORTED", "1") == "1":
        extra_cuda_cflags += ["-fhip-allow-unsupported"]
"""
    if old2 not in text:
        raise SystemExit("setup.py hip block not found")
    return text.replace(old2, new2, 1)


def patch_ext(text: str) -> str:
    old = """    if torch.version.hip:
        extra_cuda_cflags += ["-DHIPBLAS_USE_HIP_HALF"]
"""
    new = """    if getattr(torch.version, "hip", None):
        extra_cuda_cflags += ["-DHIPBLAS_USE_HIP_HALF"]
        arch = (
            os.environ.get("PYTORCH_ROCM_ARCH")
            or os.environ.get("GPU_TARGETS")
            or os.environ.get("HIP_ARCHITECTURES")
            or "gfx1100"
        )
        for a in arch.replace(";", ",").split(","):
            a = a.strip()
            if a and f"--offload-arch={a}" not in extra_cuda_cflags:
                extra_cuda_cflags += [f"--offload-arch={a}"]
        if os.environ.get("EXLLAMA_HIP_ALLOW_UNSUPPORTED", "1") == "1":
            if "-fhip-allow-unsupported" not in extra_cuda_cflags:
                extra_cuda_cflags += ["-fhip-allow-unsupported"]
"""
    if old not in text:
        raise SystemExit("ext.py hip block not found")
    return text.replace(old, new, 1)


def main() -> None:
    setup = ROOT / "setup.py"
    ext = ROOT / "exllamav3" / "ext.py"
    setup.write_text(patch_setup(setup.read_text(encoding="utf-8")), encoding="utf-8")
    ext.write_text(patch_ext(ext.read_text(encoding="utf-8")), encoding="utf-8")
    diff = subprocess.check_output(
        ["git", "diff", "--", "setup.py", "exllamav3/ext.py"],
        cwd=ROOT,
        text=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(diff, encoding="utf-8")
    subprocess.check_call(["git", "checkout", "--", "setup.py", "exllamav3/ext.py"], cwd=ROOT)
    print(f"wrote {OUT} ({len(diff)} bytes)")


if __name__ == "__main__":
    main()
