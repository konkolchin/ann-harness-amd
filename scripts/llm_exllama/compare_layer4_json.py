#!/usr/bin/env python3
"""Compare Layer-4 AMD vs CUDA JSON into a short markdown table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _f(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("amd_json")
    ap.add_argument("cuda_json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    amd = _load(Path(args.amd_json))
    cuda = _load(Path(args.cuda_json))

    rows = [
        ("device_label", amd.get("device_label"), cuda.get("device_label")),
        ("device_name", amd.get("device_name"), cuda.get("device_name")),
        ("backend", amd.get("backend"), cuda.get("backend")),
        ("decode_tok_s", amd.get("decode_tok_s"), cuda.get("decode_tok_s")),
        ("ttft_s", amd.get("ttft_s"), cuda.get("ttft_s")),
        ("vram_alloc_gb", amd.get("vram_alloc_gb"), cuda.get("vram_alloc_gb")),
        ("n_tokens", len(amd.get("token_ids") or []), len(cuda.get("token_ids") or [])),
        ("nan", amd.get("nan"), cuda.get("nan")),
        ("error", amd.get("error"), cuda.get("error")),
    ]

    ratio = None
    if amd.get("decode_tok_s") and cuda.get("decode_tok_s"):
        ratio = float(amd["decode_tok_s"]) / float(cuda["decode_tok_s"])

    lines = [
        "# Layer 4 — ExLlamaV3 HIP vs CUDA peer",
        "",
        f"- AMD JSON: `{args.amd_json}`",
        f"- CUDA JSON: `{args.cuda_json}`",
        f"- AMD/CUDA decode tok/s ratio: **{_f(ratio)}**" if ratio is not None else "- AMD/CUDA decode tok/s ratio: —",
        "",
        "| Metric | AMD (7900 XTX) | CUDA (4080) |",
        "|--------|----------------|---------------|",
    ]
    for name, a, c in rows:
        lines.append(f"| {name} | {_f(a)} | {_f(c)} |")
    lines.append("")
    lines.append("Do **not** claim TensorRT-LLM parity. This is the local EXL / ExLlama path only.")
    lines.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
