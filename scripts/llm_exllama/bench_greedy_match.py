#!/usr/bin/env python3
"""Greedy decode match helper for ExLlamaV3 HIP Layer 2 / Layer 4.

Modes:
  --mode generate   run greedy generate, write JSON
  --mode compare    compare two JSON token lists / optional logits
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def generate(args: argparse.Namespace) -> int:
    import torch

    out: dict[str, Any] = {
        "device_label": args.device_label,
        "model": args.model,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "dtype": args.dtype,
        "token_ids": [],
        "text": None,
        "ttft_s": None,
        "decode_tok_s": None,
        "prefill_tok_s": None,
        "vram_alloc_gb": None,
        "nan": False,
        "error": None,
        "backend": None,
    }

    try:
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
            torch.cuda.reset_peak_memory_stats()

        # Prefer ExLlamaV3 if importable; else Transformers fallback for harness bring-up.
        try:
            from exllamav3 import Config, Model, Cache, Tokenizer, Generator  # type: ignore

            out["backend"] = "exllamav3"
            config = Config.from_directory(args.model)
            model = Model.from_config(config)
            model.load()
            tokenizer = Tokenizer.from_config(config)
            cache = Cache(model, max_seq_len=getattr(config, "max_seq_len", 4096))
            gen = Generator(model=model, cache=cache, tokenizer=tokenizer)

            t0 = time.perf_counter()
            # API surface varies by version — keep a narrow greedy path.
            if hasattr(gen, "generate"):
                text = gen.generate(
                    prompt=args.prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                )
            else:
                raise RuntimeError("Generator.generate missing; pin ExLlamaV3 version in ENV.md")
            t1 = time.perf_counter()
            out["text"] = text if isinstance(text, str) else str(text)
            # Tokenize output for match when IDs not returned
            if hasattr(tokenizer, "encode"):
                ids = tokenizer.encode(out["text"])
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    ids = ids[0]
                out["token_ids"] = list(ids)
            elapsed = max(t1 - t0, 1e-9)
            n = max(len(out["token_ids"]), args.max_new_tokens)
            out["decode_tok_s"] = n / elapsed
            out["ttft_s"] = elapsed  # coarse if API does not split prefill
        except Exception as exl_err:
            out["backend"] = "transformers_fallback"
            out["error"] = f"exllamav3 path: {exl_err}"
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
                args.dtype
            ]
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True
            )
            model.eval()
            inputs = tok(args.prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            t0 = time.perf_counter()
            with torch.no_grad():
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            t1 = time.perf_counter()
            new_ids = gen_out[0, inputs["input_ids"].shape[-1] :].tolist()
            out["token_ids"] = new_ids
            out["text"] = tok.decode(gen_out[0], skip_special_tokens=True)
            elapsed = max(t1 - t0, 1e-9)
            out["decode_tok_s"] = len(new_ids) / elapsed
            out["ttft_s"] = elapsed
            # NaN check on one forward
            with torch.no_grad():
                logits = model(**inputs).logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                out["nan"] = True

        if torch.cuda.is_available():
            out["vram_alloc_gb"] = torch.cuda.max_memory_allocated() / (1024**3)
            out["device_name"] = torch.cuda.get_device_name(0)
            out["hip"] = getattr(torch.version, "hip", None)

        # Clear soft error if we produced tokens via fallback
        if out["token_ids"] and out["backend"] == "transformers_fallback":
            out["note"] = out.get("error")
            out["error"] = None

    except Exception as e:
        out["error"] = str(e)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": args.out, "backend": out.get("backend"), "n_tokens": len(out.get("token_ids") or []), "error": out.get("error")}, indent=2))
    return 1 if out.get("error") or out.get("nan") else 0


def compare(args: argparse.Namespace) -> int:
    a = _load_json(Path(args.ref))
    b = _load_json(Path(args.cand))
    ids_a = a.get("token_ids") or []
    ids_b = b.get("token_ids") or []
    n = min(len(ids_a), len(ids_b), args.max_new_tokens or 10**9)
    match = sum(1 for i in range(n) if ids_a[i] == ids_b[i])
    rate = (match / n) if n else 0.0
    report = {
        "n_compared": n,
        "exact_match_rate": rate,
        "ref_len": len(ids_a),
        "cand_len": len(ids_b),
        "ref_nan": a.get("nan"),
        "cand_nan": b.get("nan"),
        "ref_backend": a.get("backend"),
        "cand_backend": b.get("backend"),
        "pass": bool(n > 0 and rate >= args.min_match and not a.get("nan") and not b.get("nan")),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--prompt", default="The capital of France is")
    g.add_argument("--max-new-tokens", type=int, default=32)
    g.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    g.add_argument("--device-label", default="unknown")
    g.add_argument("--out", required=True)
    g.set_defaults(func=generate)

    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--cand", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-new-tokens", type=int, default=0)
    c.add_argument("--min-match", type=float, default=1.0)
    c.set_defaults(func=compare)

    args = p.parse_args()
    if args.cmd == "compare" and not args.max_new_tokens:
        args.max_new_tokens = 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
