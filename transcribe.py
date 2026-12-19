#!/usr/bin/env python3
"""Open-Weight Fongbe Tonal ASR — Pure CPU ONNX Runtime CLI.

Zero PyTorch / Transformers required. Auto-downloads open weights from
Hugging Face (`generallyjustmina/fongbe-tonal-asr`) or loads from `--model-dir`.

Examples:
    python transcribe.py clip.wav
    python transcribe.py clip.wav --model whetten
    python transcribe.py clip.wav --model ensemble --syllabify
    python transcribe.py clip.wav --model mega-m1-v4 --model-dir ./weights --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ONNXRUNTIME_NUM_THREADS", "1")

from fongbe_asr.decoder import (
    DEFAULT_HF_REPO,
    MODEL_REGISTRY,
    OnnxFongbeModel,
    decode_greedy,
    fuse_multi_family_logprobs,
)
from fongbe_asr.features import SAMPLE_RATE, load_audio_16k
from fongbe_asr.text import load_atomic_vocab, syllabify


def _resolve_file(rel_path: str, model_dir: Optional[Path], repo_id: str) -> Path:
    if model_dir is not None:
        cand = model_dir / rel_path
        if cand.is_file():
            return cand
        flat = model_dir / Path(rel_path).name
        if flat.is_file():
            return flat
        raise FileNotFoundError(f"Could not find {rel_path} inside {model_dir}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=rel_path))


def _resolve_optional(rel_path: str, model_dir: Optional[Path], repo_id: str) -> Optional[Path]:
    try:
        return _resolve_file(rel_path, model_dir, repo_id)
    except Exception:
        return None


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Fongbe Tonal ASR CPU ONNX Inference CLI")
    ap.add_argument("audio", nargs="+", help="Path(s) to input audio file(s) (.wav, .flac, .ogg)")
    ap.add_argument(
        "--model",
        default="mega-m1-v4",
        choices=[*MODEL_REGISTRY.keys(), "ensemble"],
        help="Model family or 'ensemble' (4-family cross-rate fusion). Default: mega-m1-v4",
    )
    ap.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face model repository ID")
    ap.add_argument("--model-dir", default=None, help="Optional local directory containing ONNX & aux files (offline mode)")
    ap.add_argument("--vocab", default=None, help="Optional path to vocab.json (defaults to repo vocab.json)")
    ap.add_argument("--threads", type=int, default=1, help="CPU intra-op threads (1 = frugal single-core mode)")
    ap.add_argument("--syllabify", action="store_true", help="Also print syllabified tone-digit output")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = ap.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else None
    vocab_path = Path(args.vocab) if args.vocab else (Path(__file__).resolve().parent / "vocab.json")
    if not vocab_path.is_file():
        vocab_path = _resolve_file("aux/vocab.json", model_dir, args.repo_id)
    _, id_to_tok = load_atomic_vocab(vocab_path)

    keys = list(MODEL_REGISTRY.keys()) if args.model == "ensemble" else [args.model]
    w2v_basis = _resolve_optional("aux/w2vbert_fbank_basis.npz", model_dir, args.repo_id) if "mega-m1-v4" in keys else None
    wh_const = _resolve_optional("aux/whetten_fbank80_constants.npz", model_dir, args.repo_id) if "whetten" in keys else None

    models: List[OnnxFongbeModel] = []
    for k in keys:
        spec = MODEL_REGISTRY[k]
        onnx_path = _resolve_file(spec.hf_path, model_dir, args.repo_id)
        models.append(
            OnnxFongbeModel(
                spec=spec,
                onnx_path=onnx_path,
                num_threads=args.threads,
                w2v_basis_path=w2v_basis,
                whetten_constants_path=wh_const,
            )
        )

    results = []
    for audio_arg in args.audio:
        audio_path = Path(audio_arg)
        wav, _ = load_audio_16k(audio_path)
        dur_s = len(wav) / float(SAMPLE_RATE)
        t0 = time.perf_counter()
        lp = fuse_multi_family_logprobs(models, wav)
        plain = decode_greedy(lp, id_to_tok, blank_id=0)
        elapsed_s = time.perf_counter() - t0
        rtf = elapsed_s / max(dur_s, 1e-6)
        rec = {
            "audio": str(audio_path),
            "model": args.model,
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round(rtf, 4),
            "text": plain,
            "syllabified": syllabify(plain),
        }
        results.append(rec)
        if not args.json:
            print(f"[{audio_path.name} | {args.model} | {dur_s:.2f}s | RTF={rtf:.3f}]")
            print(f"  plain     : {plain}")
            if args.syllabify:
                print(f"  syllables : {rec['syllabified']}")

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
