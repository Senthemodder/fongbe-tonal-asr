#!/usr/bin/env python3
"""Open-Weight Fongbe Whisper-large-v3-turbo (P-02C, 809M BF16) Inference CLI.

Loads the fine-tuned `openai/whisper-large-v3-turbo` state dict from Hugging Face
(`generallyjustmina/fongbe-tonal-asr`, `pytorch/whisper_large_v3_turbo_fongbe_p02c_bf16.pt`)
or a local `--ckpt` path, and runs exact KV-cached greedy decoding (bypassing
`WhisperGenerationMixin` suppress-token bugs).

Domain conditioning tokens (used during training):
  - `--domain general`   -> `<|yo|>` (conversational multi-speaker Fongbe)
  - `--domain religious` -> `<|ha|>` (read Bible / formal Fongbe)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

from fongbe_asr.decoder import DEFAULT_HF_REPO
from fongbe_asr.features import SAMPLE_RATE, load_audio_16k
from fongbe_asr.text import syllabify

WHISPER_CKPT_HF_PATH = "pytorch/whisper_large_v3_turbo_fongbe_p02c_bf16.pt"


@torch.no_grad()
def greedy_decode_whisper(
    model: WhisperForConditionalGeneration,
    input_features: torch.Tensor,
    prefixes: torch.Tensor,
    eos_id: int,
    max_new_tokens: int = 160,
) -> List[List[int]]:
    bsz = input_features.shape[0]
    device = input_features.device
    enc_out = model.model.encoder(input_features=input_features)
    pkv = None
    step_in = prefixes
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    generated: List[torch.Tensor] = []

    for _ in range(max_new_tokens):
        out = model(
            encoder_outputs=enc_out,
            decoder_input_ids=step_in,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
        generated.append(next_tok)
        finished = finished | (next_tok == eos_id)
        if bool(finished.all().item()):
            break
        step_in = next_tok.unsqueeze(1)

    if not generated:
        return [[] for _ in range(bsz)]
    rows = torch.stack(generated, dim=1).cpu().tolist()
    return [row[: row.index(eos_id)] if eos_id in row else row for row in rows]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Whisper-large-v3-turbo Fongbe (P-02C) CLI")
    ap.add_argument("audio", nargs="+", help="Path(s) to input audio file(s)")
    ap.add_argument("--ckpt", default=None, help="Local path to whisper_large_v3_turbo_fongbe_p02c_bf16.pt")
    ap.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face model repository ID")
    ap.add_argument("--base-model", default="openai/whisper-large-v3-turbo", help="Base Whisper config/tokenizer repo")
    ap.add_argument("--domain", default="general", choices=["general", "religious"], help="Domain prompt token")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--syllabify", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else None
    if ckpt_path is None:
        from huggingface_hub import hf_hub_download

        ckpt_path = Path(hf_hub_download(repo_id=args.repo_id, filename=WHISPER_CKPT_HF_PATH))

    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
    fe = WhisperFeatureExtractor.from_pretrained(args.base_model)
    tok = WhisperTokenizer.from_pretrained(args.base_model)
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device=args.device, dtype=dtype).eval()

    sot_id = int(tok.convert_tokens_to_ids("<|startoftranscript|>"))
    lang_id = int(tok.convert_tokens_to_ids("<|ha|>" if args.domain == "religious" else "<|yo|>"))
    transcribe_id = int(tok.convert_tokens_to_ids("<|transcribe|>"))
    notimestamps_id = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
    eos_id = int(tok.eos_token_id)
    prefix = torch.tensor([[sot_id, lang_id, transcribe_id, notimestamps_id]], dtype=torch.long, device=args.device)

    results = []
    for audio_arg in args.audio:
        p = Path(audio_arg)
        wav, _ = load_audio_16k(p)
        dur_s = len(wav) / float(SAMPLE_RATE)
        t0 = time.perf_counter()
        mel = fe(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device=args.device, dtype=dtype)
        ids = greedy_decode_whisper(model, mel, prefix, eos_id=eos_id, max_new_tokens=args.max_new_tokens)[0]
        plain = tok.decode(ids, skip_special_tokens=True).strip()
        elapsed_s = time.perf_counter() - t0
        rec = {
            "audio": str(p),
            "model": "whisper-large-v3-turbo-fongbe-p02c",
            "domain": args.domain,
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round(elapsed_s / max(dur_s, 1e-6), 4),
            "text": plain,
            "syllabified": syllabify(plain),
        }
        results.append(rec)
        if not args.json:
            print(f"[{p.name} | whisper-p02c/{args.domain} | {dur_s:.2f}s | RTF={rec['rtf']:.3f}]")
            print(f"  plain     : {plain}")
            if args.syllabify:
                print(f"  syllables : {rec['syllabified']}")

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
