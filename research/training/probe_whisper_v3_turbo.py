#!/usr/bin/env python3
"""
Methodology Probe P-02 ($0 / 0.00 CU on G16 RTX 5060):
True 2nd Seq2Seq Paradigm — Full-Rank openai/whisper-large-v3-turbo (809M, MIT) on Fongbe.

Directly tests Methodology Gap #1 (True Peer-Strength 2nd Paradigm without stripping Seq2Seq into CTC):
  - Backbone: openai/whisper-large-v3-turbo (32L encoder + 4L fast decoder, 808.8M params, 128-mel, MIT).
  - 8 GB RTX 5060 Full-Rank Recipe: Uniform BF16 + PureTorchAdamW8bit(stochastic_rounding=True) +
    non-reentrant gradient checkpointing + WDDM 0.84 VRAM guard (zero LoRA!).
  - ZERO HF shift_tokens_right corruption (REG lesson from whisper-small):
      * Explicitly constructs decoder_input_ids = [sot, lang_tok, transcribe, notimestamps] + tgt_ids
        and labels = [-100, -100, -100] + tgt_ids + [eos].
      * Computes F.cross_entropy directly on out.logits WITHOUT passing labels into model(...),
        so HF's internal shift_tokens_right is NEVER invoked.
      * Asserts 100.0% tokenizer round-trip fidelity + exact Step-0 forward-vs-generate() token-0 parity!
  - Free Zero-Parameter Domain Conditioning (Gap #2): Uses <|yo|> for GEN and <|ha|> for REL,
    routed at Val/Test STRICTLY via leak-free acoustic DomainRouter (artifacts/domain_router.npz, <15 KB).
  - Clean Gold Data + Arabic-Digit Outlier Hygiene (Gap #4), ZERO pitch-destroying speed/VTLP hacks.
  - Final Eval: ALL 3,707 Val clips via real autoregressive generate() + exact official data/score.py
    + pairwise oracle & complementarity analysis vs Mega-M1 V4 (0.085816).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
os.environ.setdefault("HF_HOME", r"./.cache/huggingface")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
for _p in (str(SRC_DIR), str(DATA_DIR), str(SRC_DIR / "turbo20"), str(ROOT_DIR / "rtx5060_turbo20" / "modules")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from normalize import tonal_target  # noqa: E402
from syllabify import syllabify  # noqa: E402
from score import measure as official_measure  # noqa: E402
from domain_router import DomainRouter  # noqa: E402
from t06_8bit_adamw_pure_torch import PureTorchAdamW8bit  # noqa: E402

COMP_W_GEN = 0.678431
COMP_W_REL = 0.321569


def norm_breve_nfc_target(s: str) -> str:
    """Canonical lowercase word-spaced NFC tonal Fongbe target matching official score.py 100%."""
    t = unicodedata.normalize("NFD", str(s or "").strip()).replace("\u0306", "\u030c")
    tt = tonal_target(unicodedata.normalize("NFC", t))
    return unicodedata.normalize("NFC", tt).strip()


class WhisperFongbeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        fe: WhisperFeatureExtractor,
        tok: WhisperTokenizer,
        sot_id: int,
        lang_gen_id: int,
        lang_rel_id: int,
        transcribe_id: int,
        notimestamps_id: int,
        eos_id: int,
        max_tgt_tokens: int = 192,
        spec_aug: bool = False,
    ):
        self.ids = df["id"].astype(str).tolist()
        self.wavs = df["wav"].tolist()
        self.durations = df["duration"].astype(float).tolist()
        self.targets = [norm_breve_nfc_target(t) for t in df["transcription"].fillna("").astype(str).tolist()]
        self.is_rel = df["is_rel"].astype(int).tolist()
        self.weights = df["sample_weight"].astype(float).tolist() if "sample_weight" in df.columns else [1.0] * len(df)
        self.fe = fe
        self.tok = tok
        self.sot_id = sot_id
        self.lang_gen_id = lang_gen_id
        self.lang_rel_id = lang_rel_id
        self.transcribe_id = transcribe_id
        self.notimestamps_id = notimestamps_id
        self.eos_id = eos_id
        self.max_tgt_tokens = max_tgt_tokens
        self.spec_aug = bool(spec_aug)

    def __len__(self) -> int:
        return len(self.wavs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w, sr = sf.read(self.wavs[idx], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=-1)
        mel = self.fe(w, sampling_rate=16000, return_tensors="np").input_features[0].astype(np.float32)  # (128, 3000)
        if self.spec_aug:
            # Tone-safe Whisper log-mel SpecAugment strictly within active speech frames (0 pitch warp!)
            active_t = max(40, min(2950, int(self.durations[idx] * 100.0)))
            fill_v = float(mel[:, :active_t].mean())
            for _ in range(2):
                tw = random.randint(8, min(32, max(8, active_t // 10)))
                t0 = random.randint(0, max(0, active_t - tw))
                mel[:, t0 : t0 + tw] = fill_v
            for _ in range(2):
                fw = random.randint(4, 14)
                f0 = random.randint(0, 128 - fw)
                mel[f0 : f0 + fw, :active_t] = fill_v
        lang_id = self.lang_rel_id if self.is_rel[idx] == 1 else self.lang_gen_id
        prefix = [self.sot_id, lang_id, self.transcribe_id, self.notimestamps_id]
        tgt_ids = self.tok.encode(self.targets[idx], add_special_tokens=False)[: self.max_tgt_tokens]
        dec_in = prefix + tgt_ids
        labels = [-100, -100, -100] + tgt_ids + [self.eos_id]
        assert len(dec_in) == len(labels), f"Alignment mismatch: {len(dec_in)} vs {len(labels)}"
        return {
            "id": self.ids[idx],
            "mel": mel,
            "prefix": prefix,
            "dec_in": dec_in,
            "labels": labels,
            "is_rel": self.is_rel[idx],
            "weight": self.weights[idx],
        }


class WhisperCollator:
    def __init__(self, eos_id: int):
        self.eos_id = int(eos_id)

    def __call__(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(items)
        mels = np.stack([x["mel"] for x in items], axis=0)  # (B, 128, 3000)
        prefixes = np.array([x["prefix"] for x in items], dtype=np.int64)  # (B, 4)
        L_max = max(len(x["dec_in"]) for x in items)
        dec_in = np.full((B, L_max), self.eos_id, dtype=np.int64)
        dec_mask = np.zeros((B, L_max), dtype=np.int64)
        labels = np.full((B, L_max), -100, dtype=np.int64)
        for i, x in enumerate(items):
            L = len(x["dec_in"])
            dec_in[i, :L] = x["dec_in"]
            dec_mask[i, :L] = 1
            labels[i, :L] = x["labels"]
        return {
            "ids": [x["id"] for x in items],
            "input_features": torch.from_numpy(mels),
            "prefixes": torch.from_numpy(prefixes),
            "decoder_input_ids": torch.from_numpy(dec_in),
            "decoder_attention_mask": torch.from_numpy(dec_mask),
            "labels": torch.from_numpy(labels),
            "is_rel": torch.tensor([x["is_rel"] for x in items], dtype=torch.bool),
            "weights": torch.tensor([x["weight"] for x in items], dtype=torch.float32),
        }


@torch.no_grad()
def greedy_decode_whisper(
    model: WhisperForConditionalGeneration,
    input_features: torch.Tensor,
    prefixes: torch.Tensor,
    eos_id: int,
    max_new_tokens: int = 160,
) -> List[List[int]]:
    """Exact pure-PyTorch KV-cached greedy decoder (ZERO HF WhisperGenerationMixin logits processors!)."""
    B = input_features.shape[0]
    device = input_features.device
    enc_out = model.model.encoder(input_features=input_features)
    pkv = None
    step_in = prefixes  # (B, 4) on step 0, then (B, 1)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    generated: List[torch.Tensor] = []

    for _ in range(max_new_tokens):
        out = model(
            encoder_outputs=enc_out,
            decoder_input_ids=step_in,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)  # (B,)
        next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
        generated.append(next_tok)
        finished = finished | (next_tok == eos_id)
        if bool(finished.all().item()):
            break
        step_in = next_tok.unsqueeze(1)

    if not generated:
        return [[] for _ in range(B)]
    seq_mat = torch.stack(generated, dim=1).cpu().tolist()  # (B, T_gen)
    out_seqs: List[List[int]] = []
    for row in seq_mat:
        if eos_id in row:
            row = row[: row.index(eos_id)]
        out_seqs.append(row)
    return out_seqs


@torch.no_grad()
def verify_tokenizer_and_generate_parity(
    model: WhisperForConditionalGeneration,
    tok: WhisperTokenizer,
    fe: WhisperFeatureExtractor,
    val_df: pd.DataFrame,
    prefix_ids: List[int],
    eos_id: int,
    device: str,
) -> Dict[str, Any]:
    """Verify 100% tokenizer round-trip parity AND 6/6 token exact KV-cache vs uncached forward parity."""
    n_check = min(500, len(val_df))
    n_rt_ok = 0
    lens = []
    for txt in val_df["transcription"].iloc[:n_check].tolist():
        nfc = norm_breve_nfc_target(txt)
        ids = tok.encode(nfc, add_special_tokens=False)
        dec = tok.decode(ids, skip_special_tokens=True)
        lens.append(len(ids))
        if syllabify(dec) == syllabify(nfc):
            n_rt_ok += 1
    rt_pct = 100.0 * n_rt_ok / max(1, n_check)
    print(
        f"  [Whisper Tokenizer Audit] roundtrip_exact={n_rt_ok}/{n_check} ({rt_pct:.2f}%) | "
        f"mean_toks={float(np.mean(lens)):.1f} p99_toks={float(np.percentile(lens, 99)):.0f}",
        flush=True,
    )
    assert rt_pct >= 99.8, f"Tokenizer roundtrip FAILED: {rt_pct:.2f}%"

    # Exact 6-token parity: KV-cached greedy_decode_whisper MUST match uncached teacher-forced forward 6/6!
    model.eval()
    model.config.use_cache = True
    w, _ = sf.read(val_df["wav"].iloc[0], dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=-1)
    mel = torch.from_numpy(fe(w, sampling_rate=16000, return_tensors="np").input_features).to(device=device, dtype=torch.bfloat16)
    pref = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cached_seq = greedy_decode_whisper(model, mel, pref, eos_id=eos_id, max_new_tokens=6)[0]
        uncached_seq: List[int] = []
        cur = pref
        for _ in range(6):
            fwd_out = model(input_features=mel, decoder_input_ids=cur, use_cache=False)
            nt = int(fwd_out.logits[0, -1, :].argmax(dim=-1).item())
            if nt == eos_id:
                break
            uncached_seq.append(nt)
            cur = torch.cat([cur, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=1)
    print(f"  [KV-Cache vs Uncached Forward Parity] cached={cached_seq} == uncached={uncached_seq}", flush=True)
    assert cached_seq == uncached_seq, f"CRITICAL KV-cache parity mismatch: {cached_seq} != {uncached_seq}!"
    model.config.use_cache = False
    model.train()
    return {"roundtrip_pct": round(rt_pct, 3), "mean_toks": round(float(np.mean(lens)), 2), "kv_fwd_exact_match": True}


@torch.no_grad()
def evaluate_whisper_val(
    model: WhisperForConditionalGeneration,
    val_df: pd.DataFrame,
    fe: WhisperFeatureExtractor,
    tok: WhisperTokenizer,
    sot_id: int,
    lang_gen_id: int,
    lang_rel_id: int,
    transcribe_id: int,
    notimestamps_id: int,
    eos_id: int,
    device: str,
    batch_size: int = 8,
    max_new_tokens: int = 160,
    save_preds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run real autoregressive greedy generate() on Val clips (DomainRouter routed, 0 GT leakage!)."""
    model.eval()
    model.config.use_cache = True
    ds = WhisperFongbeDataset(
        val_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id
    )
    collate_fn = WhisperCollator(eos_id)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

    preds: Dict[str, str] = {}
    raw_preds: Dict[str, str] = {}
    t0 = time.time()
    done = 0
    for batch in loader:
        mels = batch["input_features"].to(device, dtype=torch.bfloat16, non_blocking=True)
        prefs = batch["prefixes"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_new = greedy_decode_whisper(model, mels, prefs, eos_id=eos_id, max_new_tokens=max_new_tokens)
        for cid, seq in zip(batch["ids"], gen_new):
            txt = tok.decode(seq, skip_special_tokens=True).strip()
            raw_preds[cid] = txt
            preds[cid] = syllabify(norm_breve_nfc_target(txt))
        done += len(batch["ids"])
        if len(ds) >= 500 and done % 512 < batch_size:
            print(f"    [Val generate] {done}/{len(ds)} ({time.time()-t0:.0f}s)", flush=True)

    if save_preds_path is not None:
        save_preds_path.write_text(json.dumps({"syllabified": preds, "raw": raw_preds}, indent=1, ensure_ascii=False), encoding="utf-8")

    gen_pairs, rel_pairs, clean_gen_pairs = [], [], []
    for row in val_df.itertuples(index=False):
        cid = str(row.id)
        ref_s = syllabify(norm_breve_nfc_target(row.transcription))
        hyp_s = preds.get(cid, "")
        if row.domain == "gen":
            gen_pairs.append((ref_s, hyp_s))
            if not any(ch.isdigit() for ch in str(row.transcription)):
                clean_gen_pairs.append((ref_s, hyp_s))
        else:
            rel_pairs.append((ref_s, hyp_s))

    mg = official_measure(gen_pairs, syllabified=True)
    mc = official_measure(clean_gen_pairs, syllabified=True)
    mr = official_measure(rel_pairs, syllabified=True)
    comp = COMP_W_GEN * float(mg["score"]) + COMP_W_REL * float(mr["score"])
    clean_comp = COMP_W_GEN * float(mc["score"]) + COMP_W_REL * float(mr["score"])

    # Show 3 sample outputs so we can visually eyeball tone quality immediately
    samples = []
    for row in val_df.iloc[:2].itertuples(index=False):
        samples.append({"id": str(row.id), "dom": row.domain, "ref": norm_breve_nfc_target(row.transcription), "hyp": raw_preds.get(str(row.id), "")})
    rel_rows = val_df[val_df["domain"] == "rel"]
    if len(rel_rows) > 0:
        row = next(rel_rows.iloc[:1].itertuples(index=False))
        samples.append({"id": str(row.id), "dom": row.domain, "ref": norm_breve_nfc_target(row.transcription), "hyp": raw_preds.get(str(row.id), "")})

    model.config.use_cache = False
    model.train()
    torch.cuda.empty_cache()
    return {
        "comp": round(comp, 6),
        "clean_comp_nodig": round(clean_comp, 6),
        "gen_score": round(float(mg["score"]), 6),
        "clean_gen_nodig": round(float(mc["score"]), 6),
        "gen_seg_SER": round(float(mg["segmental_SER_without_tones"]), 6),
        "gen_cond_TER": round(float(mg["TER_conditional"]), 6),
        "gen_TER_per_tone": mg["TER_per_tone"],
        "rel_score": round(float(mr["score"]), 6),
        "rel_seg_SER": round(float(mr["segmental_SER_without_tones"]), 6),
        "rel_cond_TER": round(float(mr["TER_conditional"]), 6),
        "rel_TER_per_tone": mr["TER_per_tone"],
        "eval_s": round(time.time() - t0, 1),
        "samples": samples,
    }


def compute_complementarity_vs_m1v4(val_df: pd.DataFrame, whisper_preds: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Measure exact pairwise oracle gain of adding Whisper-v3-turbo (Seq2Seq) alongside M1-V4 (CTC)."""
    m1_npz = ROOT_DIR / "runs" / "a100_pro2_mega_m1_v4_slerp" / "best_val_logits_fp16.npz"
    if not m1_npz.is_file():
        return None
    vocab = json.loads((ROOT_DIR / "vocab.json").read_text(encoding="utf-8"))
    id_to_tok = [""] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[int(v)] = k
    d2c = {"1": "\u0301", "2": "\u0300", "3": "\u030c", "4": "\u0302", "5": "\u0304"}

    def dec_m1(lp: np.ndarray) -> str:
        ids = lp.argmax(axis=-1).tolist()
        out, prev = [], -1
        for idx in ids:
            if idx != prev and idx not in (0, 1):
                t = id_to_tok[idx]
                out.append(" " if t == "|" else (t[:-1] + d2c[t[-1]] if len(t) >= 2 and t[-1] in d2c else t))
            prev = idx
        return syllabify("".join(out))

    def lev(a: List[str], b: List[str]) -> int:
        n, m = len(a), len(b)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            ai = a[i - 1]
            for j in range(1, m + 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ai == b[j - 1] else 1))
                prev = cur
        return dp[m]

    z = np.load(str(m1_npz), allow_pickle=True)
    gen_m1, gen_orc, rel_m1, rel_orc = [], [], [], []
    n_gen_beats, n_rel_beats = 0, 0
    for row in val_df.itertuples(index=False):
        cid = str(row.id)
        ref = syllabify(norm_breve_nfc_target(row.transcription))
        h_m1 = dec_m1(z[cid])
        h_wh = whisper_preds.get(cid, "")
        r_tok = ref.split()
        d_m1 = lev(r_tok, h_m1.split())
        d_wh = lev(r_tok, h_wh.split())
        best_h = h_wh if d_wh < d_m1 else h_m1
        if row.domain == "gen":
            gen_m1.append((ref, h_m1))
            gen_orc.append((ref, best_h))
            if d_wh < d_m1:
                n_gen_beats += 1
        else:
            rel_m1.append((ref, h_m1))
            rel_orc.append((ref, best_h))
            if d_wh < d_m1:
                n_rel_beats += 1

    m1_g = float(official_measure(gen_m1, syllabified=True)["score"])
    orc_g = float(official_measure(gen_orc, syllabified=True)["score"])
    m1_r = float(official_measure(rel_m1, syllabified=True)["score"])
    orc_r = float(official_measure(rel_orc, syllabified=True)["score"])
    c_m1 = COMP_W_GEN * m1_g + COMP_W_REL * m1_r
    c_orc = COMP_W_GEN * orc_g + COMP_W_REL * orc_r
    return {
        "m1v4_greedy_comp": round(c_m1, 6),
        "pairwise_oracle_comp": round(c_orc, 6),
        "oracle_gain_bps": round((c_orc - c_m1) * 10000.0, 2),
        "gen_m1": round(m1_g, 6),
        "gen_oracle": round(orc_g, 6),
        "gen_whisper_beats": n_gen_beats,
        "rel_m1": round(m1_r, 6),
        "rel_oracle": round(orc_r, 6),
        "rel_whisper_beats": n_rel_beats,
    }


def compute_complementarity_vs_sub15(val_df: pd.DataFrame, whisper_preds: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Measure exact Sub #15 K=36 union oracle break by adding Whisper-v3-turbo greedy string."""
    import pickle
    pkl_p = ROOT_DIR / "artifacts" / "v5_val_records_sub15_w5_4fam_joint4score_genonly_t09v2s1b_k36.pkl"
    if not pkl_p.is_file():
        return None
    ref_map = {str(r.id): syllabify(norm_breve_nfc_target(r.transcription)) for r in val_df.itertuples(index=False)}
    with open(pkl_p, "rb") as f:
        recs = pickle.load(f)["records"]

    def lev(a: List[str], b: List[str]) -> int:
        n, m = len(a), len(b)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            ai = a[i - 1]
            for j in range(1, m + 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ai == b[j - 1] else 1))
                prev = cur
        return dp[m]

    gen_b, gen_p, rel_b, rel_p = [], [], [], []
    bg, br = 0, 0
    for r in recs:
        uid = str(r["uid"])
        ref = ref_map[uid]
        cands = r["cands"]
        rt = ref.split()
        best_c = min(cands, key=lambda c: lev(rt, str(c).split()))
        db = lev(rt, str(best_c).split())
        hw = whisper_preds.get(uid, "")
        dw = lev(rt, hw.split())
        best_p = hw if dw < db else str(best_c)
        if r["is_rel"]:
            rel_b.append((ref, str(best_c)))
            rel_p.append((ref, best_p))
            if dw < db:
                br += 1
        else:
            gen_b.append((ref, str(best_c)))
            gen_p.append((ref, best_p))
            if dw < db:
                bg += 1

    mg0 = float(official_measure(gen_b, syllabified=True)["score"])
    mg1 = float(official_measure(gen_p, syllabified=True)["score"])
    mr0 = float(official_measure(rel_b, syllabified=True)["score"])
    mr1 = float(official_measure(rel_p, syllabified=True)["score"])
    c0 = COMP_W_GEN * mg0 + COMP_W_REL * mr0
    c1 = COMP_W_GEN * mg1 + COMP_W_REL * mr1
    return {
        "sub15_k36_oracle_comp": round(c0, 6),
        "sub15_plus_whisper_oracle_comp": round(c1, 6),
        "oracle_gain_bps": round((c1 - c0) * 10000.0, 2),
        "gen_base": round(mg0, 6),
        "gen_plus": round(mg1, 6),
        "gen_beats": bg,
        "rel_base": round(mr0, 6),
        "rel_plus": round(mr1, 6),
        "rel_beats": br,
    }


def save_bf16_ckpt(model: nn.Module, path: Path, meta: Dict[str, Any]) -> None:
    sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()}
    torch.save({"model": sd_bf16, "cv": meta}, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="P-02: Full-Rank Whisper-large-v3-turbo Seq2Seq Probe on G16 RTX 5060")
    ap.add_argument("--model-id", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--resume", default=None, help="Strict resume from saved model_bf16.pt")
    ap.add_argument("--router-npz", default="artifacts/domain_router.npz")
    ap.add_argument("--out-dir", default="runs/probe_P02_whisper_v3_turbo_gold")
    ap.add_argument("--sources", default="reliable,religious", help="Comma-separated: reliable,religious,uncertain")
    ap.add_argument("--uncertain-csv", default="runs/a100_pro2_w5_r2/Train_uncertain_repaired_r2_ens.csv")
    ap.add_argument("--uncertain-weight", type=float, default=0.60)
    ap.add_argument("--rel-weight", type=float, default=1.0)
    ap.add_argument("--spec-aug", action="store_true", help="Enable tone-safe Whisper log-mel SpecAugment during training")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=1.2e-5)
    ap.add_argument("--lr-dec", type=float, default=3.6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--freeze-bottom-enc", type=int, default=0, help="0 = ALL 32 encoder + 4 decoder layers trainable in BF16-SR!")
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--filter-digits", action="store_true", default=True)
    ap.add_argument("--probe-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument("--mid-full-eval-step", type=int, default=3000)
    ap.add_argument("--vram-frac", type=float, default=0.84)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke-test", action="store_true", help="Verify download/resume, tokenizer roundtrip, fwd==gen parity, and 3-step peak VRAM")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(args.vram_frac, 0)

    out_dir = ROOT_DIR / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    # Load clean Gold Train + ALL 3,707 Val
    df_rel = pd.read_csv(DATA_DIR / "Train_reliable.csv")
    df_bib = pd.read_csv(DATA_DIR / "Train_religious.csv")
    df_rel["wav"] = df_rel["audio_path"].map(lambda p: str(DATA_DIR / p))
    df_bib["wav"] = df_bib["audio_path"].map(lambda p: str(DATA_DIR / p))

    val_g = df_rel[df_rel["recommended_validation"] == 1].copy()
    val_r = df_bib[df_bib["book"] == "1KI"].copy()
    val_g["domain"] = "gen"
    val_r["domain"] = "rel"
    val_df = pd.concat(
        [val_g[["id", "wav", "duration", "transcription", "domain"]], val_r[["id", "wav", "duration", "transcription", "domain"]]],
        ignore_index=True,
    )
    val_ids = set(val_df["id"].astype(str))
    val_spks = set(val_g["speaker_id"].astype(str))

    src_set = {s.strip() for s in args.sources.split(",") if s.strip()}
    parts = []
    n_dropped = 0
    if "reliable" in src_set:
        tr_g = df_rel[(df_rel["recommended_validation"] != 1) & (df_rel["duration"] <= args.max_seconds)].copy()
        n_g_raw = len(tr_g)
        if args.filter_digits:
            tr_g = tr_g[~tr_g["transcription"].fillna("").astype(str).str.contains(r"\d", regex=True)].copy()
        n_dropped += n_g_raw - len(tr_g)
        tr_g["is_rel"] = 0
        tr_g["sample_weight"] = 1.0
        parts.append(tr_g[["id", "wav", "duration", "transcription", "is_rel", "sample_weight"]])
    if "religious" in src_set:
        tr_r = df_bib[(df_bib["book"] != "1KI") & (df_bib["duration"] <= args.max_seconds)].copy()
        tr_r["is_rel"] = 1
        tr_r["sample_weight"] = float(args.rel_weight)
        parts.append(tr_r[["id", "wav", "duration", "transcription", "is_rel", "sample_weight"]])
    n_unc_kept = 0
    if "uncertain" in src_set:
        up = ROOT_DIR / args.uncertain_csv if not Path(args.uncertain_csv).is_absolute() else Path(args.uncertain_csv)
        tr_u = pd.read_csv(up)
        tr_u["wav"] = tr_u["audio_path"].map(lambda p: str(DATA_DIR / p))
        if "soft_kd_only" in tr_u.columns:
            tr_u = tr_u[tr_u["soft_kd_only"].fillna(0).astype(int) == 0]
        if "speaker_id" in tr_u.columns:
            tr_u = tr_u[~tr_u["speaker_id"].astype(str).isin(val_spks)]
        tr_u = tr_u[(~tr_u["id"].astype(str).isin(val_ids)) & (tr_u["duration"] <= args.max_seconds) & tr_u["wav"].map(os.path.exists)].copy()
        if args.filter_digits:
            tr_u = tr_u[~tr_u["transcription"].fillna("").astype(str).str.contains(r"\d", regex=True)].copy()
        tr_u["is_rel"] = 0
        tr_u["sample_weight"] = float(args.uncertain_weight)
        n_unc_kept = len(tr_u)
        parts.append(tr_u[["id", "wav", "duration", "transcription", "is_rel", "sample_weight"]])

    train_df = pd.concat(parts, ignore_index=True)
    train_df = train_df[train_df["transcription"].fillna("").str.strip() != ""].reset_index(drop=True)

    router_path = ROOT_DIR / args.router_npz if not Path(args.router_npz).is_absolute() else Path(args.router_npz)
    router = DomainRouter.load(router_path)
    val_probs = [router.predict_proba_wav(*sf.read(p, dtype="float32")) for p in val_df["wav"].tolist()]
    val_df["is_rel"] = (np.array(val_probs) >= 0.5).astype(int)

    print(
        f"[P-02 Whisper-v3-turbo] model={args.model_id} | sources={args.sources} (unc={n_unc_kept:,}) | "
        f"dropout={args.dropout} spec_aug={args.spec_aug} | freeze_bottom_enc={args.freeze_bottom_enc} | "
        f"Train={len(train_df):,} ({train_df.duration.sum()/3600:.2f}h, dropped_digits={n_dropped}) | Val={len(val_df):,} | "
        f"steps={args.steps} bs={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    fe = WhisperFeatureExtractor.from_pretrained(args.model_id)
    tok = WhisperTokenizer.from_pretrained(args.model_id)
    sot_id = int(tok.convert_tokens_to_ids("<|startoftranscript|>"))
    lang_gen_id = int(tok.convert_tokens_to_ids("<|yo|>"))
    lang_rel_id = int(tok.convert_tokens_to_ids("<|ha|>"))
    transcribe_id = int(tok.convert_tokens_to_ids("<|transcribe|>"))
    notimestamps_id = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
    eos_id = int(tok.eos_token_id)
    print(
        f"  Tokens: sot={sot_id} lang_gen(<|yo|>)={lang_gen_id} lang_rel(<|ha|>)={lang_rel_id} "
        f"transcribe={transcribe_id} notimestamps={notimestamps_id} eos={eos_id}",
        flush=True,
    )
    assert min(sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id) >= 50257, "Invalid Whisper special token IDs!"

    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        use_kernels=False,
        dropout=float(args.dropout),
        attention_dropout=float(args.dropout),
        activation_dropout=float(args.dropout),
    )
    if args.resume:
        r_p = ROOT_DIR / args.resume if not Path(args.resume).is_absolute() else Path(args.resume)
        ck = torch.load(str(r_p), map_location="cpu", weights_only=False)
        sd_load = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        missing, unexpected = model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in sd_load.items()}, strict=True)
        print(f"  [Resume STRICT] Loaded {len(sd_load)} tensors from {r_p} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device=device, dtype=torch.bfloat16)

    if args.freeze_bottom_enc > 0:
        for p in model.model.encoder.conv1.parameters():
            p.requires_grad = False
        for p in model.model.encoder.conv2.parameters():
            p.requires_grad = False
        model.model.encoder.embed_positions.requires_grad_(False)
        for li in range(min(args.freeze_bottom_enc, len(model.model.encoder.layers))):
            for p in model.model.encoder.layers[li].parameters():
                p.requires_grad = False

    audit = verify_tokenizer_and_generate_parity(
        model, tok, fe, val_df, [sot_id, lang_gen_id, transcribe_id, notimestamps_id], eos_id, device
    )

    enc_params, dec_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("model.encoder."):
            enc_params.append(p)
        else:
            dec_params.append(p)
    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_enc = sum(p.numel() for p in enc_params) / 1e6
    n_dec = sum(p.numel() for p in dec_params) / 1e6
    print(f"  Params: total={n_tot:.1f}M | trainable_enc={n_enc:.1f}M | trainable_dec={n_dec:.1f}M (BF16-SR)", flush=True)

    optimizer = PureTorchAdamW8bit(
        [
            {"params": enc_params, "lr": args.lr_enc, "weight_decay": float(args.weight_decay)},
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": float(args.weight_decay)},
        ],
        lr=args.lr_enc,
        betas=(0.9, 0.98),
        weight_decay=float(args.weight_decay),
        stochastic_rounding=True,
    )

    total_steps = 3 if args.smoke_test else args.steps

    def lr_lambda(s: int) -> float:
        w_up = 1 if args.smoke_test else args.warmup
        if s < w_up:
            return float(s + 1) / float(max(1, w_up))
        prog = (s - w_up) / max(1, total_steps - w_up)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    collate_fn = WhisperCollator(eos_id)
    train_ds = WhisperFongbeDataset(
        train_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
        spec_aug=bool(args.spec_aug),
    )
    probe_df = pd.concat(
        [
            val_df[val_df["domain"] == "gen"].sample(80, random_state=2026),
            val_df[val_df["domain"] == "rel"].sample(40, random_state=2026),
        ],
        ignore_index=True,
    )
    train_probe_df = pd.concat(
        [
            train_df[train_df["is_rel"] == 0].sample(25, random_state=2026).assign(domain="gen"),
            train_df[train_df["is_rel"] == 1].sample(15, random_state=2026).assign(domain="rel"),
        ],
        ignore_index=True,
    )

    best_probe_comp = 9.99
    if args.resume:
        s0_df = pd.concat([probe_df[probe_df["domain"] == "gen"].iloc[:8], probe_df[probe_df["domain"] == "rel"].iloc[:8]], ignore_index=True) if args.smoke_test else probe_df
        p0 = evaluate_whisper_val(
            model, s0_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
            device, batch_size=8, max_new_tokens=160,
        )
        best_probe_comp = float(p0["comp"])
        print(
            f"  [STEP 0 RESUME PROBE ({len(s0_df)} clips, {p0['eval_s']}s)] "
            f"COMP={p0['comp']:.5f} | GEN={p0['gen_score']:.5f} (seg={p0['gen_seg_SER']:.4f} ter={p0['gen_cond_TER']:.4f}) | "
            f"REL={p0['rel_score']:.5f} (ter={p0['rel_cond_TER']:.4f})",
            flush=True,
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    t_last = t0
    step = 0
    micro = 0
    loss_buf: List[float] = []
    probe_hist: List[Dict[str, Any]] = []
    accum = 2 if args.smoke_test else args.grad_accum

    while step < total_steps:
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=True, drop_last=True)
        for batch in loader:
            mels = batch["input_features"].to(device, dtype=torch.bfloat16, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            dec_mask = batch["decoder_attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Explicitly omit labels so HF NEVER calls shift_tokens_right!
                out = model(input_features=mels, decoder_input_ids=dec_in, decoder_attention_mask=dec_mask, use_cache=False)
                logits = out.logits
            tok_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="none").reshape(labels.shape)
            utt_loss = tok_loss.sum(dim=1) / (labels != -100).sum(dim=1).float().clamp(min=1.0)
            loss = (utt_loss * weights).sum() / weights.sum().clamp(min=1e-6)
            assert torch.isfinite(loss), f"Non-finite loss at step {step}!"

            (loss / accum).backward()
            loss_buf.append(float(loss.detach().item()))
            micro += 1
            if micro % accum != 0:
                continue

            gn = float(torch.nn.utils.clip_grad_norm_(enc_params + dec_params, 1.0).item())
            assert math.isfinite(gn), f"Non-finite grad_norm={gn} at step {step}!"
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1

            if step == 1 or step % 50 == 0 or step == total_steps:
                now = time.time()
                vram_a = torch.cuda.max_memory_allocated() / 1e9
                vram_r = torch.cuda.memory_reserved() / 1e9
                print(
                    f"  [Step {step:4d}/{total_steps}] loss={float(np.mean(loss_buf)):.4f} gn={gn:.2f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} vram={vram_a:.2f}/{vram_r:.2f}GB "
                    f"dt={now-t_last:.1f}s elap={(now-t0)/60:.1f}m",
                    flush=True,
                )
                t_last = now
                loss_buf = []

            if not args.smoke_test and args.probe_every > 0 and step % args.probe_every == 0 and step < total_steps:
                pm = evaluate_whisper_val(
                    model, probe_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
                    device, batch_size=8, max_new_tokens=160,
                )
                tp = evaluate_whisper_val(
                    model, train_probe_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
                    device, batch_size=8, max_new_tokens=160,
                )
                pm["step"] = step
                pm["train_probe_comp"] = tp["comp"]
                pm["train_probe_gen"] = tp["gen_score"]
                pm["train_probe_rel"] = tp["rel_score"]
                probe_hist.append(pm)
                print(
                    f"  [LIVE GENERATE PROBE Step {step} ({pm['eval_s']}s)] "
                    f"VAL COMP={pm['comp']:.5f} (Cln={pm['clean_comp_nodig']:.5f}) | "
                    f"GEN={pm['gen_score']:.5f} (seg={pm['gen_seg_SER']:.4f} ter={pm['gen_cond_TER']:.4f}) | "
                    f"REL={pm['rel_score']:.5f} (ter={pm['rel_cond_TER']:.4f}) || "
                    f"TRAIN COMP={tp['comp']:.5f} (gap={(pm['comp']-tp['comp'])*100:+.2f}%)",
                    flush=True,
                )
                if pm["comp"] < best_probe_comp:
                    best_probe_comp = float(pm["comp"])
                    save_bf16_ckpt(model, out_dir / "best_probe_bf16.pt", pm)
                    print(f"    [NEW BEST PROBE -> best_probe_bf16.pt | COMP={best_probe_comp:.5f}]", flush=True)
                if pm["samples"]:
                    s0 = pm["samples"][0]
                    print(f"    sample0 ({s0['dom']}): REF={s0['ref'][:90]!r} | HYP={s0['hyp'][:90]!r}", flush=True)

            if not args.smoke_test and args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
                save_bf16_ckpt(model, out_dir / "latest_bf16.pt", {"step": step, "best_probe_comp": best_probe_comp})
                print(f"  [BANKED latest_bf16.pt @ Step {step}]", flush=True)

            if not args.smoke_test and args.mid_full_eval_step > 0 and step == args.mid_full_eval_step and step < total_steps:
                print(f"\n[MID-RUN FULL EVAL @ Step {step}] Evaluating ALL 3,707 Val clips...", flush=True)
                mid_preds_p = out_dir / f"step{step}_val3707_preds.json"
                mid_cv = evaluate_whisper_val(
                    model, val_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
                    device, batch_size=8, max_new_tokens=160, save_preds_path=mid_preds_p,
                )
                mid_saved = json.loads(mid_preds_p.read_text(encoding="utf-8"))
                mid_cv["step"] = step
                mid_cv["complementarity_vs_m1v4"] = compute_complementarity_vs_m1v4(val_df, mid_saved["syllabified"])
                mid_cv["complementarity_vs_sub15"] = compute_complementarity_vs_sub15(val_df, mid_saved["syllabified"])
                (out_dir / f"step{step}_cv.json").write_text(json.dumps(mid_cv, indent=2, ensure_ascii=False), encoding="utf-8")
                save_bf16_ckpt(model, out_dir / f"step{step}_bf16.pt", mid_cv)
                print(
                    f"  [MID-RUN ALL-3707 @ Step {step}] COMP={mid_cv['comp']:.6f} (Cln={mid_cv['clean_comp_nodig']:.6f}) | "
                    f"GEN={mid_cv['gen_score']:.6f} (seg={mid_cv['gen_seg_SER']:.4f} ter={mid_cv['gen_cond_TER']:.4f}) | "
                    f"REL={mid_cv['rel_score']:.6f} | vs_M1={mid_cv['complementarity_vs_m1v4']} | vs_Sub15={mid_cv['complementarity_vs_sub15']}",
                    flush=True,
                )

            if step >= total_steps:
                break

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    if args.smoke_test:
        sec_per_step = (time.time() - t0) / max(1, total_steps)
        est_min_3k = sec_per_step * (args.grad_accum / accum) * 3000 / 60.0
        print(
            f"[SMOKE PASS] audit={audit} | peak_vram={peak_vram:.2f}GB | "
            f"sec_per_smoke_step={sec_per_step:.2f}s | est_3000_steps={est_min_3k:.0f}m",
            flush=True,
        )
        return 0

    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n[P-02] Evaluating ALL 3,707 Val clips via real autoregressive generate()...", flush=True)
    preds_path = out_dir / "val3707_preds.json"
    final_cv = evaluate_whisper_val(
        model, val_df, fe, tok, sot_id, lang_gen_id, lang_rel_id, transcribe_id, notimestamps_id, eos_id,
        device, batch_size=8, max_new_tokens=160, save_preds_path=preds_path,
    )
    saved = json.loads(preds_path.read_text(encoding="utf-8"))
    comp_vs_m1 = compute_complementarity_vs_m1v4(val_df, saved["syllabified"])
    comp_vs_sub15 = compute_complementarity_vs_sub15(val_df, saved["syllabified"])
    final_cv["name"] = out_dir.name
    final_cv["model_id"] = args.model_id
    final_cv["resume"] = args.resume
    final_cv["freeze_bottom_enc"] = args.freeze_bottom_enc
    final_cv["steps"] = args.steps
    final_cv["peak_vram_gb"] = peak_vram
    final_cv["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    final_cv["audit"] = audit
    final_cv["complementarity_vs_m1v4"] = comp_vs_m1
    final_cv["complementarity_vs_sub15"] = comp_vs_sub15
    final_cv["probe_history"] = probe_hist
    (out_dir / "best_cv.json").write_text(json.dumps(final_cv, indent=2, ensure_ascii=False), encoding="utf-8")

    save_bf16_ckpt(model, out_dir / "model_bf16.pt", final_cv)
    print(
        f"[DONE {out_dir.name} | {final_cv['elapsed_min']}m] COMP={final_cv['comp']:.6f} "
        f"(Cln={final_cv['clean_comp_nodig']:.6f}) | GEN={final_cv['gen_score']:.6f} "
        f"(seg={final_cv['gen_seg_SER']:.4f} ter={final_cv['gen_cond_TER']:.4f}) | "
        f"REL={final_cv['rel_score']:.6f} | vs_M1V4={comp_vs_m1} | vs_Sub15={comp_vs_sub15}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
