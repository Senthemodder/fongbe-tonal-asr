#!/usr/bin/env python3
"""Train & Export Dual-Causal (L2R + R2L) Phonologically-Factored 4L RoPE-Transformer Syllable LM (`d08_01`).

Designed for Aspire 7 GTX 1650 (4 GB VRAM, Turing sm_75 FP16) -> ZERO G16 RTX 5060 GPU cost!
Strict Zindi Compliance:
  - Trained 100% on in-competition transcripts (zero external Fongbe / Bible text).
  - CV split strictly excludes all 14 `recommended_validation==1` General speakers & book `1KI`.
  - Exports BOTH L2R and R2L directions to compact QUInt8 ONNX (~3.6 MB each = ~7.2 MB total!)
    with ZERO PyTorch runtime dependency (pure NumPy + ONNX Runtime in `infer_cpu_seq.py`).

Exact Mathematical Factorization (`d08_01`):
  Every syllable `s_i` decomposes deterministically into `(base, onset, rime, tone)`:
    log P(s_i | ctx) = log P(o_i | h_i)
                     + log P(r_i | h_i, e_o(o_i))
                     + log P(t_i | h_i, e_o(o_i), e_r(r_i))
  Benefits:
    1. ZERO OOVs on unseen 1KI Hebrew proper nouns & French code-switched loanwords!
    2. Explicit voiced-obstruent depressor-onset conditioning on lexical tone!
    3. Exact decoupled outputs `S_seg = sum(log P(o) + log P(r))` and `S_tone = sum(log P(t))`
       so segmental fluency and tonal sandhi can be weighted independently inside Exact-SylWER MBR!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
for p in (str(SRC_DIR), str(DATA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from syllabify import syllabify  # noqa: E402

# ---------------------------------------------------------------------------
# Phonological Syllable Decomposition (shared identically at train & CPU infer)
# ---------------------------------------------------------------------------
_VOWELS = frozenset("aeiou\u025b\u0254\u0259")  # a e i o u ɛ ɔ ə
_TONE_DIGITS = frozenset("12345")
_GARBAGE_RE = re.compile(r"(.)\1{4,}|[^\w\s\u00C0-\u024F\u0254\u0256\u025B\u0300-\u036F'\-]", re.UNICODE)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

TONE_PAD = 6
TONE_BOS = 7
TONE_EOS = 8
NUM_TONE_CLASSES = 9  # 0..5 real tones + PAD(6), BOS(7), EOS(8)


def decompose_syllable(syl: str) -> Tuple[str, str, str, int]:
    """Deterministically split a syllabify() token into (base, onset, rime, tone_id[0..5])."""
    if not syl:
        return "", "<EMPTY>", "<EMPTY>", 0
    ch = syl[-1]
    if ch in _TONE_DIGITS:
        i = len(syl) - 1
        while i > 0 and syl[i - 1] in _TONE_DIGITS:
            i -= 1
        base = syl[:i]
        tone = int(syl[i])
    else:
        base = syl
        tone = 0

    if not base:
        return "", "<EMPTY>", "<EMPTY>", tone

    v_idx = -1
    for i, c in enumerate(base):
        if c in _VOWELS:
            v_idx = i
            break
    if v_idx == -1:
        # Syllabic nasal / rare consonant-only token (e.g. 'n', 'm')
        return base, "<CONS>", base, tone
    onset = base[:v_idx] if v_idx > 0 else "<EMPTY>"
    rime = base[v_idx:]
    return base, onset, rime, tone


class PhonologicalSylVocab:
    def __init__(
        self,
        base_to_id: Dict[str, int],
        onset_to_id: Dict[str, int],
        rime_to_id: Dict[str, int],
    ):
        self.base_to_id = base_to_id
        self.onset_to_id = onset_to_id
        self.rime_to_id = rime_to_id

    @classmethod
    def fit(
        cls,
        utterances: Sequence[Sequence[str]],
        max_bases: int = 2560,
        max_onsets: int = 96,
        max_rimes: int = 128,
    ) -> "PhonologicalSylVocab":
        c_base, c_on, c_ri = Counter(), Counter(), Counter()
        for toks in utterances:
            for s in toks:
                b, o, r, _ = decompose_syllable(s)
                if b:
                    c_base[b] += 1
                c_on[o] += 1
                c_ri[r] += 1

        def _build(cnt: Counter, limit: int) -> Dict[str, int]:
            v = {"<PAD>": PAD_ID, "<BOS>": BOS_ID, "<EOS>": EOS_ID, "<UNK>": UNK_ID}
            for k, _ in cnt.most_common(limit - 4):
                if k not in v:
                    v[k] = len(v)
            return v

        return cls(
            _build(c_base, max_bases),
            _build(c_on, max_onsets),
            _build(c_ri, max_rimes),
        )

    def encode_sequence(self, toks: Sequence[str], reverse: bool = False, max_len: int = 128) -> Tuple[List[int], List[int], List[int], List[int]]:
        seq = list(toks)[::-1] if reverse else list(toks)
        if len(seq) > max_len - 2:
            seq = seq[: max_len - 2]
        b_ids = [BOS_ID]
        o_ids = [BOS_ID]
        r_ids = [BOS_ID]
        t_ids = [TONE_BOS]
        for s in seq:
            b, o, r, t = decompose_syllable(s)
            b_ids.append(self.base_to_id.get(b, UNK_ID))
            o_ids.append(self.onset_to_id.get(o, UNK_ID))
            r_ids.append(self.rime_to_id.get(r, UNK_ID))
            t_ids.append(t)
        b_ids.append(EOS_ID)
        o_ids.append(EOS_ID)
        r_ids.append(EOS_ID)
        t_ids.append(TONE_EOS)
        return b_ids, o_ids, r_ids, t_ids

    def to_dict(self) -> Dict:
        return {
            "base_to_id": self.base_to_id,
            "onset_to_id": self.onset_to_id,
            "rime_to_id": self.rime_to_id,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PhonologicalSylVocab":
        return cls(d["base_to_id"], d["onset_to_id"], d["rime_to_id"])


# ---------------------------------------------------------------------------
# 4L Pre-RMSNorm RoPE Transformer + Factored Phonological Output Head
# (ONNX opset-17 + Dynamic QUInt8 clean — zero SDPA / zero exotic ops!)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (1, 1, T, D/2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalRoPEBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_head: int = 4, d_ff: int = 768, dropout: float = 0.1):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, causal_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale + causal_bias  # (B, H, T, T)
        attn = torch.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.proj(out))

        h2 = self.norm2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class PhonologicalCausalSylLM(nn.Module):
    def __init__(
        self,
        n_base: int,
        n_onset: int,
        n_rime: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_head: int = 4,
        d_ff: int = 768,
        max_seq: int = 160,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_onset = n_onset
        self.n_rime = n_rime
        self.max_seq = max_seq

        self.emb_base = nn.Embedding(n_base, d_model, padding_idx=PAD_ID)
        self.emb_onset = nn.Embedding(n_onset, d_model, padding_idx=PAD_ID)
        self.emb_rime = nn.Embedding(n_rime, d_model, padding_idx=PAD_ID)
        self.emb_tone = nn.Embedding(NUM_TONE_CLASSES, d_model, padding_idx=TONE_PAD)
        self.emb_dom = nn.Embedding(2, d_model)  # 0=GEN, 1=REL
        self.in_drop = nn.Dropout(dropout)

        # Compact condition projections for chain-rule factored head (d_c = 64)
        self.out_emb_onset = nn.Embedding(n_onset, 64, padding_idx=PAD_ID)
        self.out_emb_rime = nn.Embedding(n_rime, 64, padding_idx=PAD_ID)

        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_head, d_ff, dropout) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)

        self.head_onset = nn.Linear(d_model, n_onset)
        self.head_rime = nn.Linear(d_model + 64, n_rime)
        self.head_tone = nn.Linear(d_model + 128, NUM_TONE_CLASSES)

        cos, sin = _build_rope_cache(max_seq, d_model // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # Upper-triangular causal bias (-1e4 on future positions)
        mask = torch.triu(torch.full((max_seq, max_seq), -1e4, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward_logits(
        self,
        base_ids: torch.Tensor,
        onset_ids: torch.Tensor,
        rime_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        dom_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next-step (onset, rime, tone) logits for positions 0..T-2 targeting 1..T-1."""
        x_b = base_ids[:, :-1]
        x_o = onset_ids[:, :-1]
        x_r = rime_ids[:, :-1]
        x_t = tone_ids[:, :-1]

        tgt_o = onset_ids[:, 1:]
        tgt_r = rime_ids[:, 1:]

        T = x_b.shape[1]
        x = (
            self.emb_base(x_b)
            + self.emb_onset(x_o)
            + self.emb_rime(x_r)
            + self.emb_tone(x_t)
            + self.emb_dom(dom_id).unsqueeze(1)
        )
        x = self.in_drop(x)

        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        cbias = self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, cos, sin, cbias)
        h = self.norm_f(x)

        eo = self.out_emb_onset(tgt_o)
        er = self.out_emb_rime(tgt_r)

        logits_o = self.head_onset(h)
        logits_r = self.head_rime(torch.cat([h, eo], dim=-1))
        logits_t = self.head_tone(torch.cat([h, eo, er], dim=-1))
        return logits_o, logits_r, logits_t


class ONNXScorerWrapper(nn.Module):
    """Exports exact batched (seg_logp [B], tone_logp [B]) in a single ONNX call!"""

    def __init__(self, core: PhonologicalCausalSylLM):
        super().__init__()
        self.core = core

    def forward(
        self,
        base_ids: torch.Tensor,
        onset_ids: torch.Tensor,
        rime_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        dom_id: torch.Tensor,
        valid_mask: torch.Tensor,  # (B, T-1) float32: 1.0 on real target tokens + EOS, 0.0 on PAD
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_o, logits_r, logits_t = self.core.forward_logits(base_ids, onset_ids, rime_ids, tone_ids, dom_id)
        lp_o = F.log_softmax(logits_o, dim=-1)
        lp_r = F.log_softmax(logits_r, dim=-1)
        lp_t = F.log_softmax(logits_t, dim=-1)

        tgt_o = onset_ids[:, 1:].unsqueeze(-1)
        tgt_r = rime_ids[:, 1:].unsqueeze(-1)
        tgt_t = tone_ids[:, 1:].unsqueeze(-1)

        tok_o = lp_o.gather(-1, tgt_o).squeeze(-1)
        tok_r = lp_r.gather(-1, tgt_r).squeeze(-1)
        tok_t = lp_t.gather(-1, tgt_t).squeeze(-1)

        # Exclude EOS from tone score (EOS is structural, not tonal); include EOS in segmental score
        is_real_syl = valid_mask * (tone_ids[:, 1:] < 6).to(valid_mask.dtype)
        seg_logp = ((tok_o + tok_r) * valid_mask).sum(dim=-1)
        tone_logp = (tok_t * is_real_syl).sum(dim=-1)
        return seg_logp, tone_logp


# ---------------------------------------------------------------------------
# Dataset & Training Loop
# ---------------------------------------------------------------------------
class LengthBucketBatchSampler:
    """Stochastic length-bucketed batch sampler: slashes padding T=128 -> ~24 (6-10x faster on GTX 1650!)."""

    def __init__(self, lengths: Sequence[int], batch_size: int, mega_mult: int = 24, seed: int = 42):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.mega_size = self.batch_size * int(mega_mult)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        # Tiny jitter so boundary utterances mix across buckets every epoch
        noisy_lens = np.array(self.lengths, dtype=np.float32) + self.rng.uniform(-2.0, 2.0, size=n)
        order = np.argsort(noisy_lens)
        batches: List[List[int]] = []
        for st in range(0, n, self.mega_size):
            mega = order[st : st + self.mega_size].copy()
            self.rng.shuffle(mega)
            for b_st in range(0, len(mega), self.batch_size):
                batches.append(mega[b_st : b_st + self.batch_size].tolist())
        self.rng.shuffle(batches)
        for b in batches:
            yield b


class SylLMDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[List[int], List[int], List[int], List[int], int, float]],
    ):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_batch(batch):
    max_t = max(len(x[0]) for x in batch)
    B = len(batch)
    b_t = np.full((B, max_t), PAD_ID, dtype=np.int64)
    o_t = np.full((B, max_t), PAD_ID, dtype=np.int64)
    r_t = np.full((B, max_t), PAD_ID, dtype=np.int64)
    t_t = np.full((B, max_t), TONE_PAD, dtype=np.int64)
    dom = np.zeros((B,), dtype=np.int64)
    wts = np.ones((B,), dtype=np.float32)
    for i, (b, o, r, t, d, w) in enumerate(batch):
        L = len(b)
        b_t[i, :L] = b
        o_t[i, :L] = o
        r_t[i, :L] = r
        t_t[i, :L] = t
        dom[i] = d
        wts[i] = w
    return (
        torch.from_numpy(b_t),
        torch.from_numpy(o_t),
        torch.from_numpy(r_t),
        torch.from_numpy(t_t),
        torch.from_numpy(dom),
        torch.from_numpy(wts),
    )


def load_corpora(data_dir: Path, repaired_csv: Optional[Path], include_val_in_train: bool = False):
    rel = pd.read_csv(data_dir / "Train_reliable.csv")
    bib = pd.read_csv(data_dir / "Train_religious.csv")

    val_speakers = set(rel[rel["recommended_validation"] == 1]["speaker_id"].astype(str).unique()) if "speaker_id" in rel.columns else set()
    gen_tr_raw = rel["transcription"].fillna("").tolist() if include_val_in_train else rel[rel["recommended_validation"] == 0]["transcription"].fillna("").tolist()
    gen_va_raw = rel[rel["recommended_validation"] == 1]["transcription"].fillna("").tolist()
    bib_tr_raw = bib["transcription"].fillna("").tolist() if include_val_in_train else bib[bib["book"] != "1KI"]["transcription"].fillna("").tolist()
    bib_va_raw = bib[bib["book"] == "1KI"]["transcription"].fillna("").tolist()

    def _to_toks(raws: Sequence[str]) -> List[List[str]]:
        out = []
        for t in raws:
            s = str(t or "").strip()
            if not s:
                continue
            toks = syllabify(s).split()
            if len(toks) >= 1:
                out.append(toks)
        return out

    gen_tr = _to_toks(gen_tr_raw)
    gen_va = _to_toks(gen_va_raw)
    bib_tr = _to_toks(bib_tr_raw)
    bib_va = _to_toks(bib_va_raw)

    rep_tr: List[List[str]] = []
    if repaired_csv is not None and repaired_csv.is_file():
        df_rep = pd.read_csv(repaired_csv)
        status_col = "repair_action" if "repair_action" in df_rep.columns else ("status" if "status" in df_rep.columns else None)
        text_col = "transcription" if "transcription" in df_rep.columns else "repaired_transcription"
        for _, row in df_rep.iterrows():
            if not include_val_in_train and "speaker_id" in df_rep.columns and str(row["speaker_id"]) in val_speakers:
                continue
            if status_col is not None and str(row[status_col]).strip().lower() == "drop":
                continue
            txt = str(row[text_col] or "").strip()
            if not txt or len(txt) < 2 or _GARBAGE_RE.search(txt):
                continue
            toks = syllabify(txt).split()
            if 2 <= len(toks) <= 120:
                rep_tr.append(toks)

    return gen_tr, bib_tr, rep_tr, gen_va, bib_va


@torch.no_grad()
def evaluate_lm(model: PhonologicalCausalSylLM, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    tot_o = tot_r = tot_t = 0.0
    n_tok = n_tone = 0
    for b, o, r, t, dom, _ in loader:
        b, o, r, t, dom = b.to(device), o.to(device), r.to(device), t.to(device), dom.to(device)
        lo, lr, lt = model.forward_logits(b, o, r, t, dom)
        tgt_o = o[:, 1:]
        tgt_r = r[:, 1:]
        tgt_t = t[:, 1:]
        mask = (tgt_o != PAD_ID)
        tmask = mask & (tgt_t < 6)
        loss_o = F.cross_entropy(lo.reshape(-1, lo.size(-1)), tgt_o.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        loss_r = F.cross_entropy(lr.reshape(-1, lr.size(-1)), tgt_r.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        loss_t_all = F.cross_entropy(lt.reshape(-1, lt.size(-1)), tgt_t.reshape(-1), reduction="none").view_as(tgt_t)
        loss_t = (loss_t_all * tmask.float()).sum()
        tot_o += float(loss_o.item())
        tot_r += float(loss_r.item())
        tot_t += float(loss_t.item())
        n_tok += int(mask.sum().item())
        n_tone += int(tmask.sum().item())

    nll_seg = (tot_o + tot_r) / max(1, n_tok)
    nll_tone = tot_t / max(1, n_tone)
    nll_tot = (tot_o + tot_r + tot_t) / max(1, n_tok)
    return {
        "ppl_total": math.exp(min(20.0, nll_tot)),
        "ppl_seg": math.exp(min(20.0, nll_seg)),
        "ppl_tone": math.exp(min(20.0, nll_tone)),
        "nll_total": nll_tot,
        "nll_tone": nll_tone,
    }


def train_one_direction(
    direction: str,
    vocab: PhonologicalSylVocab,
    gen_tr: List[List[str]],
    bib_tr: List[List[str]],
    rep_tr: List[List[str]],
    gen_va: List[List[str]],
    bib_va: List[List[str]],
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    reverse = (direction == "r2l")
    t0 = time.time()
    print(f"\n================ TRAINING {direction.upper()} PHONOLOGICAL 4L RoPE SYL-LM ================", flush=True)

    def _pack(utts: Sequence[Sequence[str]], dom_id: int, weight: float):
        return [(*vocab.encode_sequence(u, reverse=reverse, max_len=args.max_len), dom_id, weight) for u in utts]

    # Stage 1: Full clean + repaired corpus (upweight clean REL 1.4x so studio Bible stays sharp)
    stage1_samples = _pack(gen_tr, 0, 1.0) + _pack(bib_tr, 1, 1.4) + _pack(rep_tr, 0, 0.65)
    # Stage 2: Clean-only cooldown (exact competition double-validated tone distribution!)
    stage2_samples = _pack(gen_tr, 0, 1.0) + _pack(bib_tr, 1, 1.2)
    val_gen_samples = _pack(gen_va, 0, 1.0)
    val_bib_samples = _pack(bib_va, 1, 1.0)

    s1_lens = [len(x[0]) for x in stage1_samples]
    s2_lens = [len(x[0]) for x in stage2_samples]
    dl_s1 = DataLoader(SylLMDataset(stage1_samples), batch_sampler=LengthBucketBatchSampler(s1_lens, args.batch_size, seed=args.seed), num_workers=0, collate_fn=collate_batch)
    dl_s2 = DataLoader(SylLMDataset(stage2_samples), batch_sampler=LengthBucketBatchSampler(s2_lens, args.batch_size, seed=args.seed + 1), num_workers=0, collate_fn=collate_batch)
    dl_vg = DataLoader(SylLMDataset(val_gen_samples), batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_batch)
    dl_vb = DataLoader(SylLMDataset(val_bib_samples), batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_batch)

    model = PhonologicalCausalSylLM(
        n_base=len(vocab.base_to_id),
        n_onset=len(vocab.onset_to_id),
        n_rime=len(vocab.rime_to_id),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_head=args.n_head,
        d_ff=args.d_ff,
        max_seq=args.max_len + 8,
        dropout=args.dropout,
    ).to(device)
    if getattr(args, "init_prefix", None):
        init_pt = out_dir / f"{args.init_prefix}_{direction}.pt"
        ck = torch.load(str(init_pt), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"  [{direction.upper()}] Warm-started from {init_pt.name}!", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [{direction.upper()}] params={n_params/1e6:.2f}M | s1={len(stage1_samples):,} s2={len(stage2_samples):,} vg={len(val_gen_samples):,} vb={len(val_bib_samples):,}", flush=True)

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = 1e9
    best_state = None
    best_metrics = None

    def _run_epochs(dl: DataLoader, epochs: int, lr_max: float, lr_min: float, stage_name: str):
        nonlocal best_score, best_state, best_metrics
        opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.03, betas=(0.9, 0.98))
        total_steps = max(1, epochs * len(dl))
        warmup = max(20, int(0.05 * total_steps))
        step = 0
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            te = time.time()
            for b, o, r, t, dom, wts in dl:
                step += 1
                if step <= warmup:
                    lr = lr_max * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                b, o, r, t, dom, wts = b.to(device), o.to(device), r.to(device), t.to(device), dom.to(device), wts.to(device)
                tgt_o = o[:, 1:]
                tgt_r = r[:, 1:]
                tgt_t = t[:, 1:]
                mask = (tgt_o != PAD_ID).float()
                tmask = ((tgt_o != PAD_ID) & (tgt_t < 6)).float()

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lo, lr_out, lt = model.forward_logits(b, o, r, t, dom)
                    l_o = F.cross_entropy(lo.reshape(-1, lo.size(-1)), tgt_o.reshape(-1), reduction="none", label_smoothing=0.015).view_as(tgt_o)
                    l_r = F.cross_entropy(lr_out.reshape(-1, lr_out.size(-1)), tgt_r.reshape(-1), reduction="none", label_smoothing=0.015).view_as(tgt_r)
                    l_t = F.cross_entropy(lt.reshape(-1, lt.size(-1)), tgt_t.reshape(-1), reduction="none", label_smoothing=0.01).view_as(tgt_t)
                    # Per-sample weighted average with 1.4x emphasis on lexical tones
                    per_tok = (l_o + l_r) * mask + 1.4 * l_t * tmask
                    per_utt = per_tok.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
                    loss = (per_utt * wts).sum() / wts.sum().clamp(min=1e-6)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                n_b += 1
                if ep == 1 and n_b % 300 == 0:
                    print(f"    [{direction.upper()} {stage_name} Ep 1 step {n_b}/{len(dl)} ({time.time()-te:.1f}s)] loss={ep_loss/n_b:.4f}", flush=True)

            mg = evaluate_lm(model, dl_vg, device)
            mb = evaluate_lm(model, dl_vb, device)
            comp_nll = mb["nll_total"] if args.rel_only else (0.678431 * mg["nll_total"] + 0.321569 * mb["nll_total"])
            mark = ""
            if comp_nll < best_score:
                best_score = comp_nll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"gen": mg, "rel": mb, "comp_nll": comp_nll, "stage": stage_name, "epoch": ep}
                mark = " *BEST*"
            print(
                f"  [{direction.upper()} {stage_name} Ep {ep}/{epochs} ({time.time()-te:.1f}s)] "
                f"loss={ep_loss/max(1,n_b):.4f} | GEN ppl={mg['ppl_total']:.2f} (seg={mg['ppl_seg']:.2f} tone={mg['ppl_tone']:.3f}) | "
                f"REL ppl={mb['ppl_total']:.2f} (seg={mb['ppl_seg']:.2f} tone={mb['ppl_tone']:.3f}) | comp_nll={comp_nll:.4f}{mark}",
                flush=True,
            )

    _run_epochs(dl_s1, args.s1_epochs, args.lr, args.lr * 0.12, "S1-271h")
    if args.s2_epochs > 0:
        if best_state is not None:
            model.load_state_dict(best_state)
        _run_epochs(dl_s2, args.s2_epochs, args.lr * 0.15, args.lr * 0.015, "S2-Clean")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save PyTorch checkpoint + Export FP32 ONNX -> Dynamic QUInt8 ONNX (~3.6 MB!)
    pt_path = out_dir / f"{args.prefix}_{direction}.pt"
    torch.save({"state_dict": best_state, "vocab": vocab.to_dict(), "args": vars(args), "metrics": best_metrics}, pt_path)

    model_cpu = model.cpu().eval()
    wrapper = ONNXScorerWrapper(model_cpu).eval()
    fp32_onnx = out_dir / f"{args.prefix}_{direction}_fp32.onnx"
    q8_onnx = out_dir / f"{args.prefix}_{direction}_quint8.onnx"

    dummy_b = torch.ones((2, 12), dtype=torch.long)
    dummy_o = torch.ones((2, 12), dtype=torch.long)
    dummy_r = torch.ones((2, 12), dtype=torch.long)
    dummy_t = torch.zeros((2, 12), dtype=torch.long)
    dummy_d = torch.zeros((2,), dtype=torch.long)
    dummy_m = torch.ones((2, 11), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_b, dummy_o, dummy_r, dummy_t, dummy_d, dummy_m),
            str(fp32_onnx),
            input_names=["base_ids", "onset_ids", "rime_ids", "tone_ids", "dom_id", "valid_mask"],
            output_names=["seg_logp", "tone_logp"],
            dynamic_axes={
                "base_ids": {0: "B", 1: "T"},
                "onset_ids": {0: "B", 1: "T"},
                "rime_ids": {0: "B", 1: "T"},
                "tone_ids": {0: "B", 1: "T"},
                "dom_id": {0: "B"},
                "valid_mask": {0: "B", 1: "Tm1"},
                "seg_logp": {0: "B"},
                "tone_logp": {0: "B"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(q8_onnx),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # Verify ONNX QUInt8 parity & 1-core speed on batch of 24 hypotheses!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(q8_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        pt_seg, pt_tone = wrapper(dummy_b, dummy_o, dummy_r, dummy_t, dummy_d, dummy_m)
    ort_seg, ort_tone = sess.run(
        None,
        {
            "base_ids": dummy_b.numpy(),
            "onset_ids": dummy_o.numpy(),
            "rime_ids": dummy_r.numpy(),
            "tone_ids": dummy_t.numpy(),
            "dom_id": dummy_d.numpy(),
            "valid_mask": dummy_m.numpy(),
        },
    )
    diff_seg = float(np.max(np.abs(pt_seg.numpy() - ort_seg)))
    diff_tone = float(np.max(np.abs(pt_tone.numpy() - ort_tone)))

    # Benchmark 24 candidates x 28 tokens (typical utterance MBR batch) on 1-core CPU
    b24 = np.ones((24, 28), dtype=np.int64)
    m24 = np.ones((24, 27), dtype=np.float32)
    t_b0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"base_ids": b24, "onset_ids": b24, "rime_ids": b24, "tone_ids": np.zeros_like(b24), "dom_id": np.zeros((24,), dtype=np.int64), "valid_mask": m24})
    ms_per_utt = (time.perf_counter() - t_b0) * 1000.0 / 20.0

    # Remove intermediate fp32 ONNX to keep disk lean
    if fp32_onnx.is_file():
        fp32_onnx.unlink()

    sz_mb = q8_onnx.stat().st_size / 1e6
    print(
        f"  [{direction.upper()} EXPORTED] {q8_onnx.name} ({sz_mb:.2f} MB) | "
        f"QUInt8 parity diff_seg={diff_seg:.4f} diff_tone={diff_tone:.4f} | "
        f"1-core 24-cand batch={ms_per_utt:.1f} ms/utt (~{ms_per_utt/8000.0:.4f} RTF) | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "direction": direction,
        "onnx": str(q8_onnx),
        "size_mb": round(sz_mb, 3),
        "ms_per_utt_24cand": round(ms_per_utt, 2),
        "parity_diff_seg": round(diff_seg, 5),
        "parity_diff_tone": round(diff_tone, 5),
        "best_metrics": best_metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repaired-csv", default=str(DATA_DIR / "Train_uncertain_repaired_m3.csv"))
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "artifacts" / "neural_lm"))
    ap.add_argument("--prefix", default="dual_syl_lm_cv")
    ap.add_argument("--include-val-in-train", action="store_true")
    ap.add_argument("--rel-only", action="store_true", help="Train strictly on Religious Bible splits (zero GEN dilution!)")
    ap.add_argument("--init-prefix", default=None, help="Warm-start from an existing <prefix>_{l2r,r2l}.pt + vocab.json in out-dir")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--s1-epochs", type=int, default=10)
    ap.add_argument("--s2-epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_tr, bib_tr, rep_tr, gen_va, bib_va = load_corpora(
        DATA_DIR, Path(args.repaired_csv), include_val_in_train=args.include_val_in_train
    )
    if args.rel_only:
        gen_tr, rep_tr = [], []
        print(f"[REL-ONLY MODE] bib_tr={len(bib_tr):,} | val_bib(1KI)={len(bib_va):,}", flush=True)
    else:
        print(f"Corpora loaded: gen_tr={len(gen_tr):,} bib_tr={len(bib_tr):,} rep_tr={len(rep_tr):,} | val_gen={len(gen_va):,} val_bib={len(bib_va):,}", flush=True)

    if args.init_prefix:
        init_vocab_path = out_dir / f"{args.init_prefix}_vocab.json"
        vocab = PhonologicalSylVocab.from_dict(json.loads(init_vocab_path.read_text(encoding="utf-8")))
        print(f"Loaded shared vocab from {init_vocab_path.name}", flush=True)
    else:
        vocab = PhonologicalSylVocab.fit(gen_tr + bib_tr + rep_tr, max_bases=2560, max_onsets=96, max_rimes=128)
    vocab_path = out_dir / f"{args.prefix}_vocab.json"
    vocab_path.write_text(json.dumps(vocab.to_dict(), ensure_ascii=False), encoding="utf-8")
    print(
        f"Vocab saved -> {vocab_path.name} (base={len(vocab.base_to_id)}, onset={len(vocab.onset_to_id)}, rime={len(vocab.rime_to_id)})",
        flush=True,
    )

    r_l2r = train_one_direction("l2r", vocab, gen_tr, bib_tr, rep_tr, gen_va, bib_va, out_dir, args, device)
    r_r2l = train_one_direction("r2l", vocab, gen_tr, bib_tr, rep_tr, gen_va, bib_va, out_dir, args, device)

    summary = {
        "prefix": args.prefix,
        "total_size_mb": round(r_l2r["size_mb"] + r_r2l["size_mb"], 3),
        "total_ms_per_utt_24cand": round(r_l2r["ms_per_utt_24cand"] + r_r2l["ms_per_utt_24cand"], 2),
        "l2r": r_l2r,
        "r2l": r_r2l,
    }
    (out_dir / f"{args.prefix}_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DUAL-CAUSAL SYL-LM COMPLETE: {summary['total_size_mb']:.2f} MB total, {summary['total_ms_per_utt_24cand']:.1f} ms/utt ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
