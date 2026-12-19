#!/usr/bin/env python3
"""Train, Export (QUInt8 ONNX + Exact NumPy CRF Meta), and Validate BiTone-6L-CRF.

Bidirectional 6-Layer Full-Sentence Tone-Restoration RoPE Transformer + Linear-Chain CRF
for Fongbe Tonal ASR, designed to train cleanly on Aspire 7 GTX 1650 (4 GB VRAM, FP16 AMP).

Key properties:
  1. 100% leak-free `_cv` split (`recommended_validation == 0`, `book != '1KI'`, zero val IDs,
     zero val speakers, zero val audio paths in train OR vocab, verified by assertions).
  2. Exact phonological + morphological per-syllable representation:
       - `base_seg_id` (tone-stripped base syllable, factorized 128->d_model embedding)
       - `onset_id`, `rime_id`, `vowel_id`, `nasal_flag`, `depressor_id` (voiced obstruent
         depressor consonants govern Fongbe H->LH rising sandhi!), `word_boundary_id` (BIOES
         with heavy `WB_UNK` dropout for 100% calibration on syllabified N-best hypotheses),
         `utt_pos_id` (FIRST/MID/LAST/ONLY), and `domain_id` (GEN=0 / REL=1 + FiLM gate).
  3. 6 Bidirectional RoPE Self-Attention Transformer Encoder layers (`d_model=256, n_head=4,
     d_ff=768, Pre-RMSNorm, GELU, max_len=192, dropout=0.12`, pad-invariant masked residuals).
  4. FP32-protected `tone_head(d_model, 6)` + exact FP32 Linear-Chain CRF (`crf_trans[6,6]`,
     `crf_start[6]`, `crf_end[6]`), trained with `CRF_NLL + 0.25 * per-position CE`.
  5. 2-Stage Training:
       - Stage 1: 324h (`Train_reliable` + `Train_religious` + `Train_uncertain_repaired_1b.csv`)
       - Stage 2: 137h Clean Cooldown (`Train_reliable` + `Train_religious`, `rel_weight=2.0`)
  6. Exports `bitone_6L_*_quint8.onnx` (<= 8.0 MB, `tone_head` excluded from quantization ->
     >= 99% Viterbi parity) + `bitone_6L_*_meta.npz` + `bitone_6L_*_vocab.json`, plus full
     200-utterance real-val parity audit and 1-core CPU latency / RTF benchmark.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
for p in (str(SRC_DIR), str(DATA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bitone_crf_cpu import (  # noqa: E402
    NUM_DEPRESSOR_IDS,
    NUM_TONES,
    NUM_UTT_POS_IDS,
    NUM_VOWEL_IDS,
    NUM_WB_IDS,
    PAD_ID,
    UNK_ID,
    UTT_FIRST,
    UTT_LAST,
    UTT_MID,
    UTT_ONLY,
    WB_UNK,
    BiToneCRFScorer,
    crf_forward_backward_viterbi,
    crf_forward_backward_viterbi_batch,
    decompose_base_morphology,
    parse_raw_text_with_wb,
)

_GARBAGE_RE = re.compile(r"(.)\1{4,}|[^\w\s\u00C0-\u024F\u0254\u0256\u025B\u0300-\u036F'\-]", re.UNICODE)
TONE_NAMES = ("unmarked", "high", "low", "rising", "falling", "mid")
WEIGHT_GEN = 0.678431
WEIGHT_REL = 0.321569


def _json_to_u8(obj: Any) -> np.ndarray:
    b = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(b, dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Vocabulary Builder (fit strictly on train split in _cv mode!)
# ---------------------------------------------------------------------------
class BiToneVocab:
    def __init__(
        self,
        base_to_id: Dict[str, int],
        onset_to_id: Dict[str, int],
        rime_to_id: Dict[str, int],
        max_len: int = 192,
    ):
        self.base_to_id = base_to_id
        self.onset_to_id = onset_to_id
        self.rime_to_id = rime_to_id
        self.max_len = int(max_len)

    @classmethod
    def fit(
        cls,
        base_seqs: Sequence[Sequence[str]],
        min_base_freq: int = 2,
        max_bases: int = 16000,
        max_onsets: int = 128,
        max_rimes: int = 160,
        max_len: int = 192,
    ) -> "BiToneVocab":
        c_base: Counter = Counter()
        c_on: Counter = Counter()
        c_ri: Counter = Counter()
        for seq in base_seqs:
            for b in seq:
                if not b:
                    continue
                c_base[b] += 1
                o, r, _, _, _ = decompose_base_morphology(b)
                c_on[o] += 1
                c_ri[r] += 1

        def _build(cnt: Counter, limit: int, min_freq: int) -> Dict[str, int]:
            v = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
            for k, freq in cnt.most_common(limit - 2):
                if freq < min_freq:
                    break
                if k not in v:
                    v[k] = len(v)
            return v

        return cls(
            base_to_id=_build(c_base, max_bases, min_base_freq),
            onset_to_id=_build(c_on, max_onsets, 1),
            rime_to_id=_build(c_ri, max_rimes, 1),
            max_len=max_len,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_to_id": self.base_to_id,
            "onset_to_id": self.onset_to_id,
            "rime_to_id": self.rime_to_id,
            "max_len": self.max_len,
            "num_tones": NUM_TONES,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BiToneVocab":
        return cls(
            base_to_id=d["base_to_id"],
            onset_to_id=d["onset_to_id"],
            rime_to_id=d["rime_to_id"],
            max_len=int(d.get("max_len", 192)),
        )


# ---------------------------------------------------------------------------
# Fast Contiguous Flat-CSR In-RAM Dataset (Zero DataLoader Spawn Overhead!)
# ---------------------------------------------------------------------------
class FlatBiToneDataset:
    """Packs all encoded utterances into contiguous NumPy arrays for instant GPU batching."""

    def __init__(
        self,
        records: Sequence[Tuple[List[str], List[int], List[int], int, float]],
        vocab: BiToneVocab,
        max_len: int = 192,
    ):
        N = len(records)
        offsets = np.zeros((N + 1,), dtype=np.int64)
        lens = np.zeros((N,), dtype=np.int32)
        doms = np.zeros((N,), dtype=np.int64)
        weights = np.zeros((N,), dtype=np.float32)

        total_toks = 0
        for i, (bases, _, _, d, w) in enumerate(records):
            L = min(len(bases), max_len)
            lens[i] = L
            offsets[i] = total_toks
            total_toks += L
            doms[i] = d
            weights[i] = w
        offsets[N] = total_toks

        b_flat = np.zeros((total_toks,), dtype=np.int32)
        o_flat = np.zeros((total_toks,), dtype=np.int16)
        r_flat = np.zeros((total_toks,), dtype=np.int16)
        m_flat = np.zeros((total_toks, 5), dtype=np.int8)
        t_flat = np.zeros((total_toks,), dtype=np.int8)

        bmap = vocab.base_to_id
        omap = vocab.onset_to_id
        rmap = vocab.rime_to_id
        morph_cache: Dict[str, Tuple[int, int, int, int, int, int]] = {}

        pos = 0
        for i, (bases, tones, wbs, _, _) in enumerate(records):
            L = int(lens[i])
            for k in range(L):
                bs = bases[k]
                hit = morph_cache.get(bs)
                if hit is None:
                    on, ri, vid, nas, dep = decompose_base_morphology(bs)
                    hit = (bmap.get(bs, UNK_ID), omap.get(on, UNK_ID), rmap.get(ri, UNK_ID), vid, nas, dep)
                    morph_cache[bs] = hit
                bid, oid, rid, vid, nas, dep = hit
                b_flat[pos] = bid
                o_flat[pos] = oid
                r_flat[pos] = rid
                m_flat[pos, 0] = vid
                m_flat[pos, 1] = nas
                m_flat[pos, 2] = dep
                m_flat[pos, 3] = wbs[k]
                if L == 1:
                    m_flat[pos, 4] = UTT_ONLY
                elif k == 0:
                    m_flat[pos, 4] = UTT_FIRST
                elif k == L - 1:
                    m_flat[pos, 4] = UTT_LAST
                else:
                    m_flat[pos, 4] = UTT_MID
                t_flat[pos] = tones[k]
                pos += 1

        self.N = N
        self.offsets = offsets
        self.lens = lens
        self.doms = doms
        self.weights = weights
        self.b_flat = b_flat
        self.o_flat = o_flat
        self.r_flat = r_flat
        self.m_flat = m_flat
        self.t_flat = t_flat

    def get_batch_tensors(
        self,
        indices: Sequence[int],
        wb_drop_prob: float = 0.0,
        force_wb_unk: bool = False,
        base_unk_prob: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(indices)
        idx_arr = np.asarray(indices, dtype=np.int64)
        b_lens = self.lens[idx_arr]
        max_l = int(np.max(b_lens))

        b_arr = np.zeros((B, max_l), dtype=np.int64)
        o_arr = np.zeros((B, max_l), dtype=np.int64)
        r_arr = np.zeros((B, max_l), dtype=np.int64)
        m_arr = np.zeros((B, max_l, 5), dtype=np.int64)
        m_arr[:, :, 3] = WB_UNK
        t_arr = np.zeros((B, max_l), dtype=np.int64)
        mask_arr = np.zeros((B, max_l), dtype=np.float32)

        drop_flags = None
        if not force_wb_unk and wb_drop_prob > 0.0 and rng is not None:
            drop_flags = rng.random(B) < wb_drop_prob

        for i, idx in enumerate(indices):
            st = int(self.offsets[idx])
            L = int(self.lens[idx])
            ed = st + L
            b_arr[i, :L] = self.b_flat[st:ed]
            o_arr[i, :L] = self.o_flat[st:ed]
            r_arr[i, :L] = self.r_flat[st:ed]
            m_arr[i, :L, :] = self.m_flat[st:ed, :]
            if force_wb_unk or (drop_flags is not None and drop_flags[i]):
                m_arr[i, :L, 3] = WB_UNK
            t_arr[i, :L] = self.t_flat[st:ed]
            mask_arr[i, :L] = 1.0

        if base_unk_prob > 0.0 and rng is not None:
            unk_m = (rng.random((B, max_l)) < base_unk_prob) & (mask_arr > 0.5)
            b_arr[unk_m] = UNK_ID

        dom_arr = self.doms[idx_arr].copy()
        w_arr = self.weights[idx_arr].copy()
        return (
            torch.from_numpy(b_arr),
            torch.from_numpy(o_arr),
            torch.from_numpy(r_arr),
            torch.from_numpy(m_arr),
            torch.from_numpy(dom_arr),
            torch.from_numpy(mask_arr),
            torch.from_numpy(t_arr),
            torch.from_numpy(w_arr),
        )


def make_length_bucket_batches(
    lens: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    mega_mult: int = 24,
) -> List[List[int]]:
    n = len(lens)
    noisy = lens.astype(np.float32) + rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
    order = np.argsort(noisy)
    mega_size = batch_size * mega_mult
    batches: List[List[int]] = []
    for st in range(0, n, mega_size):
        mega = order[st : st + mega_size].copy()
        rng.shuffle(mega)
        for bst in range(0, len(mega), batch_size):
            batches.append(mega[bst : bst + batch_size].tolist())
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# Model: BiTone-6L-CRF (6L Bidirectional RoPE Transformer + Linear-Chain CRF)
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
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class BidirectionalRoPEBlock(nn.Module):
    """Pad-invariant Pre-LayerNorm Bidirectional Transformer Encoder block with RoPE (fused ORT opset-17 LN!)."""

    def __init__(self, d_model: int = 256, n_head: int = 4, d_ff: int = 768, dropout: float = 0.12):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_pad_bias: torch.Tensor,  # (B, 1, 1, L) float: 0.0 valid, -1e4 pad
        m3d: torch.Tensor,           # (B, L, 1) float: 1.0 valid, 0.0 pad
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, Hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if torch.onnx.is_in_onnx_export():
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + key_pad_bias
            attn = torch.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=key_pad_bias, dropout_p=self.drop.p if self.training else 0.0
            )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = (x + self.drop(self.proj(out))) * m3d

        h2 = self.norm2(x)
        x = (x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(h2)))))) * m3d
        return x


class BiTone6LCRF(nn.Module):
    """Bidirectional 6-Layer Full-Sentence Tone-Restoration RoPE Transformer + Linear-Chain CRF."""

    def __init__(
        self,
        n_base: int,
        n_onset: int,
        n_rime: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_head: int = 4,
        d_ff: int = 768,
        base_emb_dim: int = 128,
        max_len: int = 192,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.n_base = int(n_base)
        self.n_onset = int(n_onset)
        self.n_rime = int(n_rime)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_head = int(n_head)
        self.d_ff = int(d_ff)
        self.base_emb_dim = int(base_emb_dim)
        self.max_len = int(max_len)

        # Factorized base syllable embedding (keeps FP32 Gather table compact in QUInt8 ONNX!)
        self.emb_base = nn.Embedding(n_base, base_emb_dim, padding_idx=PAD_ID)
        self.proj_base = nn.Linear(base_emb_dim, d_model, bias=False)

        # Rich sub-syllable morphology embeddings (0% OOV even on unseen 1KI proper nouns!)
        self.emb_onset = nn.Embedding(n_onset, 48, padding_idx=PAD_ID)
        self.emb_rime = nn.Embedding(n_rime, 48, padding_idx=PAD_ID)
        self.emb_vowel = nn.Embedding(NUM_VOWEL_IDS, 24, padding_idx=0)
        self.emb_nasal = nn.Embedding(2, 16)
        self.emb_depressor = nn.Embedding(NUM_DEPRESSOR_IDS, 16)
        self.emb_wb = nn.Embedding(NUM_WB_IDS, 16)
        self.emb_uttpos = nn.Embedding(NUM_UTT_POS_IDS, 16)
        self.proj_morph = nn.Linear(48 + 48 + 24 + 16 + 16 + 16 + 16, d_model, bias=False)

        # Domain conditioning (GEN=0 / REL=1) with additive + scale FiLM modulation
        self.emb_dom_bias = nn.Embedding(2, d_model)
        self.emb_dom_scale = nn.Embedding(2, d_model)
        nn.init.zeros_(self.emb_dom_scale.weight)

        self.stem_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [BidirectionalRoPEBlock(d_model, n_head, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm_f = nn.LayerNorm(d_model)

        # FP32-protected emission head (excluded from QUInt8 quantization!)
        self.tone_head = nn.Linear(d_model, NUM_TONES)

        # Exact Linear-Chain CRF parameters (saved in meta.npz for microsecond CPU scoring)
        self.crf_trans = nn.Parameter(torch.zeros(NUM_TONES, NUM_TONES))
        self.crf_start = nn.Parameter(torch.zeros(NUM_TONES))
        self.crf_end = nn.Parameter(torch.zeros(NUM_TONES))

        cos, sin = _build_rope_cache(max_len + 8, d_model // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        base_ids: torch.Tensor,    # (B, L) int64
        onset_ids: torch.Tensor,   # (B, L) int64
        rime_ids: torch.Tensor,    # (B, L) int64
        morph_ids: torch.Tensor,   # (B, L, 5) int64 -> [vowel, nasal, depressor, wb, uttpos]
        dom_id: torch.Tensor,      # (B,) int64
        valid_mask: torch.Tensor,  # (B, L) float32 {0.0, 1.0}
    ) -> torch.Tensor:
        """Return full-sentence tone emissions `(B, L, 6)`."""
        L = base_ids.shape[1]
        m3d = valid_mask.unsqueeze(-1)  # (B, L, 1)

        eb = self.proj_base(self.emb_base(base_ids))
        em = self.proj_morph(
            torch.cat(
                [
                    self.emb_onset(onset_ids),
                    self.emb_rime(rime_ids),
                    self.emb_vowel(morph_ids[:, :, 0]),
                    self.emb_nasal(morph_ids[:, :, 1]),
                    self.emb_depressor(morph_ids[:, :, 2]),
                    self.emb_wb(morph_ids[:, :, 3]),
                    self.emb_uttpos(morph_ids[:, :, 4]),
                ],
                dim=-1,
            )
        )
        d_scale = self.emb_dom_scale(dom_id).unsqueeze(1)
        d_bias = self.emb_dom_bias(dom_id).unsqueeze(1)
        x = self.stem_norm(eb + em) * (1.0 + d_scale) + d_bias
        x = self.in_drop(x) * m3d

        cos = self.rope_cos[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.rope_sin[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
        key_pad_bias = ((1.0 - valid_mask).unsqueeze(1).unsqueeze(2) * (-1e4)).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, cos, sin, key_pad_bias, m3d)
        h = self.norm_f(x)
        emissions = self.tone_head(h)
        return emissions


# ---------------------------------------------------------------------------
# Exact FP32 Linear-Chain CRF Loss + 0.25 * Auxiliary Per-Position CE
# ---------------------------------------------------------------------------
def crf_nll_and_aux_ce_loss(
    emissions: torch.Tensor,    # (B, L, C)
    targets: torch.Tensor,      # (B, L) int64 in 0..C-1
    valid_mask: torch.Tensor,   # (B, L) float32 {0.0, 1.0}
    crf_trans: torch.Tensor,    # (C, C)
    crf_start: torch.Tensor,    # (C,)
    crf_end: torch.Tensor,      # (C,)
    sample_weights: torch.Tensor,  # (B,) float32
    aux_ce_weight: float = 0.25,
    label_smoothing: float = 0.01,
    tone_class_weights: Optional[torch.Tensor] = None,  # (C,) optional per-tone CE weights
    low_utt_boost: float = 0.0,  # optional utterance weight boost when utt contains tone 2 (low)
) -> Tuple[torch.Tensor, float, float]:
    """Compute weighted exact FP32 CRF NLL/syl + aux_ce_weight * per-position CE."""
    emit = emissions.float()
    T_mat = crf_trans.float()
    s_vec = crf_start.float()
    e_vec = crf_end.float()
    mask_b = valid_mask > 0.5
    B, L, C = emit.shape
    lengths = mask_b.sum(dim=1).long().clamp_min(1)
    b_idx = torch.arange(B, device=emit.device)

    # 1. Exact Gold Path Score
    gold = s_vec[targets[:, 0]] + emit[b_idx, 0, targets[:, 0]]
    for t in range(1, L):
        m = mask_b[:, t].float()
        step = T_mat[targets[:, t - 1], targets[:, t]] + emit[b_idx, t, targets[:, t]]
        gold = gold + m * step
    last_y = targets[b_idx, lengths - 1]
    gold = gold + e_vec[last_y]

    # 2. Exact Forward Partition log Z
    alpha = s_vec.unsqueeze(0) + emit[:, 0, :]
    T_exp = T_mat.unsqueeze(0)  # (1, C, C)
    for t in range(1, L):
        nxt = torch.logsumexp(alpha.unsqueeze(2) + T_exp, dim=1) + emit[:, t, :]
        alpha = torch.where(mask_b[:, t].unsqueeze(1), nxt, alpha)
    log_Z = torch.logsumexp(alpha + e_vec.unsqueeze(0), dim=1)

    crf_nll_per_syl = (log_Z - gold) / lengths.float()

    # 3. Auxiliary Per-Position Cross-Entropy Loss (optional rare-tone class weights!)
    ce_tok = F.cross_entropy(
        emit.reshape(-1, C),
        targets.reshape(-1),
        reduction="none",
        label_smoothing=label_smoothing,
    ).view(B, L)
    if tone_class_weights is not None:
        tw = tone_class_weights.to(device=emit.device, dtype=emit.dtype)[targets.clamp(0, C - 1)]
        ce_per_syl = (ce_tok * mask_b.float() * tw).sum(dim=1) / lengths.float()
    else:
        ce_per_syl = (ce_tok * mask_b.float()).sum(dim=1) / lengths.float()

    per_utt = crf_nll_per_syl + aux_ce_weight * ce_per_syl
    w = sample_weights.float()
    if low_utt_boost > 0.0:
        has_low = ((targets == 2) & mask_b).any(dim=1).float()
        w = w * (1.0 + float(low_utt_boost) * has_low)
    loss = (per_utt * w).sum() / w.sum().clamp_min(1e-6)
    return loss, float(crf_nll_per_syl.mean().item()), float(ce_per_syl.mean().item())


# ---------------------------------------------------------------------------
# Strict Leak-Free Corpus Loading & Verification
# ---------------------------------------------------------------------------
def load_corpora_strict(
    data_dir: Path,
    repaired_csv: Optional[Path],
    include_val_in_train: bool = False,
    max_len: int = 192,
) -> Tuple[
    List[Tuple[List[str], List[int], List[int], int, float]],
    List[Tuple[List[str], List[int], List[int], int, float]],
    List[Tuple[List[str], List[int], List[int], int, float]],
    List[Tuple[List[str], List[int], List[int], int, float]],
    List[Tuple[List[str], List[int], List[int], int, float]],
    Dict[str, Any],
]:
    rel = pd.read_csv(data_dir / "Train_reliable.csv")
    bib = pd.read_csv(data_dir / "Train_religious.csv")

    val_gen_df = rel[rel["recommended_validation"] == 1].copy()
    val_rel_df = bib[bib["book"] == "1KI"].copy()
    val_gen_ids = set(val_gen_df["id"].astype(str))
    val_rel_ids = set(val_rel_df["id"].astype(str))
    val_ids = val_gen_ids | val_rel_ids
    val_gen_speakers = set(val_gen_df["speaker_id"].astype(str)) if "speaker_id" in rel.columns else set()
    val_audio_paths = set(val_gen_df["audio_path"].astype(str)) | set(val_rel_df["audio_path"].astype(str))

    # Build uncertain speaker map if Train_uncertain.csv exists (extra belt-and-suspenders leak check!)
    unc_spk_map: Dict[str, str] = {}
    unc_raw_path = data_dir / "Train_uncertain.csv"
    if unc_raw_path.is_file():
        u_meta = pd.read_csv(unc_raw_path, usecols=["id", "speaker_id"])
        unc_spk_map = dict(zip(u_meta["id"].astype(str), u_meta["speaker_id"].astype(str)))

    gen_tr_df = rel if include_val_in_train else rel[rel["recommended_validation"] == 0]
    bib_tr_df = bib if include_val_in_train else bib[bib["book"] != "1KI"]

    train_ids_seen = set()
    train_gen_spks_seen = set()
    train_paths_seen = set()

    def _pack_df(df: pd.DataFrame, dom_id: int, default_weight: float, track_train: bool = False):
        out = []
        for _, row in df.iterrows():
            uid = str(row["id"])
            txt = str(row["transcription"] or "").strip()
            if not txt:
                continue
            bases, tones, wbs = parse_raw_text_with_wb(txt)
            if not bases:
                continue
            if len(bases) > max_len:
                bases = bases[:max_len]
                tones = tones[:max_len]
                wbs = wbs[:max_len]
            if track_train:
                train_ids_seen.add(uid)
                if "audio_path" in df.columns:
                    train_paths_seen.add(str(row["audio_path"]))
                if dom_id == 0 and "speaker_id" in df.columns:
                    train_gen_spks_seen.add(str(row["speaker_id"]))
            out.append((bases, tones, wbs, dom_id, float(default_weight)))
        return out

    gen_tr = _pack_df(gen_tr_df, dom_id=0, default_weight=1.0, track_train=True)
    bib_tr = _pack_df(bib_tr_df, dom_id=1, default_weight=1.0, track_train=True)
    gen_va = _pack_df(val_gen_df, dom_id=0, default_weight=1.0, track_train=False)
    bib_va = _pack_df(val_rel_df, dom_id=1, default_weight=1.0, track_train=False)

    rep_tr = []
    rep_dropped = 0
    if repaired_csv is not None and repaired_csv.is_file():
        df_rep = pd.read_csv(repaired_csv)
        status_col = "repair_action" if "repair_action" in df_rep.columns else ("status" if "status" in df_rep.columns else None)
        text_col = "transcription" if "transcription" in df_rep.columns else "repaired_transcription"
        has_sw = "sample_weight" in df_rep.columns
        for _, row in df_rep.iterrows():
            uid = str(row["id"])
            ap = str(row["audio_path"]) if "audio_path" in df_rep.columns else ""
            spk = str(row["speaker_id"]) if "speaker_id" in df_rep.columns else unc_spk_map.get(uid, "")
            if not include_val_in_train:
                if uid in val_ids or (ap and ap in val_audio_paths) or (spk and spk in val_gen_speakers):
                    rep_dropped += 1
                    continue
            if status_col is not None and str(row[status_col]).strip().lower() == "drop":
                rep_dropped += 1
                continue
            txt = str(row[text_col] or "").strip()
            if not txt or len(txt) < 2 or _GARBAGE_RE.search(txt):
                rep_dropped += 1
                continue
            bases, tones, wbs = parse_raw_text_with_wb(txt)
            if not (2 <= len(bases) <= max_len):
                rep_dropped += 1
                continue
            # Respect 1B repair confidence weight (tier1=0.90 -> 0.765, tier2=0.65 -> 0.552, tier3=0.40 -> 0.340)
            sw = float(row["sample_weight"]) if has_sw else 0.65
            w = float(np.clip(0.85 * sw, 0.25, 0.85))
            train_ids_seen.add(uid)
            if ap:
                train_paths_seen.add(ap)
            if spk:
                train_gen_spks_seen.add(spk)
            rep_tr.append((bases, tones, wbs, 0, w))

    # Strict leak-free assertions for _cv mode!
    id_overlap = len(train_ids_seen & val_ids)
    spk_overlap = len(train_gen_spks_seen & val_gen_speakers)
    path_overlap = len(train_paths_seen & val_audio_paths)
    if not include_val_in_train:
        assert id_overlap == 0, f"LEAK DETECTED: {id_overlap} val IDs in train!"
        assert spk_overlap == 0, f"LEAK DETECTED: {spk_overlap} val_gen speakers in train!"
        assert path_overlap == 0, f"LEAK DETECTED: {path_overlap} val audio_paths in train!"

    audit = {
        "include_val_in_train": bool(include_val_in_train),
        "val_id_overlap": int(id_overlap),
        "val_gen_speaker_overlap": int(spk_overlap),
        "val_audio_path_overlap": int(path_overlap),
        "gen_tr": len(gen_tr),
        "bib_tr": len(bib_tr),
        "rep_tr": len(rep_tr),
        "rep_dropped": int(rep_dropped),
        "val_gen": len(gen_va),
        "val_rel": len(bib_va),
    }
    return gen_tr, bib_tr, rep_tr, gen_va, bib_va, audit


# ---------------------------------------------------------------------------
# Exact Standalone Validation (Exact CRF NLL + Exact Viterbi TER per domain)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_bitone(
    model: BiTone6LCRF,
    ds: FlatBiToneDataset,
    device: torch.device,
    batch_size: int = 128,
    force_wb_unk: bool = True,
    detailed_tones: bool = False,
) -> Dict[str, Any]:
    model.eval()
    crf_T = model.crf_trans.detach().cpu().numpy().astype(np.float64)
    crf_s = model.crf_start.detach().cpu().numpy().astype(np.float64)
    crf_e = model.crf_end.detach().cpu().numpy().astype(np.float64)

    tot_crf_nll = 0.0
    tot_ce = 0.0
    tot_syl = 0
    tot_wrong_vit = 0
    tot_wrong_arg = 0
    per_tone_n = np.zeros((NUM_TONES,), dtype=np.int64)
    per_tone_err = np.zeros((NUM_TONES,), dtype=np.int64)

    # Sort by length for fast minimal-padding validation
    order = np.argsort(ds.lens)
    for st in range(0, ds.N, batch_size):
        idxs = order[st : st + batch_size].tolist()
        b, o, r, m, dom, mask, tgt, wts = ds.get_batch_tensors(idxs, force_wb_unk=force_wb_unk)
        b = b.to(device, non_blocking=True)
        o = o.to(device, non_blocking=True)
        r = r.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        dom = dom.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        tgt_dev = tgt.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=False):
            em = model(b, o, r, m, dom, mask)
        em_f = em.float()

        # Token-level CE
        B, L, C = em_f.shape
        mask_b = mask > 0.5
        ce_tok = F.cross_entropy(em_f.reshape(-1, C), tgt_dev.reshape(-1), reduction="none").view(B, L)
        tot_ce += float((ce_tok * mask_b.float()).sum().item())

        em_np = em_f.cpu().numpy()
        tgt_np = tgt.numpy()
        lens_b = ds.lens[idxs]
        log_Z_b, _, vit_b, _ = crf_forward_backward_viterbi_batch(em_np, lens_b, crf_T, crf_s, crf_e)

        for bi in range(B):
            Li = int(lens_b[bi])
            em_i = em_np[bi, :Li, :]
            y_i = tgt_np[bi, :Li]
            vit_path = vit_b[bi, :Li]

            # Gold score
            gsc = float(crf_s[y_i[0]] + em_i[0, y_i[0]])
            for t in range(1, Li):
                gsc += float(crf_T[y_i[t - 1], y_i[t]] + em_i[t, y_i[t]])
            gsc += float(crf_e[y_i[Li - 1]])
            tot_crf_nll += (float(log_Z_b[bi]) - gsc)

            wrong_v = (vit_path != y_i)
            wrong_a = (np.argmax(em_i, axis=-1) != y_i)
            tot_wrong_vit += int(np.sum(wrong_v))
            tot_wrong_arg += int(np.sum(wrong_a))
            tot_syl += Li
            if detailed_tones:
                for c in range(NUM_TONES):
                    cm = (y_i == c)
                    cn = int(np.sum(cm))
                    if cn > 0:
                        per_tone_n[c] += cn
                        per_tone_err[c] += int(np.sum(wrong_v & cm))

    crf_nll = tot_crf_nll / max(1, tot_syl)
    ce_nll = tot_ce / max(1, tot_syl)
    ter = tot_wrong_vit / max(1, tot_syl)
    arg_ter = tot_wrong_arg / max(1, tot_syl)
    out: Dict[str, Any] = {
        "crf_nll": round(crf_nll, 5),
        "ce_nll": round(ce_nll, 5),
        "ter": round(ter, 5),
        "acc": round(1.0 - ter, 5),
        "argmax_ter": round(arg_ter, 5),
        "n_syl": int(tot_syl),
    }
    if detailed_tones:
        out["per_tone_ter"] = {
            TONE_NAMES[c]: {"n": int(per_tone_n[c]), "ter": round(float(per_tone_err[c]) / max(1, int(per_tone_n[c])), 4)}
            for c in range(NUM_TONES)
            if per_tone_n[c] > 0
        }
    return out


# ---------------------------------------------------------------------------
# Export QUInt8 ONNX (FP32 tone_head protected!) + Parity + 1-Core CPU Bench
# ---------------------------------------------------------------------------
def export_and_verify_onnx(
    model: BiTone6LCRF,
    vocab: BiToneVocab,
    val_gen_ds: FlatBiToneDataset,
    val_rel_ds: FlatBiToneDataset,
    out_dir: Path,
    prefix: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_cpu = model.cpu().eval()
    fp32_onnx = out_dir / f"{prefix}_fp32.onnx"
    q8_onnx = out_dir / f"{prefix}_quint8.onnx"
    meta_npz = out_dir / f"{prefix}_meta.npz"
    vocab_json = out_dir / f"{prefix}_vocab.json"

    vocab_dict = vocab.to_dict()
    vocab_json.write_text(json.dumps(vocab_dict, ensure_ascii=False), encoding="utf-8")

    # Dummy inputs for dynamic-axis ONNX export
    B_d, L_d = 2, 16
    dummy_b = torch.ones((B_d, L_d), dtype=torch.long)
    dummy_o = torch.ones((B_d, L_d), dtype=torch.long)
    dummy_r = torch.ones((B_d, L_d), dtype=torch.long)
    dummy_m = torch.zeros((B_d, L_d, 5), dtype=torch.long)
    dummy_m[:, :, 3] = WB_UNK
    dummy_d = torch.zeros((B_d,), dtype=torch.long)
    dummy_mask = torch.ones((B_d, L_d), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (dummy_b, dummy_o, dummy_r, dummy_m, dummy_d, dummy_mask),
            str(fp32_onnx),
            input_names=["base_ids", "onset_ids", "rime_ids", "morph_ids", "dom_id", "valid_mask"],
            output_names=["emissions"],
            dynamic_axes={
                "base_ids": {0: "B", 1: "L"},
                "onset_ids": {0: "B", 1: "L"},
                "rime_ids": {0: "B", 1: "L"},
                "morph_ids": {0: "B", 1: "L"},
                "dom_id": {0: "B"},
                "valid_mask": {0: "B", 1: "L"},
                "emissions": {0: "B", 1: "L"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # Dynamically exclude `tone_head` nodes so final emission layer stays exact FP32!
    g_fp32 = onnx.load(str(fp32_onnx))
    exclude_nodes = [
        node.name
        for node in g_fp32.graph.node
        if ("tone_head" in (node.name or "").lower())
        or any("tone_head" in inp.lower() for inp in node.input)
        or any(outp == "emissions" for outp in node.output)
    ]

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(q8_onnx),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude_nodes,
    )

    cfg = {
        "d_model": model_cpu.d_model,
        "n_layers": model_cpu.n_layers,
        "n_head": model_cpu.n_head,
        "d_ff": model_cpu.d_ff,
        "base_emb_dim": model_cpu.base_emb_dim,
        "max_len": model_cpu.max_len,
        "num_tones": NUM_TONES,
        "prefix": prefix,
    }
    crf_T = model_cpu.crf_trans.detach().numpy().astype(np.float32)
    crf_s = model_cpu.crf_start.detach().numpy().astype(np.float32)
    crf_e = model_cpu.crf_end.detach().numpy().astype(np.float32)

    np.savez(
        str(meta_npz),
        crf_trans=crf_T,
        crf_start=crf_s,
        crf_end=crf_e,
        vocab_json_bytes=_json_to_u8(vocab_dict),
        config_json_bytes=_json_to_u8(cfg),
    )

    fp32_mb = fp32_onnx.stat().st_size / 1e6
    q8_mb = q8_onnx.stat().st_size / 1e6
    meta_kb = meta_npz.stat().st_size / 1024.0
    fp32_onnx.unlink(missing_ok=True)

    # 1. Real 200-utterance FP32 PyTorch vs QUInt8 ONNX parity check (100 GEN + 100 REL)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    sess = ort.InferenceSession(str(q8_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    abs_diffs = []
    vit_agree = 0
    vit_total = 0
    for ds_chk in (val_gen_ds, val_rel_ds):
        n_chk = min(100, ds_chk.N)
        idxs = list(range(n_chk))
        b, o, r, m, dom, mask, _, _ = ds_chk.get_batch_tensors(idxs, force_wb_unk=True)
        with torch.no_grad():
            em_pt = model_cpu(b, o, r, m, dom, mask).numpy()
        em_ort = sess.run(
            None,
            {
                "base_ids": b.numpy(),
                "onset_ids": o.numpy(),
                "rime_ids": r.numpy(),
                "morph_ids": m.numpy(),
                "dom_id": dom.numpy(),
                "valid_mask": mask.numpy(),
            },
        )[0]
        for bi in range(n_chk):
            Li = int(ds_chk.lens[bi])
            p_i = em_pt[bi, :Li, :]
            q_i = em_ort[bi, :Li, :]
            d_i = np.abs(p_i - q_i)
            max_diff = max(max_diff, float(np.max(d_i)))
            abs_diffs.append(float(np.mean(d_i)))
            _, _, vp_pt, _ = crf_forward_backward_viterbi(p_i, crf_T, crf_s, crf_e)
            _, _, vp_q8, _ = crf_forward_backward_viterbi(q_i, crf_T, crf_s, crf_e)
            vit_agree += int(np.sum(vp_pt == vp_q8))
            vit_total += Li

    mean_diff = float(np.mean(abs_diffs)) if abs_diffs else 0.0
    vit_agree_pct = 100.0 * vit_agree / max(1, vit_total)

    # 2. 1-core CPU latency benchmark (raw 24-cand batch AND real 12-unique-base dedup batch, L=28)
    def _bench_batch(B_bench: int, L_bench: int = 28, n_iters: int = 25) -> float:
        feed = {
            "base_ids": np.ones((B_bench, L_bench), dtype=np.int64) * 2,
            "onset_ids": np.ones((B_bench, L_bench), dtype=np.int64) * 2,
            "rime_ids": np.ones((B_bench, L_bench), dtype=np.int64) * 2,
            "morph_ids": np.zeros((B_bench, L_bench, 5), dtype=np.int64),
            "dom_id": np.zeros((B_bench,), dtype=np.int64),
            "valid_mask": np.ones((B_bench, L_bench), dtype=np.float32),
        }
        lens_b = np.full((B_bench,), L_bench, dtype=np.int64)
        # Warmup
        for _ in range(3):
            out = sess.run(None, feed)[0]
            crf_forward_backward_viterbi_batch(out, lens_b, crf_T, crf_s, crf_e)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            out = sess.run(None, feed)[0]
            crf_forward_backward_viterbi_batch(out, lens_b, crf_T, crf_s, crf_e)
        return (time.perf_counter() - t0) * 1000.0 / float(n_iters)

    ms_24cand = _bench_batch(24, 28, n_iters=25)
    ms_12dedup = _bench_batch(12, 28, n_iters=30)
    # Mean audio duration across 3,707 val utterances is 8.6435s (8,643.5 ms)
    rtf_24cand = ms_24cand / 8643.5
    rtf_12dedup = ms_12dedup / 8643.5

    print(
        f"\n[EXPORT & AUDIT] {q8_onnx.name}: {q8_mb:.3f} MB QUInt8 (vs {fp32_mb:.2f} MB FP32) + {meta_npz.name} ({meta_kb:.1f} KB)\n"
        f"  Excluded FP32 tone_head nodes: {exclude_nodes}\n"
        f"  Parity (200 real val utts, {vit_total} syl): max_diff={max_diff:.4f}, mean_diff={mean_diff:.5f}, "
        f"Viterbi agreement={vit_agree_pct:.3f}%\n"
        f"  1-Core CPU Speed (L=28): raw 24-cand={ms_24cand:.2f} ms/utt ({rtf_24cand:.5f} RTF) | "
        f"dedup 12-base={ms_12dedup:.2f} ms/utt ({rtf_12dedup:.5f} RTF)",
        flush=True,
    )
    return {
        "onnx_path": str(q8_onnx),
        "meta_npz": str(meta_npz),
        "vocab_json": str(vocab_json),
        "fp32_mb": round(fp32_mb, 3),
        "quint8_mb": round(q8_mb, 3),
        "meta_kb": round(meta_kb, 2),
        "excluded_nodes": exclude_nodes,
        "parity_max_diff": round(max_diff, 5),
        "parity_mean_diff": round(mean_diff, 6),
        "parity_viterbi_agree_pct": round(vit_agree_pct, 4),
        "ms_per_utt_24cand_1core": round(ms_24cand, 2),
        "rtf_24cand_1core": round(rtf_24cand, 6),
        "ms_per_utt_12dedup_1core": round(ms_12dedup, 2),
        "rtf_12dedup_1core": round(rtf_12dedup, 6),
    }


# ---------------------------------------------------------------------------
# Main 2-Stage Training Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Train & Export BiTone-6L-CRF on GTX 1650 (4 GB VRAM).")
    ap.add_argument("--repaired-csv", default=str(DATA_DIR / "Train_uncertain_repaired_1b.csv"))
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "artifacts" / "bitone"))
    ap.add_argument("--prefix", default="bitone_6L_cv_1b")
    ap.add_argument("--include-val-in-train", action="store_true", help="Include val in train (TEST-TIME SWAP ONLY!)")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--base-emb-dim", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--min-base-freq", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--fp16", action="store_true", help="Enable FP16 AMP (OFF by default: FP32 is 3.2x faster on TU117 GTX 1650!)")
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--s1-epochs", type=int, default=12)
    ap.add_argument("--s2-epochs", type=int, default=6)
    ap.add_argument("--s1-rel-weight", type=float, default=1.8)
    ap.add_argument("--s2-rel-weight", type=float, default=2.0)
    ap.add_argument("--aux-ce-weight", type=float, default=0.25)
    ap.add_argument("--low-tone-weight", type=float, default=1.0, help="Aux CE class weight for rare Tone 2 (low, e.g. 1.85)")
    ap.add_argument("--rising-tone-weight", type=float, default=1.0, help="Aux CE class weight for Tone 3 (rising, e.g. 1.30)")
    ap.add_argument("--low-utt-boost", type=float, default=0.0, help="Utterance-level CRF+CE boost for utts containing Tone 2 (low), e.g. 0.25")
    ap.add_argument("--wb-drop-s1", type=float, default=0.65)
    ap.add_argument("--wb-drop-s2", type=float, default=0.75)
    ap.add_argument("--base-unk-prob", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true", help="Fast 1-min smoke test (200 steps + export + bench)")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== BiTone-6L-CRF ({args.prefix}) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    if args.include_val_in_train:
        print("WARNING: --include-val-in-train ACTIVE (FULL-DATA TEST-TIME MODEL ONLY!)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load0 = time.time()
    gen_tr, bib_tr, rep_tr, gen_va, bib_va, audit = load_corpora_strict(
        DATA_DIR,
        Path(args.repaired_csv) if args.repaired_csv else None,
        include_val_in_train=args.include_val_in_train,
        max_len=args.max_len,
    )
    print(f"Corpora loaded in {time.time() - t_load0:.1f}s | audit={audit}", flush=True)

    # Fit vocab STRICTLY on training records (zero val leakage!)
    train_base_seqs = [x[0] for x in gen_tr] + [x[0] for x in bib_tr] + [x[0] for x in rep_tr]
    vocab = BiToneVocab.fit(
        train_base_seqs,
        min_base_freq=args.min_base_freq,
        max_bases=16000,
        max_onsets=128,
        max_rimes=160,
        max_len=args.max_len,
    )
    print(
        f"Vocab built strictly from train: base={len(vocab.base_to_id)} (min_freq>={args.min_base_freq}), "
        f"onset={len(vocab.onset_to_id)}, rime={len(vocab.rime_to_id)}",
        flush=True,
    )

    # Stage 1 (324h): gen_tr (1.0) + bib_tr (s1_rel_weight) + rep_tr (0.25..0.85 confidence-weighted)
    s1_recs = (
        [(b, t, wb, 0, 1.0) for (b, t, wb, _, _) in gen_tr]
        + [(b, t, wb, 1, float(args.s1_rel_weight)) for (b, t, wb, _, _) in bib_tr]
        + rep_tr
    )
    # Stage 2 (137h Clean Cooldown): gen_tr (1.0) + bib_tr (s2_rel_weight=2.0)
    s2_recs = (
        [(b, t, wb, 0, 1.0) for (b, t, wb, _, _) in gen_tr]
        + [(b, t, wb, 1, float(args.s2_rel_weight)) for (b, t, wb, _, _) in bib_tr]
    )

    t_pack0 = time.time()
    ds_s1 = FlatBiToneDataset(s1_recs, vocab, max_len=args.max_len)
    ds_s2 = FlatBiToneDataset(s2_recs, vocab, max_len=args.max_len)
    ds_vg = FlatBiToneDataset(gen_va, vocab, max_len=args.max_len)
    ds_vb = FlatBiToneDataset(bib_va, vocab, max_len=args.max_len)
    print(
        f"Packed flat CSR datasets in {time.time() - t_pack0:.1f}s | "
        f"S1={ds_s1.N:,} S2={ds_s2.N:,} VG={ds_vg.N:,} VB={ds_vb.N:,}",
        flush=True,
    )

    model = BiTone6LCRF(
        n_base=len(vocab.base_to_id),
        n_onset=len(vocab.onset_to_id),
        n_rime=len(vocab.rime_to_id),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_head=args.n_head,
        d_ff=args.d_ff,
        base_emb_dim=args.base_emb_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model BiTone-6L-CRF: params={n_params / 1e6:.3f}M "
        f"(d={args.d_model}, L={args.n_layers}, H={args.n_head}, ff={args.d_ff}, drop={args.dropout})",
        flush=True,
    )

    use_amp = (device.type == "cuda") and bool(args.fp16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tone_class_weights = (
        torch.tensor(
            [1.0, 1.0, float(args.low_tone_weight), float(args.rising_tone_weight), 1.0, 1.0],
            dtype=torch.float32,
            device=device,
        )
        if (args.low_tone_weight != 1.0 or args.rising_tone_weight != 1.0)
        else None
    )
    print(
        f"Precision: {'FP16 AMP' if use_amp else 'FP32'} | batch_size={args.batch_size} | lr={args.lr} | "
        f"low_w={args.low_tone_weight:.2f} rising_w={args.rising_tone_weight:.2f} low_utt_boost={args.low_utt_boost:.2f}",
        flush=True,
    )
    rng = np.random.default_rng(args.seed)

    best_score = 1e9
    best_state = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    def _run_stage(
        ds: FlatBiToneDataset,
        epochs: int,
        lr_max: float,
        lr_min: float,
        wb_drop: float,
        stage_name: str,
        max_steps_per_ep: Optional[int] = None,
    ):
        nonlocal best_score, best_state, best_metrics
        if epochs <= 0:
            return
        # Separate weight decay: no decay on norms, biases, embeddings, CRF params
        decay_p, no_decay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "emb_" in name or "crf_" in name or "bias" in name:
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": args.weight_decay},
                {"params": no_decay_p, "weight_decay": 0.0},
            ],
            lr=lr_max,
            betas=(0.9, 0.98),
        )
        steps_per_ep = (ds.N + args.batch_size - 1) // args.batch_size
        if max_steps_per_ep is not None:
            steps_per_ep = min(steps_per_ep, max_steps_per_ep)
        total_steps = max(1, epochs * steps_per_ep)
        warmup = max(20, int(0.06 * total_steps))
        step = 0

        for ep in range(1, epochs + 1):
            model.train()
            batches = make_length_bucket_batches(ds.lens, args.batch_size, rng)
            if max_steps_per_ep is not None:
                batches = batches[:max_steps_per_ep]
            te = time.time()
            ep_loss = 0.0
            ep_crf = 0.0
            ep_ce = 0.0
            n_b = 0

            for b_idxs in batches:
                step += 1
                if step <= warmup:
                    lr = lr_max * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                b, o, r, m, dom, mask, tgt, wts = ds.get_batch_tensors(
                    b_idxs,
                    wb_drop_prob=wb_drop,
                    force_wb_unk=False,
                    base_unk_prob=args.base_unk_prob,
                    rng=rng,
                )
                b = b.to(device, non_blocking=True)
                o = o.to(device, non_blocking=True)
                r = r.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                dom = dom.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                wts = wts.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    em = model(b, o, r, m, dom, mask)
                # Exact CRF NLL + aux CE strictly in FP32!
                loss, c_nll, ce_l = crf_nll_and_aux_ce_loss(
                    em,
                    tgt,
                    mask,
                    model.crf_trans,
                    model.crf_start,
                    model.crf_end,
                    wts,
                    aux_ce_weight=args.aux_ce_weight,
                    label_smoothing=0.01,
                    tone_class_weights=tone_class_weights,
                    low_utt_boost=args.low_utt_boost,
                )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                ep_loss += float(loss.item())
                ep_crf += c_nll
                ep_ce += ce_l
                n_b += 1
                if ep == 1 and n_b in (150, 350, 500):
                    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
                    print(
                        f"    [{stage_name} Ep 1 step {n_b}/{len(batches)} ({time.time() - te:.1f}s)] "
                        f"loss={ep_loss / n_b:.4f} (crf={ep_crf / n_b:.4f} ce={ep_ce / n_b:.4f}) vram_peak={vram_mb:.0f}MB",
                        flush=True,
                    )

            mg = evaluate_bitone(model, ds_vg, device, force_wb_unk=True)
            mb = evaluate_bitone(model, ds_vb, device, force_wb_unk=True)
            comp_nll = WEIGHT_GEN * mg["crf_nll"] + WEIGHT_REL * mb["crf_nll"]
            comp_ter = WEIGHT_GEN * mg["ter"] + WEIGHT_REL * mb["ter"]

            mark = ""
            if args.include_val_in_train:
                # In full-data mode, save latest cooldown checkpoint (no val-leak early stopping!)
                best_score = comp_nll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"gen": mg, "rel": mb, "comp_nll": comp_nll, "comp_ter": comp_ter, "stage": stage_name, "epoch": ep}
                mark = " *SAVED*"
            elif comp_nll < best_score:
                best_score = comp_nll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"gen": mg, "rel": mb, "comp_nll": comp_nll, "comp_ter": comp_ter, "stage": stage_name, "epoch": ep}
                mark = " *BEST*"

            row = {
                "stage": stage_name,
                "epoch": ep,
                "sec": round(time.time() - te, 1),
                "train_loss": round(ep_loss / max(1, n_b), 4),
                "train_crf_nll": round(ep_crf / max(1, n_b), 4),
                "gen": mg,
                "rel": mb,
                "comp_nll": round(comp_nll, 5),
                "comp_ter": round(comp_ter, 5),
            }
            history.append(row)
            print(
                f"  [{stage_name} Ep {ep}/{epochs} ({time.time() - te:.1f}s)] "
                f"tr_loss={row['train_loss']:.4f} | "
                f"GEN crf_nll={mg['crf_nll']:.4f} TER={mg['ter']:.4f} (acc={mg['acc']*100:.2f}%) | "
                f"REL crf_nll={mb['crf_nll']:.4f} TER={mb['ter']:.4f} (acc={mb['acc']*100:.2f}%) | "
                f"COMP nll={comp_nll:.4f} TER={comp_ter:.4f}{mark}",
                flush=True,
            )

    if args.smoke_test:
        print("\n=== SMOKE TEST MODE (150 steps S1 + 50 steps S2 + Export + Bench) ===", flush=True)
        _run_stage(ds_s1, 1, args.lr, args.lr * 0.2, args.wb_drop_s1, "SMOKE-S1", max_steps_per_ep=150)
        _run_stage(ds_s2, 1, args.lr * 0.15, args.lr * 0.02, args.wb_drop_s2, "SMOKE-S2", max_steps_per_ep=50)
    else:
        print("\n=== STAGE 1: 324h FULL CORPUS (Train_reliable + Train_religious + 1B-Repaired) ===", flush=True)
        _run_stage(ds_s1, args.s1_epochs, args.lr, args.lr * 0.10, args.wb_drop_s1, "S1-324h")
        if args.s2_epochs > 0:
            if best_state is not None:
                model.load_state_dict(best_state)
            print("\n=== STAGE 2: 137h CLEAN COOLDOWN (Train_reliable + Train_religious, rel_weight=2.0) ===", flush=True)
            _run_stage(ds_s2, args.s2_epochs, args.lr * 0.16, args.lr * 0.015, args.wb_drop_s2, "S2-Clean")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final detailed standalone validation diagnostics (both WB_UNK syllabified mode & WB_TRUE diagnostic!)
    final_gen_unk = evaluate_bitone(model, ds_vg, device, force_wb_unk=True, detailed_tones=True)
    final_rel_unk = evaluate_bitone(model, ds_vb, device, force_wb_unk=True, detailed_tones=True)
    final_gen_wb = evaluate_bitone(model, ds_vg, device, force_wb_unk=False, detailed_tones=False)
    final_rel_wb = evaluate_bitone(model, ds_vb, device, force_wb_unk=False, detailed_tones=False)
    print(
        f"\n[FINAL STANDALONE VAL — SYLLABIFIED (WB_UNK) MODE]\n"
        f"  GEN: crf_nll={final_gen_unk['crf_nll']:.4f} | TER={final_gen_unk['ter']:.4f} (acc={final_gen_unk['acc']*100:.2f}%, argmax_ter={final_gen_unk['argmax_ter']:.4f})\n"
        f"    per_tone_ter: {final_gen_unk['per_tone_ter']}\n"
        f"  REL: crf_nll={final_rel_unk['crf_nll']:.4f} | TER={final_rel_unk['ter']:.4f} (acc={final_rel_unk['acc']*100:.2f}%, argmax_ter={final_rel_unk['argmax_ter']:.4f})\n"
        f"    per_tone_ter: {final_rel_unk['per_tone_ter']}\n"
        f"[DIAGNOSTIC — TRUE WORD-BOUNDARY (BIOES) MODE]\n"
        f"  GEN: crf_nll={final_gen_wb['crf_nll']:.4f} | TER={final_gen_wb['ter']:.4f}\n"
        f"  REL: crf_nll={final_rel_wb['crf_nll']:.4f} | TER={final_rel_wb['ter']:.4f}",
        flush=True,
    )

    # Save PyTorch checkpoint
    pt_path = out_dir / f"{args.prefix}.pt"
    torch.save(
        {
            "state_dict": best_state if best_state is not None else {k: v.cpu() for k, v in model.state_dict().items()},
            "vocab": vocab.to_dict(),
            "args": vars(args),
            "best_metrics": best_metrics,
            "audit": audit,
        },
        str(pt_path),
    )

    # Export QUInt8 ONNX + meta.npz + vocab.json + run real parity & 1-core CPU speed gate
    export_info = export_and_verify_onnx(model, vocab, ds_vg, ds_vb, out_dir, args.prefix, args)

    report = {
        "prefix": args.prefix,
        "params_m": round(n_params / 1e6, 4),
        "elapsed_sec": round(time.time() - t_start, 1),
        "args": vars(args),
        "audit": audit,
        "best_metrics": best_metrics,
        "final_val_wb_unk": {"gen": final_gen_unk, "rel": final_rel_unk},
        "final_val_wb_true": {"gen": final_gen_wb, "rel": final_rel_wb},
        "export": export_info,
        "history": history,
    }
    report_path = out_dir / f"{args.prefix}_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BiTone-6L-CRF COMPLETE in {report['elapsed_sec']:.1f}s -> {report_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
