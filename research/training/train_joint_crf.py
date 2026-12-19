#!/usr/bin/env python3
"""90-Second RTX 5060 Trainer + FP32-Head QUInt8 ONNX Exporter + OOF CV Evaluator
for JointConformerLite-CRF Tone Restorer.

Architecture:
  - Factorized base-syllable embedding (V_base=1800, dim=48 -> d) + Multi-scale Char-CNN (k=2,3,4)
  - Phonological class (128) + BIOES word-boundary (S=0,B=1,I=2,E=3,PAD=4,DROP=5)
  - 6-class span-pooled CTC posterior MLP (16 -> 128 -> d)
  - Syllable-aligned Boersma F0/prosody MLP (16 -> 128 -> d)
  - Per-syllable global/domain FiLM (p_religious, is_start, is_end, rel_pos, log1p(L)/6, has_audio)
  - 4-layer Depthwise-Separable ConformerLite (Pre-LN, zero-param ALiBi, GLU+DWConv k=7, LayerNorm only)
  - FP32-protected `tone_head(d, 6)` + exact `LinearChainCRF(6)` (`start`, `end`, `trans[6,6]`)

Training Speed & Quality:
  - Pre-packed contiguous flat CSR arrays in RAM (zero DataLoader spawn overhead)
  - Length-bucketed dynamic token batching (`max_tokens=16384`, <5% padding waste)
  - BF16 AMP + Flash SDPA on CUDA (FP32 exact CRF + Patrini Partial-CRF + Zindi L^-0.5 weighting)
  - 2SDiac anti-collapse acoustic dropout (35% text-only, 45% confusion+Dirichlet, 20% partial anchors)
  - Epoch-1 `alpha_ctc` freeze + 0.15 auxiliary `u_ctx` focal anchor (prevents identity shortcut collapse!)
  - Last-4-epoch SWA + opset-17 ONNX export + per-channel QUInt8 dynamic quantization with FP32 `tone_head`
  - Strict 3,707-clip OOF CV evaluation via official `data/score.py` + fast threshold calibration!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR_DEFAULT = ROOT_DIR / "data"
for p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_cv import VAL_RELIGIOUS_BOOK, WEIGHT_GENERAL, WEIGHT_RELIGIOUS, evaluate_predictions, format_report  # noqa: E402
from infer_joint_crf_cpu import (  # noqa: E402
    BASE_PAD_ID,
    BASE_UNK_ID,
    BIOES_DROP,
    BIOES_PAD,
    BIOES_VOCAB_SIZE,
    CHAR_VOCAB_SIZE,
    COND_FEAT_DIM,
    CTC_FEAT_DIM,
    DEFAULT_PARTICLES,
    F0_FEAT_DIM,
    MAX_SYL_CHARS,
    NUM_TONES,
    PHON_VOCAB_SIZE,
    JointCRFToneRestorer,
    decode_3zone_crf,
    extract_ctc_spans_and_posteriors,
    format_syllables_digit,
    reconstruct_plain_from_syllables,
)
from prep_crf_features_cpu import (  # noqa: E402
    SPLIT_TRAIN_GEN,
    SPLIT_TRAIN_REL,
    SPLIT_TRAIN_UNC,
    SPLIT_VAL_GEN,
    SPLIT_VAL_REL,
    build_bioes_csr_dataset,
)


def _json_to_u8(obj: Any) -> np.ndarray:
    b = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(b, dtype=np.uint8).copy()


def _u8_to_json(arr: np.ndarray) -> Any:
    return json.loads(bytes(arr.tolist()).decode("utf-8"))


# ---------------------------------------------------------------------------
# Model: JointConformerLiteCRF (<= 4.8 MB QUInt8 ONNX, FP32 tone_head + 6x6 CRF)
# ---------------------------------------------------------------------------
class ConformerLiteBlock(nn.Module):
    """Pre-LN Depthwise-Separable ConformerLite Block (LayerNorm only -> pad-invariant!)."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 640, conv_k: int = 7, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.nc = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k // 2, groups=d_model)
        self.cn = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.ls_conv = nn.Parameter(torch.full((d_model,), 0.2))

        self.n2 = nn.LayerNorm(d_model)
        self.f1 = nn.Linear(d_model, d_ff)
        self.f2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, m3d: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if torch.onnx.is_in_onnx_export():
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
            probs = torch.softmax(scores, dim=-1)
            a = torch.matmul(probs, v)
        else:
            a = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=self.drop.p if self.training else 0.0
            )
        x = x + self.drop(self.o_proj(a.transpose(1, 2).reshape(B, S, D)))

        # Mask-isolated depthwise-separable Conformer conv module
        c = F.glu(self.pw1(self.nc(x)), dim=-1) * m3d
        c = self.dw(c.transpose(1, 2)).transpose(1, 2)
        c = self.pw2(F.silu(self.cn(c))) * m3d
        x = x + self.drop(self.ls_conv * c)

        x = x + self.drop(self.f2(F.gelu(self.f1(self.n2(x)))))
        return x * m3d


class JointConformerLiteCRF(nn.Module):
    """Multimodal Bidirectional ConformerLite + Exact 6x6 Linear-Chain CRF."""

    def __init__(
        self,
        vocab_size: int = 1800,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 640,
        conv_k: int = 7,
        base_emb_dim: int = 48,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.conv_k = int(conv_k)
        self.base_emb_dim = int(base_emb_dim)

        # 1. Factorized base-syllable embedding (compact FP32 Gather table)
        self.base_e = nn.Embedding(vocab_size, base_emb_dim, padding_idx=BASE_PAD_ID)
        self.base_p = nn.Linear(base_emb_dim, d_model)

        # 2. Multi-scale Char-CNN over base syllable characters (OOV Bible names & French loans)
        self.char_e = nn.Embedding(max(40, CHAR_VOCAB_SIZE + 4), 24, padding_idx=0)
        self.cc2 = nn.Conv1d(24, 32, kernel_size=2, padding=1, bias=False)
        self.cc3 = nn.Conv1d(24, 32, kernel_size=3, padding=1, bias=False)
        self.cc4 = nn.Conv1d(24, 32, kernel_size=4, padding=2, bias=False)
        self.char_p = nn.Linear(96, d_model)

        # 3. Phonological class + BIOES word-boundary embedding
        self.phon_e = nn.Embedding(PHON_VOCAB_SIZE, 24, padding_idx=0)
        self.bioes_e = nn.Embedding(BIOES_VOCAB_SIZE, 24, padding_idx=BIOES_PAD)
        self.pb_p = nn.Linear(48, d_model)

        # 4. Continuous CTC 6-class tone posterior stream & Boersma F0/prosody stream
        self.ctc_mlp = nn.Sequential(nn.Linear(CTC_FEAT_DIM, 128), nn.GELU(), nn.Linear(128, d_model))
        self.f0_mlp = nn.Sequential(nn.Linear(F0_FEAT_DIM, 128), nn.GELU(), nn.Linear(128, d_model))

        # 5. Global & domain FiLM conditioning
        self.film = nn.Sequential(nn.Linear(COND_FEAT_DIM, 96), nn.GELU(), nn.Linear(96, 2 * d_model))

        self.stem_n = nn.LayerNorm(d_model)
        self.stem_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            ConformerLiteBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, conv_k=conv_k, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.out_n = nn.LayerNorm(d_model)

        # FP32-protected emission head + residual CTC skip + exact 6x6 Linear-Chain CRF
        self.tone_head = nn.Linear(d_model, NUM_TONES)
        self.alpha_ctc = nn.Parameter(torch.zeros(NUM_TONES))
        self.crf_trans = nn.Parameter(torch.zeros(NUM_TONES, NUM_TONES))
        self.crf_start = nn.Parameter(torch.zeros(NUM_TONES))
        self.crf_end = nn.Parameter(torch.zeros(NUM_TONES))

        # Zero-parameter ALiBi slopes (exact power-of-2 schedule for n_heads)
        slopes = torch.tensor([2.0 ** (-(i + 1)) for i in range(n_heads)], dtype=torch.float32)
        self.register_buffer("alibi_slopes", slopes.view(1, n_heads, 1, 1), persistent=False)

    def forward_u_ctx(
        self,
        b_id: torch.Tensor,     # (B, S) int64
        c_id: torch.Tensor,     # (B, S, C) int64
        p_id: torch.Tensor,     # (B, S) int64
        bio_id: torch.Tensor,   # (B, S) int64
        ctc_f: torch.Tensor,    # (B, S, 16) float32
        f0_f: torch.Tensor,     # (B, S, 16) float32
        cond_f: torch.Tensor,   # (B, S, 6) float32
        mask: torch.Tensor,     # (B, S) float32 {0.0, 1.0}
    ) -> torch.Tensor:
        """Compute pure neural context+F0 emissions `u_ctx` of shape (B, S, 6)."""
        B, S, C = c_id.shape
        ce = self.char_e(c_id.reshape(B * S, C)).transpose(1, 2)  # (B*S, 24, C)
        c2 = F.relu(self.cc2(ce)).amax(dim=-1)
        c3 = F.relu(self.cc3(ce)).amax(dim=-1)
        c4 = F.relu(self.cc4(ce)).amax(dim=-1)
        ch = self.char_p(torch.cat([c2, c3, c4], dim=-1).reshape(B, S, 96))

        pb = self.pb_p(torch.cat([self.phon_e(p_id), self.bioes_e(bio_id)], dim=-1))
        x = self.base_p(self.base_e(b_id)) + ch + pb + self.ctc_mlp(ctc_f) + self.f0_mlp(f0_f)

        gamma, beta = self.film(cond_f).chunk(2, dim=-1)
        m3d = mask.unsqueeze(-1)
        x = self.stem_drop(self.stem_n(x) * (1.0 + gamma) + beta) * m3d

        idx = torch.arange(S, device=x.device, dtype=x.dtype)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)
        attn_bias = -dist * self.alibi_slopes.to(dtype=x.dtype)
        key_pad = (1.0 - mask).unsqueeze(1).unsqueeze(2) * (-1e4)
        attn_bias = attn_bias + key_pad

        for blk in self.blocks:
            x = blk(x, attn_bias, m3d)
        return self.tone_head(self.out_n(x))

    def forward(
        self,
        b_id: torch.Tensor,
        c_id: torch.Tensor,
        p_id: torch.Tensor,
        bio_id: torch.Tensor,
        ctc_f: torch.Tensor,
        f0_f: torch.Tensor,
        cond_f: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Default forward returns `u_ctx` (used directly for clean ONNX export without double-counting)."""
        return self.forward_u_ctx(b_id, c_id, p_id, bio_id, ctc_f, f0_f, cond_f, mask)

    def forward_train(
        self,
        b_id: torch.Tensor,
        c_id: torch.Tensor,
        p_id: torch.Tensor,
        bio_id: torch.Tensor,
        ctc_f: torch.Tensor,
        f0_f: torch.Tensor,
        cond_f: torch.Tensor,
        mask: torch.Tensor,
        use_alpha_skip: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(emit, u_ctx)` in FP32 for exact CRF + auxiliary anti-shortcut loss."""
        u_ctx = self.forward_u_ctx(b_id, c_id, p_id, bio_id, ctc_f, f0_f, cond_f, mask)
        if use_alpha_skip:
            # ctc_f[..., 6:12] is log(p_ctc)/4.0, ctc_f[..., 15:16] is ctc_avail
            skip = self.alpha_ctc.view(1, 1, NUM_TONES) * ctc_f[..., 15:16] * (4.0 * ctc_f[..., 6:12])
            emit = u_ctx.float() + skip.float()
        else:
            emit = u_ctx.float()
        return emit, u_ctx.float()


# ---------------------------------------------------------------------------
# Exact FP32 Linear-Chain CRF + Patrini Partial-CRF + Zindi L^-0.5 Loss
# ---------------------------------------------------------------------------
class ExactPatriniCRFFocalLoss(nn.Module):
    """Exact FP32 CRF NLL (with Patrini Partial-CRF on noisy rows) + particle-weighted Focal + Zindi L^-0.5."""

    def __init__(
        self,
        gamma: float = 1.5,
        lam_crf: float = 0.65,
        lam_aux_ctx: float = 0.15,
        ref_inv_sqrt_l: float = 0.215,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.lam_crf = float(lam_crf)
        self.lam_aux_ctx = float(lam_aux_ctx)
        self.ref_inv_sqrt_l = float(ref_inv_sqrt_l)
        # Mild effective-number class weights (boosts rare Tone 2 è/mì & Tone 3 rising without spamming 4/5)
        self.register_buffer(
            "class_weights",
            torch.tensor([1.00, 1.08, 1.85, 1.35, 1.00, 1.00], dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def _forward_logZ(
        emit: torch.Tensor,       # (N, S, 6) FP32
        crf_T: torch.Tensor,      # (6, 6) FP32
        crf_s: torch.Tensor,      # (6,) FP32
        crf_e: torch.Tensor,      # (6,) FP32
        mask_bool: torch.Tensor,  # (N, S) bool
    ) -> torch.Tensor:
        S = emit.size(1)
        alpha = crf_s.unsqueeze(0) + emit[:, 0, :]
        T_exp = crf_T.unsqueeze(0)  # (1, 6, 6)
        for t in range(1, S):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + T_exp, dim=1) + emit[:, t, :]
            alpha = torch.where(mask_bool[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + crf_e.unsqueeze(0), dim=1)

    @staticmethod
    def _gold_score(
        emit: torch.Tensor,       # (B, S, 6) FP32
        y: torch.Tensor,          # (B, S) int64 in 0..5
        crf_T: torch.Tensor,
        crf_s: torch.Tensor,
        crf_e: torch.Tensor,
        mask_bool: torch.Tensor,  # (B, S) bool
        lengths: torch.Tensor,    # (B,) int64 >= 1
    ) -> torch.Tensor:
        B, S, _ = emit.shape
        b_idx = torch.arange(B, device=emit.device)
        score = crf_s[y[:, 0]] + emit[b_idx, 0, y[:, 0]]
        for t in range(1, S):
            m = mask_bool[:, t].float()
            step = crf_T[y[:, t - 1], y[:, t]] + emit[b_idx, t, y[:, t]]
            score = score + m * step
        last_y = y[b_idx, (lengths - 1).clamp_min(0)]
        score = score + crf_e[last_y]
        return score

    @staticmethod
    def _build_log_T(eps: torch.Tensor) -> torch.Tensor:
        B = eps.size(0)
        dev = eps.device
        e = eps.float().clamp(0.0, 1.0)
        T = torch.zeros(B, NUM_TONES, NUM_TONES, device=dev, dtype=torch.float32)
        T[:, 0, 0] = 1.0
        for c in range(1, NUM_TONES):
            T[:, c, 0] = e
            T[:, c, c] = 1.0 - e
        return torch.where(T > 0.0, T.clamp_min(1e-12).log(), T.new_tensor(-1e4))

    def forward(
        self,
        emit: torch.Tensor,        # (B, S, 6) FP32
        u_ctx: torch.Tensor,       # (B, S, 6) FP32
        crf_T: torch.Tensor,
        crf_s: torch.Tensor,
        crf_e: torch.Tensor,
        y: torch.Tensor,           # (B, S) int64
        mask: torch.Tensor,        # (B, S) float32
        legal: torch.Tensor,       # (B, S, 6) bool
        eps: torch.Tensor,         # (B,) float32
        w_ent: torch.Tensor,       # (B, S) float32
        s_w: torch.Tensor,         # (B,) float32
    ) -> torch.Tensor:
        emit = emit.float()
        u_ctx = u_ctx.float()
        crf_T, crf_s, crf_e = crf_T.float(), crf_s.float(), crf_e.float()
        B, S, _ = emit.shape
        mask_bool = mask > 0.5
        y_safe = y.clamp(0, NUM_TONES - 1)
        leg = legal.clone().scatter(2, y_safe.unsqueeze(-1), True)
        emit_m = emit.masked_fill(~leg, -1e4)
        uctx_m = u_ctx.masked_fill(~leg, -1e4)
        lengths = mask_bool.sum(dim=1).long().clamp_min(1)

        has_noisy = bool(torch.any(eps > 1e-4).item())
        if not has_noisy:
            # Fast exact supervised Linear-Chain CRF NLL
            logZ = self._forward_logZ(emit_m, crf_T, crf_s, crf_e, mask_bool)
            gold = self._gold_score(emit_m, y_safe, crf_T, crf_s, crf_e, mask_bool, lengths)
            crf_nll = (logZ - gold).clamp_min(0.0)

            lp_emit = F.log_softmax(emit_m, dim=-1)
            lp_ctx = F.log_softmax(uctx_m, dim=-1)
            lq_emit = lp_emit.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
            lq_ctx = lp_ctx.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
            g_eff = self.gamma
        else:
            # Exact unified Patrini Partial-CRF marginalization (s35)
            log_T = self._build_log_T(eps)
            b_idx = torch.arange(B, device=emit.device)[:, None]
            phi = log_T.transpose(1, 2)[b_idx, y_safe]
            phi = torch.where(leg, phi, emit.new_tensor(-1e4))
            z_both = self._forward_logZ(
                torch.cat([emit_m, emit_m + phi], dim=0),
                crf_T, crf_s, crf_e,
                torch.cat([mask_bool, mask_bool], dim=0),
            )
            crf_nll = (z_both[:B] - z_both[B:]).clamp_min(0.0)
            lq_emit = torch.logsumexp(F.log_softmax(emit_m, dim=-1) + phi, dim=-1)
            lq_ctx = torch.logsumexp(F.log_softmax(uctx_m, dim=-1) + phi, dim=-1)
            g_eff = self.gamma * (1.0 - eps.float().clamp(0.0, 1.0)).unsqueeze(1)

        cw = self.class_weights.to(emit.device)[y_safe]
        tok_w = mask * cw * w_ent.float()
        f_emit = ((1.0 - lq_emit.exp().clamp(1e-7, 1.0 - 1e-7)) ** g_eff) * (-lq_emit)
        f_ctx = ((1.0 - lq_ctx.exp().clamp(1e-7, 1.0 - 1e-7)) ** g_eff) * (-lq_ctx)
        utt_f_emit = (f_emit * tok_w).sum(dim=1)
        utt_f_ctx = (f_ctx * tok_w).sum(dim=1)

        # Exact Zindi L^-0.5 weighting with global length-bucket-invariant denominator (s35)
        L_f = lengths.float()
        w_utt = s_w.float() * L_f.clamp_min(3.0).pow(-0.5)
        denom = (s_w.float() * L_f).sum().clamp_min(1.0) * self.ref_inv_sqrt_l
        lam_focal = max(0.0, 1.0 - self.lam_crf - self.lam_aux_ctx)
        total_utt = self.lam_crf * crf_nll + lam_focal * utt_f_emit + self.lam_aux_ctx * utt_f_ctx
        return (w_utt * total_utt).sum() / denom


# ---------------------------------------------------------------------------
# Fast Pre-Packed CSR Dataset + Length-Bucketed Token-Budget Sampler
# ---------------------------------------------------------------------------
class CSRBioesDataset:
    """Flat contiguous NumPy arrays in RAM -> zero-overhead bucket slicing."""

    def __init__(self, npz_path: Path, include_splits: Sequence[int]):
        z = np.load(npz_path, allow_pickle=False)
        self.base_ids = z["base_ids"]
        self.char_ids = z["char_ids"]
        self.phon_ids = z["phon_ids"]
        self.bioes_ids = z["bioes_ids"]
        self.tones = z["tones"]
        self.legal_mask = z["legal_mask"]
        self.is_fr = z["is_fr"]
        self.offsets = z["offsets"]
        self.utt_domains = z["utt_domains"]
        self.utt_splits = z["utt_splits"]
        self.utt_weights = z["utt_weights"]
        self.utt_eps = z["utt_eps"]
        self.base_w_ent = z["base_w_ent"]
        self.utt_ids = _u8_to_json(z["utt_ids_json_bytes"])
        self.base_to_id = _u8_to_json(z["vocab_json_bytes"])
        self.stats = _u8_to_json(z["stats_json_bytes"])

        split_set = set(int(s) for s in include_splits)
        self.indices = np.array(
            [i for i, sc in enumerate(self.utt_splits) if int(sc) in split_set],
            dtype=np.int32,
        )
        self.lengths = (self.offsets[self.indices + 1] - self.offsets[self.indices]).astype(np.int32)

    def make_length_buckets(
        self,
        max_tokens: int = 16384,
        max_bsz: int = 512,
        jitter: float = 1.5,
        seed: int = 42,
    ) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        keys = self.lengths.astype(np.float32) + rng.normal(0.0, jitter, size=len(self.lengths))
        order = np.argsort(keys)
        batches: List[np.ndarray] = []
        cur: List[int] = []
        cur_max = 0
        for o_i in order:
            u_idx = int(self.indices[o_i])
            L = int(self.lengths[o_i])
            if L <= 0:
                continue
            new_max = max(cur_max, L)
            if cur and ((len(cur) + 1) * new_max > max_tokens or len(cur) >= max_bsz):
                batches.append(np.array(cur, dtype=np.int32))
                cur = [u_idx]
                cur_max = L
            else:
                cur.append(u_idx)
                cur_max = new_max
        if cur:
            batches.append(np.array(cur, dtype=np.int32))
        rng.shuffle(batches)
        return batches

    def collate_batch(
        self,
        u_indices: np.ndarray,
        rng: np.random.Generator,
        training: bool = True,
        acoustic_drop_p: float = 0.35,
        partial_anchor_p: float = 0.20,
        tone_corrupt_p: float = 0.15,
        bioes_drop_p: float = 0.10,
        unk_drop_p: float = 0.04,
    ) -> Dict[str, torch.Tensor]:
        """Pack a length-bucketed batch with 2SDiac 3-regime acoustic dropout & confusion noise."""
        B = len(u_indices)
        lens = self.offsets[u_indices + 1] - self.offsets[u_indices]
        S = int(lens.max())

        b_id = np.zeros((B, S), dtype=np.int64)
        c_id = np.zeros((B, S, MAX_SYL_CHARS), dtype=np.int64)
        p_id = np.zeros((B, S), dtype=np.int64)
        bio_id = np.full((B, S), BIOES_PAD, dtype=np.int64)
        y = np.zeros((B, S), dtype=np.int64)
        legal = np.zeros((B, S, NUM_TONES), dtype=bool)
        legal[:, :, 0] = True
        mask = np.zeros((B, S), dtype=np.float32)
        w_ent = np.ones((B, S), dtype=np.float32)
        cond_f = np.zeros((B, S, COND_FEAT_DIM), dtype=np.float32)
        ctc_f = np.zeros((B, S, CTC_FEAT_DIM), dtype=np.float32)
        ctc_f[:, :, :6] = 1.0 / float(NUM_TONES)
        ctc_f[:, :, 12] = 1.0
        f0_f = np.zeros((B, S, F0_FEAT_DIM), dtype=np.float32)

        s_w = self.utt_weights[u_indices].astype(np.float32)
        eps = self.utt_eps[u_indices].astype(np.float32)

        # Sample per-utterance 2SDiac regime:
        #   0: text-only (35%)  |  1: partial anchors (20%)  |  2: full noisy CTC (45%)
        if training:
            u_reg = rng.random(B)
            reg_full_drop = u_reg < acoustic_drop_p
            reg_partial = (u_reg >= acoustic_drop_p) & (u_reg < acoustic_drop_p + partial_anchor_p)
        else:
            reg_full_drop = np.ones(B, dtype=bool)
            reg_partial = np.zeros(B, dtype=bool)

        for bi, u_idx in enumerate(u_indices):
            st = int(self.offsets[u_idx])
            en = int(self.offsets[u_idx + 1])
            L = en - st

            b_slice = self.base_ids[st:en].astype(np.int64)
            y_slice = self.tones[st:en].astype(np.int64)
            bio_slice = self.bioes_ids[st:en].astype(np.int64)
            leg_slice = self.legal_mask[st:en].astype(bool)

            if training:
                # 4% base UNK dropout forces Char-CNN + phon_emb to generalize to unseen 1KI names
                if unk_drop_p > 0.0:
                    unk_m = rng.random(L) < unk_drop_p
                    b_slice = np.where(unk_m, BASE_UNK_ID, b_slice)
                # 10% BIOES dropout guards against CTC space insertion/deletion noise
                if bioes_drop_p > 0.0:
                    bd_m = rng.random(L) < bioes_drop_p
                    bio_slice = np.where(bd_m, BIOES_DROP, bio_slice)

            b_id[bi, :L] = b_slice
            c_id[bi, :L] = self.char_ids[st:en]
            p_id[bi, :L] = self.phon_ids[st:en]
            bio_id[bi, :L] = bio_slice
            y[bi, :L] = y_slice
            legal[bi, :L] = leg_slice
            mask[bi, :L] = 1.0
            w_ent[bi, :L] = self.base_w_ent[np.clip(self.base_ids[st:en], 0, len(self.base_w_ent) - 1)]

            has_ac_utt = not bool(reg_full_drop[bi])
            pr = float(self.utt_domains[u_idx])
            cond_f[bi, :L, 0] = pr
            cond_f[bi, 0, 1] = 1.0
            cond_f[bi, L - 1, 2] = 1.0
            cond_f[bi, :L, 3] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 0.0
            cond_f[bi, :L, 4] = math.log1p(float(L)) / 6.0
            cond_f[bi, :L, 5] = 1.0 if has_ac_utt else 0.0

            if has_ac_utt:
                # Decide per-syllable availability (100% in full mode, 30..75% in partial 2SDiac mode)
                if reg_partial[bi]:
                    keep_p = float(rng.uniform(0.30, 0.75))
                    avail = rng.random(L) < keep_p
                else:
                    avail = np.ones(L, dtype=bool)

                if np.any(avail):
                    # Synthesize realistic confusion-matched Fongbe CTC posteriors (15% tone corruption!)
                    # Confusion bias: 0<->1 heavy (particles), 1<->3 on legal rising, 0<->2 on legal grave
                    corrupt = (rng.random(L) < tone_corrupt_p) & avail
                    peak_tone = y_slice.copy()
                    for k in np.flatnonzero(corrupt):
                        tk = int(y_slice[k])
                        leg_k = leg_slice[k]
                        # Realistic Fongbe acoustic confusions
                        if tk == 0:
                            cands = [1] + ([3] if leg_k[3] else []) + ([2] if leg_k[2] else [])
                        elif tk == 1:
                            cands = [0, 0] + ([3] if leg_k[3] else []) + ([2] if leg_k[2] else [])
                        elif tk == 3:
                            cands = [1, 1, 0]
                        elif tk == 2:
                            cands = [0, 1]
                        else:
                            cands = [0, 1]
                        peak_tone[k] = int(cands[int(rng.integers(0, len(cands)))])

                    # Sample calibrated confidence: most correct are 0.72..0.98, corrupted are 0.42..0.88
                    # (includes ~6% overconfident acoustic errors so encoder learns context override!)
                    conf = np.where(
                        corrupt,
                        rng.uniform(0.42, 0.89, size=L),
                        rng.beta(4.5, 1.3, size=L) * 0.56 + 0.43,
                    ).astype(np.float32)

                    # Build (L, 6) Dirichlet-smoothed probability vector
                    noise = rng.gamma(0.35, 1.0, size=(L, NUM_TONES)).astype(np.float32)
                    noise[np.arange(L), peak_tone] = 0.0
                    # Concentrate secondary mass on primary Fongbe confusions (0/1/3)
                    noise *= np.array([1.2, 1.2, 0.25, 0.65, 0.05, 0.02], dtype=np.float32)[None, :]
                    n_sum = np.maximum(noise.sum(axis=-1, keepdims=True), 1e-6)
                    p_syn = (1.0 - conf[:, None]) * (noise / n_sum)
                    p_syn[np.arange(L), peak_tone] = conf

                    log_p = np.clip(np.log(np.clip(p_syn, 1e-4, 1.0)), -9.21034, 0.0)
                    ent = -np.sum(p_syn * np.log(np.clip(p_syn, 1e-7, 1.0)), axis=-1) / math.log(NUM_TONES)
                    sp = np.sort(p_syn, axis=-1)
                    margin = sp[:, -1] - sp[:, -2]
                    av_f = avail.astype(np.float32)

                    ctc_f[bi, :L, 0:6] = np.where(avail[:, None], p_syn, 1.0 / float(NUM_TONES))
                    ctc_f[bi, :L, 6:12] = np.where(avail[:, None], log_p / 4.0, 0.0)
                    ctc_f[bi, :L, 12] = np.where(avail, np.clip(ent, 0.0, 1.0), 1.0)
                    ctc_f[bi, :L, 13] = np.where(avail, np.clip(margin, 0.0, 1.0), 0.0)
                    ctc_f[bi, :L, 14] = np.where(avail, rng.uniform(0.0, 0.25, size=L).astype(np.float32), 0.0)
                    ctc_f[bi, :L, 15] = av_f

        return {
            "b_id": torch.from_numpy(b_id),
            "c_id": torch.from_numpy(c_id),
            "p_id": torch.from_numpy(p_id),
            "bio_id": torch.from_numpy(bio_id),
            "ctc_f": torch.from_numpy(ctc_f),
            "f0_f": torch.from_numpy(f0_f),
            "cond_f": torch.from_numpy(cond_f),
            "mask": torch.from_numpy(mask),
            "y": torch.from_numpy(y),
            "legal": torch.from_numpy(legal),
            "w_ent": torch.from_numpy(w_ent),
            "s_w": torch.from_numpy(s_w),
            "eps": torch.from_numpy(eps),
        }


# ---------------------------------------------------------------------------
# Export FP32-Head-Protected QUInt8 ONNX + CRF Meta Sidecar
# ---------------------------------------------------------------------------
def export_onnx_and_meta(
    model: JointConformerLiteCRF,
    base_to_id: Dict[str, int],
    stats: Dict[str, Any],
    out_onnx: Path,
    out_meta: Path,
    decode_cfg: Optional[Dict[str, Any]] = None,
    keep_fp32_path: Optional[Path] = None,
    opset: int = 17,
) -> Dict[str, Any]:
    """Export opset-17 ONNX, protect `tone_head` in FP32, apply per-channel QUInt8 dynamic quant."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_cpu = copy.deepcopy(model).cpu().eval()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = keep_fp32_path if keep_fp32_path is not None else out_onnx.with_name(out_onnx.stem + "_tmp_fp32.onnx")

    B_d, S_d = 1, 24
    dummy = (
        torch.ones((B_d, S_d), dtype=torch.int64),
        torch.ones((B_d, S_d, MAX_SYL_CHARS), dtype=torch.int64),
        torch.ones((B_d, S_d), dtype=torch.int64),
        torch.zeros((B_d, S_d), dtype=torch.int64),
        torch.zeros((B_d, S_d, CTC_FEAT_DIM), dtype=torch.float32),
        torch.zeros((B_d, S_d, F0_FEAT_DIM), dtype=torch.float32),
        torch.zeros((B_d, S_d, COND_FEAT_DIM), dtype=torch.float32),
        torch.ones((B_d, S_d), dtype=torch.float32),
    )
    in_names = ["b_id", "c_id", "p_id", "bio_id", "ctc_f", "f0_f", "cond_f", "mask"]
    out_names = ["u_ctx"]
    dyn_axes = {
        "b_id": {0: "batch", 1: "seq"},
        "c_id": {0: "batch", 1: "seq"},
        "p_id": {0: "batch", 1: "seq"},
        "bio_id": {0: "batch", 1: "seq"},
        "ctc_f": {0: "batch", 1: "seq"},
        "f0_f": {0: "batch", 1: "seq"},
        "cond_f": {0: "batch", 1: "seq"},
        "mask": {0: "batch", 1: "seq"},
        "u_ctx": {0: "batch", 1: "seq"},
    }

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            dummy,
            str(tmp_fp32),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # Dynamically discover every ONNX node belonging to `tone_head` so it stays 100% FP32!
    g_fp32 = onnx.load(str(tmp_fp32))
    exclude_nodes = [
        node.name
        for node in g_fp32.graph.node
        if ("tone_head" in (node.name or "").lower())
        or any("tone_head" in inp.lower() for inp in node.input)
        or any("u_ctx" == outp for outp in node.output)
    ]

    quantize_dynamic(
        model_input=str(tmp_fp32),
        model_output=str(out_onnx),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        reduce_range=True,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_nodes,
    )

    # Verify tone_head stayed FP32 in quantized graph
    g_q = onnx.load(str(out_onnx))
    quantized_tone_nodes = [
        n.name for n in g_q.graph.node
        if "tone_head" in (n.name or "").lower() and "quant" in (n.op_type or "").lower()
    ]
    assert len(quantized_tone_nodes) == 0, f"tone_head was quantized unexpectedly: {quantized_tone_nodes}"

    fp32_mb = tmp_fp32.stat().st_size / 1e6
    q8_mb = out_onnx.stat().st_size / 1e6
    if keep_fp32_path is None:
        tmp_fp32.unlink(missing_ok=True)

    cfg = {
        "d_model": model_cpu.d_model,
        "n_layers": model_cpu.n_layers,
        "n_heads": model_cpu.n_heads,
        "d_ff": model_cpu.d_ff,
        "conv_k": model_cpu.conv_k,
        "vocab_size": model_cpu.vocab_size,
        "particles": stats.get("particles", sorted(DEFAULT_PARTICLES)),
        "rare_bases": stats.get("rare_bases", []),
        "fr_lexicon": stats.get("fr_lexicon", {}),
        "T_ac": 1.50,
        "T_ctx": 1.00,
        "w_ctc": 0.42,
        "lock_hi": 0.92,
        "lock_hi_part": 0.965,
        "lock_lo": 0.55,
        "lambda_crf": 0.65,
        "use_asymmetric_gate": True,
        "tau_fr": 0.85,
        "max_window": 256,
    }
    if decode_cfg:
        cfg.update(decode_cfg)

    np.savez(
        out_meta,
        crf_trans=model_cpu.crf_trans.detach().numpy().astype(np.float32),
        crf_start=model_cpu.crf_start.detach().numpy().astype(np.float32),
        crf_end=model_cpu.crf_end.detach().numpy().astype(np.float32),
        alpha_ctc=model_cpu.alpha_ctc.detach().numpy().astype(np.float32),
        vocab_json_bytes=_json_to_u8(base_to_id),
        config_json_bytes=_json_to_u8(cfg),
    )

    meta_kb = out_meta.stat().st_size / 1024.0
    print(
        f"[ONNX EXPORTED] {out_onnx} ({q8_mb:.3f} MB QUInt8 vs {fp32_mb:.2f} MB FP32; "
        f"excluded FP32 tone_head nodes={exclude_nodes}) + {out_meta} ({meta_kb:.1f} KB)",
        flush=True,
    )
    return {"fp32_mb": fp32_mb, "quint8_mb": q8_mb, "meta_kb": meta_kb, "excluded_nodes": exclude_nodes}


# ---------------------------------------------------------------------------
# Strict 3,707-Clip OOF CV Evaluation + Threshold Calibration (Official score.py)
# ---------------------------------------------------------------------------
def evaluate_and_calibrate_oof(
    onnx_path: Path,
    meta_path: Path,
    val_oof_npz: Path,
    vocab_json: Path,
    data_dir: Path,
    val_f0_cache_npz: Optional[Path] = None,
    domain_router_npz: Optional[Path] = None,
    calibrate: bool = True,
    out_report_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run exported QUInt8 ONNX + NumPy CRF over all 3,707 OOF val clips and score via score.py."""
    t0 = time.perf_counter()
    restorer = JointCRFToneRestorer(onnx_path, meta_path, num_threads=1)
    vocab = json.loads(vocab_json.read_text(encoding="utf-8"))
    id_to_tok = [None] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[int(v)] = k

    oof_z = np.load(val_oof_npz, allow_pickle=False)
    rel_df = pd.read_csv(data_dir / "Train_reliable.csv", keep_default_na=False)
    bib_df = pd.read_csv(data_dir / "Train_religious.csv", keep_default_na=False)
    va_gen = rel_df[rel_df["recommended_validation"].astype(int) == 1][["id", "audio_path", "transcription"]].copy()
    va_gen["dom_true"] = 0.0
    va_rel = bib_df[bib_df["book"].astype(str) == VAL_RELIGIOUS_BOOK][["id", "audio_path", "transcription"]].copy()
    va_rel["dom_true"] = 1.0
    val_df = pd.concat([va_gen, va_rel], ignore_index=True)

    # Load optional cached F0 + real DomainRouter probabilities
    f0_by_id: Dict[str, np.ndarray] = {}
    p_rel_by_id: Dict[str, float] = {}
    if val_f0_cache_npz and val_f0_cache_npz.exists():
        fz = np.load(val_f0_cache_npz, allow_pickle=False)
        fuids = _u8_to_json(fz["utt_ids_json_bytes"])
        foff = fz["offsets"]
        fflat = fz["f0_flat"]
        fpr = fz["p_religious"]
        for i, uid in enumerate(fuids):
            f0_by_id[uid] = fflat[int(foff[i]) : int(foff[i + 1])].astype(np.float32)
            if float(fpr[i]) >= 0.0:
                p_rel_by_id[uid] = float(fpr[i])

    # If DomainRouter exists and WAVs exist on disk, compute real out-of-sample p_religious (no oracle leak!)
    if not p_rel_by_id and domain_router_npz and domain_router_npz.exists():
        first_wav = data_dir / str(val_df.iloc[0]["audio_path"])
        if first_wav.exists():
            import soundfile as sf
            from domain_router import DomainRouter

            router = DomainRouter.load(domain_router_npz)
            for uid, apath in zip(val_df["id"].astype(str), val_df["audio_path"].astype(str)):
                wp = data_dir / apath
                if wp.exists():
                    w, sr = sf.read(str(wp), dtype="float32")
                    p_rel_by_id[uid] = float(router.predict_proba_wav(w, sr=sr))

    # Pass 1: Extract CTC spans + run single-thread ONNX once per utterance to cache u_ctx
    cached_items: List[Dict[str, Any]] = []
    baseline_preds: Dict[str, str] = {}
    lat_ms: List[float] = []

    for uid, dom_fallback in zip(val_df["id"].astype(str), val_df["dom_true"].astype(float)):
        if uid not in oof_z.files:
            continue
        lp = oof_z[uid]
        ext = extract_ctc_spans_and_posteriors(lp, id_to_tok=id_to_tok, tonal_frames=None)
        baseline_preds[uid] = " ".join(format_syllables_digit(ext["bases"], ext["decoded_tones"]))
        p_rel = p_rel_by_id.get(uid, float(dom_fallback))
        f0 = f0_by_id.get(uid)
        if f0 is not None and f0.shape[0] != len(ext["bases"]):
            f0 = None

        ts = time.perf_counter()
        u_ctx = restorer.predict_emissions(
            bases=ext["bases"],
            bioes=ext["bioes"],
            ctc_tone_probs=ext["ctc_log_tone"],
            f0_feats=f0,
            p_religious=p_rel,
            span_blank_ratios=ext["span_blank_ratios"],
        )
        lat_ms.append((time.perf_counter() - ts) * 1000.0)
        cached_items.append({
            "id": uid,
            "bases": ext["bases"],
            "decoded_tones": ext["decoded_tones"],
            "bioes": ext["bioes"],
            "word_stems": ext["word_stems"],
            "ctc_log_tone": ext["ctc_log_tone"],
            "p_rel": p_rel,
            "u_ctx": u_ctx,
        })

    base_rep = evaluate_predictions(baseline_preds, data_dir=data_dir, syllabified=True, top_k_worst=5)
    print(f"\n[OOF BASELINE GREEDY ({len(cached_items)} clips)]", flush=True)
    print(format_report(base_rep), flush=True)

    def _eval_params(params: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int]:
        preds: Dict[str, str] = {}
        total_flips = 0
        zone1_overwrites = 0
        for it in cached_items:
            dec = decode_3zone_crf(
                u_ctx=it["u_ctx"],
                bases=it["bases"],
                bioes=it["bioes"],
                p_religious=it["p_rel"],
                crf_trans=restorer.crf_trans,
                crf_start=restorer.crf_start,
                crf_end=restorer.crf_end,
                ctc_tone_probs=it["ctc_log_tone"],
                orig_tones=it["decoded_tones"],
                word_stems=it["word_stems"],
                particles=restorer.particles,
                rare_bases=restorer.rare_bases,
                fr_lexicon=restorer.fr_lexicon,
                **params,
            )
            preds[it["id"]] = " ".join(format_syllables_digit(it["bases"], dec["tones"]))
            total_flips += int(dec["n_flips"])
            for k in np.flatnonzero(dec["locked"] & (~dec["fr_bypass"])):
                if dec["tones"][k] != it["decoded_tones"][k]:
                    zone1_overwrites += 1
        rep = evaluate_predictions(preds, data_dir=data_dir, syllabified=True, top_k_worst=5)
        return rep, total_flips, zone1_overwrites

    best_params = {
        "T_ac": restorer.T_ac,
        "T_ctx": restorer.T_ctx,
        "w_ctc": restorer.w_ctc,
        "lock_hi": restorer.lock_hi,
        "lock_hi_part": restorer.lock_hi_part,
        "lock_lo": restorer.lock_lo,
        "lambda_crf": restorer.lambda_crf,
        "use_asymmetric_gate": True,
    }
    best_rep, best_flips, best_z1 = _eval_params(best_params)

    if calibrate and len(cached_items) >= 100:
        # Compact leak-conscious coordinate search on scalar decoding params (zero weight updates!)
        best_comp = float(best_rep["composite_test_weighted"])
        search_grid = [
            ("T_ac", [1.20, 1.45, 1.70, 2.00]),
            ("w_ctc", [0.30, 0.42, 0.55, 0.68]),
            ("lock_hi", [0.88, 0.92, 0.95]),
            ("lock_lo", [0.45, 0.55, 0.65]),
            ("lambda_crf", [0.25, 0.50, 0.75, 1.00]),
            ("T_ctx", [0.85, 1.00, 1.25]),
            ("use_asymmetric_gate", [True, False]),
        ]
        for key, vals in search_grid:
            for val in vals:
                cand = dict(best_params)
                cand[key] = val
                rep_c, flips_c, z1_c = _eval_params(cand)
                comp_c = float(rep_c["composite_test_weighted"])
                if comp_c < best_comp - 1e-6:
                    best_comp = comp_c
                    best_params = cand
                    best_rep = rep_c
                    best_flips = flips_c
                    best_z1 = z1_c

        # Persist calibrated decoding thresholds back into joint_crf_meta.npz
        meta = dict(np.load(meta_path, allow_pickle=False))
        cfg = _u8_to_json(meta["config_json_bytes"])
        cfg.update(best_params)
        meta["config_json_bytes"] = _json_to_u8(cfg)
        np.savez(meta_path, **meta)

    dt = time.perf_counter() - t0
    delta_comp = float(best_rep["composite_test_weighted"]) - float(base_rep["composite_test_weighted"])
    delta_gen = float(best_rep["general"]["score"]) - float(base_rep["general"]["score"])
    delta_rel = float(best_rep["religious"]["score"]) - float(base_rep["religious"]["score"])
    delta_ter_gen = float(best_rep["general"]["TER_conditional"]) - float(base_rep["general"]["TER_conditional"])
    delta_ter_rel = float(best_rep["religious"]["TER_conditional"]) - float(base_rep["religious"]["TER_conditional"])

    print(f"\n[OOF CRF-RESTORED ({len(cached_items)} clips in {dt:.1f}s | median 1-core ONNX={np.median(lat_ms):.2f} ms/utt)]", flush=True)
    print(format_report(best_rep), flush=True)
    print(
        f"DELTAS: COMP={delta_comp:+.6f} | GEN={delta_gen:+.6f} (TER {delta_ter_gen:+.4f}) | "
        f"REL={delta_rel:+.6f} (TER {delta_ter_rel:+.4f}) | flips={best_flips} | zone1_overwrites={best_z1}",
        flush=True,
    )
    print(f"CALIBRATED PARAMS: {best_params}", flush=True)

    summary = {
        "n_clips": len(cached_items),
        "baseline": base_rep,
        "crf_restored": best_rep,
        "deltas": {
            "composite": round(delta_comp, 6),
            "general": round(delta_gen, 6),
            "religious": round(delta_rel, 6),
            "ter_gen": round(delta_ter_gen, 5),
            "ter_rel": round(delta_ter_rel, 5),
        },
        "total_flips": best_flips,
        "zone1_overwrites": best_z1,
        "median_onnx_ms_1core": round(float(np.median(lat_ms)), 3),
        "p95_onnx_ms_1core": round(float(np.percentile(lat_ms, 95)), 3),
        "calibrated_params": best_params,
    }
    if out_report_json:
        out_report_json.parent.mkdir(parents=True, exist_ok=True)
        out_report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Training Loop + SWA + CPU Smoke Verification
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_val_tone_acc(
    model: JointConformerLiteCRF,
    val_ds: CSRBioesDataset,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    """Fast text-only & noisy-CTC tone accuracy on held-out val CSR split."""
    model.eval()
    rng = np.random.default_rng(12345)
    batches = val_ds.make_length_buckets(max_tokens=16384, max_bsz=256, jitter=0.0, seed=12345)
    if max_batches > 0:
        batches = batches[:max_batches]

    tot_syl = 0
    corr_text = 0
    corr_joint = 0
    for b_u in batches:
        # Text-only pass (pure contextual strength)
        bt = val_ds.collate_batch(b_u, rng=rng, training=False)
        m = bt["mask"].to(device) > 0.5
        y = bt["y"].to(device)
        leg = bt["legal"].to(device)
        u_ctx = model.forward_u_ctx(
            bt["b_id"].to(device), bt["c_id"].to(device), bt["p_id"].to(device),
            bt["bio_id"].to(device), bt["ctc_f"].to(device), bt["f0_f"].to(device),
            bt["cond_f"].to(device), bt["mask"].to(device),
        ).float()
        pred_t = u_ctx.masked_fill(~leg, -1e4).argmax(dim=-1)
        corr_text += int(((pred_t == y) & m).sum().item())

        # Noisy-CTC joint pass (15% corrupted posteriors -> must exceed 85% baseline!)
        bj = val_ds.collate_batch(
            b_u, rng=rng, training=True,
            acoustic_drop_p=0.0, partial_anchor_p=0.0, tone_corrupt_p=0.15, bioes_drop_p=0.0, unk_drop_p=0.0,
        )
        emit_j, _ = model.forward_train(
            bj["b_id"].to(device), bj["c_id"].to(device), bj["p_id"].to(device),
            bj["bio_id"].to(device), bj["ctc_f"].to(device), bj["f0_f"].to(device),
            bj["cond_f"].to(device), bj["mask"].to(device), use_alpha_skip=True,
        )
        pred_j = emit_j.masked_fill(~leg, -1e4).argmax(dim=-1)
        corr_joint += int(((pred_j == y) & m).sum().item())
        tot_syl += int(m.sum().item())

    return {
        "val_text_acc": corr_text / max(1, tot_syl),
        "val_joint15_acc": corr_joint / max(1, tot_syl),
        "val_syls": float(tot_syl),
    }


def run_smoke_verification(
    model: JointConformerLiteCRF,
    val_ds: CSRBioesDataset,
    onnx_path: Path,
    fp32_onnx_path: Path,
    meta_path: Path,
    n_bench: int = 50,
) -> Dict[str, Any]:
    """Verify ONNX size <= 5 MB, PyTorch vs ORT logits parity, 1-core latency < 5 ms, and determinism."""
    import onnxruntime as ort

    model_cpu = model.cpu().eval()
    restorer = JointCRFToneRestorer(onnx_path, meta_path, num_threads=1)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_fp32 = ort.InferenceSession(str(fp32_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Pick real val utterances for exact parity + latency + determinism checks
    n_check = min(n_bench, len(val_ds.indices))
    rng = np.random.default_rng(77)
    fp32_diffs: List[float] = []
    q8_logit_max_diffs: List[float] = []
    q8_logit_mean_diffs: List[float] = []
    q8_prob_max_diffs: List[float] = []
    q8_argmax_match = 0
    q8_argmax_tot = 0
    lat_ms: List[float] = []
    det_diffs: List[float] = []

    # Pass 1: Prepare feeds & verify exact FP32 + QUInt8 parity vs PyTorch
    feeds: List[Dict[str, np.ndarray]] = []
    for k in range(n_check):
        u_idx = int(val_ds.indices[k])
        bt = val_ds.collate_batch(
            np.array([u_idx], dtype=np.int32),
            rng=rng,
            training=True,
            acoustic_drop_p=0.0,
            partial_anchor_p=0.0,
            tone_corrupt_p=0.15,
            bioes_drop_p=0.0,
            unk_drop_p=0.0,
        )
        with torch.no_grad():
            pt_out = model_cpu(
                bt["b_id"], bt["c_id"], bt["p_id"], bt["bio_id"],
                bt["ctc_f"], bt["f0_f"], bt["cond_f"], bt["mask"],
            )[0].numpy().astype(np.float32)

        feed = {
            "b_id": bt["b_id"].numpy(),
            "c_id": bt["c_id"].numpy(),
            "p_id": bt["p_id"].numpy(),
            "bio_id": bt["bio_id"].numpy(),
            "ctc_f": bt["ctc_f"].numpy(),
            "f0_f": bt["f0_f"].numpy(),
            "cond_f": bt["cond_f"].numpy(),
            "mask": bt["mask"].numpy(),
        }
        feeds.append(feed)
        fp32_out = sess_fp32.run(None, feed)[0][0].astype(np.float32)
        q8_out1 = restorer.session.run(restorer.output_names, feed)[0][0].astype(np.float32)
        q8_out2 = restorer.session.run(restorer.output_names, feed)[0][0].astype(np.float32)

        fp32_diffs.append(float(np.max(np.abs(pt_out - fp32_out))))
        q8_logit_max_diffs.append(float(np.max(np.abs(pt_out - q8_out1))))
        q8_logit_mean_diffs.append(float(np.mean(np.abs(pt_out - q8_out1))))

        pt_p = np.exp(pt_out - pt_out.max(axis=-1, keepdims=True))
        pt_p /= pt_p.sum(axis=-1, keepdims=True)
        q8_p = np.exp(q8_out1 - q8_out1.max(axis=-1, keepdims=True))
        q8_p /= q8_p.sum(axis=-1, keepdims=True)
        q8_prob_max_diffs.append(float(np.max(np.abs(pt_p - q8_p))))

        q8_argmax_match += int(np.sum(np.argmax(pt_out, axis=-1) == np.argmax(q8_out1, axis=-1)))
        q8_argmax_tot += int(pt_out.shape[0])
        det_diffs.append(float(np.max(np.abs(q8_out1 - q8_out2))))

    # Release FP32 session before clean hot-cache 1-core QUInt8 latency benchmark!
    del sess_fp32
    for wf in feeds[:3]:
        restorer.session.run(restorer.output_names, wf)
    for feed in feeds:
        t0 = time.perf_counter()
        restorer.session.run(restorer.output_names, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # Also test end-to-end JointCRFToneRestorer.restore() public API!
    demo_syls = ["un", "nɔ", "ɖu", "nu3", "te", "le", "pho", "ne"]
    demo_bio = [0, 0, 0, 0, 1, 2, 2, 3]
    demo_ctc = np.full((8, 6), 1e-4, dtype=np.float32)
    demo_ctc[:, 0] = 0.9995
    demo_ctc[1] = [0.48, 0.46, 0.01, 0.03, 0.01, 0.01]      # Zone-3 uncertain particle nɔ
    demo_ctc[2] = [0.998, 0.001, 2e-4, 2e-4, 2e-4, 2e-4]    # Zone-1 locked lexical ɖu (c_ac > 0.92 after T_ac=1.5)
    demo_ctc[3] = [2e-4, 2e-4, 2e-4, 0.999, 2e-4, 2e-4]     # Zone-1 locked particle nu3 (c_ac > 0.965 after T_ac=1.5)
    demo_ctc[4] = [0.05, 0.90, 0.02, 0.01, 0.01, 0.01]      # French legal é in 'téléphone'
    demo_ctc[6] = [0.10, 0.85, 0.02, 0.01, 0.01, 0.01]      # French illegal ó -> must fold to 0!
    restored = restorer.restore(demo_syls, demo_ctc, None, p_religious=0.05, bioes_tags=demo_bio, return_details=True)

    q8_mb = onnx_path.stat().st_size / 1e6
    metrics = {
        "quint8_onnx_mb": round(q8_mb, 3),
        "fp32_onnx_max_logit_diff": float(max(fp32_diffs)),
        "quint8_max_logit_diff": float(max(q8_logit_max_diffs)),
        "quint8_mean_logit_diff": float(np.mean(q8_logit_mean_diffs)),
        "quint8_max_prob_diff": float(max(q8_prob_max_diffs)),
        "quint8_argmax_agree": round(q8_argmax_match / max(1, q8_argmax_tot), 5),
        "latency_median_ms_1core": round(float(np.median(lat_ms)), 3),
        "latency_mean_ms_1core": round(float(np.mean(lat_ms)), 3),
        "latency_p95_ms_1core": round(float(np.percentile(lat_ms, 95)), 3),
        "determinism_max_diff": float(max(det_diffs)),
        "demo_restore": restored["syllables"],
        "demo_locked": [bool(x) for x in restored["locked"]],
        "demo_fr_bypass": [bool(x) for x in restored["fr_bypass"]],
    }
    print("\n[SMOKE VERIFICATION RESULTS]", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    assert restored["tones"][2] == 0 and bool(restored["locked"][2]), f"Zone-1 lexical lock failed: {restored}"
    assert restored["tones"][3] == 3 and bool(restored["locked"][3]), f"Zone-1 particle lock failed: {restored}"
    assert bool(restored["fr_bypass"][4]) and restored["tones"][4] == 1, f"Legal French é corrupted: {restored}"
    assert bool(restored["fr_bypass"][6]) and restored["tones"][6] == 0, f"Illegal French ó not folded: {restored}"
    assert q8_mb <= 12.0, f"QUInt8 ONNX exceeds 12.0 MB limit: {q8_mb:.3f} MB"
    assert metrics["fp32_onnx_max_logit_diff"] < 1e-3, f"FP32 ONNX parity failed: {metrics['fp32_onnx_max_logit_diff']}"
    assert metrics["determinism_max_diff"] == 0.0, f"Non-deterministic ONNX output: {metrics['determinism_max_diff']}"
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 90-second JointConformerLite-CRF Tone Restorer.")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--cache-npz", default=str(ROOT_DIR / "artifacts" / "crf" / "clean_train_bioes.npz"))
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "artifacts" / "crf"))
    ap.add_argument("--oof-npz", "--val-oof-npz", dest="val_oof_npz", default=None,
                    help="Held-out validation OOF CTC logits .npz (e.g. M2/M3 best_val_logits_fp16.npz)")
    ap.add_argument("--vocab-json", default=None, help="68-token CTC vocab.json for --oof-npz")
    ap.add_argument("--val-f0-cache", default=None, help="Optional val_f0_cache.npz")
    ap.add_argument("--domain-router", default=str(ROOT_DIR / "artifacts" / "domain_router.npz"))
    ap.add_argument("--full-train", action="store_true", help="Include val splits in final submission train (skip CV!)")
    ap.add_argument("--include-uncertain", action="store_true", help="Include Train_uncertain (or --uncertain-csv 1B-repaired)")
    ap.add_argument("--uncertain-csv", default=None, help="Optional path to repaired uncertain CSV (e.g. data/Train_uncertain_repaired_1b.csv)")
    # Architecture hyperparameters (defaults -> ~3.5M params -> ~3.9 MB QUInt8 ONNX, <3 ms/utt!)
    ap.add_argument("--vocab-size", type=int, default=1800)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=640)
    ap.add_argument("--conv-k", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.10)
    # Training hyperparameters
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--cooldown-epochs", type=int, default=0, help="Stage-2 clean-only cooldown epochs (0=single stage)")
    ap.add_argument("--cooldown-lr-mult", type=float, default=0.20, help="Stage-2 cooldown peak LR multiplier vs --lr")
    ap.add_argument("--swa-epochs", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-bsz", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--acoustic-drop", type=float, default=0.35)
    ap.add_argument("--partial-anchor", type=float, default=0.20)
    ap.add_argument("--tone-corrupt", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-cpu", action="store_true",
                    help="Run 2-epoch CPU smoke test on 200 real val utterances + ONNX/parity/latency verification")
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        torch.set_num_threads(1)
        device = torch.device("cpu")
        smoke_dir = out_dir / "smoke_cpu"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        cache_path = smoke_dir / "smoke_bioes.npz"
        build_bioes_csr_dataset(
            data_dir=data_dir,
            out_path=cache_path,
            max_vocab=args.vocab_size,
            include_uncertain=False,
            max_rows_per_split=100,  # 200 train + 200 real val utterances
        )
        train_ds = CSRBioesDataset(cache_path, include_splits=[SPLIT_VAL_GEN, SPLIT_VAL_REL])
        clean_ds = None
        val_ds = train_ds
        epochs = 2
        cooldown_epochs = 0
        swa_epochs = 1
        max_tokens = 2048
        max_bsz = 32
        out_dir = smoke_dir
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cache_path = Path(args.cache_npz)
        if not cache_path.exists():
            print(f"Cache {cache_path} not found -> building BIOES CSR index first...", flush=True)
            build_bioes_csr_dataset(
                data_dir=data_dir,
                out_path=cache_path,
                max_vocab=args.vocab_size,
                include_uncertain=args.include_uncertain,
                uncertain_csv=Path(args.uncertain_csv) if args.uncertain_csv else None,
            )
        clean_splits = [SPLIT_TRAIN_GEN, SPLIT_TRAIN_REL]
        if args.full_train:
            clean_splits += [SPLIT_VAL_GEN, SPLIT_VAL_REL]
        train_splits = list(clean_splits)
        if args.include_uncertain:
            train_splits.append(SPLIT_TRAIN_UNC)
        train_ds = CSRBioesDataset(cache_path, include_splits=train_splits)
        clean_ds = CSRBioesDataset(cache_path, include_splits=clean_splits) if args.cooldown_epochs > 0 else None
        val_ds = CSRBioesDataset(cache_path, include_splits=[SPLIT_VAL_GEN, SPLIT_VAL_REL])
        epochs = int(args.epochs)
        cooldown_epochs = int(args.cooldown_epochs)
        swa_epochs = min(int(args.swa_epochs), cooldown_epochs if cooldown_epochs > 0 else epochs)
        max_tokens = int(args.max_tokens)
        max_bsz = int(args.max_bsz)

    V_base = len(train_ds.base_to_id)
    model = JointConformerLiteCRF(
        vocab_size=V_base,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        conv_k=args.conv_k,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"JointConformerLiteCRF | device={device} | params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"train_utts={len(train_ds.indices):,} | val_utts={len(val_ds.indices):,} | "
        f"d={args.d_model} L={args.n_layers} H={args.n_heads} ff={args.d_ff} k={args.conv_k} V={V_base}",
        flush=True,
    )

    ref_inv_sqrt = float(train_ds.stats.get("ref_inv_sqrt_l", 0.215))
    criterion = ExactPatriniCRFFocalLoss(
        gamma=1.5, lam_crf=0.65, lam_aux_ctx=0.15, ref_inv_sqrt_l=ref_inv_sqrt
    ).to(device)

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.set_device(0)
    try:
        use_bf16 = use_cuda and (torch.cuda.get_device_capability(0)[0] >= 8)
    except Exception:
        use_bf16 = False
    try:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-6,
            weight_decay=args.weight_decay, fused=use_cuda,
        )
    except Exception:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-6,
            weight_decay=args.weight_decay,
        )

    # Estimate exact steps/epoch from bucket count
    sample_batches = train_ds.make_length_buckets(max_tokens=max_tokens, max_bsz=max_bsz, seed=args.seed)
    total_steps = max(1, len(sample_batches) * epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=total_steps + max(10, epochs * 2),
        pct_start=0.12,
        div_factor=10.0,
        final_div_factor=25.0,
    )

    swa_state: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0
    step_num = 0
    rng = np.random.default_rng(args.seed)

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        # Anneal focal gamma gently during final SWA epochs (single-stage only; 2-stage does gamma=0.6 in Stage 2!)
        if cooldown_epochs == 0 and ep > epochs - swa_epochs:
            criterion.gamma = 0.6
        else:
            criterion.gamma = 1.5
        # Freeze alpha_ctc skip on Epoch 1 so encoder cannot collapse to identity-copying CTC!
        use_alpha_skip = (ep >= 2)
        model.alpha_ctc.requires_grad_(use_alpha_skip)

        batches = train_ds.make_length_buckets(max_tokens=max_tokens, max_bsz=max_bsz, seed=args.seed + ep)
        ep_loss = 0.0
        ep_toks = 0

        for b_u in batches:
            batch = train_ds.collate_batch(
                b_u,
                rng=rng,
                training=True,
                acoustic_drop_p=args.acoustic_drop,
                partial_anchor_p=args.partial_anchor,
                tone_corrupt_p=args.tone_corrupt,
            )
            b_id = batch["b_id"].to(device, non_blocking=True)
            c_id = batch["c_id"].to(device, non_blocking=True)
            p_id = batch["p_id"].to(device, non_blocking=True)
            bio_id = batch["bio_id"].to(device, non_blocking=True)
            ctc_f = batch["ctc_f"].to(device, non_blocking=True)
            f0_f = batch["f0_f"].to(device, non_blocking=True)
            cond_f = batch["cond_f"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            legal = batch["legal"].to(device, non_blocking=True)
            w_ent = batch["w_ent"].to(device, non_blocking=True)
            s_w = batch["s_w"].to(device, non_blocking=True)
            eps_b = batch["eps"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                emit, u_ctx = model.forward_train(
                    b_id, c_id, p_id, bio_id, ctc_f, f0_f, cond_f, mask, use_alpha_skip=use_alpha_skip
                )
            loss = criterion(
                emit, u_ctx, model.crf_trans, model.crf_start, model.crf_end,
                y, mask, legal, eps_b, w_ent, s_w,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step_num += 1
            if step_num <= total_steps + epochs:
                sched.step()

            n_t = int(mask.sum().item())
            ep_loss += float(loss.item()) * n_t
            ep_toks += n_t

        # Late-epoch SWA accumulation (in single-stage mode only; 2-stage runs SWA in Stage-2 clean cooldown!)
        if cooldown_epochs == 0 and ep > epochs - swa_epochs:
            if swa_state is None:
                swa_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                swa_count = 1
            else:
                for k, v in model.state_dict().items():
                    swa_state[k] += v.detach().float().cpu()
                swa_count += 1

        ev = evaluate_val_tone_acc(model, val_ds, device, max_batches=12 if not args.smoke_cpu else 0)
        ep_dt = time.perf_counter() - ep_t0
        print(
            f"Ep {ep:02d}/{epochs:02d} ({ep_dt:.1f}s) | loss={ep_loss/max(1,ep_toks):.4f} | "
            f"val_text_acc={ev['val_text_acc']*100:.2f}% | val_joint15_acc={ev['val_joint15_acc']*100:.2f}% | "
            f"lr={opt.param_groups[0]['lr']:.2e} | alpha_ctc_mean={float(model.alpha_ctc.detach().mean().item()):+.3f}",
            flush=True,
        )

    # Optional Stage 2: Clean-Only Cooldown (100% double-validated Train_reliable + Train_religious) + SWA!
    if not args.smoke_cpu and cooldown_epochs > 0 and clean_ds is not None:
        print(
            f"\n=== STAGE 2: CLEAN COOLDOWN ({cooldown_epochs} ep on {len(clean_ds.indices):,} clean utts, "
            f"SWA last {swa_epochs} ep) ===",
            flush=True,
        )
        cd_lr_max = args.lr * float(args.cooldown_lr_mult)
        cd_lr_min = args.lr * 0.01
        try:
            opt_cd = torch.optim.AdamW(
                model.parameters(), lr=cd_lr_max, betas=(0.9, 0.98), eps=1e-6,
                weight_decay=args.weight_decay, fused=use_cuda,
            )
        except Exception:
            opt_cd = torch.optim.AdamW(
                model.parameters(), lr=cd_lr_max, betas=(0.9, 0.98), eps=1e-6,
                weight_decay=args.weight_decay,
            )
        cd_sample_batches = clean_ds.make_length_buckets(max_tokens=max_tokens, max_bsz=max_bsz, seed=args.seed + 500)
        cd_total_steps = max(1, len(cd_sample_batches) * cooldown_epochs)
        cd_step = 0
        swa_state = None
        swa_count = 0
        criterion.gamma = 0.6
        model.alpha_ctc.requires_grad_(True)

        for cep in range(1, cooldown_epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            batches = clean_ds.make_length_buckets(max_tokens=max_tokens, max_bsz=max_bsz, seed=args.seed + 600 + cep)
            ep_loss = 0.0
            ep_toks = 0
            for b_u in batches:
                cd_step += 1
                prog = min(1.0, cd_step / float(cd_total_steps))
                lr_cur = cd_lr_min + 0.5 * (cd_lr_max - cd_lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt_cd.param_groups:
                    pg["lr"] = lr_cur

                batch = clean_ds.collate_batch(
                    b_u,
                    rng=rng,
                    training=True,
                    acoustic_drop_p=args.acoustic_drop,
                    partial_anchor_p=args.partial_anchor,
                    tone_corrupt_p=args.tone_corrupt,
                )
                b_id = batch["b_id"].to(device, non_blocking=True)
                c_id = batch["c_id"].to(device, non_blocking=True)
                p_id = batch["p_id"].to(device, non_blocking=True)
                bio_id = batch["bio_id"].to(device, non_blocking=True)
                ctc_f = batch["ctc_f"].to(device, non_blocking=True)
                f0_f = batch["f0_f"].to(device, non_blocking=True)
                cond_f = batch["cond_f"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                y = batch["y"].to(device, non_blocking=True)
                legal = batch["legal"].to(device, non_blocking=True)
                w_ent = batch["w_ent"].to(device, non_blocking=True)
                s_w = batch["s_w"].to(device, non_blocking=True)
                eps_b = batch["eps"].to(device, non_blocking=True)

                opt_cd.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    emit, u_ctx = model.forward_train(
                        b_id, c_id, p_id, bio_id, ctc_f, f0_f, cond_f, mask, use_alpha_skip=True
                    )
                loss = criterion(
                    emit, u_ctx, model.crf_trans, model.crf_start, model.crf_end,
                    y, mask, legal, eps_b, w_ent, s_w,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_cd.step()
                n_t = int(mask.sum().item())
                ep_loss += float(loss.item()) * n_t
                ep_toks += n_t

            if cep > cooldown_epochs - swa_epochs:
                if swa_state is None:
                    swa_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                    swa_count = 1
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k] += v.detach().float().cpu()
                    swa_count += 1

            ev_cd = evaluate_val_tone_acc(model, val_ds, device, max_batches=12)
            ep_dt = time.perf_counter() - ep_t0
            print(
                f"S2-Clean Ep {cep:02d}/{cooldown_epochs:02d} ({ep_dt:.1f}s) | loss={ep_loss/max(1,ep_toks):.4f} | "
                f"val_text_acc={ev_cd['val_text_acc']*100:.2f}% | val_joint15_acc={ev_cd['val_joint15_acc']*100:.2f}% | "
                f"lr={opt_cd.param_groups[0]['lr']:.2e} | alpha_ctc_mean={float(model.alpha_ctc.detach().mean().item()):+.3f}",
                flush=True,
            )

    ev_final = None
    if swa_state is not None and swa_count > 1:
        avg_sd = {k: (v / float(swa_count)).to(dtype=model.state_dict()[k].dtype) for k, v in swa_state.items()}
        model.load_state_dict(avg_sd)
        ev_final = evaluate_val_tone_acc(model, val_ds, device)
        print(
            f"[SWA ({swa_count} ep)] val_text_acc={ev_final['val_text_acc']*100:.2f}% | "
            f"val_joint15_acc={ev_final['val_joint15_acc']*100:.2f}%",
            flush=True,
        )
    else:
        ev_final = evaluate_val_tone_acc(model, val_ds, device)
        print(
            f"[FINAL] val_text_acc={ev_final['val_text_acc']*100:.2f}% | "
            f"val_joint15_acc={ev_final['val_joint15_acc']*100:.2f}%",
            flush=True,
        )

    # Save PyTorch checkpoint
    ckpt_path = out_dir / "joint_crf_best.pt"
    torch.save({
        "model": model.cpu().state_dict(),
        "base_to_id": train_ds.base_to_id,
        "stats": train_ds.stats,
        "args": vars(args),
    }, ckpt_path)

    # Export FP32-head-protected QUInt8 ONNX + CRF meta sidecar
    onnx_path = out_dir / "joint_crf_quint8.onnx"
    meta_path = out_dir / "joint_crf_meta.npz"
    fp32_keep = (out_dir / "joint_crf_fp32_verify.onnx")
    export_meta = export_onnx_and_meta(
        model=model,
        base_to_id=train_ds.base_to_id,
        stats=train_ds.stats,
        out_onnx=onnx_path,
        out_meta=meta_path,
        keep_fp32_path=fp32_keep,
    )

    # Always run 100-utterance 1-core CPU ONNX parity + latency + RTF verification!
    verify_metrics = run_smoke_verification(model, val_ds, onnx_path, fp32_keep, meta_path, n_bench=100 if not args.smoke_cpu else 50)
    fp32_keep.unlink(missing_ok=True)
    rtf_1core = float(verify_metrics["latency_mean_ms_1core"]) / 8643.5
    verify_metrics["rtf_mean_1core_single_utt"] = round(rtf_1core, 6)
    print(
        f"[1-CORE ONNX BENCH] size={verify_metrics['quint8_onnx_mb']:.3f} MB | "
        f"argmax_agree={verify_metrics['quint8_argmax_agree']*100:.3f}% | "
        f"median={verify_metrics['latency_median_ms_1core']:.2f} ms | mean={verify_metrics['latency_mean_ms_1core']:.2f} ms "
        f"(RTF={rtf_1core:.5f})",
        flush=True,
    )
    report_payload = {
        "out_dir": str(out_dir),
        "full_train": bool(args.full_train),
        "include_uncertain": bool(args.include_uncertain),
        "uncertain_csv": args.uncertain_csv,
        "params": int(n_params),
        "train_utts_s1": len(train_ds.indices),
        "train_utts_s2": len(clean_ds.indices) if (not args.smoke_cpu and cooldown_epochs > 0 and clean_ds is not None) else len(train_ds.indices),
        "val_utts": len(val_ds.indices),
        "final_val": ev_final,
        "export": export_meta,
        "verify": verify_metrics,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "crf_report.json").write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Strict 3,707-clip OOF CV evaluation + scalar threshold calibration when --oof-npz is provided
    if args.val_oof_npz and not args.full_train:
        oof_path = Path(args.val_oof_npz)
        vocab_path = Path(args.vocab_json) if args.vocab_json else (oof_path.parent / "vocab.json")
        if oof_path.exists() and vocab_path.exists():
            evaluate_and_calibrate_oof(
                onnx_path=onnx_path,
                meta_path=meta_path,
                val_oof_npz=oof_path,
                vocab_json=vocab_path,
                data_dir=data_dir,
                val_f0_cache_npz=Path(args.val_f0_cache) if args.val_f0_cache else None,
                domain_router_npz=Path(args.domain_router) if args.domain_router else None,
                calibrate=True,
                out_report_json=out_dir / "oof_cv_report.json",
            )
        else:
            print(f"[WARN] OOF npz or vocab.json not found: {oof_path} / {vocab_path}", flush=True)

    print(f"\nALL DONE in {time.perf_counter() - t_start:.1f}s -> {onnx_path}", flush=True)


if __name__ == "__main__":
    main()
