#!/usr/bin/env python
"""Frugal Tonal ASR Training Engine for Fongbe (G16 RTX 5060 bf16).

Supports:
  - Backbones:
      * omniasr_300m  (hf-audio/omniasr-ctc-300m-v2, Apache-2.0, pretrained on Fon)
      * omniasr_1b    (hf-audio/omniasr-ctc-1b-v2, Apache-2.0, GPU Teacher)
      * w2vbert_600m  (facebook/w2v-bert-2.0, MIT, 100% pure SSL Conformer, 50 Hz)
  - Optional layer pruning (--num-layers K) & stride-2 temporal downsampling (--stride2-after L)
  - Atomic Vowel+Tone 68-token CTC Head with exact pretrained Fon vector-arithmetic warm-start
  - Optional Zero-Init Speaker-Normalized Tonal F0 Physics Sidecar (--use-tonal-physics)
  - RTX 5060 native bf16 + gradient checkpointing + dynamic audio-seconds batching + EMA
  - Exact official Dual-Slice CV (`val_general` unseen voices + `val_religious` unseen book `1KI`)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"./.cache/huggingface")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SRC_DIR = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = SRC_DIR.parent / "data"
for p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tonal_tokenizer import (  # noqa: E402
    DIGIT_TO_MARK,
    build_atomic_vocab,
    ctc_greedy_decode,
    encode_atomic,
)
from tonal_physics import extract_tonal_physics, TONAL_FEAT_DIM  # noqa: E402
from eval_cv import evaluate_predictions, format_report, VAL_RELIGIOUS_BOOK  # noqa: E402


def build_hierarchical_maps(vocab: Dict[str, int]) -> Tuple[Dict[str, int], List[int], Dict[int, List[int]], List[int]]:
    """Build deterministic mappings from 68-token atomic vocab to:
      - base_vocab (~31 toneless segmental tokens for L12 InterCTC)
      - atom_to_base (len V list mapping atomic id -> base id)
      - tone_groups (unmarked vowel id -> all atomic ids sharing that base vowel, for Latent Softmax CTC)
      - atom_to_tone (len V list mapping vowel atomic id -> 1..5 tone class, 0 for blank/consonant)
    """
    base_tokens = {"[PAD]", "[UNK]", "|"}
    for tok in vocab:
        if tok not in base_tokens and len(tok) >= 1:
            base_tokens.add(tok[0])
    ordered_base = ["[PAD]", "[UNK]"] + sorted(t for t in base_tokens if t not in ("[PAD]", "[UNK]"))
    base_vocab = {t: i for i, t in enumerate(ordered_base)}

    V = len(vocab)
    atom_to_base = [0] * V
    atom_to_tone = [0] * V
    vowels = set("aeiouɛɔ")
    for tok, idx in vocab.items():
        if tok in ("[PAD]", "[UNK]", "|"):
            atom_to_base[idx] = base_vocab[tok]
            atom_to_tone[idx] = 0
        else:
            b = tok[0]
            d = tok[1:]
            atom_to_base[idx] = base_vocab.get(b, base_vocab["[UNK]"])
            if b in vowels:
                if d == "":
                    atom_to_tone[idx] = 1
                elif d == "1":
                    atom_to_tone[idx] = 2
                elif d == "2":
                    atom_to_tone[idx] = 3
                elif d == "3":
                    atom_to_tone[idx] = 4
                else:
                    atom_to_tone[idx] = 5
            else:
                atom_to_tone[idx] = 0

    tone_groups: Dict[int, List[int]] = {}
    for v in vowels:
        if v in vocab:
            u_id = vocab[v]
            grp = [idx for tok, idx in vocab.items() if tok not in ("[PAD]", "[UNK]", "|") and tok[0] == v]
            if len(grp) > 1:
                tone_groups[u_id] = sorted(grp)
    return base_vocab, atom_to_base, tone_groups, atom_to_tone


def apply_latent_softmax(log_probs: torch.Tensor, tone_groups: Dict[int, List[int]]) -> torch.Tensor:
    """Yusuyin et al. (arXiv:2608.01281) Latent Softmax CTC: marginalize unmarked vowels over all tone classes."""
    out = log_probs.clone()
    for u_id, grp in tone_groups.items():
        out[:, :, u_id] = torch.logsumexp(log_probs[:, :, grp], dim=-1).clamp(max=0.0)
    return out


def build_all_tone_groups(vocab: Dict[str, int]) -> Tuple[Dict[int, List[int]], List[int]]:
    """Build complete tone marginalization groups for ALL bases with tonal variants (vowels + m/n/z/ɖ)."""
    V = len(vocab)
    atom_to_unmarked = list(range(V))
    by_base: Dict[str, List[int]] = {}
    for tok, idx in vocab.items():
        if tok in ("[PAD]", "[UNK]", "|"):
            continue
        b = tok[0]
        by_base.setdefault(b, []).append(idx)
    all_groups: Dict[int, List[int]] = {}
    for b, ids in by_base.items():
        if len(ids) > 1 and b in vocab:
            u_id = vocab[b]
            all_groups[u_id] = sorted(ids)
            for idx in ids:
                atom_to_unmarked[idx] = u_id
    return all_groups, atom_to_unmarked


def compute_adjacent_tone_smooth_loss(
    lp: torch.Tensor,
    tone_groups: Dict[int, List[int]],
    out_lens: torch.Tensor,
    is_unc: torch.Tensor,
) -> torch.Tensor:
    """Adjacent-frame tone consistency regularizer on uncertain clips: prevents mid-vowel a1->a0 doubling inside wildcards."""
    if not bool(is_unc.any().item()) or lp.shape[0] < 2:
        return lp.new_zeros((), dtype=torch.float32)
    T, B, _ = lp.shape
    probs = lp.exp()  # (T, B, V)
    valid_pair = (
        (torch.arange(1, T, device=lp.device).unsqueeze(1) < out_lens.unsqueeze(0))
        & is_unc.unsqueeze(0)
    ).float()  # (T-1, B)
    denom = valid_pair.sum().clamp(min=1.0)
    reg = lp.new_zeros((), dtype=torch.float32)
    for _u_id, grp in tone_groups.items():
        if len(grp) < 2:
            continue
        p_g = probs[:, :, grp]  # (T, B, G)
        mass = p_g.sum(dim=-1, keepdim=True)  # (T, B, 1)
        p_cond = p_g / mass.clamp(min=1e-5)
        w_pair = (mass[:-1, :, 0] * mass[1:, :, 0]) * valid_pair
        diff = (p_cond[1:] - p_cond[:-1]).abs().sum(dim=-1) * 0.5  # TV distance in [0, 1]
        reg = reg + (w_pair * diff).sum() / denom
    return reg


class TonalPhysicsResidual(nn.Module):
    """Legacy 6-ch zero-init residual kept for M1/M2 checkpoint compatibility."""

    def __init__(self, d_model: int, in_ch: int = 6, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tonal_feats: torch.Tensor, target_len: int) -> torch.Tensor:
        x = tonal_feats.transpose(1, 2)
        if x.shape[-1] != target_len:
            x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return self.proj(self.net(x).transpose(1, 2))


def _build_w2vbert_attention_mask(
    enc_config: Any,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Build Wav2Vec2Bert 4D attention mask compatibly across transformers 4.x and 5.x."""
    if attention_mask is None:
        return None
    from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as _w2v_mod

    if hasattr(_w2v_mod, "create_bidirectional_mask"):
        return _w2v_mod.create_bidirectional_mask(
            config=enc_config, inputs_embeds=hidden_states, attention_mask=attention_mask
        )
    attn_4d = 1.0 - attention_mask[:, None, None, :].to(dtype=hidden_states.dtype)
    attn_4d = attn_4d * torch.finfo(hidden_states.dtype).min
    return attn_4d.expand(attn_4d.shape[0], 1, attn_4d.shape[-1], attn_4d.shape[-1])


class VoicingGatedTonalFiLM(nn.Module):
    """Zero-initialized Multi-Scale (k=3,5,9 -> 60-180ms) Voicing-Gated FiLM + Residual pitch injector.

    Injected at L0 & L8 so Transformer/Conformer self-attention jointly attends over
    (phoneme, local declination-free F0, voicing).
    Exact identity at step 0 (`proj=0` OR `zero_gate=True` with `gate_alpha=0.0` + small non-zero `proj`
    so Step 0 has zero warm-start shock and Step 1 has non-zero gradient!), 100% opset-17 ONNX exportable.
    """

    def __init__(self, d_model: int, in_ch: int = TONAL_FEAT_DIM, hidden: int = 128, zero_gate: bool = False):
        super().__init__()
        self.c3 = nn.Conv1d(in_ch, hidden // 2, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_ch, hidden // 2, kernel_size=5, padding=2)
        self.c9 = nn.Conv1d(in_ch, hidden // 2, kernel_size=9, padding=4)
        self.mix = nn.Sequential(
            nn.Conv1d((hidden // 2) * 3, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden, d_model * 2)
        self.zero_gate = bool(zero_gate)
        if self.zero_gate:
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.proj.bias)
            self.gate_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            self.register_parameter("gate_alpha", None)

    def forward(
        self,
        h: torch.Tensor,
        tonal_feats: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_len = h.shape[1]
        x = tonal_feats.transpose(1, 2)  # (B, C, T_f0)
        if x.shape[-1] != target_len:
            x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        vm = valid_mask.bool().unsqueeze(1) if valid_mask is not None else None
        if vm is not None:
            x = x.masked_fill(~vm, 0.0)
        v_gate = x[:, 4:5, :].transpose(1, 2).clamp(0.0, 1.0)  # continuous Kaldi POV in [0,1]
        ms = torch.cat([F.gelu(self.c3(x)), F.gelu(self.c5(x)), F.gelu(self.c9(x))], dim=1)
        if vm is not None:
            # Stops Conv1d bias bleed across padding boundary (exact B=1 vs batched parity)!
            h_mix = self.mix[1](self.mix[0](ms)).masked_fill(~vm, 0.0)
            feat = self.mix[3](self.mix[2](h_mix)).transpose(1, 2)
        else:
            feat = self.mix(ms).transpose(1, 2)
        gamma, beta = self.proj(feat).chunk(2, dim=-1)
        delta = h * (0.5 * v_gate * torch.tanh(gamma)) + beta
        if self.gate_alpha is not None:
            return h + torch.tanh(self.gate_alpha).to(dtype=h.dtype) * delta
        return h + delta


class FongbeCTCModel(nn.Module):
    """Unified Tonal CTC wrapper supporting OmniASR (raw wav) & w2v-bert-2.0 (mel),
    DONDO evenly-spaced pruning, L0+L8 Voicing-Gated Tonal FiLM, SUPERB Weighted Layer Sum,
    3-Tier Hierarchical InterCTC (L12 base + L18 atomic + Tone Aux), Zero-Init SC-CTC, and CR-CTC."""

    def __init__(
        self,
        arch: str,
        vocab: Dict[str, int],
        num_layers: Optional[int] = None,
        stride2_after: int = -1,
        use_tonal_physics: bool = True,
        pretrained_id: Optional[str] = None,
        freeze_feature_extractor: bool = True,
        freeze_bottom_layers: int = 0,
        layerdrop: float = 0.0,
        use_wls: bool = False,
        use_inter_ctc: bool = False,
        use_sc_ctc: bool = False,
        base_vocab_size: int = 32,
        apply_spec_augment: bool = False,
        mask_time_prob: float = 0.05,
        mask_time_length: int = 6,
        mask_feature_prob: float = 0.04,
        mask_feature_length: int = 10,
        tonal_in_loop: bool = True,
        mid_inject_idx_override: Optional[int] = None,
        config_override: Optional[Any] = None,
    ):
        super().__init__()
        self.arch = arch
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.use_tonal_physics = use_tonal_physics
        self.stride2_after = stride2_after
        self.freeze_bottom_layers = freeze_bottom_layers
        self.use_wls = use_wls
        self.use_inter_ctc = use_inter_ctc
        self.use_sc_ctc = use_sc_ctc
        self.apply_spec_augment = bool(apply_spec_augment)
        self.tonal_in_loop = bool(tonal_in_loop) if arch == "w2vbert_600m" else True

        if arch in ("omniasr_300m", "omniasr_1b", "omniasr_3b"):
            from transformers import OmniASRForCTC, AutoTokenizer
            _id_map = {
                "omniasr_300m": "hf-audio/omniasr-ctc-300m-v2",
                "omniasr_1b": "hf-audio/omniasr-ctc-1b-v2",
                "omniasr_3b": "hf-audio/omniasr-ctc-3b-v2",
            }
            model_id = pretrained_id or _id_map[arch]
            base = OmniASRForCTC.from_pretrained(model_id, use_kernels=False)
            old_head = base.ctc_head
            old_w = old_head.weight.detach().clone()
            old_b = old_head.bias.detach().clone() if old_head.bias is not None else None
            old_blank_id = int(getattr(base.config, "blank_token_id", getattr(base.config, "pad_token_id", 0)))
            tok = AutoTokenizer.from_pretrained(model_id)
            old_vocab = tok.get_vocab()

            self.encoder = base.model.audio_tower
            self.encoder.layerdrop = float(layerdrop)
            self.d_model = old_w.shape[1]
            self.input_mode = "raw"

            # DONDO-nanos evenly-spaced layer pruning (preserves mid-layer tonal representations!)
            enc_layers = self.encoder.layers
            if num_layers is not None and num_layers < len(enc_layers):
                keep_idx = np.linspace(0, len(enc_layers) - 1, num_layers).round().astype(int).tolist()
                self.encoder.layers = nn.ModuleList([enc_layers[i] for i in keep_idx])
                self.encoder.config.num_hidden_layers = num_layers

            if freeze_feature_extractor and hasattr(self.encoder, "subsampling"):
                for p in self.encoder.subsampling.parameters():
                    p.requires_grad = False
                if freeze_bottom_layers > 0:
                    if hasattr(self.encoder, "encode_positions"):
                        for p in self.encoder.encode_positions.parameters():
                            p.requires_grad = False
                    for li in range(min(freeze_bottom_layers, len(self.encoder.layers))):
                        for p in self.encoder.layers[li].parameters():
                            p.requires_grad = False

            if stride2_after >= 0:
                self.down = nn.Sequential(
                    nn.Conv1d(self.d_model, self.d_model, kernel_size=3, stride=2, padding=1, groups=self.d_model),
                    nn.Conv1d(self.d_model, self.d_model, kernel_size=1),
                    nn.GELU(),
                )
            else:
                self.down = None

            self.dropout = nn.Dropout(0.1)
            self.lm_head = nn.Linear(self.d_model, self.vocab_size)
            self._warmstart_head_from_omniasr(old_w, old_b, old_vocab, old_blank_id)

        elif arch == "w2vbert_600m":
            from transformers import Wav2Vec2BertModel, Wav2Vec2BertConfig
            model_id = pretrained_id or "facebook/w2v-bert-2.0"
            cfg = copy.deepcopy(config_override) if config_override is not None else Wav2Vec2BertConfig.from_pretrained(model_id)
            cfg.attention_dropout = 0.05
            cfg.hidden_dropout = 0.05
            cfg.feat_proj_dropout = 0.0
            # Bug #1 fix: cached facebook/w2v-bert-2.0 config.json ships apply_spec_augment=False!
            # Keep mask_*_prob > 0 so masked_spec_embed always exists for checkpoint parity, and gate
            # masking cleanly via cfg.apply_spec_augment = bool(apply_spec_augment) (auto-off in eval!).
            cfg.apply_spec_augment = bool(apply_spec_augment)
            cfg.mask_time_prob = max(float(mask_time_prob), 1e-4 if not apply_spec_augment else float(mask_time_prob))
            cfg.mask_time_length = max(1, int(mask_time_length))
            cfg.mask_time_min_masks = 2
            cfg.mask_feature_prob = float(mask_feature_prob)
            cfg.mask_feature_length = max(1, int(mask_feature_length))
            cfg.mask_feature_min_masks = 0
            cfg.layerdrop = float(layerdrop)
            if config_override is not None:
                base = Wav2Vec2BertModel(cfg)
            else:
                try:
                    base = Wav2Vec2BertModel.from_pretrained(model_id, config=cfg, use_kernels=False)
                except TypeError:
                    base = Wav2Vec2BertModel.from_pretrained(model_id, config=cfg)
            if num_layers is not None and num_layers < len(base.encoder.layers):
                keep_idx = np.linspace(0, len(base.encoder.layers) - 1, num_layers).round().astype(int).tolist()
                base.encoder.layers = nn.ModuleList([base.encoder.layers[i] for i in keep_idx])
                base.config.num_hidden_layers = num_layers
            if freeze_bottom_layers > 0:
                if hasattr(base, "feature_projection"):
                    for p in base.feature_projection.parameters():
                        p.requires_grad = False
                # When bottom layers are frozen, detach masked_spec_embed so SpecAugment stays 100% active
                # without forcing an expensive 2GB backward graph through frozen L0..L(K-1) layers!
                if hasattr(base, "masked_spec_embed") and isinstance(base.masked_spec_embed, nn.Parameter):
                    base.masked_spec_embed.requires_grad = False
                if hasattr(base, "encoder") and hasattr(base.encoder, "embed_positions") and base.encoder.embed_positions is not None:
                    for p in base.encoder.embed_positions.parameters():
                        p.requires_grad = False
                for li in range(min(freeze_bottom_layers, len(base.encoder.layers))):
                    for p in base.encoder.layers[li].parameters():
                        p.requires_grad = False
            self.encoder = base
            self.d_model = cfg.hidden_size
            self.input_mode = "mel"
            self.down = None
            self.dropout = nn.Dropout(0.1)
            self.lm_head = nn.Linear(self.d_model, self.vocab_size)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        n_L = len(self._get_encoder_layers())
        default_mid = max(1, n_L // 3)        # L8 in 24L (L4 in 12L)
        if mid_inject_idx_override is not None and 0 <= int(mid_inject_idx_override) < n_L:
            self.mid_inject_idx = int(mid_inject_idx_override)
        elif freeze_bottom_layers > default_mid and freeze_bottom_layers < n_L - 1:
            # B2-2 / B1-3 fix: shift mid tonal injection to first unfrozen layer so tonal_mid trains instead of staying frozen at 0.0!
            self.mid_inject_idx = int(freeze_bottom_layers)
        else:
            self.mid_inject_idx = default_mid
        self.inter_base_idx = max(2, n_L // 2 - 1)    # L12 (idx 11) in 24L
        self.inter_atom_idx = max(3, (3 * n_L) // 4 - 1)  # L18 (idx 17) in 24L
        # Keep WLS taps pinned to default_mid-1 so 5-tap wls_logits stays 100% checkpoint-compatible!
        self.wls_taps = sorted(set([default_mid - 1, self.inter_base_idx, max(0, (2 * n_L) // 3 - 1), max(0, (5 * n_L) // 6 - 1), n_L - 1]))
        self.protected_layers = set(self.wls_taps) | set(range(min(6, n_L))) | {self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, n_L - 1}

        # Multi-depth Voicing-Gated Tonal FiLM:
        #   - On OmniASR (`raw`): L0 + Mid L8 in-loop.
        #   - On w2v-BERT-2.0 (`mel`): zero-gated (alpha=0.0) Pre-L0 (`tonal_pre_l0`) + Mid-L8 (`tonal_mid`)
        #     PLUS post-encoder `tonal_l0` kept intact for exact 0.0 Step-0 warm-start from legacy T2/T2v2!
        if self.arch == "w2vbert_600m":
            self.tonal_pre_l0 = VoicingGatedTonalFiLM(self.d_model, in_ch=TONAL_FEAT_DIM, zero_gate=True) if (use_tonal_physics and self.tonal_in_loop) else None
            if self.tonal_pre_l0 is not None and freeze_bottom_layers > 0:
                for p in self.tonal_pre_l0.parameters():
                    p.requires_grad = False
                print(
                    f"[WARN B2-2] freeze_bottom_layers={freeze_bottom_layers} > 0 froze tonal_pre_l0 "
                    f"(gate_alpha=0.0 will NOT train; use freeze_bottom_layers=0 to train tonal_pre_l0).",
                    flush=True,
                )
            self.tonal_l0 = VoicingGatedTonalFiLM(self.d_model, in_ch=TONAL_FEAT_DIM, zero_gate=False) if use_tonal_physics else None
            self.tonal_mid = VoicingGatedTonalFiLM(self.d_model, in_ch=TONAL_FEAT_DIM, zero_gate=self.tonal_in_loop) if use_tonal_physics else None
            if self.tonal_mid is not None and freeze_bottom_layers > self.mid_inject_idx:
                for p in self.tonal_mid.parameters():
                    p.requires_grad = False
                print(
                    f"[WARN B2-2] freeze_bottom_layers={freeze_bottom_layers} > mid_inject_idx={self.mid_inject_idx} "
                    f"froze tonal_mid (gate_alpha will NOT update!).",
                    flush=True,
                )
        else:
            self.tonal_pre_l0 = None
            self.tonal_l0 = VoicingGatedTonalFiLM(self.d_model, in_ch=TONAL_FEAT_DIM) if use_tonal_physics else None
            self.tonal_mid = VoicingGatedTonalFiLM(self.d_model, in_ch=TONAL_FEAT_DIM) if use_tonal_physics else None

        # SUPERB Learnable Weighted Layer Sum (init to ~99.9% final layer -> exact step-0 warm-start!)
        if use_wls:
            init_w = [-4.0] * (len(self.wls_taps) - 1) + [4.0]
            self.wls_logits = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        else:
            self.wls_logits = None

        # Hierarchical InterCTC heads (DECOUPLED from lm_head to prevent gn_head=26 resume shock! Dropped at export!)
        self.inter12_base_head = nn.Linear(self.d_model, base_vocab_size) if use_inter_ctc else None
        self.inter18_atom_head = copy.deepcopy(self.lm_head) if use_inter_ctc else None
        self.tone_aux_head = nn.Linear(self.d_model, 6)  # 0=blank, 1=unmarked_v, 2=high, 3=low, 4=rising, 5=rare

        # Zero-Init Self-Conditioned CTC projection at L18 (breaks CTC conditional independence; +0.07MB ONNX)
        if use_sc_ctc:
            self.sc18_proj = nn.Linear(self.vocab_size, self.d_model)
            nn.init.zeros_(self.sc18_proj.weight)
            nn.init.zeros_(self.sc18_proj.bias)
        else:
            self.sc18_proj = None

    def _get_encoder_layers(self):
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layers"):
            return self.encoder.encoder.layers
        if hasattr(self.encoder, "layers"):
            return self.encoder.layers
        raise RuntimeError(f"Cannot find layers on {type(self.encoder)}")

    def _set_encoder_layers(self, new_layers: nn.ModuleList):
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layers"):
            self.encoder.encoder.layers = new_layers
        elif hasattr(self.encoder, "layers"):
            self.encoder.layers = new_layers
        else:
            raise RuntimeError(f"Cannot set layers on {type(self.encoder)}")

    def _warmstart_head_from_omniasr(self, old_w: torch.Tensor, old_b: Optional[torch.Tensor], old_vocab: Dict[str, int], old_pad_id: int):
        """Copy pretrained Fon logit rows + tone-shift vector arithmetic for ɔ1/ɛ1/ɔ3/ɛ3!"""
        with torch.no_grad():
            # Compute average tone shift vectors across Latin vowels present in OmniASR vocab
            tone_shifts: Dict[str, torch.Tensor] = {}
            tone_b_shifts: Dict[str, float] = {}
            for d, mark in DIGIT_TO_MARK.items():
                w_diffs, b_diffs = [], []
                for v in "aeiou":
                    nfc = unicodedata.normalize("NFC", v + mark)
                    if v in old_vocab and nfc in old_vocab:
                        w_diffs.append(old_w[old_vocab[nfc]] - old_w[old_vocab[v]])
                        if old_b is not None:
                            b_diffs.append(float(old_b[old_vocab[nfc]] - old_b[old_vocab[v]]))
                if w_diffs:
                    tone_shifts[d] = torch.stack(w_diffs).mean(dim=0)
                    tone_b_shifts[d] = float(np.mean(b_diffs)) if b_diffs else 0.0

            hits_exact, hits_arith = 0, 0
            for tok, idx in self.vocab.items():
                if tok == "[PAD]":
                    src_id = old_pad_id
                    self.lm_head.weight[idx].copy_(old_w[src_id])
                    if old_b is not None:
                        self.lm_head.bias[idx].copy_(old_b[src_id])
                    hits_exact += 1
                elif tok == "|":
                    src_id = old_vocab.get(" ", None)
                    if src_id is not None:
                        self.lm_head.weight[idx].copy_(old_w[src_id])
                        if old_b is not None:
                            self.lm_head.bias[idx].copy_(old_b[src_id])
                        hits_exact += 1
                elif tok == "[UNK]":
                    src_id = old_vocab.get("<unk>", None)
                    if src_id is not None:
                        self.lm_head.weight[idx].copy_(old_w[src_id])
                        if old_b is not None:
                            self.lm_head.bias[idx].copy_(old_b[src_id])
                else:
                    base_c = tok[0]
                    digit = tok[1:] if len(tok) > 1 else ""
                    nfc = unicodedata.normalize("NFC", base_c + DIGIT_TO_MARK.get(digit, "")) if digit else base_c
                    if nfc in old_vocab:
                        src_id = old_vocab[nfc]
                        self.lm_head.weight[idx].copy_(old_w[src_id])
                        if old_b is not None:
                            self.lm_head.bias[idx].copy_(old_b[src_id])
                        hits_exact += 1
                    elif base_c in old_vocab and digit in tone_shifts:
                        self.lm_head.weight[idx].copy_(old_w[old_vocab[base_c]] + tone_shifts[digit])
                        if old_b is not None:
                            self.lm_head.bias[idx].fill_(float(old_b[old_vocab[base_c]]) + tone_b_shifts[digit])
                        hits_arith += 1
            print(f"[WarmStart] Head initialized from OmniASR: {hits_exact} exact + {hits_arith} tone-arithmetic / {self.vocab_size} tokens")

    def enable_gradient_checkpointing(self):
        self._grad_ckpt = True
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.encoder.gradient_checkpointing_enable()
        # Disable checkpointing on frozen bottom layers so they run with zero autograd graph / zero recompute;
        # keep checkpointing active on unfrozen top layers to stay well under 8 GB VRAM.
        if self.freeze_bottom_layers > 0:
            enc_layers = self._get_encoder_layers()
            for li in range(min(self.freeze_bottom_layers, len(enc_layers))):
                if hasattr(enc_layers[li], "gradient_checkpointing"):
                    enc_layers[li].gradient_checkpointing = False

    def _spec_augment(self, h: torch.Tensor, heavy: bool = False) -> torch.Tensor:
        """Tone-safe short-span SpecAugment (Kim ICASSP 2026 + Yao CR-CTC ICLR 2025).

        Uses short 2-6 frame (40-120ms) masks so 150-180ms Fongbe lexical tone nuclei survive
        while masking ~22-30% of frames under CR-CTC heavy mode.
        """
        out = h.clone()
        B, T, D = out.shape
        if T > 16:
            n_t = max(4, min(14, int(T * (0.06 if heavy else 0.035))))
            max_w = 6 if heavy else 5
            for b in range(B):
                for _ in range(n_t):
                    w = random.randint(2, min(max_w, max(2, T // 4)))
                    s = random.randint(0, T - w)
                    out[b, s : s + w, :] = 0.0
        elif heavy and T >= 3:
            for b in range(B):
                s = random.randint(0, T - 1)
                out[b, s : s + 1, :] = 0.0
        n_c = 2 if heavy else 1
        c_w = min(64 if heavy else 32, max(1, D // 4))
        if D > c_w:
            for b in range(B):
                for _ in range(n_c):
                    c = random.randint(0, D - c_w)
                    out[b, :, c : c + c_w] = 0.0
        return out

    def _mask_hidden_states_cr_pair(
        self,
        h_fp: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate two genuinely distinct CR-CTC SpecAugment views with boosted dual-view mask probs."""
        orig_mtp = getattr(self.encoder.config, "mask_time_prob", 0.05)
        orig_mfp = getattr(self.encoder.config, "mask_feature_prob", 0.04)
        try:
            self.encoder.config.mask_time_prob = max(0.15, float(orig_mtp))
            self.encoder.config.mask_feature_prob = max(0.10, float(orig_mfp))
            h_a = self.encoder._mask_hidden_states(h_fp.clone(), attention_mask=attention_mask)
            h_b = self.encoder._mask_hidden_states(h_fp.clone(), attention_mask=attention_mask)
            return h_a, h_b
        finally:
            self.encoder.config.mask_time_prob = orig_mtp
            self.encoder.config.mask_feature_prob = orig_mfp

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        tonal_feats: Optional[torch.Tensor] = None,
        cr_dual_view: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux: Dict[str, torch.Tensor] = {}
        if self.input_mode == "raw":
            x_in = inputs.unsqueeze(1) if inputs.ndim == 2 else inputs
            if self.down is None and attention_mask is None and not self.training:
                # Ultra-clean ONNX-exportable fast path (ZERO create_bidirectional_mask bloat!)
                h = self.encoder.subsampling(x_in)
                h = self.encoder.encode_positions(h)
                if self.tonal_l0 is not None and tonal_feats is not None:
                    h = self.tonal_l0(h, tonal_feats)
                tapped: List[torch.Tensor] = []
                for li, layer in enumerate(self.encoder.layers):
                    if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                        h = self.tonal_mid(h, tonal_feats)
                    h = layer(h, attention_mask=None)
                    if li == self.inter_atom_idx and self.sc18_proj is not None:
                        z18 = self.lm_head(self.encoder.layer_norm(h))
                        h = h + self.sc18_proj(F.softmax(z18, dim=-1))
                    if self.wls_logits is not None and li in self.wls_taps:
                        tapped.append(h)
                if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
                    w = F.softmax(self.wls_logits, dim=0)
                    h_mix = tapped[0] * w[0]
                    for ti in range(1, len(tapped)):
                        h_mix = h_mix + tapped[ti] * w[ti]
                    h = self.encoder.layer_norm(h_mix)
                else:
                    h = self.encoder.layer_norm(h)
            elif self.down is None:
                from transformers.masking_utils import create_bidirectional_mask
                n_frozen = self.freeze_bottom_layers if self.freeze_bottom_layers > 0 else 0
                with torch.no_grad():
                    h = self.encoder.subsampling(x_in)
                    out_mask = None
                    if attention_mask is not None:
                        out_mask = self.encoder._get_output_attention_mask(attention_mask, target_length=h.shape[1]).to(h.device)
                        h = h.masked_fill(~out_mask[..., None], 0.0)
                    attn_m = create_bidirectional_mask(config=self.encoder.config, inputs_embeds=h, attention_mask=out_mask)
                    if n_frozen > 0:
                        h = self.encoder.encode_positions(h)
                        if self.tonal_l0 is not None and tonal_feats is not None:
                            h = self.tonal_l0(h, tonal_feats)
                        for li in range(n_frozen):
                            h = self.encoder.layers[li](h, attention_mask=attn_m)
                h = h.detach()
                tf_run = tonal_feats
                if self.training:
                    if cr_dual_view:
                        h = torch.cat([self._spec_augment(h, heavy=True), self._spec_augment(h, heavy=True)], dim=0)
                        if attn_m is not None:
                            attn_m = torch.cat([attn_m, attn_m], dim=0)
                        if tf_run is not None:
                            tf_run = torch.cat([tf_run, tf_run], dim=0)
                    else:
                        h = self._spec_augment(h, heavy=False)
                if n_frozen == 0:
                    h = self.encoder.encode_positions(h)
                    if self.tonal_l0 is not None and tf_run is not None:
                        h = self.tonal_l0(h, tf_run)
                if self.training and not h.requires_grad:
                    h = h.requires_grad_(True)
                tapped = []
                for li in range(n_frozen, len(self.encoder.layers)):
                    layer = self.encoder.layers[li]
                    if li == self.mid_inject_idx and self.tonal_mid is not None and tf_run is not None:
                        h = self.tonal_mid(h, tf_run)
                    ld = getattr(self.encoder, "layerdrop", 0.0)
                    if self.training and ld > 0.0 and (li not in self.protected_layers) and random.random() < ld:
                        continue
                    ckpt_this = (li % 4 != 3) if len(self.encoder.layers) >= 36 else (li % 2 == 0)
                    if getattr(self, "_grad_ckpt", False) and self.training and ckpt_this:
                        h = torch.utils.checkpoint.checkpoint(
                            lambda x, m=attn_m, lyr=layer: lyr(x, attention_mask=m), h, use_reentrant=False
                        )
                    else:
                        h = layer(h, attention_mask=attn_m)
                    if li == self.inter_base_idx and self.inter12_base_head is not None and self.training:
                        aux["inter12_base"] = self.inter12_base_head(self.dropout(h))
                    if li == self.inter_atom_idx:
                        if self.use_inter_ctc or self.sc18_proj is not None:
                            h18_n = self.encoder.layer_norm(h)
                            if self.use_inter_ctc and self.training and self.inter18_atom_head is not None:
                                z18 = self.inter18_atom_head(self.dropout(h18_n))
                                aux["inter18_atom"] = z18
                                aux["tone_aux"] = self.tone_aux_head(self.dropout(h))
                            if self.sc18_proj is not None:
                                z18_sc = self.lm_head(h18_n).detach()
                                h = h + self.sc18_proj(F.softmax(z18_sc, dim=-1))
                    if self.wls_logits is not None and li in self.wls_taps:
                        tapped.append(h)
                if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
                    w = F.softmax(self.wls_logits, dim=0)
                    h_mix = tapped[0] * w[0]
                    for ti in range(1, len(tapped)):
                        h_mix = h_mix + tapped[ti] * w[ti]
                    h = self.encoder.layer_norm(h_mix)
                else:
                    h = self.encoder.layer_norm(h)
            else:
                from transformers.masking_utils import create_bidirectional_mask
                h = self.encoder.subsampling(x_in)
                out_mask = None
                if attention_mask is not None:
                    out_mask = self.encoder._get_output_attention_mask(attention_mask, target_length=h.shape[1]).to(h.device)
                    h = h.masked_fill(~out_mask[..., None], 0.0)
                attn_m = create_bidirectional_mask(config=self.encoder.config, inputs_embeds=h, attention_mask=out_mask)
                h = self.encoder.encode_positions(h)
                if self.tonal_l0 is not None and tonal_feats is not None:
                    h = self.tonal_l0(h, tonal_feats)
                for li, layer in enumerate(self.encoder.layers):
                    h = layer(h, attention_mask=attn_m)
                    if li == self.stride2_after:
                        h = self.down(h.transpose(1, 2)).transpose(1, 2)
                        if out_mask is not None:
                            out_mask = F.max_pool1d(out_mask.float().unsqueeze(1), kernel_size=3, stride=2, padding=1).squeeze(1) > 0.5
                            out_mask = out_mask[:, : h.shape[1]]
                            h = h.masked_fill(~out_mask[..., None], 0.0)
                            attn_m = create_bidirectional_mask(config=self.encoder.config, inputs_embeds=h, attention_mask=out_mask)
                h = self.encoder.layer_norm(h)
        else:
            # [T2V3-2XT4-PATCH:mel_cr_forward]
            _mask_len = max(1, int(getattr(self.encoder.config, "mask_time_length", 1)))
            _min_valid = int(attention_mask.sum(-1).min().item()) if attention_mask is not None else int(inputs.shape[1])
            _can_hf_sa = bool(getattr(self.encoder.config, "apply_spec_augment", False)) and self.training and (_min_valid > _mask_len)
            if not self.tonal_in_loop:
                need_hs = (self.wls_logits is not None) or (self.use_inter_ctc and self.training)
                if cr_dual_view and self.training:
                    inp_run = torch.cat([inputs, inputs], dim=0)
                    mask_run = torch.cat([attention_mask, attention_mask], dim=0) if attention_mask is not None else None
                    tf_run = torch.cat([tonal_feats, tonal_feats], dim=0) if tonal_feats is not None else None
                else:
                    inp_run = inputs
                    mask_run = attention_mask
                    tf_run = tonal_feats
                orig_apply_sa = getattr(self.encoder.config, "apply_spec_augment", False)
                orig_mtp = getattr(self.encoder.config, "mask_time_prob", 0.05)
                orig_mfp = getattr(self.encoder.config, "mask_feature_prob", 0.04)
                short_clip = not _can_hf_sa
                if orig_apply_sa and self.training and short_clip:
                    self.encoder.config.apply_spec_augment = False
                elif cr_dual_view and self.training and _can_hf_sa:
                    self.encoder.config.mask_time_prob = max(0.15, float(orig_mtp))
                    self.encoder.config.mask_feature_prob = max(0.10, float(orig_mfp))
                try:
                    out = self.encoder(input_features=inp_run, attention_mask=mask_run, output_hidden_states=need_hs)
                finally:
                    self.encoder.config.apply_spec_augment = orig_apply_sa
                    self.encoder.config.mask_time_prob = orig_mtp
                    self.encoder.config.mask_feature_prob = orig_mfp
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                if need_hs and getattr(out, "hidden_states", None) is not None:
                    hs = out.hidden_states  # tuple of (N_layers + 1) tensors: [emb, layer0, ..., layer_{N-1}]
                    if self.use_inter_ctc and self.training:
                        if self.inter12_base_head is not None and (self.inter_base_idx + 1) < len(hs):
                            aux["inter12_base"] = self.inter12_base_head(self.dropout(hs[self.inter_base_idx + 1]))
                        if self.inter18_atom_head is not None and (self.inter_atom_idx + 1) < len(hs):
                            h18 = hs[self.inter_atom_idx + 1]
                            aux["inter18_atom"] = self.inter18_atom_head(self.dropout(h18))
                            aux["tone_aux"] = self.tone_aux_head(self.dropout(h18))
                    if self.wls_logits is not None:
                        tapped = [hs[ti + 1] for ti in self.wls_taps if (ti + 1) < len(hs)]
                        if len(tapped) == len(self.wls_taps):
                            w = F.softmax(self.wls_logits, dim=0)
                            h = sum(tapped[k] * w[k] for k in range(len(tapped)))
                # Apply short-clip CR-CTC fallback SpecAugment AFTER WLS mix so WLS never overwrites view A/B!
                if cr_dual_view and self.training and not _can_hf_sa:
                    _B = inputs.shape[0]
                    h = torch.cat([self._spec_augment(h[:_B], heavy=True), self._spec_augment(h[_B:], heavy=True)], dim=0)
                if self.tonal_l0 is not None and tf_run is not None:
                    h = self.tonal_l0(h, tf_run, valid_mask=mask_run if getattr(self.encoder, "adapter", None) is None else None)
            else:
                # True Pre-L0 + Mid-L8 gated residual 50Hz tonal injection (with real HF SpecAugment + CR-CTC dual view!)
                enc = self.encoder.encoder
                _frozen_k = int(self.freeze_bottom_layers) if self.freeze_bottom_layers > 0 else 0
                if _frozen_k > 0:
                    with torch.no_grad():
                        h_fp, _ = self.encoder.feature_projection(inputs)
                    if cr_dual_view and self.training:
                        if _can_hf_sa:
                            h_a, h_b = self._mask_hidden_states_cr_pair(h_fp, attention_mask=attention_mask)
                        else:
                            h_a = self._spec_augment(h_fp, heavy=True)
                            h_b = self._spec_augment(h_fp, heavy=True)
                        hidden_states = torch.cat([h_a, h_b], dim=0)
                        attn_run = torch.cat([attention_mask, attention_mask], dim=0) if attention_mask is not None else None
                        tf_run = torch.cat([tonal_feats, tonal_feats], dim=0) if tonal_feats is not None else None
                    else:
                        if _can_hf_sa:
                            hidden_states = self.encoder._mask_hidden_states(h_fp.clone(), attention_mask=attention_mask)
                        else:
                            hidden_states = h_fp
                        attn_run = attention_mask
                        tf_run = tonal_feats
                    conv_attention_mask = attn_run
                    with torch.no_grad():
                        if attn_run is not None:
                            hidden_states = hidden_states.masked_fill(~attn_run.bool().unsqueeze(-1), 0.0)
                        attn_mask_4d = _build_w2vbert_attention_mask(enc.config, hidden_states, attn_run)
                        hidden_states = enc.dropout(hidden_states)
                        rel_pos_emb = enc.embed_positions(hidden_states) if getattr(enc, "embed_positions", None) is not None else None
                        if self.tonal_pre_l0 is not None and tf_run is not None:
                            hidden_states = self.tonal_pre_l0(hidden_states, tf_run, valid_mask=conv_attention_mask)
                            if conv_attention_mask is not None:
                                hidden_states = hidden_states.masked_fill(~conv_attention_mask.bool().unsqueeze(-1), 0.0)
                else:
                    h_fp, _ = self.encoder.feature_projection(inputs)
                    if cr_dual_view and self.training:
                        if _can_hf_sa:
                            h_a, h_b = self._mask_hidden_states_cr_pair(h_fp, attention_mask=attention_mask)
                        else:
                            h_a = self._spec_augment(h_fp, heavy=True)
                            h_b = self._spec_augment(h_fp, heavy=True)
                        hidden_states = torch.cat([h_a, h_b], dim=0)
                        attn_run = torch.cat([attention_mask, attention_mask], dim=0) if attention_mask is not None else None
                        tf_run = torch.cat([tonal_feats, tonal_feats], dim=0) if tonal_feats is not None else None
                    else:
                        hidden_states = self.encoder._mask_hidden_states(h_fp.clone(), attention_mask=attention_mask) if _can_hf_sa else h_fp
                        attn_run = attention_mask
                        tf_run = tonal_feats
                    conv_attention_mask = attn_run
                    if attn_run is not None:
                        hidden_states = hidden_states.masked_fill(~attn_run.bool().unsqueeze(-1), 0.0)
                    attn_mask_4d = _build_w2vbert_attention_mask(enc.config, hidden_states, attn_run)
                    hidden_states = enc.dropout(hidden_states)
                    rel_pos_emb = enc.embed_positions(hidden_states) if getattr(enc, "embed_positions", None) is not None else None
                    # Pre-L0 zero-gated residual tonal FiLM (gate_alpha=0.0 -> exact 0.0 Step-0 shock!)
                    if self.tonal_pre_l0 is not None and tf_run is not None:
                        hidden_states = self.tonal_pre_l0(hidden_states, tf_run, valid_mask=conv_attention_mask)
                        if conv_attention_mask is not None:
                            hidden_states = hidden_states.masked_fill(~conv_attention_mask.bool().unsqueeze(-1), 0.0)

                tapped = []
                ld = float(getattr(enc.config, "layerdrop", 0.0))
                for li, layer in enumerate(enc.layers):
                    if li == self.mid_inject_idx and self.tonal_mid is not None and tf_run is not None:
                        if _frozen_k > self.mid_inject_idx and not hidden_states.requires_grad:
                            with torch.no_grad():
                                h_mid = self.tonal_mid(hidden_states, tf_run, valid_mask=conv_attention_mask)
                                hidden_states = torch.where(conv_attention_mask.bool().unsqueeze(-1), h_mid, hidden_states) if conv_attention_mask is not None else h_mid
                        else:
                            h_mid = self.tonal_mid(hidden_states, tf_run, valid_mask=conv_attention_mask)
                            if conv_attention_mask is not None:
                                hidden_states = torch.where(conv_attention_mask.bool().unsqueeze(-1), h_mid, hidden_states)
                            else:
                                hidden_states = h_mid
                    if self.training and ld > 0.0 and (li not in self.protected_layers) and random.random() < ld:
                        continue
                    if _frozen_k > 0 and li < _frozen_k and not hidden_states.requires_grad:
                        with torch.no_grad():
                            layer_out = layer(
                                hidden_states,
                                attention_mask=attn_mask_4d,
                                relative_position_embeddings=rel_pos_emb,
                                conv_attention_mask=conv_attention_mask,
                            )
                            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    else:
                        layer_out = layer(
                            hidden_states,
                            attention_mask=attn_mask_4d,
                            relative_position_embeddings=rel_pos_emb,
                            conv_attention_mask=conv_attention_mask,
                        )
                        hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    if li == self.inter_base_idx and self.use_inter_ctc and self.training and self.inter12_base_head is not None:
                        aux["inter12_base"] = self.inter12_base_head(self.dropout(hidden_states))
                    if li == self.inter_atom_idx:
                        if self.use_inter_ctc and self.training and self.inter18_atom_head is not None:
                            aux["inter18_atom"] = self.inter18_atom_head(self.dropout(hidden_states))
                            aux["tone_aux"] = self.tone_aux_head(self.dropout(hidden_states))
                        if self.sc18_proj is not None:
                            z18_sc = self.lm_head(hidden_states).detach() if self.training else self.lm_head(hidden_states)
                            hidden_states = hidden_states + self.sc18_proj(F.softmax(z18_sc, dim=-1))
                    if self.wls_logits is not None and li in self.wls_taps:
                        tapped.append(hidden_states)

                h = hidden_states
                if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
                    w = F.softmax(self.wls_logits, dim=0)
                    h = sum(tapped[k] * w[k] for k in range(len(tapped)))
                if getattr(self.encoder, "intermediate_ffn", None) is not None:
                    h = h + 0.5 * self.encoder.intermediate_ffn(h)
                if getattr(self.encoder, "adapter", None) is not None:
                    h = self.encoder.adapter(h, attention_mask=conv_attention_mask)
                if self.tonal_l0 is not None and tf_run is not None:
                    h = self.tonal_l0(h, tf_run, valid_mask=conv_attention_mask if getattr(self.encoder, "adapter", None) is None else None)

        logits = self.lm_head(self.dropout(h))
        return logits, aux

    def compute_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "raw":
            if hasattr(self.encoder, "_get_subsampling_output_length"):
                lens = self.encoder._get_subsampling_output_length(input_lengths)
            else:
                lens = input_lengths.clone()
                for k, s in [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]:
                    lens = torch.div(lens - k, s, rounding_mode="floor") + 1
            if self.down is not None:
                lens = torch.div(lens + 2 - 3, 2, rounding_mode="floor") + 1
            return lens.clamp(min=1)
        else:
            if hasattr(self.encoder, "_get_feat_extract_output_lengths"):
                return self.encoder._get_feat_extract_output_lengths(input_lengths).clamp(min=1)
            return torch.div(input_lengths + 1, 2, rounding_mode="floor").clamp(min=1)


class EMA:
    """Stride-K Trainable-Only CPU FP32 EMA (removes 87.5% of synchronous 1.26 GB PCIe stalls!)."""

    def __init__(self, model: nn.Module, decay: float = 0.9985, stride: int = 8, is_resume: bool = False):
        self.decay = float(decay)
        self.stride = max(1, int(stride))
        self.is_resume = bool(is_resume)
        self.steps = 0
        self.last_update_step = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self.reset(model)

    @staticmethod
    def _step_decay(decay: float, step: int, is_resume: bool = False) -> float:
        """Per-step EMA decay: skips scratch (1+s)/(10+s) warmup on --resume (fixes B1-5 98.4% wipeout!)."""
        if is_resume:
            return float(decay)
        return min(float(decay), (1.0 + float(step)) / (10.0 + float(step)))

    @staticmethod
    def estimate_init_retention(
        decay: float,
        stride: int,
        total_steps: int,
        is_resume: bool = False,
    ) -> float:
        """Exact initial-checkpoint retention fraction after `total_steps` under stride-K EMA."""
        s = max(1, int(stride))
        n = max(0, int(total_steps))
        if n == 0:
            return 1.0
        ret = 1.0
        last_u = 0
        for step in range(s, n + 1, s):
            d_step = EMA._step_decay(decay, step, is_resume=is_resume)
            ret *= d_step ** (step - last_u)
            last_u = step
        rem = n - last_u
        if rem > 0:
            d_step = EMA._step_decay(decay, n, is_resume=is_resume)
            ret *= d_step ** rem
        return float(ret)

    @staticmethod
    def recommend_decay(total_steps: int, target_retention: float = 0.007) -> float:
        """Recommend per-step EMA decay so initial-checkpoint retention <= target_retention (e.g. ~0.995 for 1000 steps)."""
        n = max(1, int(total_steps))
        return float(max(0.90, min(0.9999, float(target_retention) ** (1.0 / n))))

    @torch.no_grad()
    def reset(self, model: nn.Module):
        self.steps = 0
        self.last_update_step = 0
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        self.shadow = {
            k: v.detach().float().cpu().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point() and (k in trainable_names or "running_" in k)
        }

    @torch.no_grad()
    def update(self, model: nn.Module, force: bool = False):
        if force:
            # Flush only the exact unapplied residual steps since last_update_step (do NOT increment self.steps!)
            delta_steps = self.steps - self.last_update_step
            if delta_steps <= 0:
                return
            d_step = self._step_decay(self.decay, self.steps, is_resume=self.is_resume)
            d = d_step ** delta_steps
            self.last_update_step = self.steps
        else:
            self.steps += 1
            if self.steps % self.stride != 0:
                return
            delta_steps = self.steps - self.last_update_step
            d_step = self._step_decay(self.decay, self.steps, is_resume=self.is_resume)
            d = d_step ** delta_steps
            self.last_update_step = self.steps
        sd = model.state_dict()
        for k, sh in self.shadow.items():
            if k in sd:
                sh.mul_(d).add_(sd[k].detach().float().cpu(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))


def vtlp_lpc_envelope_vectorized(
    wav: np.ndarray,
    sr: int = 16000,
    alpha: float = 1.08,
    order: int = 16,
    n_fft: int = 512,
    hop: int = 160,
    f_protect_hz: float = 400.0,
    f_hi_hz: float = 6800.0,
    max_gain_db: float = 18.0,
) -> np.ndarray:
    """Pitch-preserving synthetic unseen-speaker vocal-tract warp (0.00 Hz F0 shift, exact length)."""
    from scipy.signal import stft, istft
    x = np.asarray(wav, dtype=np.float32)
    orig_len = len(x)
    if orig_len < n_fft or abs(alpha - 1.0) < 1e-3:
        return x.copy()
    freqs, _, Z = stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    power = (Z.real * Z.real + Z.imag * Z.imag).astype(np.float64)
    r = np.fft.irfft(power, n=n_fft, axis=0)[: order + 1, :]
    r[0] = np.maximum(r[0], 1e-10) * 1.0005

    T = r.shape[1]
    a = np.zeros((order + 1, T), dtype=np.float64)
    a[0] = 1.0
    err = r[0].copy()
    for m in range(1, order + 1):
        acc = r[m].copy()
        if m > 1:
            acc += np.sum(a[1:m] * r[m - 1 : 0 : -1], axis=0)
        k = np.clip(-acc / np.maximum(err, 1e-12), -0.98, 0.98)
        if m > 1:
            a_prev = a[1:m].copy()
            a[1:m] = a_prev + k[None, :] * a_prev[::-1]
        a[m] = k
        err = err * np.maximum(1.0 - k * k, 1e-6)

    log_env = (0.5 * np.log(np.maximum(err, 1e-12))[None, :] - np.log(np.abs(np.fft.rfft(a, n=n_fft, axis=0)) + 1e-7)).astype(np.float32)
    nyq = 0.5 * sr
    f_dst = freqs.astype(np.float32)
    eff_alpha = 1.0 + np.clip((f_dst - f_protect_hz) / 150.0, 0.0, 1.0) * (alpha - 1.0)
    f_hi_src = min(f_hi_hz / alpha, nyq * 0.96)
    f_hi_dst = f_hi_src * alpha
    f_src = np.where(
        f_dst <= f_hi_dst,
        f_dst / eff_alpha,
        f_hi_src + (f_dst - f_hi_dst) * (nyq - f_hi_src) / max(1.0, nyq - f_hi_dst),
    )
    bin_f = np.clip(f_src / (sr / n_fft), 0.0, len(freqs) - 1.0001)
    idx0 = bin_f.astype(np.int32)
    frac = (bin_f - idx0).astype(np.float32)[:, None]
    warped_env = (1.0 - frac) * log_env[idx0] + frac * log_env[idx0 + 1]

    max_log_g = float(max_gain_db / 8.6858896)
    Z_new = Z * np.exp(np.clip(warped_env - log_env, -max_log_g, max_log_g))
    _, y = istft(Z_new, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, input_onesided=True)
    y = y[:orig_len].astype(np.float32)
    y *= float(np.sqrt((np.mean(x * x) + 1e-10) / (np.mean(y * y) + 1e-10)))
    return np.clip(y, -1.0, 1.0)


def augment_waveform(
    wav: np.ndarray,
    sr: int = 16000,
    allow_speed_perturb: bool = True,
    speed_prob: float = 0.45,
    speed_perturb_high: bool = False,
    vtlp_prob: float = 0.50,
    field_mic_aug: bool = True,
    is_religious: bool = False,
    return_meta: bool = False,
    return_tonal_meta: bool = False,
):
    """Wave-2 + B2-3 Fongbe-Safe Unseen-Speaker + Field-Mic CPU augmentation.

    B2-3 fixes:
      - VTLP and speed-perturb are strictly mutually exclusive (no 0.79x-1.344x double formant shift!).
      - F0-safe 2nd-order 70-3400 Hz bandpass replaces destructive 8th-order 300-3400 Hz (-81.2 dB @ 100 Hz).
      - When return_tonal_meta=True, returns `(x, speed_changed, x_for_tonal, speed_factor)` where
        `x_for_tonal` is captured cleanly BEFORE heavy 6-12 dB noise and `speed_factor = down / up`
        so `extract_tonal_physics` scales `fmax = min(700.0, 480.0 * speed_factor)`.
    """
    from scipy.signal import butter, resample_poly, sosfiltfilt
    x = wav.astype(np.float32, copy=True)
    speed_changed = False
    speed_factor = 1.0

    # 1 & 2. Mutually exclusive Speed Perturbation OR Pitch-Preserving Batched-LPC-VTLP
    eff_vtlp_p = (vtlp_prob * 0.45) if is_religious else vtlp_prob
    if allow_speed_perturb and random.random() < speed_prob and len(x) >= 3200:
        if is_religious:
            choices = [(9, 10), (20, 19), (10, 9), (19, 20)] if speed_perturb_high else [(20, 19), (10, 9), (19, 20)]
        elif speed_perturb_high:
            # Includes 1.15x (up=20, down=23) and 1.20x (up=5, down=6) fast-speech ratios for JML_S416!
            choices = [(5, 6), (20, 23), (9, 10), (19, 20), (20, 19), (10, 9)]
        else:
            choices = [(9, 10), (19, 20), (20, 19), (10, 9)]
        up, down = random.choice(choices)
        x = resample_poly(x, up, down).astype(np.float32)
        speed_changed = True
        # Speed 1.20x uses (up=5, down=6) -> shorter audio -> pitch increases by down/up = 6/5 = 1.20x!
        speed_factor = float(down) / float(up)
    elif eff_vtlp_p > 0.0 and len(x) >= 1600:
        cond_vtlp_p = min(0.95, eff_vtlp_p / max(0.25, 1.0 - (speed_prob if allow_speed_perturb else 0.0)))
        if random.random() < cond_vtlp_p:
            alpha = random.uniform(0.88, 1.12)
            if abs(alpha - 1.0) >= 0.015:
                x = vtlp_lpc_envelope_vectorized(x, sr=sr, alpha=alpha)

    if field_mic_aug and len(x) >= 640:
        # 3. Cheap mobile mic soft-clip overdrive (p=0.22, 0.0005 st F0 shift)
        if random.random() < 0.22:
            drive = random.uniform(1.8, 4.2)
            peak = float(np.max(np.abs(x))) + 1e-6
            xn = x / peak
            x = (np.tanh(drive * xn) / math.tanh(drive) * peak).astype(np.float32)
        # 4. B2-3 fix: F0-safe 2nd-order 70-3600 Hz (p=0.20) + 2nd-order 70-3400 Hz phone bandpass (p=0.06)
        r_bp = random.random()
        if r_bp < 0.20:
            sos = butter(2, [70.0 / (0.5 * sr), 3600.0 / (0.5 * sr)], btype="band", output="sos")
            x = sosfiltfilt(sos, x).astype(np.float32)
        elif r_bp < 0.26:
            sos = butter(2, [70.0 / (0.5 * sr), 3400.0 / (0.5 * sr)], btype="band", output="sos")
            x = sosfiltfilt(sos, x).astype(np.float32)

    # 5. Gentle spectral-tilt pre-emphasis simulating mic coloration (p=0.35)
    if random.random() < 0.35 and len(x) > 4:
        mu = random.uniform(-0.22, 0.22)
        x[1:] = x[1:] - mu * x[:-1]
    # 6. Random gain (0.70 - 1.30)
    if random.random() < 0.7:
        x *= random.uniform(0.70, 1.30)

    x_pre_heavy_noise: Optional[np.ndarray] = None
    # 7. Two-tier field room noise: core 12-28 dB (p=0.38) + hard 6-12 dB stress (p=0.10)
    r_n = random.random()
    if r_n < 0.48:
        heavy_noise = bool(field_mic_aug and r_n < 0.10)
        if heavy_noise and return_tonal_meta:
            # Snapshot clean waveform BEFORE 6-12 dB stress noise so NACF F0 never collapses!
            x_pre_heavy_noise = np.clip(x, -1.0, 1.0).astype(np.float32, copy=True)
        rms = float(np.sqrt(np.mean(x * x) + 1e-8))
        snr_db = random.uniform(6.0, 12.0) if heavy_noise else random.uniform(12.0, 28.0)
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        wn = np.random.normal(0.0, 1.0, size=x.shape).astype(np.float32)
        if field_mic_aug and random.random() < 0.55 and len(x) >= 64:
            # 1/sqrt(f) pink-ish ambient street/room noise
            wn_f = np.fft.rfft(wn)
            freqs_n = np.maximum(1.0, np.arange(len(wn_f), dtype=np.float32))
            wn = np.fft.irfft(wn_f / np.sqrt(freqs_n), n=len(x)).astype(np.float32)
            wn = wn / (float(np.std(wn)) + 1e-7)
        x = x + wn * noise_std

    x = np.clip(x, -1.0, 1.0)
    if return_tonal_meta:
        x_tonal = x_pre_heavy_noise if x_pre_heavy_noise is not None else x
        return x, speed_changed, x_tonal, speed_factor
    if return_meta:
        return x, speed_changed
    return x


class FongbeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        vocab: Dict[str, int],
        input_mode: str = "raw",
        feature_extractor=None,
        use_tonal_physics: bool = True,
        augment: bool = False,
        with_labels: bool = True,
        atom_to_base: Optional[List[int]] = None,
        atom_to_tone: Optional[List[int]] = None,
        right_pad_samples: int = 0,
        kd_mode: bool = False,
        tonal_hop_samples: int = 320,
        speed_perturb_high: bool = False,
        tonal_voiced_median: bool = False,
        partial_label_uncertain: bool = False,
        atom_to_unmarked: Optional[List[int]] = None,
    ):
        self.ids = df["id"].astype(str).tolist()
        self.wavs = df["wav"].tolist()
        self.durations = df["duration"].astype(float).tolist() if "duration" in df.columns else [8.0] * len(df)
        self.texts = df["transcription"].fillna("").astype(str).tolist() if with_labels and "transcription" in df.columns else None
        self.weights = df["sample_weight"].astype(float).tolist() if "sample_weight" in df.columns else [1.0] * len(df)
        self.is_uncertain = df["is_uncertain"].astype(int).tolist() if "is_uncertain" in df.columns else [0] * len(df)
        self.soft_kd_only = df["soft_kd_only"].astype(int).tolist() if "soft_kd_only" in df.columns else [0] * len(df)
        self.n_syls = df["n_syl"].astype(float).tolist() if "n_syl" in df.columns else [10.0] * len(df)
        self.is_rel = df["is_religious"].astype(int).tolist() if "is_religious" in df.columns else [int(str(u).startswith("bib_")) for u in self.ids]
        self.vocab = vocab
        self.input_mode = input_mode
        self.feature_extractor = feature_extractor
        self.use_tonal_physics = use_tonal_physics
        self.augment = augment
        self.atom_to_base = atom_to_base
        self.atom_to_tone = atom_to_tone
        self.right_pad_samples = int(right_pad_samples)
        self.kd_mode = bool(kd_mode)
        self.tonal_hop_samples = max(1, int(tonal_hop_samples))
        self.speed_perturb_high = bool(speed_perturb_high)
        self.tonal_voiced_median = bool(tonal_voiced_median)
        self.partial_label_uncertain = bool(partial_label_uncertain)
        self.atom_to_unmarked = atom_to_unmarked

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, idx: int):
        w, sr = sf.read(self.wavs[idx], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        speed_changed = False
        w_tonal = w
        speed_factor = 1.0
        if self.augment:
            # In KD mode: 75% length-preserving VTLP+FieldMic (exact Frame-KL sync!) + 25% speed (Frame-KL gated off!)
            w, speed_changed, w_tonal, speed_factor = augment_waveform(
                w, sr=sr,
                allow_speed_perturb=True,
                speed_prob=0.25 if self.kd_mode else 0.45,
                speed_perturb_high=self.speed_perturb_high,
                vtlp_prob=0.50,
                field_mic_aug=True,
                is_religious=bool(self.is_rel[idx]),
                return_tonal_meta=True,
            )

        inp_mask = None
        if self.input_mode == "raw":
            mu = float(np.mean(w))
            sd = float(np.std(w)) + 1e-7
            inp = ((w - mu) / sd).astype(np.float32)
            if self.right_pad_samples > 0:
                inp = np.pad(inp, (0, self.right_pad_samples), mode="constant")
        else:
            if hasattr(self.feature_extractor, "mel_filters"):
                inp, inp_mask = self.feature_extractor(w, sampling_rate=16000, return_attention_mask=True)
            else:
                fe_out = self.feature_extractor(w, sampling_rate=16000, return_attention_mask=True, return_tensors="np")
                inp = fe_out.input_features[0].astype(np.float32)
                inp_mask = fe_out.attention_mask[0].astype(np.int64) if "attention_mask" in fe_out else np.ones((inp.shape[0],), dtype=np.int64)

        if self.use_tonal_physics:
            fmax_eff = min(700.0, 480.0 * float(speed_factor))
            tonal = extract_tonal_physics(
                w_tonal,
                sr=16000,
                hop_samples=self.tonal_hop_samples,
                fmax=fmax_eff,
                voiced_median_only=self.tonal_voiced_median,
            )
            # R6: F0-Sidecar Modality Dropout (p=0.15) prevents reliance on noisy field-mic NACF!
            if self.augment and random.random() < 0.15:
                tonal = np.zeros_like(tonal)
        else:
            tonal = None
        labels = encode_atomic(self.texts[idx], self.vocab) if self.texts is not None else None
        if labels is not None and self.partial_label_uncertain and self.is_uncertain[idx] == 1 and self.atom_to_unmarked is not None:
            labels = [self.atom_to_unmarked[i] for i in labels]
        base_labels = [self.atom_to_base[i] for i in labels] if (labels is not None and self.atom_to_base is not None) else None
        tone_labels = [self.atom_to_tone[i] for i in labels if self.atom_to_tone[i] > 0] if (labels is not None and self.atom_to_tone is not None) else None
        return {
            "id": self.ids[idx],
            "inp": inp,
            "inp_mask": inp_mask,
            "tonal": tonal,
            "labels": labels,
            "base_labels": base_labels,
            "tone_labels": tone_labels,
            "weight": self.weights[idx],
            "is_uncertain": self.is_uncertain[idx],
            "soft_kd_only": self.soft_kd_only[idx],
            "n_syl": self.n_syls[idx],
            "frame_kd_ok": 0 if speed_changed else 1,
        }


def _raw_subsampling_len(n_samples: int) -> int:
    L = int(n_samples)
    for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
        L = (L - k) // s + 1
    return max(1, L)


def _align_tonal_1d(arr_np: np.ndarray, target_len: int) -> torch.Tensor:
    """Exact per-clip linear alignment of (T_f0, C) tonal features -> (target_len, C) BEFORE batch zero-pad."""
    t = torch.from_numpy(np.asarray(arr_np, dtype=np.float32))
    target_len = max(1, int(target_len))
    if t.shape[0] == target_len:
        return t
    return (
        F.interpolate(t.transpose(0, 1).unsqueeze(0), size=target_len, mode="linear", align_corners=False)
        .squeeze(0)
        .transpose(0, 1)
        .contiguous()
    )


class CollateFn:
    """Top-level picklable collate callable for Windows DataLoader spawn workers."""

    def __init__(self, input_mode: str, use_tonal_physics: bool):
        self.input_mode = input_mode
        self.use_tonal_physics = use_tonal_physics

    def __call__(self, items):
        bsz = len(items)
        ids = [x["id"] for x in items]
        weights = torch.tensor([x["weight"] for x in items], dtype=torch.float32)
        is_uncertain = torch.tensor([x["is_uncertain"] for x in items], dtype=torch.bool)
        soft_kd_only = torch.tensor([x.get("soft_kd_only", 0) for x in items], dtype=torch.bool)
        n_syl = torch.tensor([x.get("n_syl", 10.0) for x in items], dtype=torch.float32)
        frame_kd_ok = torch.tensor([x.get("frame_kd_ok", 1) for x in items], dtype=torch.bool)

        if self.input_mode == "raw":
            lens = [len(x["inp"]) for x in items]
            max_len = max(lens)
            inp = torch.zeros((bsz, max_len), dtype=torch.float32)
            mask = torch.zeros((bsz, max_len), dtype=torch.long)
            tonal_target_lens = []
            for i, x in enumerate(items):
                L = lens[i]
                inp[i, :L] = torch.from_numpy(x["inp"])
                mask[i, :L] = 1
                tonal_target_lens.append(_raw_subsampling_len(L))
            input_lengths = lens
            tonal_batch_len = max(tonal_target_lens)
        else:
            lens = [x["inp"].shape[0] for x in items]
            max_len = max(lens)
            feat_dim = items[0]["inp"].shape[1]
            inp = torch.zeros((bsz, max_len, feat_dim), dtype=torch.float32)
            mask = torch.zeros((bsz, max_len), dtype=torch.long)
            valid_lens = []
            for i, x in enumerate(items):
                L = lens[i]
                inp[i, :L] = torch.from_numpy(x["inp"])
                im = x.get("inp_mask", None)
                if im is not None:
                    m_t = torch.from_numpy(np.asarray(im, dtype=np.int64))
                    mask[i, :L] = m_t[:L]
                    valid_lens.append(max(1, int(m_t[:L].sum().item())))
                else:
                    mask[i, :L] = 1
                    valid_lens.append(L)
            # Exact unmasked valid frame count (fixes half-frame odd tail leak in CTC/KD/val!)
            input_lengths = valid_lens
            tonal_target_lens = valid_lens
            tonal_batch_len = max_len

        tonal = None
        if self.use_tonal_physics and items[0]["tonal"] is not None:
            t_dim = items[0]["tonal"].shape[1]
            tonal = torch.zeros((bsz, tonal_batch_len, t_dim), dtype=torch.float32)
            for i, x in enumerate(items):
                t_len_i = min(tonal_target_lens[i], tonal_batch_len)
                # Per-clip exact-length interpolation BEFORE batch zero-padding (zero batch skew!)
                tonal[i, :t_len_i] = _align_tonal_1d(x["tonal"], t_len_i)

        batch = {
            "ids": ids,
            "inputs": inp,
            "attention_mask": mask,
            "input_lengths": torch.tensor(input_lengths, dtype=torch.long),
            "tonal": tonal,
            "weights": weights,
            "is_uncertain": is_uncertain,
            "soft_kd_only": soft_kd_only,
            "n_syl": n_syl,
            "frame_kd_ok": frame_kd_ok,
        }
        if items[0]["labels"] is not None:
            llens = [len(x["labels"]) for x in items]
            flat = []
            for x in items:
                flat.extend(x["labels"])
            batch["targets"] = torch.tensor(flat, dtype=torch.long)
            batch["target_lengths"] = torch.tensor(llens, dtype=torch.long)
        if items[0].get("base_labels") is not None:
            b_lens = [len(x["base_labels"]) for x in items]
            b_flat = []
            for x in items:
                b_flat.extend(x["base_labels"])
            batch["base_targets"] = torch.tensor(b_flat, dtype=torch.long)
            batch["base_target_lengths"] = torch.tensor(b_lens, dtype=torch.long)
        if items[0].get("tone_labels") is not None:
            t_lens = [len(x["tone_labels"]) for x in items]
            t_flat = []
            for x in items:
                t_flat.extend(x["tone_labels"])
            batch["tone_targets"] = torch.tensor(t_flat, dtype=torch.long) if t_flat else torch.zeros(0, dtype=torch.long)
            batch["tone_target_lengths"] = torch.tensor(t_lens, dtype=torch.long)
        return batch


def make_collate(input_mode: str, use_tonal_physics: bool):
    return CollateFn(input_mode, use_tonal_physics)


def dynamic_duration_batches(
    durations: Sequence[float],
    max_sec: float,
    max_bsz: int,
    shuffle: bool,
    jitter_sec: float = 0.5,
    seed: Optional[int] = None,
) -> List[List[int]]:
    """Pack utterances by duration; applies +/-jitter_sec sort jitter when shuffle=True to mix domains/speakers."""
    if shuffle and jitter_sec > 0.0:
        rng = random.Random(seed) if seed is not None else random
        keys = [float(d) + rng.uniform(-float(jitter_sec), float(jitter_sec)) for d in durations]
        order = np.argsort(keys, kind="mergesort")
    else:
        order = np.argsort(durations, kind="mergesort")
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0.0
    for idx in order:
        d = float(durations[idx])
        cand_max = max(cur_max, d)
        if cur and (cand_max * (len(cur) + 1) > max_sec or len(cur) >= max_bsz):
            batches.append(cur)
            cur = [int(idx)]
            cur_max = d
        else:
            cur.append(int(idx))
            cur_max = cand_max
    if cur:
        batches.append(cur)
    if shuffle:
        if seed is not None:
            random.Random(seed + 1).shuffle(batches)
        else:
            random.shuffle(batches)
    return batches


@torch.no_grad()
def run_validation(
    model: FongbeCTCModel,
    val_df: pd.DataFrame,
    vocab: Dict[str, int],
    id_to_tok: List[str],
    device: str,
    feature_extractor=None,
    data_dir: Path = DATA_DIR_DEFAULT,
    save_logits_path: Optional[Path] = None,
    return_logits: bool = False,
    right_pad_samples: int = 0,
    tonal_hop_samples: int = 320,
    tonal_voiced_median: bool = False,
) -> Tuple:
    model.eval()
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.cuda.empty_cache()
    val_amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    ds = FongbeDataset(
        val_df, vocab, input_mode=model.input_mode, feature_extractor=feature_extractor,
        use_tonal_physics=model.use_tonal_physics, augment=False, with_labels=False,
        right_pad_samples=right_pad_samples,
        tonal_hop_samples=tonal_hop_samples,
        tonal_voiced_median=tonal_voiced_median,
    )
    batches = dynamic_duration_batches(ds.durations, max_sec=28.0, max_bsz=6, shuffle=False)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=make_collate(model.input_mode, model.use_tonal_physics), num_workers=2)

    preds: Dict[str, str] = {}
    collect_logits = (save_logits_path is not None) or return_logits
    saved_logits: Dict[str, np.ndarray] = {}

    for batch in loader:
        inp = batch["inputs"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        tonal = batch["tonal"].to(device, non_blocking=True) if batch["tonal"] is not None else None
        out_lens = model.compute_output_lengths(batch["input_lengths"]).cpu().numpy()

        with torch.autocast(device_type="cuda", dtype=val_amp_dtype, enabled=is_cuda):
            logits, _ = model(inp, attention_mask=mask, tonal_feats=tonal)

        log_p = F.log_softmax(logits.float(), dim=-1)
        argmax_ids = log_p.argmax(dim=-1).cpu().numpy()
        if collect_logits:
            lp_np = log_p.to(torch.float16).cpu().numpy()

        for i, uid in enumerate(batch["ids"]):
            L = min(int(out_lens[i]), argmax_ids.shape[1])
            preds[uid] = ctc_greedy_decode(argmax_ids[i, :L], id_to_tok, blank_id=0)
            if collect_logits:
                saved_logits[uid] = lp_np[i, :L]

    if save_logits_path is not None:
        save_logits_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_logits_path, **saved_logits)

    if is_cuda:
        torch.cuda.empty_cache()
    rep = evaluate_predictions(preds, data_dir=data_dir, syllabified=False)
    if return_logits:
        return rep, preds, saved_logits
    return rep, preds


class CSRTeacherKDStore:
    """Zero-dependency O(1) CSR Top-8 50Hz Teacher Logit Store (safe to import alongside PyTorch!)."""

    def __init__(self, path: Path):
        with np.load(str(path), allow_pickle=False) as z:
            self.uids = [str(u) for u in z["clip_ids"].tolist()]
            self.uid_to_idx = {u: i for i, u in enumerate(self.uids)}
            self.n_frames = z["T_lens"]
            self.frame_offsets = z["frame_offsets"]
            self.offsets = z["active_offsets"]
            self.blank_lp = z["blank_lp"]
            self.active_idx = z["active_frames"]
            self.top_ids = z["top8_idx"]
            self.top_lps = z["top8_val"]
            self.vocab_size = 68

    def __contains__(self, uid: str) -> bool:
        return uid in self.uid_to_idx

    def get_dense_with_support(self, uid: str, blank_id: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Return (log_probs[T, V], support_mask[T, V]) where support_mask marks blank + stored active Top-K."""
        idx = self.uid_to_idx[uid]
        T = int(self.n_frames[idx])
        if T == 0:
            return (
                np.zeros((0, self.vocab_size), dtype=np.float32),
                np.zeros((0, self.vocab_size), dtype=bool),
            )
        fs, fe = int(self.frame_offsets[idx]), int(self.frame_offsets[idx + 1])
        as_, ae = int(self.offsets[idx]), int(self.offsets[idx + 1])
        blp = self.blank_lp[fs:fe].astype(np.float32)
        act = self.active_idx[as_:ae].astype(np.int64)
        t8i = self.top_ids[as_:ae].astype(np.int64)
        t8v = self.top_lps[as_:ae].astype(np.float32)

        p_b_all = np.exp(np.clip(blp, -30.0, 0.0))
        rem_inact = np.clip((1.0 - p_b_all) / float(max(1, self.vocab_size - 1)), 1e-12, 1.0)
        lp = np.broadcast_to(np.log(rem_inact).astype(np.float32)[:, None], (T, self.vocab_size)).copy()
        lp[:, blank_id] = blp

        support = np.zeros((T, self.vocab_size), dtype=bool)
        support[:, blank_id] = True
        if act.size > 0:
            p_b = np.exp(np.clip(blp[act], -30.0, 0.0))
            p_nb = np.sum(np.exp(np.clip(t8v, -30.0, 0.0)), axis=-1)
            rem = np.clip((1.0 - p_b - p_nb) / float(max(1, self.vocab_size - 1 - t8i.shape[1])), 1e-12, 1.0)
            lp[act, :] = np.log(rem).astype(np.float32)[:, None]
            lp[act, blank_id] = blp[act]
            lp[act[:, None], t8i] = t8v
            support[act[:, None], t8i] = True
        return lp, support

    def get_dense(self, uid: str, blank_id: int = 0) -> np.ndarray:
        lp, _ = self.get_dense_with_support(uid, blank_id=blank_id)
        return lp


def sparse_support_temp_scale(
    t_lp: torch.Tensor,
    temp: float,
    active_mask: Optional[torch.Tensor] = None,
    support_prob_thresh: float = 1e-4,
    blank_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bug #5 fix: Temperature-scale ONLY over active Top-K sparse support + un-inflated residual tail mass.

    Prevents dividing inactive log(1e-7) = -16.118 floors by T_kd=2.0 -> -8.059 (which previously created
    ~2.1% phantom non-blank probability on pure-silence teacher frames).
    Returns normalized `(t_soft_p, t_soft_lp)` of shape `(T, V)` with `sum_v t_soft_p == 1.0`.
    """
    inv_T = 1.0 / max(0.25, float(temp))
    p = torch.exp(t_lp.clamp(min=-30.0, max=0.0))
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if active_mask is not None:
        sup = active_mask.bool() & (p > float(support_prob_thresh))
    else:
        sup = p > float(support_prob_thresh)
    sup = sup.clone()
    sup[:, blank_id] = True
    sup.scatter_(1, p.argmax(dim=-1, keepdim=True), True)

    p_act = (p * sup.float()).sum(dim=-1, keepdim=True).clamp(min=1e-12, max=1.0)
    p_tail = (1.0 - p_act).clamp(min=0.0)
    n_inact = (~sup).float().sum(dim=-1, keepdim=True)

    # Soften ONLY active support with temperature T_kd, preserving exact active vs tail probability mass!
    scaled_logits = torch.where(sup, torch.log(p.clamp(min=1e-12)) * inv_T, torch.full_like(p, -1e9))
    q_act = F.softmax(scaled_logits, dim=-1) * p_act
    q_tail_each = torch.where(n_inact > 0.0, p_tail / n_inact.clamp(min=1.0), torch.zeros_like(p_tail))

    t_soft_p = torch.where(sup, q_act, q_tail_each)
    t_soft_p = t_soft_p / t_soft_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    t_soft_lp = torch.log(t_soft_p.clamp(min=1e-12))
    return t_soft_p, t_soft_lp


def chain_rule_sparse_kd_kl(
    t_lp: torch.Tensor,
    s_logits: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    temp: float = 2.0,
    support_prob_thresh: float = 1e-4,
    blank_id: int = 0,
) -> torch.Tensor:
    """B3-3 fix: Exact Proper Chain-Rule Sparse-KD (zero overconfidence bias, zero silence phantom mass!).

    Decomposes distribution into active support S vs tail S^c via probability chain rule:
      L_frame = KL(Ber(p_act) || Ber(q_act))              [binary sup-vs-tail KL at T=1.0]
              + p_act * (T^2) * KL(P_T(.|S) || Q_T(.|S))  [conditional within-support KL at T=temp]

    Properties:
      - Exact global minimum = 0.000000 and gradient = 0.000000 when s_logits == t_lp (1.0x match).
      - Strictly penalizes 2.0x overconfident student logits (fixes asymmetric sparse_support_temp_scale).
      - Zero phantom non-blank silence mass on pure-blank frames (|S|=1 -> kl_cond == 0.0).
      - Includes p_act * (T^2) inside -> callers MUST NOT multiply by an extra outer T^2!
    """
    t_val = max(0.25, float(temp))
    inv_T = 1.0 / t_val
    p_t = torch.exp(t_lp.float().clamp(min=-30.0, max=0.0))
    p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if active_mask is not None:
        sup = active_mask.bool() & (p_t > float(support_prob_thresh))
    else:
        sup = p_t > float(support_prob_thresh)
    sup = sup.clone()
    sup[..., blank_id] = True
    sup.scatter_(-1, p_t.argmax(dim=-1, keepdim=True), True)

    neg_big = torch.full_like(p_t, -1e9)
    has_tail = (~sup).any(dim=-1)
    lp_t_norm = torch.log(p_t.clamp(min=1e-12))

    # 1. Binary active-vs-tail KL at T=1.0 (computed in log-space via logsumexp -> exact FP32 stability!)
    log_p_act = torch.logsumexp(torch.where(sup, lp_t_norm, neg_big), dim=-1).clamp(max=0.0)
    p_act = log_p_act.exp().clamp(min=1e-12, max=1.0)
    p_tail = torch.where(has_tail, (p_t * (~sup).float()).sum(dim=-1).clamp(min=0.0), torch.zeros_like(p_act))
    log_p_tail = torch.where(
        has_tail & (p_tail > 1e-12),
        torch.logsumexp(torch.where(~sup, lp_t_norm, neg_big), dim=-1).clamp(max=0.0),
        torch.zeros_like(p_act),
    )

    lp_s1 = F.log_softmax(s_logits.float(), dim=-1)
    log_q_act = torch.logsumexp(torch.where(sup, lp_s1, neg_big), dim=-1).clamp(max=0.0)
    log_q_tail = torch.where(
        has_tail,
        torch.logsumexp(torch.where(~sup, lp_s1, neg_big), dim=-1).clamp(max=0.0),
        torch.zeros_like(p_act),
    )
    kl_bin = p_act * (log_p_act - log_q_act) + torch.where(
        has_tail & (p_tail > 1e-12),
        p_tail * (log_p_tail - log_q_tail),
        torch.zeros_like(p_act),
    )

    # 2. Conditional distribution OVER `sup` ONLY at temperature T on BOTH teacher AND student!
    t_cond_lp = F.log_softmax(torch.where(sup, lp_t_norm * inv_T, neg_big), dim=-1)
    t_cond_p = torch.where(sup, t_cond_lp.exp(), torch.zeros_like(p_t))
    s_cond_lp = F.log_softmax(torch.where(sup, s_logits.float() * inv_T, neg_big), dim=-1)
    kl_cond = torch.where(sup, t_cond_p * (t_cond_lp - s_cond_lp), torch.zeros_like(p_t)).sum(dim=-1)
    return (kl_bin + p_act * (t_val * t_val) * kl_cond).clamp(min=0.0)


def build_stratified_probe_df(
    val_df: pd.DataFrame,
    n_gen: int = 200,
    n_rel: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """B1-1 / B2-7 fix: Fixed seed=42 probe stratified across ALL val_gen speakers (200 GEN + 100 REL)."""
    if val_df is None or len(val_df) == 0:
        return val_df
    pg = val_df[val_df["id"].astype(str).str.startswith("rel_")].copy()
    pb = val_df[val_df["id"].astype(str).str.startswith("bib_")].copy()

    if len(pg) > 0:
        target_g = min(int(n_gen), len(pg))
        if "speaker_id" in pg.columns and pg["speaker_id"].notna().any():
            pg["_spk_key"] = pg["speaker_id"].fillna("UNK_SPK").astype(str)
            spks = sorted(pg["_spk_key"].unique().tolist())
            counts = {s: int((pg["_spk_key"] == s).sum()) for s in spks}
            # Proportional allocation with >=1 guarantee per speaker so ALL 14 unseen voices are covered!
            alloc = {s: min(counts[s], max(1, int(math.floor(target_g * counts[s] / len(pg))))) for s in spks}
            # Trim or top up deterministically to exact target_g
            while sum(alloc.values()) > target_g:
                cand = [s for s in spks if alloc[s] > 1]
                if not cand:
                    cand = [s for s in spks if alloc[s] > 0]
                s_max = max(cand, key=lambda s: (alloc[s], s))
                alloc[s_max] -= 1
            while sum(alloc.values()) < target_g:
                cand = [s for s in spks if alloc[s] < counts[s]]
                if not cand:
                    break
                s_best = max(cand, key=lambda s: (target_g * counts[s] / len(pg) - alloc[s], s))
                alloc[s_best] += 1
            parts = []
            for idx_s, s in enumerate(spks):
                k = alloc[s]
                if k > 0:
                    grp = pg[pg["_spk_key"] == s]
                    parts.append(grp.sample(k, random_state=int(seed) + idx_s))
            pg_sub = pd.concat(parts, ignore_index=True).drop(columns=["_spk_key"])
        else:
            pg_sub = pg.sample(target_g, random_state=int(seed))
    else:
        pg_sub = pg

    pb_sub = pb.sample(min(int(n_rel), len(pb)), random_state=int(seed)) if len(pb) > 0 else pb
    return pd.concat([pg_sub, pb_sub], ignore_index=True)


def compute_rel_no_hdr_score(preds: Dict[str, str], df_sub: pd.DataFrame) -> Optional[float]:
    """Compute official score.py RELIGIOUS metric excluding ultra-short n_syl <= 5 Bible chapter headers."""
    if df_sub is None or len(df_sub) == 0 or "transcription" not in df_sub.columns:
        return None
    from score import measure as _score_measure
    from syllabify import syllabify as _syl

    bib_rows = df_sub[df_sub["id"].astype(str).str.startswith("bib_")]
    pairs: List[Tuple[str, str]] = []
    for _, row in bib_rows.iterrows():
        uid = str(row["id"])
        if uid not in preds:
            continue
        ref = str(row["transcription"] or "")
        if len(_syl(ref).split()) <= 5:
            continue
        pairs.append((ref, str(preds.get(uid, "") or "")))
    if not pairs:
        return None
    return float(_score_measure(pairs, syllabified=False)["score"])


def load_training_dataframe(
    data_dir: Path,
    sources: List[str],
    max_seconds: float,
    full_data: bool = False,
    uncertain_csv: Optional[str] = None,
    p2_weight: float = 0.75,
    include_all_uncertain: bool = False,
    p13_weight: float = 0.50,
    rel_weight: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    import re as _re
    import unicodedata as _ud
    from syllabify import syllabify as _syl

    _non_latin_re = _re.compile(r"[\u3000-\u9fff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")
    _digit_re = _re.compile(r"\d")

    def _clean_txt(s: str) -> str:
        # R6: recover 272 combining-breve U+0306 tones -> caron U+030C
        t = _ud.normalize("NFD", str(s or "").strip()).replace("\u0306", "\u030c")
        return _ud.normalize("NFC", t)

    rel = pd.read_csv(data_dir / "Train_reliable.csv")
    bib = pd.read_csv(data_dir / "Train_religious.csv")
    rel["wav"] = rel["audio_path"].map(lambda p: str(data_dir / p))
    bib["wav"] = bib["audio_path"].map(lambda p: str(data_dir / p))
    rel = rel[rel["wav"].map(lambda p: os.path.exists(p))].copy()
    bib = bib[bib["wav"].map(lambda p: os.path.exists(p))].copy()

    val_gen = rel[rel["recommended_validation"] == 1].copy()
    val_bib = bib[bib["book"] == VAL_RELIGIOUS_BOOK].copy()
    val_gen_cols = ["id", "wav", "duration", "transcription"] + (["speaker_id"] if "speaker_id" in val_gen.columns else [])
    val_bib_cols = ["id", "wav", "duration", "transcription"] + (["speaker_id"] if "speaker_id" in val_bib.columns else [])
    val_df = pd.concat([val_gen[val_gen_cols], val_bib[val_bib_cols]], ignore_index=True)

    # R4: Prevent REL domain starvation (1.50 clean 137h, 2.20 when Train_uncertain is active -> matches 32.2% test!)
    eff_rel_w = float(rel_weight) if rel_weight is not None else (2.20 if "uncertain" in sources else 1.50)

    train_parts = []
    if "reliable" in sources:
        tr_rel = rel if full_data else rel[rel["recommended_validation"] == 0]
        tr_rel = tr_rel[tr_rel["duration"] <= max_seconds].copy()
        tr_rel["transcription"] = tr_rel["transcription"].map(_clean_txt)
        # R1: Drop 304 ASCII-digit phone-number rows from hard CTC (stops blank-poisoning spoken French numbers!)
        has_dig = tr_rel["transcription"].map(lambda s: bool(_digit_re.search(s)))
        n_dig = int(has_dig.sum())
        if n_dig > 0:
            tr_rel = tr_rel[~has_dig].copy()
        tr_rel["sample_weight"] = 1.0
        tr_rel["is_uncertain"] = 0
        tr_rel["soft_kd_only"] = 0
        tr_rel["is_religious"] = 0
        train_parts.append(tr_rel[["id", "wav", "duration", "transcription", "sample_weight", "is_uncertain", "soft_kd_only", "is_religious"]])
    if "religious" in sources:
        tr_bib = bib if full_data else bib[bib["book"] != VAL_RELIGIOUS_BOOK]
        tr_bib = tr_bib[(tr_bib["duration"] <= max_seconds) & (tr_bib["id"] != "bib_013007")].copy()
        tr_bib["transcription"] = tr_bib["transcription"].map(_clean_txt)
        tr_bib["sample_weight"] = eff_rel_w
        tr_bib["is_uncertain"] = 0
        tr_bib["soft_kd_only"] = 0
        tr_bib["is_religious"] = 1
        train_parts.append(tr_bib[["id", "wav", "duration", "transcription", "sample_weight", "is_uncertain", "soft_kd_only", "is_religious"]])
    if "uncertain" in sources:
        unc_path = Path(uncertain_csv) if uncertain_csv else (data_dir / "Train_uncertain.csv")
        unc = pd.read_csv(unc_path)
        unc["wav"] = unc["audio_path"].map(lambda p: str(data_dir / p))
        unc = unc[unc["wav"].map(lambda p: os.path.exists(p)) & (unc["duration"] <= max_seconds)].copy()
        unc["transcription"] = unc["transcription"].map(_clean_txt)
        unc["is_uncertain"] = 1
        unc["is_religious"] = 0
        if "soft_kd_only" not in unc.columns:
            unc["soft_kd_only"] = 0
        else:
            unc["soft_kd_only"] = unc["soft_kd_only"].fillna(0).astype(int)

        # R6 Pre-model sieve: strip non-Latin/CJK & extreme rate outliers from hard CTC
        bad_nl = unc["transcription"].map(lambda s: bool(_non_latin_re.search(s)))
        if bool(bad_nl.any()):
            unc = unc[~bad_nl].copy()
        n_s_u = unc["transcription"].map(lambda s: max(0, len(_syl(s).split())))
        rate_u = n_s_u / np.maximum(unc["duration"].astype(float).values, 0.25)
        bad_rate = (rate_u < 1.0) | (rate_u > 10.0)
        if bool(bad_rate.any()):
            unc.loc[bad_rate, "soft_kd_only"] = 1

        if "sample_weight" not in unc.columns:
            if "protocol" in unc.columns:
                if include_all_uncertain:
                    unc["sample_weight"] = np.where(unc["protocol"] == "p2", float(p2_weight), float(p13_weight))
                else:
                    unc = unc[unc["protocol"] == "p2"].copy()
                    unc["sample_weight"] = float(p2_weight)
            else:
                unc["sample_weight"] = float(p2_weight)

        # R6 Inverse-Power Speaker Balancing (neutralizes Top-5 UNC speakers = 44.9% concentration!)
        spk_col = "speaker_id" if "speaker_id" in unc.columns else ("speaker" if "speaker" in unc.columns else None)
        if spk_col is None and (data_dir / "Train_uncertain.csv").is_file():
            orig_hdr = pd.read_csv(data_dir / "Train_uncertain.csv", nrows=0).columns.tolist()
            orig_spk = "speaker_id" if "speaker_id" in orig_hdr else ("speaker" if "speaker" in orig_hdr else None)
            if orig_spk is not None:
                orig_u = pd.read_csv(data_dir / "Train_uncertain.csv", usecols=["id", orig_spk])
                unc = unc.merge(orig_u, on="id", how="left")
                spk_col = orig_spk
        if spk_col is not None:
            unc[spk_col] = unc[spk_col].fillna("UNK_SPK").astype(str)
            spk_h = unc.groupby(spk_col)["duration"].sum() / 3600.0
            med_h = float(max(0.25, spk_h.median()))
            h_map = unc[spk_col].map(spk_h).astype(float).values
            w_bal = np.clip((med_h / np.maximum(h_map, 0.05)) ** 0.5, 0.25, 1.50)
            unc["sample_weight"] = unc["sample_weight"].astype(float).values * w_bal
            # Hard <= 3.0% weight share cap per speaker across uncertain pool
            tot_w = float(unc["sample_weight"].sum()) + 1e-9
            spk_w = unc.groupby(spk_col)["sample_weight"].sum()
            for sp, sw_val in spk_w.items():
                if sw_val > 0.03 * tot_w:
                    unc.loc[unc[spk_col] == sp, "sample_weight"] *= (0.03 * tot_w) / sw_val

        train_parts.append(unc[["id", "wav", "duration", "transcription", "sample_weight", "is_uncertain", "soft_kd_only", "is_religious"]])

    train_df = pd.concat(train_parts, ignore_index=True)
    train_df = train_df[train_df["transcription"].fillna("").str.strip() != ""].reset_index(drop=True)
    # R4: Precompute exact official syllable count n_syl for score.py 1/sqrt(n_syl) loss alignment!
    train_df["n_syl"] = train_df["transcription"].map(lambda s: max(1, len(_syl(s).split()))).astype(np.float32)
    return train_df, val_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="omniasr_300m", choices=["omniasr_300m", "omniasr_1b", "omniasr_3b", "w2vbert_600m"])
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sources", default="reliable,religious")
    ap.add_argument("--uncertain-csv", default=None)
    ap.add_argument("--rel-weight", type=float, default=None, help="REL sample weight (default 1.50 clean / 2.20 w/ uncertain)")
    ap.add_argument("--blank-ent-weight", type=float, default=0.004, help="Hinged active-frame blank-entropy floor weight")
    ap.add_argument("--full-data", action="store_true")
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--stride2-after", type=int, default=-1)
    ap.add_argument("--use-tonal-physics", action="store_true")
    ap.add_argument("--tonal-hop-samples", type=int, default=320, help="Tonal physics hop samples (default 320 = 50Hz; pass 640 only for legacy 25Hz T2 checkpoints)")
    ap.add_argument("--tonal-voiced-median", action="store_true", default=False, help="Apply 3-frame F0 median ONLY on voiced frames (default False for legacy checkpoint parity; opt-in True for fresh models)")
    ap.add_argument("--no-tonal-in-loop", dest="tonal_in_loop", action="store_false", default=True, help="Disable zero-gated Pre-L0/Mid-L8 tonal injection on w2vbert_600m (legacy post-encoder only)")
    ap.add_argument("--mask-time-prob", type=float, default=0.05, help="w2v-BERT SpecAugment time mask prob when --aug is active (default 0.05)")
    ap.add_argument("--mask-time-length", type=int, default=6, help="w2v-BERT SpecAugment time mask span in 50Hz frames (default 6 = 120ms, tone-safe)")
    ap.add_argument("--mask-feature-prob", type=float, default=0.04, help="w2v-BERT SpecAugment feature mask prob when --aug is active (default 0.04)")
    ap.add_argument("--mask-feature-length", type=int, default=10, help="w2v-BERT SpecAugment feature mask span (default 10)")
    ap.add_argument("--speed-perturb-high", action="store_true", help="Add 1.15x/1.20x fast speech speed-perturb ratios for JML_S416 fast-speaker coverage")
    ap.add_argument("--save-optim", action="store_true", help="Save CPU-offloaded optimizer & scheduler states in checkpoints (default off for slim ckpts)")
    ap.add_argument("--resume-optim", action="store_true", help="Restore optimizer state from --resume checkpoint when present and compatible")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, cap total optimizer steps")
    ap.add_argument("--max-batch-sec", type=float, default=42.0)
    ap.add_argument("--max-bsz", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--max-seconds", type=float, default=16.0)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--val-limit", type=int, default=0, help="Quick dev subset if >0")
    ap.add_argument("--freeze-bottom-layers", type=int, default=0, help="Freeze bottom K acoustic layers for fast no_grad pass")
    ap.add_argument("--llrd", type=float, default=1.0, help="Layer-wise LR decay (e.g. 0.92 across encoder layers)")
    ap.add_argument("--use-8bit-adamw", action="store_true", help="Use PureTorchAdamW8bit (saves ~1.8GB VRAM on 8GB GPU)")
    ap.add_argument("--metric-sqrt-loss", action="store_true", help="Weight CTC loss by sqrt(target_len) toward micro-WER")
    ap.add_argument("--save-oof-every-best", action="store_true", help="Dump best_val_logits_fp16.npz at every new best epoch")
    ap.add_argument("--p2-weight", type=float, default=0.75, help="Sample weight for Train_uncertain p2 rows")
    ap.add_argument("--p13-weight", type=float, default=0.50, help="Sample weight for Train_uncertain p1/p3 rows")
    ap.add_argument("--include-all-uncertain", action="store_true", help="Include p1+p2+p3 Train_uncertain (use with --latent-softmax-uncertain)")
    ap.add_argument("--latent-softmax-uncertain", action="store_true", help="Apply Yusuyin Latent Softmax CTC on uncertain unmarked vowels")
    ap.add_argument("--partial-label-uncertain", action="store_true", help="Strip ALL tones on Train_uncertain rows & marginalize ALL tonal variants via exact logsumexp CTC + adjacent-frame tone consistency")
    ap.add_argument("--partial-smooth-w", type=float, default=0.25, help="Adjacent-frame tone-consistency weight when --partial-label-uncertain is active")
    ap.add_argument("--layerdrop", type=float, default=0.0, help="Encoder LayerDrop (e.g. 0.08; never drops anchor/tap layers)")
    ap.add_argument("--use-wls", action="store_true", help="Enable SUPERB learnable Weighted Layer Sum across [L8,L12,L16,L20,L24]")
    ap.add_argument("--use-inter-ctc", action="store_true", help="Enable 3-Tier Hierarchical InterCTC (L12 base + L18 atomic + Tone Aux)")
    ap.add_argument("--use-sc-ctc", action="store_true", help="Enable Zero-Init Self-Conditioned CTC at L18")
    ap.add_argument("--cr-ctc-alpha", type=float, default=0.0, help="CR-CTC dual-view stop-grad KL weight (e.g. 0.20; 0=off)")
    ap.add_argument("--cr-off-after-epoch", type=int, default=0, help="If >0, disable CR-CTC & LayerDrop after epoch K for fast 1-view cooldown")
    ap.add_argument("--ep2-max-batch-sec", type=float, default=36.0, help="Batch seconds when CR-CTC turns off in cooldown")
    ap.add_argument("--ep2-max-bsz", type=int, default=7, help="Max bsz when CR-CTC turns off in cooldown")
    ap.add_argument("--ep2-grad-accum", type=int, default=5, help="Grad accum when CR-CTC turns off in cooldown")
    ap.add_argument("--head-burnin-steps", type=int, default=0, help="Freeze encoder for first K steps so new heads settle with zero shock")
    ap.add_argument("--right-pad-samples", type=int, default=0, help="Post-norm zero right-pad samples on raw wav (e.g. 480 = 30ms to protect final ɔ́)")
    ap.add_argument("--ema-decay", type=float, default=0.9985, help="EMA decay (default 0.9985)")
    ap.add_argument("--ema-stride", type=int, default=8, help="Update CPU EMA every K steps (default 8 -> removes sync PCIe stall)")
    ap.add_argument("--vram-frac", type=float, default=0.86, help="Hard per-process CUDA VRAM fraction to prevent Windows WDDM spillover")
    ap.add_argument("--probe-every", type=int, default=400, help="Run fast 150-clip stratified live diagnostic probe every N steps (0=off)")
    ap.add_argument("--skip-step0", action="store_true", help="Skip step-0 zero-shot check")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing for faster training when VRAM fits")
    ap.add_argument("--w8a16-lora-r", type=int, default=0, help="If >0, quantize encoder Linear weights to W8A16 int8 + FP32 LoRA of rank r (for 1B teacher on 8GB GPU)")
    ap.add_argument("--w8a16-lora-alpha", type=float, default=64.0, help="LoRA alpha for W8A16 LoRA")
    ap.add_argument("--loraplus-ratio", type=float, default=12.0, help="LoRA+ eta_B / eta_A multiplier (default 12.0)")
    ap.add_argument("--kd-teacher-npz", default="", help="Optional CSR Top-8 50Hz 1B teacher KD logit cache (.npz)")
    ap.add_argument("--kd-alpha", type=float, default=0.0, help="Weight of Same-Rate 50Hz Frame-KL KD loss (e.g. 0.5)")
    ap.add_argument("--kd-temp", type=float, default=2.0, help="Temperature for Frame-KL KD (default 2.0)")
    ap.add_argument("--time-budget-min", type=float, default=0.0, help="Optional graceful stop after N minutes (saves Kaggle outputs before 12h timeout)")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (default 4; use 2 per rank in 2xT4 DDP)")
    ap.add_argument("--export-onnx", action="store_true", help="Auto-export clean QUInt8 ONNX at end")
    args = ap.parse_args()

    # Optional multi-GPU DDP (torchrun --nproc_per_node=2 on Kaggle 2x T4!)
    import datetime
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_ddp = local_rank >= 0
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        is_main = (rank == 0)
    else:
        rank = 0
        world_size = 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_main = True
    is_cuda = device.startswith("cuda")
    has_hw_bf16 = is_cuda and (torch.cuda.get_device_capability(local_rank if is_ddp else 0)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
    use_fp16_scaler = (is_cuda and amp_dtype == torch.float16)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    if is_cuda and 0.1 < args.vram_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, local_rank if is_ddp else 0)
        if is_main:
            print(f"[VRAM Guard] Per-process CUDA fraction capped at {args.vram_frac:.2f} | AMP={amp_dtype} | world_size={world_size}", flush=True)
    elif is_main:
        print(f"[Runtime] device={device} | AMP={amp_dtype} | scaler={use_fp16_scaler} | world_size={world_size}", flush=True)

    # Build canonical atomic vocab from reliable + religious
    rel_all = pd.read_csv(data_dir / "Train_reliable.csv")["transcription"].fillna("").tolist()
    bib_all = pd.read_csv(data_dir / "Train_religious.csv")["transcription"].fillna("").tolist()
    vocab = build_atomic_vocab(rel_all + bib_all, min_count=1)
    base_vocab, atom_to_base, tone_groups, atom_to_tone = build_hierarchical_maps(vocab)
    id_to_tok = [None] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[v] = k
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    train_df, val_df = load_training_dataframe(
        data_dir, sources, args.max_seconds, full_data=args.full_data,
        uncertain_csv=args.uncertain_csv, p2_weight=args.p2_weight,
        include_all_uncertain=args.include_all_uncertain, p13_weight=args.p13_weight,
        rel_weight=args.rel_weight,
    )
    if args.val_limit > 0:
        vg = val_df[val_df["id"].str.startswith("rel_")].head(args.val_limit)
        vb = val_df[val_df["id"].str.startswith("bib_")].head(args.val_limit // 2)
        val_df = pd.concat([vg, vb], ignore_index=True)

    n_unc = int(train_df["is_uncertain"].sum()) if "is_uncertain" in train_df.columns else 0
    print(
        f"Train utterances: {len(train_df):,} ({train_df.duration.sum()/3600:.2f} h | clean={len(train_df)-n_unc:,} unc={n_unc:,}) | "
        f"Val utterances: {len(val_df):,} ({val_df.duration.sum()/3600:.2f} h)",
        flush=True,
    )

    feature_extractor = None
    if args.arch == "w2vbert_600m":
        from w2vbert_featurizer_np import PureNumpyW2VBertFeaturizer
        feature_extractor = PureNumpyW2VBertFeaturizer()
        print("[Featurizer] Using PureNumpyW2VBertFeaturizer (exact 8.7e-6 HF parity, 10x faster CPU)", flush=True)

    model = FongbeCTCModel(
        arch=args.arch,
        vocab=vocab,
        num_layers=args.num_layers,
        stride2_after=args.stride2_after,
        use_tonal_physics=args.use_tonal_physics,
        freeze_bottom_layers=args.freeze_bottom_layers,
        layerdrop=args.layerdrop,
        use_wls=args.use_wls,
        use_inter_ctc=args.use_inter_ctc,
        use_sc_ctc=args.use_sc_ctc,
        base_vocab_size=len(base_vocab),
        apply_spec_augment=bool(args.aug),
        mask_time_prob=float(args.mask_time_prob),
        mask_time_length=int(args.mask_time_length),
        mask_feature_prob=float(args.mask_feature_prob),
        mask_feature_length=int(args.mask_feature_length),
        tonal_in_loop=bool(args.tonal_in_loop),
    )
    if args.w8a16_lora_r > 0:
        for cand in (SRC_DIR / "turbo20", SRC_DIR.parent / "rtx5060_turbo20" / "modules"):
            if cand.exists() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        from t04_int8_weightonly_fast_lora import inject_w8a16_lora  # noqa: E402
        qsum = inject_w8a16_lora(
            model,
            r=int(args.w8a16_lora_r),
            lora_alpha=float(args.w8a16_lora_alpha),
            lora_dropout=0.05,
            compute_dtype=amp_dtype,
            lora_dtype=torch.float32,
            skip_substrings=("lm_head", "ctc_head", "subsampling", "tonal_", "inter12_", "inter18_", "tone_aux_", "sc18_proj"),
            unfreeze_substrings=("lm_head", "tonal_pre_l0", "tonal_l0", "tonal_mid", "inter12_base_head", "inter18_atom_head", "tone_aux_head", "sc18_proj", "layer_norm"),
            freeze_non_lora=True,
            target_device=device,
        )
        if model.wls_logits is not None:
            model.wls_logits.requires_grad_(True)
        model.to(device)
        if device == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[W8A16-LoRA+] replaced={qsum.replaced_layers} lora_layers={qsum.lora_layers} "
            f"base_int8={qsum.base_int8_mb:.1f}MB lora_fp32={qsum.lora_param_mb:.1f}MB "
            f"(dense_bf16={qsum.dense_bf16_equiv_mb:.1f}MB) trainable={qsum.trainable_params/1e6:.2f}M",
            flush=True,
        )
    else:
        model = model.to(device)
    if not args.no_grad_ckpt:
        model.enable_gradient_checkpointing()
    else:
        print("[GradCkpt] Disabled (--no-grad-ckpt) for maximum throughput", flush=True)

    resumed_optim_sd = None
    resume_cv_score: Optional[float] = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        ckpt_model = ckpt["model"]
        ckpt_args = dict(ckpt.get("args") or {})
        if isinstance(ckpt.get("cv"), dict) and ckpt["cv"].get("composite_test_weighted") is not None:
            resume_cv_score = float(ckpt["cv"]["composite_test_weighted"])
        if ckpt_args.get("tonal_voiced_median", False) and not args.tonal_voiced_median:
            args.tonal_voiced_median = True
            if is_main:
                print("[Resume] Inherited tonal_voiced_median=True from checkpoint for exact F0 parity.", flush=True)
        # Preserve exact checkpoint mid_inject_idx when resuming a checkpoint with stored mid_inject_idx or live tonal_mid!
        n_enc_l_res = len(model._get_encoder_layers())
        default_mid_res = max(1, n_enc_l_res // 3)
        has_live_mid = (
            "tonal_mid.gate_alpha" in ckpt_model
            and abs(float(ckpt_model["tonal_mid.gate_alpha"].detach().float().item())) >= 1e-7
        )
        if "mid_inject_idx" in ckpt_args or has_live_mid:
            ckpt_mid = int(ckpt_args.get("mid_inject_idx", default_mid_res))
            if 0 <= ckpt_mid < n_enc_l_res and ckpt_mid != model.mid_inject_idx:
                model.mid_inject_idx = ckpt_mid
                model.protected_layers.add(ckpt_mid)
                if model.tonal_mid is not None and model.arch == "w2vbert_600m":
                    want_grad = not (args.freeze_bottom_layers > model.mid_inject_idx)
                    for p in model.tonal_mid.parameters():
                        p.requires_grad = want_grad
                    if not want_grad and is_main:
                        print(
                            f"[WARN B2-2] Resumed ckpt pinned mid_inject_idx={ckpt_mid} < freeze_bottom_layers={args.freeze_bottom_layers}; tonal_mid frozen.",
                            flush=True,
                        )
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in ckpt_model.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        skipped_shape = [k for k, v in ckpt_model.items() if k in cur_sd and cur_sd[k].shape != v.shape]
        # Zero-shock guard: when warm-starting zero-gated tonal_mid from a legacy checkpoint whose
        # tonal_mid was dead (no gate_alpha & zero proj), keep fresh small-init proj + gate_alpha=0.0
        # so Step 0 has 0.0 shock AND Step 1 has non-zero gradient!
        if (
            model.tonal_mid is not None
            and getattr(model.tonal_mid, "zero_gate", False)
            and "tonal_mid.gate_alpha" not in ckpt_model
        ):
            for k in list(compat_sd.keys()):
                if k.startswith("tonal_mid."):
                    del compat_sd[k]
        missing, unexpected = model.load_state_dict(compat_sd, strict=False)
        if model.inter18_atom_head is not None and "inter18_atom_head.weight" not in compat_sd:
            model.inter18_atom_head.load_state_dict(model.lm_head.state_dict())
        if args.resume_optim and "optimizer" in ckpt:
            resumed_optim_sd = ckpt["optimizer"]
        n_resumed = len(compat_sd)
        del ckpt, ckpt_model, compat_sd, cur_sd
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        print(
            f"Resumed {n_resumed} tensors from {args.resume} "
            f"(missing={len(missing)}, skipped_shape={skipped_shape}, optim_found={resumed_optim_sd is not None}, "
            f"resume_cv={resume_cv_score}, mid_inject_idx={model.mid_inject_idx})",
            flush=True,
        )
    args.mid_inject_idx = int(model.mid_inject_idx)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"Model: {args.arch} | total={n_params:.1f}M trainable={n_train:.1f}M | tonal_L0L8={args.use_tonal_physics} "
        f"(in_loop={model.tonal_in_loop} hop={args.tonal_hop_samples}) | spec_aug={model.apply_spec_augment} | "
        f"wls={args.use_wls} | inter_ctc={args.use_inter_ctc} | sc_ctc={args.use_sc_ctc} | "
        f"cr_alpha={args.cr_ctc_alpha} | cr_off_ep={args.cr_off_after_epoch} | burnin={args.head_burnin_steps} | "
        f"rpad={args.right_pad_samples} | ld={args.layerdrop}",
        flush=True,
    )

    # Parameter groups: optional LLRD across encoder layers + higher LR for head/tonal/WLS/SC-CTC/InterCTC
    import re
    HEAD_KEYS = ("lm_head", "tonal_pre_l0", "tonal_l0", "tonal_mid", "tonal_sidecar", "down", "tone_aux_head", "inter12_base_head", "inter18_atom_head", "sc18_proj", "wls_logits")
    n_enc_layers = len(model._get_encoder_layers())
    param_groups = []
    if args.w8a16_lora_r > 0:
        lora_a_p, lora_b_p, norm_p, head_p, other_p = [], [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_p.append(p)
            elif name.endswith(".lora_A") or ".lora_A." in name:
                lora_a_p.append(p)
            elif name.endswith(".lora_B") or ".lora_B." in name:
                lora_b_p.append(p)
            elif "norm" in name.lower():
                norm_p.append(p)
            else:
                other_p.append(p)
        lr_b = args.lr_enc * float(args.loraplus_ratio)
        if lora_a_p:
            param_groups.append({"params": lora_a_p, "lr": args.lr_enc, "weight_decay": 0.01})
        if lora_b_p:
            param_groups.append({"params": lora_b_p, "lr": lr_b, "weight_decay": 0.0})
        if norm_p:
            param_groups.append({"params": norm_p, "lr": min(2.0e-4, args.lr_head), "weight_decay": 0.0})
        if other_p:
            param_groups.append({"params": other_p, "lr": args.lr_enc, "weight_decay": 0.01})
        if head_p:
            param_groups.append({"params": head_p, "lr": args.lr_head, "weight_decay": 0.01})
        print(
            f"[LoRA+ lambda={args.loraplus_ratio:.1f}] A={len(lora_a_p)}@{args.lr_enc:.2e} | "
            f"B={len(lora_b_p)}@{lr_b:.2e} | norm={len(norm_p)}@{min(2.0e-4, args.lr_head):.2e} | head={len(head_p)}@{args.lr_head:.2e}",
            flush=True,
        )
    elif args.llrd < 1.0:
        layer_buckets: Dict[float, List[nn.Parameter]] = {}
        head_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_params.append(p)
                continue
            m = re.search(r"layers\.(\d+)\.", name)
            if m is not None:
                li = int(m.group(1))
                scale = args.llrd ** (max(0, n_enc_layers - 1 - li))
            elif any(k in name for k in ("encode_positions", "embed_positions", "subsampling", "feature_projection", "masked_spec_embed")):
                scale = args.llrd ** n_enc_layers
            else:
                scale = 1.0
            lr_g = round(args.lr_enc * scale, 10)
            layer_buckets.setdefault(lr_g, []).append(p)
        for lr_g in sorted(layer_buckets.keys(), reverse=True):
            param_groups.append({"params": layer_buckets[lr_g], "lr": lr_g})
        if head_params:
            param_groups.append({"params": head_params, "lr": args.lr_head})
        print(
            f"[LLRD={args.llrd}] {len(layer_buckets)} enc groups: "
            f"top={max(layer_buckets):.2e} .. bot={min(layer_buckets):.2e} | head={args.lr_head:.2e}",
            flush=True,
        )
    else:
        head_params, enc_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_params.append(p)
            else:
                enc_params.append(p)
        param_groups = [{"params": enc_params, "lr": args.lr_enc}, {"params": head_params, "lr": args.lr_head}]

    if args.use_8bit_adamw:
        for cand in (SRC_DIR / "turbo20", SRC_DIR.parent / "rtx5060_turbo20" / "modules"):
            if cand.exists() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        from t06_8bit_adamw_pure_torch import PureTorchAdamW8bit  # noqa: E402
        optimizer = PureTorchAdamW8bit(
            param_groups,
            lr=args.lr_enc,
            weight_decay=0.01,
            betas=(0.9, 0.98),
        )
        print("[Optimizer] PureTorchAdamW8bit active (3.9x smaller optimizer VRAM)", flush=True)
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=0.01,
            betas=(0.9, 0.98),
        )

    def _cpu_optim_state_dict(opt: torch.optim.Optimizer) -> Dict[str, Any]:
        """Recursively detach & copy optimizer state tensors to CPU (zero GPU VRAM spike during save!)."""
        sd_raw = opt.state_dict()
        state_cpu: Dict[Any, Any] = {}
        for pid, st in sd_raw.get("state", {}).items():
            if isinstance(st, dict):
                state_cpu[pid] = {
                    sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in st.items()
                }
            else:
                state_cpu[pid] = st
        return {"state": state_cpu, "param_groups": copy.deepcopy(sd_raw.get("param_groups", []))}

    if resumed_optim_sd is not None:
        saved_lrs = [pg["lr"] for pg in optimizer.param_groups]
        try:
            optimizer.load_state_dict(resumed_optim_sd)
            # Re-apply current CLI stage LRs so Stage-2 cooldown LR overrides Stage-1 LR cleanly!
            for pg, lr_val in zip(optimizer.param_groups, saved_lrs):
                pg["lr"] = lr_val
                pg["initial_lr"] = lr_val
            if is_main:
                print(f"[Optimizer] Resumed optimizer state ({len(resumed_optim_sd.get('state', {}))} param states, CLI LRs preserved)", flush=True)
        except Exception as exc:
            if is_main:
                print(f"[Optimizer WARN] Could not resume optimizer state cleanly ({exc}); starting fresh AdamW moments.", flush=True)
        del resumed_optim_sd
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    all_tone_groups, atom_to_unmarked = build_all_tone_groups(vocab)
    if args.partial_label_uncertain and is_main:
        print(
            f"[PartialLabelTonalCTC] Active on Train_uncertain: {len(all_tone_groups)} tonal base families marginalized "
            f"(smooth_w={args.partial_smooth_w:.3f}); Gold rows use exact tonal CTC.",
            flush=True,
        )

    kd_active = bool(args.kd_teacher_npz and args.kd_alpha > 0.0 and Path(args.kd_teacher_npz).is_file())
    train_ds = FongbeDataset(
        train_df, vocab, input_mode=model.input_mode, feature_extractor=feature_extractor,
        use_tonal_physics=args.use_tonal_physics, augment=args.aug, with_labels=True,
        atom_to_base=atom_to_base if args.use_inter_ctc else None,
        atom_to_tone=atom_to_tone if args.use_inter_ctc else None,
        right_pad_samples=args.right_pad_samples,
        kd_mode=kd_active,
        tonal_hop_samples=args.tonal_hop_samples,
        speed_perturb_high=bool(args.speed_perturb_high),
        tonal_voiced_median=bool(args.tonal_voiced_median),
        partial_label_uncertain=bool(args.partial_label_uncertain),
        atom_to_unmarked=atom_to_unmarked if args.partial_label_uncertain else None,
    )
    # R4: Fixed epoch normalization constant Z_const so per_utt / sqrt(n_syl) aligns 1.000x with score.py!
    _ctc_mask_df = (train_df["soft_kd_only"].values == 0) if "soft_kd_only" in train_df.columns else np.ones(len(train_df), dtype=bool)
    _w_df = train_df["sample_weight"].values[_ctc_mask_df]
    _ns_df = np.maximum(1.0, train_df["n_syl"].values[_ctc_mask_df])
    z_const_sqrt = float(np.sum(_w_df * np.sqrt(_ns_df)) / max(1e-6, np.sum(_w_df))) if len(_w_df) else 5.10
    est_steps_total = 0
    for ep_i in range(1, args.epochs + 1):
        ep_cr_off = (args.cr_off_after_epoch > 0 and ep_i > args.cr_off_after_epoch)
        b_sec = args.ep2_max_batch_sec if ep_cr_off else args.max_batch_sec
        b_max = args.ep2_max_bsz if ep_cr_off else args.max_bsz
        g_acc = args.ep2_grad_accum if ep_cr_off else args.grad_accum
        est_steps_total += max(1, len(dynamic_duration_batches(train_ds.durations, b_sec, b_max, shuffle=False)) // (g_acc * world_size))
    total_steps = args.max_steps if args.max_steps > 0 else est_steps_total
    warmup_steps = min(400, max(50, int(0.06 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    ema = EMA(model, decay=args.ema_decay, stride=args.ema_stride, is_resume=bool(args.resume)) if is_main else None
    if is_main:
        eff_ema_steps = max(0, total_steps - int(args.head_burnin_steps))
        ema_init_ret = EMA.estimate_init_retention(args.ema_decay, args.ema_stride, eff_ema_steps, is_resume=bool(args.resume))
        print(
            f"[EMA] decay={args.ema_decay} stride={args.ema_stride} is_resume={bool(args.resume)} eff_steps={eff_ema_steps} | "
            f"init_ckpt_retention={ema_init_ret:.4f} ({ema_init_ret*100:.2f}%)",
            flush=True,
        )
        if eff_ema_steps > 0 and ema_init_ret > 0.05:
            rec_decay = EMA.recommend_decay(eff_ema_steps, target_retention=0.007)
            print(
                f"[EMA WARN] Initial-checkpoint retention is {ema_init_ret*100:.1f}% (> 5.0%!) over {eff_ema_steps} steps "
                f"with decay={args.ema_decay}, stride={args.ema_stride}. For short cooldowns, consider "
                f"--ema-decay {rec_decay:.4f} (e.g. 0.995 for 1000 steps -> 0.67% retention).",
                flush=True,
            )
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16_scaler)
    train_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True) if is_ddp else model

    def _compute_atomic_ctc(
        logits_bv: torch.Tensor,
        targets: torch.Tensor,
        out_lens: torch.Tensor,
        target_lens: torch.Tensor,
        eff_w: torch.Tensor,
        is_unc: torch.Tensor,
        n_syl: Optional[torch.Tensor] = None,
        w_denom: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lp = F.log_softmax(logits_bv.float(), dim=-1).transpose(0, 1)  # (T, B, V)
        ol = out_lens.clamp(max=lp.shape[0])
        if args.partial_label_uncertain and bool(is_unc.any().item()):
            lp_lat = apply_latent_softmax(lp, all_tone_groups)
            lp_eff = torch.where(is_unc.view(1, -1, 1), lp_lat, lp)
        elif args.latent_softmax_uncertain and bool(is_unc.any().item()):
            lp_lat = apply_latent_softmax(lp, tone_groups)
            lp_eff = torch.where(is_unc.view(1, -1, 1), lp_lat, lp)
        else:
            lp_eff = lp
        if float(eff_w.sum().item()) <= 1e-6:
            return logits_bv.new_zeros((), dtype=torch.float32), lp
        denom = float(w_denom) if (w_denom is not None and w_denom > 0.0) else eff_w.sum().clamp(min=1e-6)
        with torch.backends.cudnn.flags(enabled=False):
            per_utt = ctc_loss_fn(lp_eff, targets, ol, target_lens)
        if args.metric_sqrt_loss and n_syl is not None:
            # R4 + B1-4 + B2-1 fix: Exact score.py E_i / sqrt(n_i) / Z_const / 2.6 normalized by fixed epoch w_denom!
            # Keeps CTC O(1) aligned with blank_ent, CR-CTC, inter12, tone_aux & KD (fixes 4.89x inflation!).
            scale = (per_utt / n_syl.float().clamp(min=1.0).sqrt()) / max(1.0, z_const_sqrt)
            loss_v = (scale * eff_w).sum() / denom / 2.6
        else:
            per_char = per_utt / target_lens.float().clamp(min=1.0)
            loss_v = (per_char * eff_w).sum() / denom
        if args.partial_label_uncertain and args.partial_smooth_w > 0.0 and bool(is_unc.any().item()):
            loss_v = loss_v + float(args.partial_smooth_w) * compute_adjacent_tone_smooth_loss(
                lp, all_tone_groups, ol, is_unc
            )
        # R4: Hinged Active-Frame Blank-Entropy Floor (prevents overconfident deletion bias & boosts beam diversity)
        if args.blank_ent_weight > 0.0:
            p_b = lp[:, :, 0].exp()
            T_cur = lp.shape[0]
            valid_t = (torch.arange(T_cur, device=lp.device).unsqueeze(1) < ol.unsqueeze(0))
            act_m = valid_t & (p_b < 0.98)
            if bool(act_m.any().item()):
                ent = -(lp.exp() * lp).sum(dim=-1)
                hinge = F.relu(0.22 - ent)[act_m].mean()
                loss_v = loss_v + float(args.blank_ent_weight) * hinge
        return loss_v, lp

    def _compute_cr_kl(
        lp_a: torch.Tensor,
        lp_b: torch.Tensor,
        out_lens: torch.Tensor,
        target_lens: torch.Tensor,
        eff_w: torch.Tensor,
        w_denom: Optional[float] = None,
    ) -> torch.Tensor:
        if float(eff_w.sum().item()) <= 1e-6:
            return lp_a.new_zeros((), dtype=torch.float32)
        T = lp_a.shape[0]
        ol = out_lens.clamp(max=T)
        valid_t = (torch.arange(T, device=lp_a.device).unsqueeze(1) < ol.unsqueeze(0)).float()
        p_a = lp_a.exp().detach()
        p_b = lp_b.exp().detach()
        # Einstein-04: downweight silent blank-blank agreement frames (0.35) to focus 3x more KL on tonal vowel nuclei!
        both_blank = (p_a[:, :, 0] > 0.90) & (p_b[:, :, 0] > 0.90)
        frame_w = valid_t * torch.where(both_blank, torch.full_like(valid_t, 0.35), torch.ones_like(valid_t))
        kl_ab = (p_b * (lp_b.detach() - lp_a)).sum(dim=-1)
        kl_ba = (p_a * (lp_a.detach() - lp_b)).sum(dim=-1)
        kl_utt = (0.5 * (kl_ab + kl_ba) * frame_w).sum(dim=0) / target_lens.float().clamp(min=1.0)
        denom = float(w_denom) if (w_denom is not None and w_denom > 0.0) else eff_w.sum().clamp(min=1e-6)
        return (kl_utt * eff_w).sum() / denom

    kd_store = None
    if args.kd_teacher_npz and args.kd_alpha > 0.0 and Path(args.kd_teacher_npz).is_file():
        kd_store = CSRTeacherKDStore(Path(args.kd_teacher_npz))
        print(f"[50Hz Teacher KD] Loaded {len(kd_store.uids):,} clips from {Path(args.kd_teacher_npz).name} | alpha={args.kd_alpha} T={args.kd_temp}", flush=True)

    def _compute_teacher_kd(
        student_logits: torch.Tensor,
        batch_ids: Sequence[str],
        out_lens_b: torch.Tensor,
        kd_w_b: torch.Tensor,
        frame_kd_ok_b: Optional[torch.Tensor] = None,
        w_denom: Optional[float] = None,
    ) -> Optional[torch.Tensor]:
        if kd_store is None:
            return None
        B_s, T_s, V_s = student_logits.shape
        T_kd = float(args.kd_temp)
        tot_loss = student_logits.new_zeros((), dtype=torch.float32)
        tot_w = 0.0
        for i, uid in enumerate(batch_ids):
            # R4+R6 CRITICAL FIX: NEVER align speed-perturbed audio against 1.0x cached Frame-KL logits!
            if frame_kd_ok_b is not None and not bool(frame_kd_ok_b[i].item()):
                continue
            if uid not in kd_store:
                continue
            t_lp_np, t_sup_np = kd_store.get_dense_with_support(uid, blank_id=0)
            L_stu = min(int(out_lens_b[i].item()), T_s)
            if L_stu <= 0 or t_lp_np.shape[0] <= 0:
                continue
            # R2+R6 Exact CTC 2-frame pair marginalization for 50Hz teacher -> 25Hz student!
            if t_lp_np.shape[0] >= int(1.75 * L_stu):
                n_pairs = t_lp_np.shape[0] // 2
                p1 = np.exp(np.clip(t_lp_np[0 : 2 * n_pairs : 2], -30.0, 0.0))
                p2 = np.exp(np.clip(t_lp_np[1 : 2 * n_pairs : 2], -30.0, 0.0))
                pb1, pb2 = p1[:, 0:1], p2[:, 0:1]
                p_25 = pb1 * p2 + p1 * pb2 + p1 * p2
                p_25[:, 0:1] = pb1 * pb2
                p_25 = np.clip(p_25, 1e-12, 1.0)
                p_25 /= np.sum(p_25, axis=-1, keepdims=True)
                t_lp_np = np.log(p_25).astype(np.float32)
                t_sup_np = t_sup_np[0 : 2 * n_pairs : 2] | t_sup_np[1 : 2 * n_pairs : 2]
            L_use = min(L_stu, int(t_lp_np.shape[0]))
            if L_use <= 0:
                continue
            t_lp = torch.from_numpy(t_lp_np[:L_use]).to(device=student_logits.device, dtype=torch.float32)
            t_sup = torch.from_numpy(t_sup_np[:L_use]).to(device=student_logits.device, dtype=torch.bool)
            # B3-3 fix: Exact Chain-Rule Sparse-KD (binary sup-vs-tail @ T=1 + p_act * T^2 * cond_KL @ T; NO extra outer T^2!)
            kl_f = chain_rule_sparse_kd_kl(t_lp, student_logits[i, :L_use], active_mask=t_sup, temp=T_kd, blank_id=0)
            blank_p = t_lp[:, 0].exp()
            fw = torch.where(blank_p > 0.90, torch.full_like(blank_p, 0.35), torch.ones_like(blank_p))
            kl_utt = (kl_f * fw).sum() / fw.sum().clamp(min=1.0)
            wi = float(kd_w_b[i].item())
            tot_loss = tot_loss + wi * kl_utt
            tot_w += wi
        if tot_w <= 0.0:
            return None
        denom = float(w_denom) if (w_denom is not None and w_denom > 0.0) else tot_w
        return tot_loss / denom

    meta = vars(args).copy()
    meta["vocab_size"] = len(vocab)
    meta["mid_inject_idx"] = int(model.mid_inject_idx)
    meta["tonal_voiced_median"] = bool(args.tonal_voiced_median)
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Initialize best_score safely: avoid overwriting a stronger ckpt when resuming in-place into the same out_dir!
    same_best_target = bool(
        args.resume
        and (out_dir / "best_ema.pt").is_file()
        and Path(args.resume).resolve() == (out_dir / "best_ema.pt").resolve()
    )
    best_score = float(resume_cv_score) if (same_best_target and resume_cv_score is not None) else 999.0
    global_step = 0
    t_start = time.time()
    t_last_100 = t_start
    metrics_jsonl = out_dir / "metrics_live.jsonl"

    # B1-1 / B2-7 fix: Fixed seed=42 stratified 300-clip diagnostic probe (200 GEN across all 14 speakers + 100 REL)
    probe_df = None
    if args.probe_every > 0 and len(val_df) > 0:
        probe_df = build_stratified_probe_df(val_df, n_gen=200, n_rel=100, seed=42)

    def _log_jsonl(obj: Dict):
        with open(metrics_jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _grad_bucket_norms() -> Dict[str, float]:
        b_sq = {"bot": 0.0, "mid": 0.0, "top": 0.0, "head": 0.0, "tonal": 0.0}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            gn2 = float(p.grad.detach().float().pow(2).sum().item())
            if any(k in name for k in ("tonal_pre_l0", "tonal_l0", "tonal_mid", "tonal_sidecar")):
                b_sq["tonal"] += gn2
            elif any(k in name for k in ("lm_head", "down", "tone_aux_head", "inter12_base_head", "inter18_atom_head", "sc18_proj", "wls_logits")):
                b_sq["head"] += gn2
            else:
                m = re.search(r"layers\.(\d+)\.", name)
                if m is not None:
                    li = int(m.group(1))
                    if li < 8:
                        b_sq["bot"] += gn2
                    elif li < 16:
                        b_sq["mid"] += gn2
                    else:
                        b_sq["top"] += gn2
                else:
                    b_sq["top"] += gn2
        return {k: round(math.sqrt(v), 4) for k, v in b_sq.items()}

    # Step-0 apples-to-apples baseline probe on probe_df (respects --skip-step0!)
    if is_main and probe_df is not None and args.probe_every > 0 and (not args.skip_step0):
        t_p0 = time.time()
        rep_p0, preds_p0 = run_validation(
            model, probe_df, vocab, id_to_tok, device, feature_extractor, data_dir,
            save_logits_path=None, right_pad_samples=args.right_pad_samples,
            tonal_hop_samples=args.tonal_hop_samples,
            tonal_voiced_median=bool(args.tonal_voiced_median),
        )
        rel_nh0 = compute_rel_no_hdr_score(preds_p0, probe_df)
        rel_nh0_s = f"{rel_nh0:.5f}" if rel_nh0 is not None else "n/a"
        print(
            f"  [STEP 0 PROBE ({time.time()-t_p0:.1f}s)] "
            f"COMP={rep_p0['composite_test_weighted']:.5f} | "
            f"GEN={rep_p0['general']['score']:.5f} (seg={rep_p0['general']['segmental_SER_without_tones']:.4f} ter={rep_p0['general']['TER_conditional']:.4f}) | "
            f"REL={rep_p0['religious']['score']:.5f} (REL_no_hdr={rel_nh0_s} seg={rep_p0['religious']['segmental_SER_without_tones']:.4f} ter={rep_p0['religious']['TER_conditional']:.4f})",
            flush=True,
        )
        _log_jsonl({
            "kind": "probe", "epoch": 0, "step": 0,
            "comp": round(float(rep_p0["composite_test_weighted"]), 6),
            "gen": round(float(rep_p0["general"]["score"]), 6),
            "rel": round(float(rep_p0["religious"]["score"]), 6),
            "rel_no_hdr": round(float(rel_nh0), 6) if rel_nh0 is not None else None,
            "gen_seg_ser": round(float(rep_p0["general"]["segmental_SER_without_tones"]), 6),
            "gen_cond_ter": round(float(rep_p0["general"]["TER_conditional"]), 6),
            "rel_seg_ser": round(float(rep_p0["religious"]["segmental_SER_without_tones"]), 6),
            "rel_cond_ter": round(float(rep_p0["religious"]["TER_conditional"]), 6),
            "elapsed_m": 0.0,
        })
    if is_ddp:
        dist.barrier()

    enc_param_set = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in HEAD_KEYS)]

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        ep_cr_off = (args.cr_off_after_epoch > 0 and epoch > args.cr_off_after_epoch)
        if ep_cr_off:
            # B1-6 / B3-4 fix: zero layerdrop on ALL three encoder config locations (OmniASR + w2v-BERT-2.0)!
            model.encoder.layerdrop = 0.0
            if getattr(model.encoder, "config", None) is not None and hasattr(model.encoder.config, "layerdrop"):
                model.encoder.config.layerdrop = 0.0
            if (
                getattr(model.encoder, "encoder", None) is not None
                and getattr(model.encoder.encoder, "config", None) is not None
                and hasattr(model.encoder.encoder.config, "layerdrop")
            ):
                model.encoder.encoder.config.layerdrop = 0.0
            b_sec, b_max, g_acc = args.ep2_max_batch_sec, args.ep2_max_bsz, args.ep2_grad_accum
            if is_main:
                print(f"[Epoch {epoch}] Fast 1-View Cooldown Mode: CR-CTC=OFF, LayerDrop=0.0, max_sec={b_sec}, max_bsz={b_max}, grad_accum={g_acc}", flush=True)
        else:
            b_sec, b_max, g_acc = args.max_batch_sec, args.max_bsz, args.grad_accum
        # Synchronized jittered shuffle across DDP ranks so every rank executes the exact same step count!
        random.seed(args.seed + epoch * 997)
        batches_all = dynamic_duration_batches(train_ds.durations, b_sec, b_max, shuffle=True, jitter_sec=0.5)
        # B2-1 fix: Fixed per-microbatch epoch weight constants (identical across all DDP ranks)
        # so homogeneous UNC/REL/bsz=1 microbatches NEVER cancel sample_weight or speaker caps!
        _n_batches_ep = max(1, len(batches_all))
        _tot_ctc_w_ep = sum(
            train_ds.weights[i] * (0.0 if train_ds.soft_kd_only[i] else 1.0)
            for b in batches_all
            for i in b
        )
        _tot_all_w_ep = sum(train_ds.weights[i] for b in batches_all for i in b)
        const_ctc_w = max(1e-6, float(_tot_ctc_w_ep) / float(_n_batches_ep))
        const_all_w = max(1e-6, float(_tot_all_w_ep) / float(_n_batches_ep))
        if kd_store is not None:
            _kd_avail_w_ep = sum(train_ds.weights[i] for b in batches_all for i in b if train_ds.ids[i] in kd_store)
            _kd_keep_frac = 0.75 if args.aug else 1.0
            const_kd_w = max(1e-6, float(_kd_avail_w_ep * _kd_keep_frac) / float(_n_batches_ep))
        else:
            const_kd_w = const_all_w

        batches = batches_all
        if is_ddp:
            n_keep = (len(batches_all) // (world_size * g_acc)) * (world_size * g_acc)
            batches = batches_all[rank:n_keep:world_size]
        loader = DataLoader(
            train_ds, batch_sampler=batches,
            collate_fn=make_collate(model.input_mode, args.use_tonal_physics),
            num_workers=args.num_workers, pin_memory=True, prefetch_factor=3 if args.num_workers > 0 else None, persistent_workers=False,
        )
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        run_loss = []

        for batch in loader:
            inp = batch["inputs"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            tonal = batch["tonal"].to(device, non_blocking=True) if batch["tonal"] is not None else None
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lengths"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)
            is_unc = batch["is_uncertain"].to(device, non_blocking=True)
            soft_kd_only = batch["soft_kd_only"].to(device, non_blocking=True)
            n_syl = batch["n_syl"].to(device, non_blocking=True)
            frame_kd_ok = batch["frame_kd_ok"].to(device, non_blocking=True)
            out_lens = model.compute_output_lengths(batch["input_lengths"]).to(device)
            base_targets = batch["base_targets"].to(device, non_blocking=True) if "base_targets" in batch else None
            base_tlens = batch["base_target_lengths"].to(device, non_blocking=True) if "base_target_lengths" in batch else None
            tone_targets = batch["tone_targets"].to(device, non_blocking=True) if "tone_targets" in batch else None
            tone_tlens = batch["tone_target_lengths"].to(device, non_blocking=True) if "tone_target_lengths" in batch else None

            burnin_active = (args.head_burnin_steps > 0 and global_step < args.head_burnin_steps)
            # R4+R6 CRITICAL FIX: zero hard CTC weight on Tier-3 soft_kd_only==1 rows (pure Soft-KD only!)
            ctc_w = weights * (~soft_kd_only).float()
            # [T2V3-2XT4-PATCH:mel_cr_loop]
            use_cr = (args.cr_ctc_alpha > 0.0) and (not ep_cr_off) and (not burnin_active) and (model.input_mode in ("raw", "mel"))
            B = inp.shape[0]
            inter_ramp = min(1.0, float(global_step + 1) / 300.0)

            sync_now = ((micro + 1) % g_acc == 0)
            ddp_ctx = train_model.no_sync() if (is_ddp and not sync_now) else contextlib.nullcontext()
            finite_micro = False
            with ddp_ctx:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
                    logits, aux = train_model(inp, attention_mask=mask, tonal_feats=tonal, cr_dual_view=use_cr)
                    if use_cr:
                        loss_a, lp_a = _compute_atomic_ctc(logits[:B], targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)
                        loss_b, lp_b = _compute_atomic_ctc(logits[B:], targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)
                        loss = 0.5 * (loss_a + loss_b)
                        alpha_now = args.cr_ctc_alpha * min(1.0, float(max(0, global_step - args.head_burnin_steps) + 1) / 400.0)
                        loss = loss + alpha_now * _compute_cr_kl(lp_a, lp_b, out_lens, target_lens, weights, w_denom=const_all_w)
                    else:
                        loss, _ = _compute_atomic_ctc(logits, targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)

                    # 3-Tier Hierarchical InterCTC (ramped over 300 steps -> zero warm-start shock!)
                    if "inter12_base" in aux and base_targets is not None and float(ctc_w.sum().item()) > 1e-6:
                        z12 = aux["inter12_base"]
                        with torch.backends.cudnn.flags(enabled=False):
                            if use_cr:
                                l12_a = (ctc_loss_fn(F.log_softmax(z12[:B].float(), dim=-1).transpose(0, 1), base_targets, out_lens.clamp(max=z12.shape[1]), base_tlens) / base_tlens.float().clamp(min=1.0))
                                l12_b = (ctc_loss_fn(F.log_softmax(z12[B:].float(), dim=-1).transpose(0, 1), base_targets, out_lens.clamp(max=z12.shape[1]), base_tlens) / base_tlens.float().clamp(min=1.0))
                                loss_12 = (0.5 * (l12_a + l12_b) * ctc_w).sum() / const_ctc_w
                            else:
                                l12 = ctc_loss_fn(F.log_softmax(z12.float(), dim=-1).transpose(0, 1), base_targets, out_lens.clamp(max=z12.shape[1]), base_tlens) / base_tlens.float().clamp(min=1.0)
                                loss_12 = (l12 * ctc_w).sum() / const_ctc_w
                        loss = loss + (0.20 * inter_ramp) * loss_12

                    if "inter18_atom" in aux and float(ctc_w.sum().item()) > 1e-6:
                        z18 = aux["inter18_atom"]
                        if use_cr:
                            l18_a, _ = _compute_atomic_ctc(z18[:B], targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)
                            l18_b, _ = _compute_atomic_ctc(z18[B:], targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)
                            loss = loss + (0.20 * inter_ramp) * 0.5 * (l18_a + l18_b)
                        else:
                            l18, _ = _compute_atomic_ctc(z18, targets, out_lens, target_lens, ctc_w, is_unc, n_syl=n_syl, w_denom=const_ctc_w)
                            loss = loss + (0.20 * inter_ramp) * l18

                    if "tone_aux" in aux and tone_targets is not None and tone_targets.numel() > 0:
                        clean_m = (~is_unc) & (tone_tlens > 0) & (ctc_w > 0.0)
                        if bool(clean_m.any().item()):
                            c_idx = torch.where(clean_m)[0]
                            offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=device), tone_tlens.cumsum(0)[:-1]])
                            t_slices = [tone_targets[offsets[i] : offsets[i] + tone_tlens[i]] for i in c_idx.tolist()]
                            t_cat = torch.cat(t_slices)
                            t_clens = tone_tlens[c_idx]
                            w_tc = ctc_w[c_idx]
                            ol_tc = out_lens[c_idx]
                            if use_cr:
                                zt_a = F.log_softmax(aux["tone_aux"][:B][c_idx].float(), dim=-1).transpose(0, 1)
                                zt_b = F.log_softmax(aux["tone_aux"][B:][c_idx].float(), dim=-1).transpose(0, 1)
                                with torch.backends.cudnn.flags(enabled=False):
                                    lt_a = ctc_loss_fn(zt_a, t_cat, ol_tc.clamp(max=zt_a.shape[0]), t_clens) / t_clens.float().clamp(min=1.0)
                                    lt_b = ctc_loss_fn(zt_b, t_cat, ol_tc.clamp(max=zt_b.shape[0]), t_clens) / t_clens.float().clamp(min=1.0)
                                lt_val = (0.5 * (lt_a + lt_b) * w_tc).sum() / const_ctc_w
                            else:
                                zt_c = F.log_softmax(aux["tone_aux"][c_idx].float(), dim=-1).transpose(0, 1)
                                with torch.backends.cudnn.flags(enabled=False):
                                    lt = ctc_loss_fn(zt_c, t_cat, ol_tc.clamp(max=zt_c.shape[0]), t_clens) / t_clens.float().clamp(min=1.0)
                                lt_val = (lt * w_tc).sum() / const_ctc_w
                            loss = loss + (0.10 * inter_ramp) * lt_val

                    if kd_store is not None and args.kd_alpha > 0.0 and not burnin_active:
                        # Pure Soft-KD uses full `weights` (including Tier-3 soft_kd_only==1!) gated strictly on frame_kd_ok!
                        if use_cr:
                            kd_a = _compute_teacher_kd(logits[:B], batch["ids"], out_lens, weights, frame_kd_ok_b=frame_kd_ok, w_denom=const_kd_w)
                            kd_b = _compute_teacher_kd(logits[B:], batch["ids"], out_lens, weights, frame_kd_ok_b=frame_kd_ok, w_denom=const_kd_w)
                            kd_l = (0.5 * (kd_a + kd_b)) if (kd_a is not None and kd_b is not None) else (kd_a if kd_a is not None else kd_b)
                        else:
                            kd_l = _compute_teacher_kd(logits, batch["ids"], out_lens, weights, frame_kd_ok_b=frame_kd_ok, w_denom=const_kd_w)
                        if kd_l is not None:
                            loss = loss + float(args.kd_alpha) * kd_l

                    if not loss.requires_grad:
                        zero_anchor = logits.sum() * 0.0
                        for _av in aux.values():
                            if isinstance(_av, torch.Tensor) and _av.requires_grad:
                                zero_anchor = zero_anchor + _av.sum() * 0.0
                        loss = loss + zero_anchor

                    loss_scaled = loss / g_acc

                if torch.isfinite(loss_scaled):
                    scaler.scale(loss_scaled).backward()
                    run_loss.append(float(loss.item()))
                    finite_micro = True
                elif is_ddp:
                    # Keep NCCL allreduce synchronized even if one rank hits a non-finite microbatch
                    scaler.scale(logits.sum() * 0.0).backward()
                    finite_micro = True
                else:
                    if is_main:
                        print(f"[WARN] Skipping non-finite microbatch (loss={loss.item()}) without advancing micro counter.", flush=True)

            if not finite_micro:
                continue

            micro += 1
            if micro % g_acc != 0:
                continue

            if use_fp16_scaler:
                scaler.unscale_(optimizer)

            if burnin_active:
                for p in enc_param_set:
                    p.grad = None

            gnorms = _grad_bucket_norms() if (is_main and (global_step + 1) % 100 == 0) else None
            total_gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            head_w_pre = model.lm_head.weight.detach().float().clone() if (is_main and (global_step + 1) % 100 == 0) else None
            # [T2V3-2XT4-PATCH:fp16_scaler_guard]
            _scale_before = scaler.get_scale() if use_fp16_scaler else 1.0
            scaler.step(optimizer)
            scaler.update()
            _opt_stepped = (not use_fp16_scaler) or (scaler.get_scale() >= _scale_before)
            optimizer.zero_grad(set_to_none=True)
            if _opt_stepped:
                scheduler.step()
            global_step += 1
            if is_main:
                if args.head_burnin_steps > 0 and global_step == args.head_burnin_steps:
                    ema.reset(model)
                    print(f"[Burn-In Complete @ Step {global_step}] Encoder unlocked & EMA shadow reset cleanly!", flush=True)
                elif (not burnin_active) and _opt_stepped:
                    ema.update(model)

                if global_step % 1500 == 0:
                    raw_mid = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema.shadow}
                    ema.apply_to(model)
                    mid_payload = {
                        "model": {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()},
                        "vocab": vocab,
                        "args": vars(args),
                        "step": global_step,
                        "epoch": epoch,
                    }
                    if args.save_optim:
                        mid_payload["optimizer"] = _cpu_optim_state_dict(optimizer)
                        mid_payload["scheduler"] = scheduler.state_dict()
                    _mid_tmp = out_dir / "latest_ema_mid.pt.tmp"
                    torch.save(mid_payload, _mid_tmp)
                    os.replace(str(_mid_tmp), str(out_dir / "latest_ema_mid.pt"))
                    del mid_payload
                    sd_m = model.state_dict()
                    with torch.no_grad():
                        for k, v in raw_mid.items():
                            sd_m[k].copy_(v)
                    del raw_mid
                    if is_cuda:
                        torch.cuda.empty_cache()
                    print(f"  [MID-EPOCH BANK @ Step {global_step}] Saved latest_ema_mid.pt", flush=True)

                if global_step % 100 == 0:
                    now = time.time()
                    dt100 = now - t_last_100
                    t_last_100 = now
                    vram_alloc = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else 0.0
                    vram_res = torch.cuda.memory_reserved() / 1e9 if is_cuda else 0.0
                    lr_now = scheduler.get_last_lr()[0]
                    upd_ratio = 0.0
                    if head_w_pre is not None:
                        dw = (model.lm_head.weight.detach().float() - head_w_pre).norm().item()
                        wn = max(1e-8, head_w_pre.norm().item())
                        upd_ratio = dw / wn
                    mean_loss = float(np.mean(run_loss)) if run_loss else 0.0
                    print(
                        f"[Ep {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                        f"loss={mean_loss:.4f} lr={lr_now:.2e} gn={total_gnorm:.2f} "
                        f"(b={gnorms['bot']:.2f}/m={gnorms['mid']:.2f}/t={gnorms['top']:.2f}/h={gnorms['head']:.2f}/f0={gnorms['tonal']:.2f}) "
                        f"dw/w={upd_ratio:.2e} vram={vram_alloc:.2f}/{vram_res:.2f}GB dt100={dt100:.0f}s elapsed={(now-t_start)/60:.1f}m",
                        flush=True,
                    )
                    _log_jsonl({
                        "kind": "step", "epoch": epoch, "step": global_step, "loss": round(mean_loss, 5),
                        "lr_top": lr_now, "grad_norm": round(total_gnorm, 4), "grad_buckets": gnorms,
                        "head_upd_ratio": round(upd_ratio, 7), "vram_alloc_gb": round(vram_alloc, 3),
                        "vram_res_gb": round(vram_res, 3), "dt100_s": round(dt100, 1),
                        "elapsed_m": round((now - t_start) / 60.0, 2),
                    })
                    run_loss = []
            elif global_step % 100 == 0:
                run_loss = []

            if probe_df is not None and args.probe_every > 0 and (global_step % args.probe_every == 0):
                if is_main:
                    t_p0 = time.time()
                    if is_cuda:
                        torch.cuda.empty_cache()
                    raw_p = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema.shadow}
                    ema.apply_to(model)
                    rep_p, preds_p = run_validation(
                        model, probe_df, vocab, id_to_tok, device, feature_extractor, data_dir,
                        save_logits_path=None, right_pad_samples=args.right_pad_samples,
                        tonal_hop_samples=args.tonal_hop_samples,
                        tonal_voiced_median=bool(args.tonal_voiced_median),
                    )
                    rel_nh_p = compute_rel_no_hdr_score(preds_p, probe_df)
                    rel_nh_s = f"{rel_nh_p:.5f}" if rel_nh_p is not None else "n/a"
                    sd_p = model.state_dict()
                    with torch.no_grad():
                        for k, v in raw_p.items():
                            sd_p[k].copy_(v)
                    del raw_p
                    if is_cuda:
                        torch.cuda.empty_cache()
                    train_model.train()
                    p_comp = rep_p["composite_test_weighted"]
                    p_gen = rep_p["general"]["score"] if rep_p.get("general") else None
                    p_rel = rep_p["religious"]["score"] if rep_p.get("religious") else None
                    p_gseg = rep_p["general"]["segmental_SER_without_tones"] if rep_p.get("general") else None
                    p_gter = rep_p["general"]["TER_conditional"] if rep_p.get("general") else None
                    p_rseg = rep_p["religious"]["segmental_SER_without_tones"] if rep_p.get("religious") else None
                    p_rter = rep_p["religious"]["TER_conditional"] if rep_p.get("religious") else None
                    print(
                        f"  [LIVE EMA PROBE Step {global_step} ({time.time()-t_p0:.1f}s)] "
                        f"COMP={p_comp:.5f} | GEN={p_gen:.5f} (seg={p_gseg:.4f} ter={p_gter:.4f}) | "
                        f"REL={p_rel:.5f} (REL_no_hdr={rel_nh_s} seg={p_rseg:.4f} ter={p_rter:.4f})",
                        flush=True,
                    )
                    _log_jsonl({
                        "kind": "probe", "epoch": epoch, "step": global_step,
                        "comp": round(float(p_comp), 6), "gen": round(float(p_gen), 6),
                        "rel": round(float(p_rel), 6),
                        "rel_no_hdr": round(float(rel_nh_p), 6) if rel_nh_p is not None else None,
                        "gen_seg_ser": round(float(p_gseg), 6),
                        "gen_cond_ter": round(float(p_gter), 6), "rel_seg_ser": round(float(p_rseg), 6),
                        "rel_cond_ter": round(float(p_rter), 6), "elapsed_m": round((time.time() - t_start) / 60.0, 2),
                    })
                if is_ddp:
                    dist.barrier()

            # [T2V3-2XT4-PATCH:mid_epoch_time_budget]
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            if args.time_budget_min > 0 and (global_step % 50 == 0):
                flag_mid = torch.tensor([1 if ((time.time() - t_start) / 60.0 >= args.time_budget_min) else 0], device=device)
                if is_ddp:
                    dist.broadcast(flag_mid, src=0)
                if bool(flag_mid.item()):
                    if is_main:
                        print(f"[TimeBudget] Reached {args.time_budget_min:.1f} min mid-Epoch {epoch} @ Step {global_step} -> running EMA validation & saving!", flush=True)
                    break

        # End-of-epoch validation with EMA weights (rank 0 only, barrier synced!)
        if is_main:
            ema.update(model, force=True)
            raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema.shadow}
            ema.apply_to(model)
            if args.save_oof_every_best:
                rep, preds, val_logits = run_validation(
                    model, val_df, vocab, id_to_tok, device, feature_extractor, data_dir,
                    save_logits_path=None, return_logits=True, right_pad_samples=args.right_pad_samples,
                    tonal_hop_samples=args.tonal_hop_samples,
                    tonal_voiced_median=bool(args.tonal_voiced_median),
                )
            else:
                rep, preds = run_validation(
                    model, val_df, vocab, id_to_tok, device, feature_extractor, data_dir,
                    save_logits_path=None, right_pad_samples=args.right_pad_samples,
                    tonal_hop_samples=args.tonal_hop_samples,
                    tonal_voiced_median=bool(args.tonal_voiced_median),
                )
                val_logits = None
            score_val = rep["composite_test_weighted"]
            if score_val is None:
                score_val = (rep["general"] or rep["religious"])["score"]
            rel_nh_ep = compute_rel_no_hdr_score(preds, val_df)
            delta_res_str = ""
            if resume_cv_score is not None:
                d_res = float(score_val) - float(resume_cv_score)
                delta_res_str = f" | delta_vs_resume({resume_cv_score:.6f})={d_res:+.6f}"
            rel_nh_ep_str = f" | REL_no_hdr={rel_nh_ep:.6f}" if rel_nh_ep is not None else ""
            print(f"\n[EPOCH {epoch} EMA CV{rel_nh_ep_str}{delta_res_str}]\n{format_report(rep)}", flush=True)
            _log_jsonl({
                "kind": "epoch_ema", "epoch": epoch, "step": global_step,
                "comp": round(float(score_val), 6),
                "gen": round(float(rep["general"]["score"]), 6) if rep.get("general") else None,
                "rel": round(float(rep["religious"]["score"]), 6) if rep.get("religious") else None,
                "rel_no_hdr": round(float(rel_nh_ep), 6) if rel_nh_ep is not None else None,
                "resume_cv": round(float(resume_cv_score), 6) if resume_cv_score is not None else None,
                "gen_seg_ser": round(float(rep["general"]["segmental_SER_without_tones"]), 6) if rep.get("general") else None,
                "gen_cond_ter": round(float(rep["general"]["TER_conditional"]), 6) if rep.get("general") else None,
                "rel_seg_ser": round(float(rep["religious"]["segmental_SER_without_tones"]), 6) if rep.get("religious") else None,
                "rel_cond_ter": round(float(rep["religious"]["TER_conditional"]), 6) if rep.get("religious") else None,
                "elapsed_m": round((time.time() - t_start) / 60.0, 2),
            })

            _saved_best_this_ep = False
            if score_val < best_score:
                best_score = score_val
                best_payload = {"model": model.state_dict(), "vocab": vocab, "args": vars(args), "cv": rep, "epoch": epoch, "step": global_step}
                if args.save_optim:
                    best_payload["optimizer"] = _cpu_optim_state_dict(optimizer)
                    best_payload["scheduler"] = scheduler.state_dict()
                _best_tmp = out_dir / "best_ema.pt.tmp"
                torch.save(best_payload, _best_tmp)
                os.replace(str(_best_tmp), str(out_dir / "best_ema.pt"))
                del best_payload
                _saved_best_this_ep = True
                (out_dir / "best_cv.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
                pd.DataFrame({"id": list(preds.keys()), "transcription": list(preds.values())}).to_csv(out_dir / "best_val_preds.csv", index=False)
                if val_logits is not None:
                    np.savez(out_dir / "best_val_logits_fp16.npz", **val_logits)
                print(f"*** NEW BEST EMA CV = {best_score:.6f}{delta_res_str} saved -> {out_dir / 'best_ema.pt'} ***\n", flush=True)

            # Bank latest_ema_step.pt on time-budget exit ONLY if best_ema.pt wasn't just saved at this exact step
            if args.time_budget_min > 0 and ((time.time() - t_start) / 60.0 >= args.time_budget_min) and not _saved_best_this_ep:
                step_payload = {"model": model.state_dict(), "vocab": vocab, "args": vars(args), "cv": rep, "epoch": epoch, "step": global_step}
                if args.save_optim:
                    step_payload["optimizer"] = _cpu_optim_state_dict(optimizer)
                    step_payload["scheduler"] = scheduler.state_dict()
                _step_tmp = out_dir / "latest_ema_step.pt.tmp"
                torch.save(step_payload, _step_tmp)
                os.replace(str(_step_tmp), str(out_dir / "latest_ema_step.pt"))
                del step_payload
                if not (out_dir / "best_ema.pt").is_file():
                    import shutil as _shutil
                    _shutil.copy2(out_dir / "latest_ema_step.pt", out_dir / "best_ema.pt")
                print(f"  [TIME-BUDGET SAVE @ Step {global_step}] Saved latest_ema_step.pt (CV={score_val:.6f})", flush=True)

            del val_logits
            # Restore live weights in-place tensor-by-tensor (zero 2.33 GB GPU spike!)
            sd_m = model.state_dict()
            with torch.no_grad():
                for k, v in raw_state.items():
                    sd_m[k].copy_(v)
            del raw_state
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        stop_now = False
        if args.time_budget_min > 0:
            flag_t = torch.tensor([1 if ((time.time() - t_start) / 60.0 >= args.time_budget_min) else 0], device=device)
            if is_ddp:
                dist.broadcast(flag_t, src=0)
            stop_now = bool(flag_t.item())
        elif is_ddp:
            dist.barrier()

        if stop_now:
            if is_main:
                print(f"[TimeBudget] Reached {args.time_budget_min:.1f} min gracefully after Epoch {epoch} -> saving & exiting!", flush=True)
            break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # Final OOF logits dump & ONNX export (rank 0 only!)
    if is_main:
        # [T2V3-2XT4-PATCH:safe_final_ckpt_reload]
        _reload_path = next((p for p in (out_dir / "best_ema.pt", out_dir / "latest_ema_step.pt", out_dir / "latest_ema_mid.pt") if p.is_file()), None)
        if _reload_path is not None:
            best_ckpt = torch.load(_reload_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_ckpt["model"])
            del best_ckpt
        else:
            print("[WARN] No saved EMA checkpoint found on disk; exporting current live model state.", flush=True)
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        if not (args.save_oof_every_best and (out_dir / "best_val_logits_fp16.npz").exists()):
            rep_final, _ = run_validation(
                model, val_df, vocab, id_to_tok, device, feature_extractor, data_dir,
                save_logits_path=out_dir / "best_val_logits_fp16.npz",
                right_pad_samples=args.right_pad_samples,
                tonal_hop_samples=args.tonal_hop_samples,
                tonal_voiced_median=bool(args.tonal_voiced_median),
            )
        print(f"TRAINING COMPLETE | BEST COMPOSITE CV = {best_score:.6f} | Saved OOF fp16 logits.", flush=True)
    if is_ddp:
        dist.barrier()

    if is_main and args.export_onnx:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        model.eval().cpu()
        model._grad_ckpt = False
        out_q = out_dir / f"{args.arch}_quint8.onnx"
        tmp_fp32 = out_dir / f"{args.arch}_tmp_fp32.onnx"

        class _WrapT(nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m
            def forward(self, input_values, tonal_feats):
                return self.m(input_values, attention_mask=None, tonal_feats=tonal_feats)[0]

        class _WrapNoT(nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m
            def forward(self, input_values):
                return self.m(input_values, attention_mask=None, tonal_feats=None)[0]

        dummy_in = torch.randn(1, 1, 48000) if model.input_mode == "raw" else torch.randn(1, 150, 160)
        in_name, dyn_dim = ("input_values", 2) if model.input_mode == "raw" else ("input_features", 1)
        with torch.no_grad():
            if model.use_tonal_physics:
                torch.onnx.export(
                    _WrapT(model).eval(), (dummy_in, torch.randn(1, 149, TONAL_FEAT_DIM)), str(tmp_fp32),
                    input_names=[in_name, "tonal_feats"], output_names=["logits"],
                    dynamic_axes={in_name: {0: "b", dyn_dim: "t"}, "tonal_feats": {0: "b", 1: "tt"}, "logits": {0: "b", 1: "ot"}},
                    opset_version=17, dynamo=False,
                )
            else:
                torch.onnx.export(
                    _WrapNoT(model).eval(), (dummy_in,), str(tmp_fp32),
                    input_names=[in_name], output_names=["logits"],
                    dynamic_axes={in_name: {0: "b", dyn_dim: "t"}, "logits": {0: "b", 1: "ot"}},
                    opset_version=17, dynamo=False,
                )
        # Protect 7-layer CNN frontend & final CTC head in FP32 to eliminate ~1% tonal PTQ drift!
        import onnx
        m_proto = onnx.load(str(tmp_fp32))
        excl = [n.name for n in m_proto.graph.node if n.name and any(k in n.name.lower() for k in ("subsampling", "lm_head", "tonal_"))]
        # R3 Breakthrough: QInt8(per_channel=True, reduce_range=True) -> 2.0x faster 1-core CPU + higher cos=0.9992!
        quantize_dynamic(
            str(tmp_fp32), str(out_q),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excl,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
        )
        for f in out_dir.glob(tmp_fp32.name + "*"):
            f.unlink(missing_ok=True)
        print(f"[ONNX] Exported QInt8_pc_rr -> {out_q} ({out_q.stat().st_size / 1e6:.1f} MB)", flush=True)
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
