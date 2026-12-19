#!/usr/bin/env python
"""Pure-PyTorch NVIDIA FastConformer-FR/Multi 17L + V=580 Tone-Fused Syllable-Subword CTC Trainer.

Zero `nemo_toolkit`, zero `pytorch-lightning`, zero `omegaconf` dependency at train OR CPU inference!
Extracts `model_config.yaml` + `model_weights.ckpt` directly from the official CC-BY-4.0 `.nemo`
tarfile downloaded via `huggingface_hub.hf_hub_download` (default:
`nvidia/stt_fr_fastconformer_hybrid_large_pc`, override via `--nemo-repo`).

Key Capabilities:
  1. 100% Pure-PyTorch FastConformerEncoder matching NeMo `encoder.*` state_dict keys 1:1
     (17L, d=512, 8H, k=9 depthwise conv, 8x `dw_striding` Conv2d subsampling, Transformer-XL
     relative positional encoding, 108.8M encoder params, strict=True verified).
  2. Exact Pure-NumPy 80-mel (or 128-mel) log-fbank preprocessor matching NeMo
     `AudioToMelSpectrogramPreprocessor` (Slaney mel scale+norm, 25ms symmetric Hann window,
     10ms hop, n_fft=512, preemph=0.97, log_zero_guard=2**-24, per_feature ddof=1 normalization).
  3. Dual CTC Target Modes:
       - Default (`--use-syl-subword`, ON): V=580 Tone-Fused Syllable-Subword CTC directly at
         native 12.5 Hz (0.00% Nyquist violations, 98.4% val coverage, zero-UNK atomic fallback).
       - Optional (`--upsample-25hz`): 12.5 Hz -> 25 Hz PixelShuffle1D temporal upsampler +
         68-token atomic vowel+tone CTC (0.00% Nyquist violations, optional 50->25 Hz 1B-KD).
  4. Wave-2 P0 Fixes Wired End-to-End:
       - `load_training_dataframe` (drops 304 digit-poisoned rows & bib_013007, recovers 272
         breve->caron tones, inverse-power speaker balancing, rel_weight=2.20 w/ uncertain).
       - `augment_waveform` (pitch-preserving batched-LPC VTLP + FieldMic overdrive/bandpass/noise).
       - Multi-depth 12-ch Boersma declination-free F0 FiLM (Avg+Max 80ms pooling at L0 & mid-layer).
       - Metric-aligned 1/sqrt(n_syl) CTC loss + Hinged Active-Frame Blank-Entropy Floor.
       - Stride-K CPU FP32 EMA + Official Dual-Slice `score.py` CV + Kaggle 2x T4 DDP support.
       - BatchNorm1d-folded opset-17 `QInt8(per_channel=True, reduce_range=True)` ONNX export (~116 MB).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import gc
import json
import math
import os
import random
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"./.cache/huggingface")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = SRC_DIR.parent / "data"
for _p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_cv import evaluate_predictions, format_report  # noqa: E402
from syl_subword_tokenizer import (  # noqa: E402
    build_syl_tone_map,
    ctc_greedy_decode_syl_subword,
    encode_syl_subword,
    fit_clean_train_syl_vocab,
    id_to_tok_list,
    save_vocab,
)
from tonal_physics import TONAL_FEAT_DIM, extract_tonal_physics  # noqa: E402
from tonal_tokenizer import (  # noqa: E402
    build_atomic_vocab,
    ctc_greedy_decode as ctc_greedy_decode_atomic,
    encode_atomic,
)
from train_fongbe_ctc import (  # noqa: E402
    CSRTeacherKDStore,
    EMA,
    VoicingGatedTonalFiLM,
    apply_latent_softmax,
    augment_waveform,
    build_hierarchical_maps,
    dynamic_duration_batches,
    load_training_dataframe,
)

NEMO_INF_VAL = 10000.0
NEMO_NORM_EPS = 1e-5
NEMO_LOG_ZERO_GUARD = 2.0 ** -24  # 5.960464477539063e-08


# =============================================================================
# 1. Exact Pure-NumPy NeMo AudioToMelSpectrogramPreprocessor (Zero librosa/NeMo)
# =============================================================================

def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    """Exact Slaney (auditory toolbox / librosa default) Hz -> Mel mapping."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(freqs, dtype=np.float64)
    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    if np.any(log_mask):
        mels = np.where(log_mask, min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Exact Slaney (auditory toolbox / librosa default) Mel -> Hz mapping."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    if np.any(log_mask):
        freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def build_nemo_slaney_mel_fb(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    htk: bool = False,
    slaney_norm: bool = True,
) -> np.ndarray:
    """Pure-NumPy filterbank matching `librosa.filters.mel(..., htk=False, norm='slaney')` to <1e-6."""
    fmax_val = float(sample_rate) / 2.0 if fmax is None else float(fmax)
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate)).astype(np.float64)
    if htk:
        m0 = 2595.0 * math.log10(1.0 + float(fmin) / 700.0)
        m1 = 2595.0 * math.log10(1.0 + fmax_val / 700.0)
        mels = np.linspace(m0, m1, n_mels + 2, dtype=np.float64)
        mel_f = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    else:
        m0 = float(_hz_to_mel_slaney(np.array([fmin]))[0])
        m1 = float(_hz_to_mel_slaney(np.array([fmax_val]))[0])
        mels = np.linspace(m0, m1, n_mels + 2, dtype=np.float64)
        mel_f = _mel_to_hz_slaney(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    if slaney_norm:
        enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
        weights *= enorm[:, None]
    return weights.astype(np.float32)


class NeMoMelPreprocessorNP:
    """100% Pure-NumPy exact mirror of NeMo's `AudioToMelSpectrogramPreprocessor`.

    Matches:
      - `window_size=0.025` (400 samples), `window_stride=0.01` (160 samples), `n_fft=512`
      - `window='hann'` (symmetric `periodic=False`), centered inside 512-pt FFT frame
      - `center=True, pad_mode='constant'` (`n_fft // 2 = 256` zero-pad on both sides)
      - `preemph=0.97`, `dither=0.0`, `mag_power=2.0`, `features=80` (Slaney mel scale & norm)
      - `log(mel + 2**-24)`, `normalize='per_feature'` with Bessel correction (`T - 1`) + `1e-5`
    Returns `(T_100hz, features)` float32 ready for FastConformer `pre_encode`.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        window_size: float = 0.025,
        window_stride: float = 0.01,
        n_fft: int = 512,
        features: int = 80,
        preemph: float = 0.97,
        dither: float = 0.0,
        lowfreq: float = 0.0,
        highfreq: Optional[float] = None,
        normalize: str = "per_feature",
        log_zero_guard_value: float = NEMO_LOG_ZERO_GUARD,
        mag_power: float = 2.0,
        mel_scale: str = "slaney",
        mel_norm: str = "slaney",
        periodic_window: bool = False,
    ):
        self.sample_rate = int(sample_rate)
        self.win_length = int(round(window_size * self.sample_rate))
        self.hop_length = int(round(window_stride * self.sample_rate))
        self.n_fft = int(n_fft)
        self.features = int(features)
        self.preemph = float(preemph) if preemph is not None else None
        self.dither = float(dither)
        self.normalize = normalize
        self.log_zero_guard_value = float(log_zero_guard_value)
        self.mag_power = float(mag_power)

        # Match torch.hann_window(win_length, periodic=False/True) centered inside n_fft
        if periodic_window:
            n = np.arange(self.win_length, dtype=np.float64)
            w_core = (0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(self.win_length))).astype(np.float32)
        else:
            w_core = np.hanning(self.win_length).astype(np.float32)
        pad_l = (self.n_fft - self.win_length) // 2
        pad_r = self.n_fft - self.win_length - pad_l
        self.window_padded = np.pad(w_core, (pad_l, pad_r), mode="constant").astype(np.float32)

        self.mel_fb = build_nemo_slaney_mel_fb(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.features,
            fmin=lowfreq,
            fmax=highfreq,
            htk=(mel_scale == "htk"),
            slaney_norm=(mel_norm == "slaney"),
        )  # (features, n_fft // 2 + 1)

    @classmethod
    def from_nemo_config(cls, pre_cfg: Dict[str, Any]) -> "NeMoMelPreprocessorNP":
        return cls(
            sample_rate=int(pre_cfg.get("sample_rate", 16000)),
            window_size=float(pre_cfg.get("window_size", 0.025)),
            window_stride=float(pre_cfg.get("window_stride", 0.01)),
            n_fft=int(pre_cfg.get("n_fft", 512)),
            features=int(pre_cfg.get("features", 80)),
            preemph=float(pre_cfg.get("preemph", 0.97)) if pre_cfg.get("preemph", 0.97) is not None else 0.0,
            dither=0.0,  # Deterministic inference & clean CPU parity
            lowfreq=float(pre_cfg.get("lowfreq", 0.0)),
            highfreq=pre_cfg.get("highfreq", None),
            normalize=str(pre_cfg.get("normalize", "per_feature")),
            log_zero_guard_value=float(pre_cfg.get("log_zero_guard_value", NEMO_LOG_ZERO_GUARD)),
            mag_power=float(pre_cfg.get("mag_power", 2.0)),
            mel_scale=str(pre_cfg.get("mel_scale", "slaney")),
            mel_norm=str(pre_cfg.get("mel_norm", "slaney")),
            periodic_window=bool(pre_cfg.get("periodic_window", False)),
        )

    def __call__(self, wav: np.ndarray, sampling_rate: int = 16000) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        n_samples = len(x)
        if n_samples == 0:
            return np.zeros((1, self.features), dtype=np.float32)

        if self.dither > 0.0:
            x = x + (self.dither * np.random.randn(n_samples)).astype(np.float32)

        if self.preemph is not None and self.preemph > 0.0 and n_samples > 1:
            x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])

        # NeMo FilterbankFeatures.get_seq_len with center=True: floor((N + n_fft - n_fft) / hop) = N // hop
        seq_len = max(1, n_samples // self.hop_length)
        pad_c = self.n_fft // 2
        xp = np.pad(x, (pad_c, pad_c), mode="constant")
        need_len = (seq_len - 1) * self.hop_length + self.n_fft
        if len(xp) < need_len:
            xp = np.pad(xp, (0, need_len - len(xp)), mode="constant")

        stride = xp.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            xp,
            shape=(seq_len, self.n_fft),
            strides=(self.hop_length * stride, stride),
        )
        xw = frames * self.window_padded[None, :]
        spec = np.fft.rfft(xw, n=self.n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        if self.mag_power != 2.0:
            power = np.power(np.sqrt(np.maximum(power, 0.0)), self.mag_power).astype(np.float32)

        mel = power @ self.mel_fb.T  # (seq_len, features)
        log_mel = np.log(mel + self.log_zero_guard_value).astype(np.float32)

        if self.normalize == "per_feature":
            mean = log_mel.mean(axis=0, keepdims=True)
            if seq_len > 1:
                var = np.sum((log_mel - mean) ** 2, axis=0, keepdims=True) / float(seq_len - 1)
                std = np.sqrt(np.maximum(var, 0.0)) + NEMO_NORM_EPS
            else:
                std = np.full_like(mean, NEMO_NORM_EPS)
            log_mel = ((log_mel - mean) / std).astype(np.float32)
        elif self.normalize == "all_features":
            mean = float(log_mel.mean())
            std = float(np.std(log_mel, ddof=1 if log_mel.size > 1 else 0)) + NEMO_NORM_EPS
            log_mel = ((log_mel - mean) / std).astype(np.float32)

        return log_mel


# =============================================================================
# 2. Pure-PyTorch FastConformerEncoder (1:1 Exact Match to NVIDIA NeMo Keys)
# =============================================================================

def calc_conv_out_length(
    lengths: torch.Tensor,
    all_paddings: int,
    kernel_size: int,
    stride: int,
    repeat_num: int = 1,
) -> torch.Tensor:
    """Exact match to NeMo `subsampling.calc_length(..., ceil_mode=False)`."""
    add_pad = float(all_paddings - kernel_size)
    out = lengths.to(dtype=torch.float32)
    for _ in range(repeat_num):
        out = torch.floor((out + add_pad) / float(stride) + 1.0)
    return out.to(dtype=torch.long)


class PureConvSubsampling(nn.Module):
    """Exact pure-PyTorch match to NeMo `ConvSubsampling` (`dw_striding` & `striding`).

    State-dict keys for `dw_striding`, factor=8:
      pre_encode.conv.0.{weight,bias}   # Conv2d(1, C, k=3, s=2, p=1)
      pre_encode.conv.2.{weight,bias}   # Depthwise Conv2d(C, C, k=3, s=2, p=1, groups=C)
      pre_encode.conv.3.{weight,bias}   # Pointwise Conv2d(C, C, k=1)
      pre_encode.conv.5.{weight,bias}   # Depthwise Conv2d(C, C, k=3, s=2, p=1, groups=C)
      pre_encode.conv.6.{weight,bias}   # Pointwise Conv2d(C, C, k=1)
      pre_encode.out.{weight,bias}      # Linear(C * F_out, d_model)
    """

    def __init__(
        self,
        subsampling: str = "dw_striding",
        subsampling_factor: int = 8,
        feat_in: int = 80,
        feat_out: int = 512,
        conv_channels: int = 256,
        out_bias: bool = True,
    ):
        super().__init__()
        if subsampling not in ("dw_striding", "striding"):
            raise ValueError(f"Unsupported FastConformer subsampling={subsampling!r}")
        if subsampling_factor < 2 or (subsampling_factor & (subsampling_factor - 1)) != 0:
            raise ValueError(f"subsampling_factor must be a power of 2, got {subsampling_factor}")
        self._subsampling = subsampling
        self.subsampling_factor = int(subsampling_factor)
        self._sampling_num = int(round(math.log2(self.subsampling_factor)))
        self._kernel_size = 3
        self._stride = 2
        self._pad = 1

        layers: List[nn.Module] = []
        in_ch = 1
        if subsampling == "dw_striding":
            layers.append(nn.Conv2d(in_ch, conv_channels, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            in_ch = conv_channels
            for _ in range(self._sampling_num - 1):
                layers.append(nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch))
                layers.append(nn.Conv2d(in_ch, conv_channels, kernel_size=1, stride=1, padding=0, groups=1))
                layers.append(nn.ReLU(inplace=True))
        else:
            for _ in range(self._sampling_num):
                layers.append(nn.Conv2d(in_ch, conv_channels, kernel_size=3, stride=2, padding=1))
                layers.append(nn.ReLU(inplace=True))
                in_ch = conv_channels

        self.conv = nn.Sequential(*layers)
        out_freq = int(
            calc_conv_out_length(
                torch.tensor(feat_in, dtype=torch.long),
                all_paddings=2 * self._pad,
                kernel_size=self._kernel_size,
                stride=self._stride,
                repeat_num=self._sampling_num,
            ).item()
        )
        self.out = nn.Linear(conv_channels * out_freq, feat_out, bias=out_bias)

    def calc_out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return calc_conv_out_length(
            lengths,
            all_paddings=2 * self._pad,
            kernel_size=self._kernel_size,
            stride=self._stride,
            repeat_num=self._sampling_num,
        ).clamp(min=1)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, T, F)
        h = x.unsqueeze(1)  # (B, 1, T, F)
        if lengths is None:
            # Clean B=1 ONNX export fast path (ZERO mask ops)
            h = self.conv(h)
            b, c, t, f = h.shape
            out = self.out(h.transpose(1, 2).reshape(b, t, c * f))
            return out, None

        cur_lens = lengths.long()
        b_sz = h.shape[0]
        t_cur = h.shape[2]
        mask = (torch.arange(t_cur, device=h.device).unsqueeze(0) < cur_lens.unsqueeze(1)).to(h.dtype)
        for layer in self.conv:
            h = h * mask[:, None, :, None]
            h = layer(h)
            if isinstance(layer, nn.Conv2d) and layer.stride != (1, 1):
                cur_lens = calc_conv_out_length(cur_lens, all_paddings=2, kernel_size=3, stride=2, repeat_num=1)
                t_cur = h.shape[2]
                mask = (torch.arange(t_cur, device=h.device).unsqueeze(0) < cur_lens.unsqueeze(1)).to(h.dtype)
        h = h * mask[:, None, :, None]
        b, c, t, f = h.shape
        out = self.out(h.transpose(1, 2).reshape(b, t, c * f))
        return out, cur_lens.clamp(min=1)


class PureRelPositionalEncoding(nn.Module):
    """Exact pure-PyTorch match to NeMo `RelPositionalEncoding` (Transformer-XL, persistent=False).

    During ONNX export (`onnx_dynamic_pe=True`), computes sinusoidal `pos_emb` directly from
    `div_term` (1 KB!) instead of serializing a (1, 9999, 512) FP32 constant buffer (saves 20.5 MB!).
    """

    def __init__(
        self,
        d_model: int,
        dropout_rate: float = 0.1,
        max_len: int = 5000,
        xscale: Optional[float] = None,
        dropout_rate_emb: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.xscale = xscale
        self.max_len = int(max_len)
        self.onnx_dynamic_pe = False
        self.dropout = nn.Dropout(p=dropout_rate)
        self.dropout_emb = nn.Dropout(p=dropout_rate_emb) if dropout_rate_emb > 0.0 else None
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(NEMO_INF_VAL) / float(self.d_model))
        )
        self.register_buffer("div_term", div_term, persistent=False)
        self.register_buffer("pe", self._build_pe(self.max_len, torch.device("cpu"), torch.float32), persistent=False)

    def _build_pe_dynamic(self, length: torch.Tensor | int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(length - 1, -length, -1, dtype=torch.float32, device=device).unsqueeze(1)
        angles = positions * self.div_term.to(device=device)
        pe = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(1, -1, self.d_model)
        return pe.to(dtype=dtype)

    def _build_pe(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._build_pe_dynamic(length, device, dtype)

    def extend_pe(self, length: int, device: torch.device, dtype: torch.dtype) -> None:
        needed = 2 * length - 1
        if self.pe.size(1) >= needed and self.pe.device == device:
            return
        new_len = max(self.max_len, length)
        self.max_len = new_len
        self.pe = self._build_pe(new_len, device, dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.xscale is not None:
            x = x * self.xscale
        t_len = x.shape[1]
        if self.onnx_dynamic_pe or torch.onnx.is_in_onnx_export():
            pos_emb = self._build_pe_dynamic(t_len, x.device, x.dtype)
        else:
            if not torch.jit.is_tracing() and self.pe.size(1) < 2 * t_len - 1:
                self.extend_pe(t_len, x.device, x.dtype)
            center_pos = self.pe.size(1) // 2 + 1
            pos_emb = self.pe[:, center_pos - t_len : center_pos + t_len - 1].to(dtype=x.dtype, device=x.device)
        if self.dropout_emb is not None:
            pos_emb = self.dropout_emb(pos_emb)
        return self.dropout(x), pos_emb


class PureRelPositionMultiHeadAttention(nn.Module):
    """Exact pure-PyTorch match to NeMo `RelPositionMultiHeadAttention` (state_dict keys 1:1)."""

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        dropout_rate: float = 0.1,
        pos_bias_u: Optional[nn.Parameter] = None,
        pos_bias_v: Optional[nn.Parameter] = None,
        use_bias: bool = True,
    ):
        super().__init__()
        assert n_feat % n_head == 0
        self.h = int(n_head)
        self.d_k = int(n_feat // n_head)
        self.s_d_k = math.sqrt(self.d_k)

        self.linear_q = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_v = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_out = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)

        if pos_bias_u is None or pos_bias_v is None:
            self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
            self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))
        else:
            self.pos_bias_u = pos_bias_u
            self.pos_bias_v = pos_bias_v

    @staticmethod
    def rel_shift(x: torch.Tensor) -> torch.Tensor:
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0))
        x = x.reshape(b, h, pos_len + 1, qlen)
        x = x[:, :, 1:].reshape(b, h, qlen, pos_len)
        return x

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        att_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).reshape(b, t, self.h, self.d_k)
        k = self.linear_k(x).reshape(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).reshape(b, t, self.h, self.d_k).transpose(1, 2)

        b_pos = pos_emb.shape[0]
        p = self.linear_pos(pos_emb).reshape(b_pos, -1, self.h, self.d_k).transpose(1, 2)

        q_with_u = (q + self.pos_bias_u).transpose(1, 2)  # (B, H, T, d_k)
        q_with_v = (q + self.pos_bias_v).transpose(1, 2)  # (B, H, T, d_k)

        # Keep scores/softmax stable in fp32 when running fp16 autocast (Kaggle T4!)
        if q_with_u.dtype == torch.float16:
            matrix_ac = torch.matmul(q_with_u.float(), k.float().transpose(-2, -1))
            matrix_bd = torch.matmul(q_with_v.float(), p.float().transpose(-2, -1))
        else:
            matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
            matrix_bd = torch.matmul(q_with_v, p.transpose(-2, -1))

        matrix_bd = self.rel_shift(matrix_bd)
        matrix_bd = matrix_bd[:, :, :, :t]
        scores = (matrix_ac + matrix_bd) / self.s_d_k

        if att_mask is not None:
            m = att_mask.unsqueeze(1)  # (B, 1, T, T), True = masked
            scores = scores.masked_fill(m, -NEMO_INF_VAL)
            attn = torch.softmax(scores, dim=-1).masked_fill(m, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)

        attn = self.dropout(attn.to(v.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.h * self.d_k)
        return self.linear_out(out)


class PureConformerConvolution(nn.Module):
    """Exact pure-PyTorch match to NeMo `ConformerConvolution` (state_dict keys 1:1).

    Applies pointwise_conv1 and pointwise_conv2 via `F.linear(..., weight.squeeze(-1), bias)`
    (identical to NeMo's `_apply_pointwise`), which BOTH speeds up cuBLAS on GPU AND exports
    as ONNX `MatMul` nodes eligible for 2.0x-faster QInt8(per_channel=True, reduce_range=True)!
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 9,
        norm_type: str = "batch_norm",
        use_bias: bool = True,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.norm_type = norm_type
        self.use_bias = bool(use_bias)

        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, stride=1, padding=0, bias=use_bias)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=use_bias,
        )
        if norm_type == "batch_norm":
            self.batch_norm: nn.Module = nn.BatchNorm1d(d_model, eps=norm_eps)
        elif norm_type == "layer_norm":
            self.batch_norm = nn.LayerNorm(d_model, eps=norm_eps)
        elif norm_type == "instance_norm":
            self.batch_norm = nn.InstanceNorm1d(d_model, eps=norm_eps)
        elif norm_type.startswith("group_norm"):
            ng = int(norm_type.replace("group_norm", ""))
            self.batch_norm = nn.GroupNorm(num_groups=ng, num_channels=d_model, eps=norm_eps)
        else:
            raise ValueError(f"Unsupported conv_norm_type={norm_type!r}")
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, stride=1, padding=0, bias=use_bias)

    @torch.no_grad()
    def fold_batch_norm_(self) -> bool:
        """Fold eval BatchNorm1d into depthwise_conv weight/bias for cleaner, faster ONNX export."""
        if not isinstance(self.batch_norm, nn.BatchNorm1d):
            return False
        bn = self.batch_norm
        dw = self.depthwise_conv
        inv_std = torch.rsqrt(bn.running_var.float() + bn.eps)
        scale = bn.weight.float() * inv_std if bn.weight is not None else inv_std
        bias_bn = bn.bias.float() if bn.bias is not None else torch.zeros_like(scale)

        w_new = dw.weight.float() * scale.view(-1, 1, 1)
        b_dw = dw.bias.float() if dw.bias is not None else torch.zeros_like(scale)
        b_new = (b_dw - bn.running_mean.float()) * scale + bias_bn

        dw.weight.copy_(w_new.to(dw.weight.dtype))
        if dw.bias is None:
            dw.bias = nn.Parameter(b_new.to(dw.weight.dtype))
        else:
            dw.bias.copy_(b_new.to(dw.bias.dtype))
        self.batch_norm = nn.Identity()
        self.norm_type = "identity"
        return True

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D)
        x = F.linear(x, self.pointwise_conv1.weight.squeeze(-1), self.pointwise_conv1.bias)
        x = F.glu(x, dim=-1)  # (B, T, D)
        x = x.transpose(1, 2)  # (B, D, T)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x.contiguous())
        if self.norm_type == "layer_norm":
            x = self.batch_norm(x.transpose(1, 2))
        else:
            x = self.batch_norm(x).transpose(1, 2)
        x = self.activation(x)
        x = F.linear(x, self.pointwise_conv2.weight.squeeze(-1), self.pointwise_conv2.bias)
        return x


class PureConformerFeedForward(nn.Module):
    """Exact pure-PyTorch match to NeMo `ConformerFeedForward` (state_dict keys 1:1)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, use_bias: bool = True):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=use_bias)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class PureConformerLayer(nn.Module):
    """Exact pure-PyTorch match to NeMo `ConformerLayer` (Macaron FFN + RelPos MHA + Conv + FFN + NormOut)."""

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 2048,
        n_heads: int = 8,
        conv_kernel_size: int = 9,
        conv_norm_type: str = "batch_norm",
        dropout: float = 0.1,
        dropout_att: float = 0.1,
        pos_bias_u: Optional[nn.Parameter] = None,
        pos_bias_v: Optional[nn.Parameter] = None,
        use_bias: bool = True,
    ):
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = PureConformerFeedForward(d_model, d_ff, dropout=dropout, use_bias=use_bias)

        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = PureConformerConvolution(
            d_model=d_model,
            kernel_size=conv_kernel_size,
            norm_type=conv_norm_type,
            use_bias=use_bias,
        )

        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = PureRelPositionMultiHeadAttention(
            n_head=n_heads,
            n_feat=d_model,
            dropout_rate=dropout_att,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            use_bias=use_bias,
        )

        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = PureConformerFeedForward(d_model, d_ff, dropout=dropout, use_bias=use_bias)

        self.dropout = nn.Dropout(p=dropout)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        att_mask: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.feed_forward1(self.norm_feed_forward1(x))
        residual = residual + self.dropout(x) * self.fc_factor

        x = self.self_attn(self.norm_self_att(residual), pos_emb=pos_emb, att_mask=att_mask)
        residual = residual + self.dropout(x)

        x = self.conv(self.norm_conv(residual), pad_mask=pad_mask)
        residual = residual + self.dropout(x)

        x = self.feed_forward2(self.norm_feed_forward2(residual))
        residual = residual + self.dropout(x) * self.fc_factor

        return self.norm_out(residual)


class PureFastConformerEncoder(nn.Module):
    """100% Pure-PyTorch NVIDIA FastConformer Encoder (strict=True compatible with NeMo `.nemo`)."""

    def __init__(
        self,
        feat_in: int = 80,
        n_layers: int = 17,
        d_model: int = 512,
        subsampling: str = "dw_striding",
        subsampling_factor: int = 8,
        subsampling_conv_channels: int = 256,
        ff_expansion_factor: int = 4,
        n_heads: int = 8,
        xscaling: bool = True,
        untie_biases: bool = True,
        pos_emb_max_len: int = 5000,
        conv_kernel_size: int = 9,
        conv_norm_type: str = "batch_norm",
        use_bias: bool = True,
        dropout: float = 0.1,
        dropout_pre_encoder: float = 0.1,
        dropout_emb: float = 0.0,
        dropout_att: float = 0.1,
        feat_out: int = -1,
    ):
        super().__init__()
        self.feat_in = int(feat_in)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.subsampling_factor = int(subsampling_factor)
        self.conv_kernel_size = int(conv_kernel_size)
        self.config_dict: Dict[str, Any] = {
            "feat_in": self.feat_in,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "subsampling": subsampling,
            "subsampling_factor": self.subsampling_factor,
            "subsampling_conv_channels": int(subsampling_conv_channels),
            "ff_expansion_factor": int(ff_expansion_factor),
            "n_heads": int(n_heads),
            "xscaling": bool(xscaling),
            "untie_biases": bool(untie_biases),
            "pos_emb_max_len": int(pos_emb_max_len),
            "conv_kernel_size": self.conv_kernel_size,
            "conv_norm_type": conv_norm_type,
            "use_bias": bool(use_bias),
            "dropout": float(dropout),
            "dropout_pre_encoder": float(dropout_pre_encoder),
            "dropout_emb": float(dropout_emb),
            "dropout_att": float(dropout_att),
            "feat_out": int(feat_out),
        }

        conv_ch = d_model if subsampling_conv_channels == -1 else int(subsampling_conv_channels)
        self.pre_encode = PureConvSubsampling(
            subsampling=subsampling,
            subsampling_factor=subsampling_factor,
            feat_in=feat_in,
            feat_out=d_model,
            conv_channels=conv_ch,
            out_bias=True,
        )
        xscale = math.sqrt(d_model) if xscaling else None
        self.pos_enc = PureRelPositionalEncoding(
            d_model=d_model,
            dropout_rate=dropout_pre_encoder,
            max_len=pos_emb_max_len,
            xscale=xscale,
            dropout_rate_emb=dropout_emb,
        )

        if not untie_biases:
            d_head = d_model // n_heads
            shared_u: Optional[nn.Parameter] = nn.Parameter(torch.zeros(n_heads, d_head))
            shared_v: Optional[nn.Parameter] = nn.Parameter(torch.zeros(n_heads, d_head))
        else:
            shared_u, shared_v = None, None

        d_ff = d_model * int(ff_expansion_factor)
        self.layers = nn.ModuleList(
            [
                PureConformerLayer(
                    d_model=d_model,
                    d_ff=d_ff,
                    n_heads=n_heads,
                    conv_kernel_size=conv_kernel_size,
                    conv_norm_type=conv_norm_type,
                    dropout=dropout,
                    dropout_att=dropout_att,
                    pos_bias_u=shared_u,
                    pos_bias_v=shared_v,
                    use_bias=use_bias,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_proj = nn.Linear(d_model, feat_out) if (feat_out > 0 and feat_out != d_model) else None

    @classmethod
    def from_nemo_config(cls, enc_cfg: Dict[str, Any], dropout_override: Optional[float] = None) -> "PureFastConformerEncoder":
        dr = float(enc_cfg.get("dropout", 0.1)) if dropout_override is None else float(dropout_override)
        dr_pre = float(enc_cfg.get("dropout_pre_encoder", 0.1)) if dropout_override is None else float(dropout_override)
        dr_att = float(enc_cfg.get("dropout_att", 0.1)) if dropout_override is None else float(dropout_override)
        return cls(
            feat_in=int(enc_cfg.get("feat_in", 80)),
            n_layers=int(enc_cfg.get("n_layers", 17)),
            d_model=int(enc_cfg.get("d_model", 512)),
            subsampling=str(enc_cfg.get("subsampling", "dw_striding")),
            subsampling_factor=int(enc_cfg.get("subsampling_factor", 8)),
            subsampling_conv_channels=int(enc_cfg.get("subsampling_conv_channels", 256)),
            ff_expansion_factor=int(enc_cfg.get("ff_expansion_factor", 4)),
            n_heads=int(enc_cfg.get("n_heads", 8)),
            xscaling=bool(enc_cfg.get("xscaling", True)),
            untie_biases=bool(enc_cfg.get("untie_biases", True)),
            pos_emb_max_len=int(enc_cfg.get("pos_emb_max_len", 5000)),
            conv_kernel_size=int(enc_cfg.get("conv_kernel_size", 9)),
            conv_norm_type=str(enc_cfg.get("conv_norm_type", "batch_norm")),
            use_bias=bool(enc_cfg.get("use_bias", True)),
            dropout=dr,
            dropout_pre_encoder=dr_pre,
            dropout_emb=float(enc_cfg.get("dropout_emb", 0.0)),
            dropout_att=dr_att,
            feat_out=int(enc_cfg.get("feat_out", -1)),
        )

    def fold_batch_norms_for_export_(self) -> int:
        n_folded = 0
        for layer in self.layers:
            if layer.conv.fold_batch_norm_():
                n_folded += 1
        return n_folded

    @staticmethod
    def build_masks(out_lens: torch.Tensor, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact NeMo mask convention: True = padded/masked, False = valid."""
        valid = torch.arange(max_len, device=out_lens.device).unsqueeze(0) < out_lens.unsqueeze(1)
        pad_mask = ~valid  # (B, T)
        att_valid = valid.unsqueeze(1) & valid.unsqueeze(2)  # (B, T, T)
        att_mask = ~att_valid
        return pad_mask, att_mask


def download_nemo_archive(
    repo_id: str = "nvidia/stt_fr_fastconformer_hybrid_large_pc",
    nemo_filename: Optional[str] = None,
    local_nemo_path: Optional[str] = None,
) -> Path:
    """Download `.nemo` tarfile from HuggingFace Hub (or return an existing local `.nemo` path)."""
    if local_nemo_path:
        p = Path(local_nemo_path)
        if not p.is_file():
            raise FileNotFoundError(f"Local .nemo file not found: {p}")
        return p

    from huggingface_hub import hf_hub_download, list_repo_files

    fname = nemo_filename
    if not fname:
        files = list_repo_files(repo_id)
        nemo_files = [f for f in files if f.endswith(".nemo")]
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo archive found in HuggingFace repo {repo_id!r} (files={files})")
        fname = nemo_files[0]
    local_path = hf_hub_download(repo_id=repo_id, filename=fname)
    return Path(local_path)


def inspect_and_load_nemo_encoder(
    nemo_path: Path,
    dropout_override: Optional[float] = None,
) -> Tuple[PureFastConformerEncoder, Dict[str, Any], Dict[str, Any]]:
    """Inspect `model_config.yaml` + `model_weights.ckpt` inside `.nemo` tarfile and load strict=True."""
    cfg: Optional[Dict[str, Any]] = None
    sd: Optional[Dict[str, torch.Tensor]] = None
    with tarfile.open(str(nemo_path), "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            base = Path(m.name).name
            if base == "model_config.yaml":
                fobj = tar.extractfile(m)
                assert fobj is not None
                cfg = yaml.safe_load(fobj.read().decode("utf-8"))
            elif base == "model_weights.ckpt":
                fobj = tar.extractfile(m)
                assert fobj is not None
                try:
                    sd = torch.load(fobj, map_location="cpu", weights_only=True)
                except Exception:
                    fobj2 = tar.extractfile(m)
                    assert fobj2 is not None
                    sd = torch.load(fobj2, map_location="cpu", weights_only=False)

    if cfg is None or sd is None:
        raise RuntimeError(f"Failed to find model_config.yaml and model_weights.ckpt in {nemo_path}")

    enc_cfg = cfg.get("encoder", {})
    pre_cfg = cfg.get("preprocessor", {})
    # Resolve OmegaConf interpolation `${model.preprocessor.features}` if present
    if isinstance(enc_cfg.get("feat_in"), str) and "features" in enc_cfg["feat_in"]:
        enc_cfg["feat_in"] = int(pre_cfg.get("features", 80))

    enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
    if not enc_sd:
        raise RuntimeError(f"No 'encoder.*' keys found in model_weights.ckpt of {nemo_path}")

    # Infer exact use_bias / out_bias from checkpoint keys so canary/parakeet/fr all load cleanly
    if "layers.0.self_attn.linear_q.bias" not in enc_sd:
        enc_cfg["use_bias"] = False
    encoder = PureFastConformerEncoder.from_nemo_config(enc_cfg, dropout_override=dropout_override)
    # Handle checkpoints without pre_encode.out.bias
    if "pre_encode.out.bias" not in enc_sd and encoder.pre_encode.out.bias is not None:
        encoder.pre_encode.out = nn.Linear(
            encoder.pre_encode.out.in_features, encoder.pre_encode.out.out_features, bias=False
        )
    # Strip non-persistent pos_enc.pe if an older NeMo checkpoint happened to serialize it
    enc_sd.pop("pos_enc.pe", None)

    res = encoder.load_state_dict(enc_sd, strict=True)
    assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0, (
        f"NeMo encoder strict=True failed: missing={res.missing_keys}, unexpected={res.unexpected_keys}"
    )
    print(
        f"[NeMo->PureTorch] Loaded {nemo_path.name} strict=True: {len(enc_sd)} tensors | "
        f"L={encoder.n_layers} d={encoder.d_model} feat_in={encoder.feat_in} "
        f"k={encoder.conv_kernel_size} sub={encoder.subsampling_factor}x | "
        f"params={sum(p.numel() for p in encoder.parameters()) / 1e6:.2f}M",
        flush=True,
    )
    return encoder, enc_cfg, pre_cfg


# =============================================================================
# 3. Tonal F0 FiLM (12.5 Hz Avg+Max Preserving Rising Slope) + 25 Hz Upsampler
# =============================================================================

class TonalFiLM125Hz(nn.Module):
    """Zero-initialized Voicing-Gated Tonal FiLM preserving intra-80ms rising-tone peaks.

    Downsamples 50 Hz 12-ch Boersma physics to 12.5 Hz using BOTH AvgPool(k=4, s=4) and
    MaxPool(k=4, s=4) (24 channels total) so rising-tone `ΔF0` peaks inside each 80ms frame
    are preserved, then applies zero-init Voicing-Gated FiLM (exact identity at step 0!).
    """

    def __init__(self, d_model: int, in_ch: int = TONAL_FEAT_DIM, hidden: int = 128):
        super().__init__()
        self.in_ch = int(in_ch)
        self.c3 = nn.Conv1d(in_ch * 2, hidden // 2, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_ch * 2, hidden // 2, kernel_size=5, padding=2)
        self.c9 = nn.Conv1d(in_ch * 2, hidden // 2, kernel_size=9, padding=4)
        self.mix = nn.Sequential(
            nn.Conv1d((hidden // 2) * 3, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden, d_model * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, tonal_feats: torch.Tensor) -> torch.Tensor:
        target_len = h.shape[1]
        x = tonal_feats.transpose(1, 2)  # (B, C, T_50hz)
        # Pool 4x (50 Hz -> 12.5 Hz) with Avg + Max to preserve rising F0 peak/slope, then align to exact T_out
        x_avg = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        x_pool = F.max_pool1d(x, kernel_size=4, stride=4, ceil_mode=True)
        x_max = F.interpolate(x_pool, size=target_len, mode="linear", align_corners=False)
        x24 = torch.cat([x_avg, x_max], dim=1)  # (B, 2*C, T_out)
        v_gate = x_avg[:, 4:5, :].transpose(1, 2).clamp(0.0, 1.0)
        ms = torch.cat([F.gelu(self.c3(x24)), F.gelu(self.c5(x24)), F.gelu(self.c9(x24))], dim=1)
        feat = self.mix(ms).transpose(1, 2)
        gamma, beta = self.proj(feat).chunk(2, dim=-1)
        return h * (1.0 + 0.5 * v_gate * torch.tanh(gamma)) + beta


class PixelShuffleTemporalUpsampler2x(nn.Module):
    """Lightweight 12.5 Hz -> 25 Hz PixelShuffle1D + Depthwise Conv1d + optional 25 Hz F0-FiLM."""

    def __init__(self, d_model: int, use_tonal_physics: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.expand = nn.Linear(d_model, d_model * 2)
        self.refine_dw = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.refine_pw = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)
        self.tonal_25hz = VoicingGatedTonalFiLM(d_model, in_ch=TONAL_FEAT_DIM) if use_tonal_physics else None

    def forward(self, h: torch.Tensor, tonal_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, d = h.shape
        # (B, T, 2*D) -> (B, T, 2, D) -> (B, 2*T, D)
        up = self.expand(h).reshape(b, t, 2, d).reshape(b, t * 2, d)
        up = up + F.gelu(self.refine_pw(self.refine_dw(up.transpose(1, 2)))).transpose(1, 2)
        up = self.norm(up)
        if self.tonal_25hz is not None and tonal_feats is not None:
            up = self.tonal_25hz(up, tonal_feats)
        return up


class FastConformerFongbeCTC(nn.Module):
    """Complete Pure-PyTorch FastConformer Fongbe Tonal CTC Model.

    Supports:
      - Mode A (default, `upsample_25hz=False`): V=580 Tone-Fused Syllable-Subword CTC @ 12.5 Hz
      - Mode B (`upsample_25hz=True`): 12.5 -> 25 Hz PixelShuffle upsampler + 68-token Atomic CTC
    """

    def __init__(
        self,
        encoder: PureFastConformerEncoder,
        vocab: Dict[str, int],
        use_syl_subword: bool = True,
        upsample_25hz: bool = False,
        use_tonal_physics: bool = True,
        num_layers: Optional[int] = None,
        freeze_bottom_layers: int = 0,
        layerdrop: float = 0.0,
        use_wls: bool = False,
        use_inter_ctc: bool = False,
        use_sc_ctc: bool = False,
        dropout_head: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.use_syl_subword = bool(use_syl_subword)
        self.upsample_25hz = bool(upsample_25hz)
        self.use_tonal_physics = bool(use_tonal_physics)
        self.d_model = int(encoder.d_model)
        self.layerdrop = float(layerdrop)
        self.use_wls = bool(use_wls)
        self.use_inter_ctc = bool(use_inter_ctc)
        self.use_sc_ctc = bool(use_sc_ctc)
        self._grad_ckpt = False

        if num_layers is not None and num_layers < len(self.encoder.layers):
            keep_idx = np.linspace(0, len(self.encoder.layers) - 1, num_layers).round().astype(int).tolist()
            self.encoder.layers = nn.ModuleList([self.encoder.layers[i] for i in keep_idx])
            self.encoder.n_layers = num_layers
            self.encoder.config_dict["n_layers"] = num_layers

        if freeze_bottom_layers > 0:
            for p in self.encoder.pre_encode.parameters():
                p.requires_grad = False
            for li in range(min(freeze_bottom_layers, len(self.encoder.layers))):
                for p in self.encoder.layers[li].parameters():
                    p.requires_grad = False

        n_L = len(self.encoder.layers)
        self.mid_inject_idx = max(1, n_L // 3)             # L5 in 17L
        self.inter_mid_idx = max(2, (2 * n_L) // 3 - 1)    # L10 in 17L
        self.sc_idx = max(3, (3 * n_L) // 4 - 1)           # L11 in 17L
        self.wls_taps = sorted(set([self.mid_inject_idx, self.inter_mid_idx, max(0, n_L - 4), n_L - 1]))
        self.protected_layers = set(self.wls_taps) | set(range(min(4, n_L))) | {self.mid_inject_idx, self.inter_mid_idx, self.sc_idx, n_L - 1}

        self.tonal_l0 = TonalFiLM125Hz(self.d_model, in_ch=TONAL_FEAT_DIM) if use_tonal_physics else None
        self.tonal_mid = TonalFiLM125Hz(self.d_model, in_ch=TONAL_FEAT_DIM) if use_tonal_physics else None

        if self.use_wls:
            init_w = [-4.0] * (len(self.wls_taps) - 1) + [4.0]
            self.wls_logits = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        else:
            self.wls_logits = None

        self.upsampler = PixelShuffleTemporalUpsampler2x(self.d_model, use_tonal_physics=use_tonal_physics) if upsample_25hz else None
        self.final_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(p=dropout_head)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

        # Optional InterCTC + Tone Aux (dropped at ONNX export)
        self.inter_ctc_head = nn.Linear(self.d_model, self.vocab_size) if use_inter_ctc else None
        self.tone_aux_head = nn.Linear(self.d_model, 6) if use_inter_ctc else None

        # Optional Zero-Init Self-Conditioned CTC projection
        if use_sc_ctc:
            self.sc_proj = nn.Linear(self.vocab_size, self.d_model)
            nn.init.zeros_(self.sc_proj.weight)
            nn.init.zeros_(self.sc_proj.bias)
        else:
            self.sc_proj = None

    def enable_gradient_checkpointing(self) -> None:
        self._grad_ckpt = True

    def compute_output_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        out = self.encoder.pre_encode.calc_out_lengths(mel_lengths)
        if self.upsampler is not None:
            out = out * 2
        return out.clamp(min=1)

    @staticmethod
    def _spec_augment_mel(mel: torch.Tensor) -> torch.Tensor:
        """Tone-safe SpecAugment on 100 Hz mel (protects low F0 bins 0..9 + short 40-100ms time spans)."""
        out = mel.clone()
        b_sz, t_len, n_mels = out.shape
        if t_len > 24:
            n_t = max(2, min(8, int(t_len * 0.015)))
            for b in range(b_sz):
                for _ in range(n_t):
                    w = random.randint(4, min(10, max(4, t_len // 12)))
                    s = random.randint(0, t_len - w)
                    out[b, s : s + w, :] = 0.0
        # Protect bottom 10 mel bins (0..~450 Hz) where fundamental F0 lives!
        f_lo = min(10, n_mels // 4)
        if n_mels - f_lo > 12:
            for b in range(b_sz):
                for _ in range(2):
                    fw = random.randint(4, 12)
                    fs = random.randint(f_lo, n_mels - fw)
                    out[b, :, fs : fs + fw] = 0.0
        return out

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: Optional[torch.Tensor] = None,
        tonal_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux: Dict[str, torch.Tensor] = {}
        x_in = self._spec_augment_mel(mel) if self.training else mel

        # 1. 8x Depthwise-Separable Conv2d subsampling (100 Hz -> 12.5 Hz)
        h, out_lens = self.encoder.pre_encode(x_in, lengths=mel_lengths)
        h, pos_emb = self.encoder.pos_enc(h)

        pad_mask: Optional[torch.Tensor] = None
        att_mask: Optional[torch.Tensor] = None
        if out_lens is not None:
            pad_mask, att_mask = self.encoder.build_masks(out_lens, h.shape[1])

        if self.tonal_l0 is not None and tonal_feats is not None:
            h = self.tonal_l0(h, tonal_feats)

        # 2. 17 FastConformer layers with mid-depth F0 FiLM, optional LayerDrop/InterCTC/SC-CTC/WLS
        tapped: List[torch.Tensor] = []
        for li, layer in enumerate(self.encoder.layers):
            if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                h = self.tonal_mid(h, tonal_feats)
            if self.training and self.layerdrop > 0.0 and (li not in self.protected_layers) and random.random() < self.layerdrop:
                continue
            if self._grad_ckpt and self.training and h.requires_grad and (li % 2 == 0):
                h = torch.utils.checkpoint.checkpoint(
                    lambda inp, pe=pos_emb, am=att_mask, pm=pad_mask, lyr=layer: lyr(inp, pos_emb=pe, att_mask=am, pad_mask=pm),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(h, pos_emb=pos_emb, att_mask=att_mask, pad_mask=pad_mask)

            if li == self.inter_mid_idx and self.training and self.inter_ctc_head is not None:
                aux["inter_ctc"] = self.inter_ctc_head(self.dropout(h))
                if self.tone_aux_head is not None:
                    aux["tone_aux"] = self.tone_aux_head(self.dropout(h))

            if li == self.sc_idx and self.sc_proj is not None:
                z_sc = self.lm_head(self.final_norm(h))
                if self.training:
                    z_sc = z_sc.detach()
                h = h + self.sc_proj(F.softmax(z_sc, dim=-1))

            if self.wls_logits is not None and li in self.wls_taps:
                tapped.append(h)

        if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
            w = F.softmax(self.wls_logits, dim=0)
            h_mix = tapped[0] * w[0]
            for ti in range(1, len(tapped)):
                h_mix = h_mix + tapped[ti] * w[ti]
            h = h_mix

        if self.encoder.out_proj is not None:
            h = self.encoder.out_proj(h)

        # 3. Optional 12.5 Hz -> 25 Hz PixelShuffle upsampler (for 68-token atomic parity mode)
        if self.upsampler is not None:
            h = self.upsampler(h, tonal_feats=tonal_feats)

        h = self.final_norm(h)
        logits = self.lm_head(self.dropout(h))
        return logits, aux


# =============================================================================
# 4. Dataset, Collate & Validation (Dual-Slice Official score.py CV)
# =============================================================================

class FastConformerFongbeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        vocab: Dict[str, int],
        mel_preprocessor: NeMoMelPreprocessorNP,
        use_syl_subword: bool = True,
        use_tonal_physics: bool = True,
        augment: bool = False,
        with_labels: bool = True,
        tok_to_tone: Optional[List[int]] = None,
        kd_mode: bool = False,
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
        self.mel_preprocessor = mel_preprocessor
        self.use_syl_subword = bool(use_syl_subword)
        self.use_tonal_physics = bool(use_tonal_physics)
        self.augment = bool(augment)
        self.tok_to_tone = tok_to_tone
        self.kd_mode = bool(kd_mode)

    def __len__(self) -> int:
        return len(self.wavs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w, sr = sf.read(self.wavs[idx], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        speed_changed = False
        if self.augment:
            w, speed_changed = augment_waveform(
                w,
                sr=sr,
                allow_speed_perturb=True,
                speed_prob=0.25 if self.kd_mode else 0.45,
                vtlp_prob=0.50,
                field_mic_aug=True,
                is_religious=bool(self.is_rel[idx]),
                return_meta=True,
            )

        mel = self.mel_preprocessor(w, sampling_rate=16000)  # (T_100hz, F)
        if self.use_tonal_physics:
            tonal = extract_tonal_physics(w, sr=16000, hop_samples=320)  # (T_50hz, 12)
            # R6: F0-Sidecar Modality Dropout (p=0.15)
            if self.augment and random.random() < 0.15:
                tonal = np.zeros_like(tonal)
        else:
            tonal = None

        labels = None
        tone_labels = None
        if self.texts is not None:
            txt = self.texts[idx]
            labels = encode_syl_subword(txt, self.vocab) if self.use_syl_subword else encode_atomic(txt, self.vocab)
            if self.tok_to_tone is not None:
                tone_labels = [self.tok_to_tone[i] for i in labels if self.tok_to_tone[i] > 0]

        return {
            "id": self.ids[idx],
            "mel": mel,
            "tonal": tonal,
            "labels": labels,
            "tone_labels": tone_labels,
            "weight": self.weights[idx],
            "is_uncertain": self.is_uncertain[idx],
            "soft_kd_only": self.soft_kd_only[idx],
            "n_syl": self.n_syls[idx],
            "frame_kd_ok": 0 if speed_changed else 1,
        }


class FastConformerCollate:
    """Top-level picklable collate callable safe for Windows & Linux multiprocessing DataLoaders."""

    def __init__(self, use_tonal_physics: bool):
        self.use_tonal_physics = bool(use_tonal_physics)

    def __call__(self, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(items)
        ids = [x["id"] for x in items]
        weights = torch.tensor([x["weight"] for x in items], dtype=torch.float32)
        is_uncertain = torch.tensor([x["is_uncertain"] for x in items], dtype=torch.bool)
        soft_kd_only = torch.tensor([x["soft_kd_only"] for x in items], dtype=torch.bool)
        n_syl = torch.tensor([x["n_syl"] for x in items], dtype=torch.float32)
        frame_kd_ok = torch.tensor([x["frame_kd_ok"] for x in items], dtype=torch.bool)

        mlens = [x["mel"].shape[0] for x in items]
        max_m = max(mlens)
        feat_dim = items[0]["mel"].shape[1]
        mel = torch.zeros((bsz, max_m, feat_dim), dtype=torch.float32)
        for i, x in enumerate(items):
            mel[i, : mlens[i]] = torch.from_numpy(x["mel"])

        tonal = None
        if self.use_tonal_physics and items[0]["tonal"] is not None:
            tlens = [x["tonal"].shape[0] for x in items]
            max_t = max(tlens)
            t_dim = items[0]["tonal"].shape[1]
            tonal = torch.zeros((bsz, max_t, t_dim), dtype=torch.float32)
            for i, x in enumerate(items):
                tonal[i, : tlens[i]] = torch.from_numpy(x["tonal"])

        batch: Dict[str, Any] = {
            "ids": ids,
            "mel": mel,
            "mel_lengths": torch.tensor(mlens, dtype=torch.long),
            "tonal": tonal,
            "weights": weights,
            "is_uncertain": is_uncertain,
            "soft_kd_only": soft_kd_only,
            "n_syl": n_syl,
            "frame_kd_ok": frame_kd_ok,
        }
        if items[0]["labels"] is not None:
            llens = [len(x["labels"]) for x in items]
            flat: List[int] = []
            for x in items:
                flat.extend(x["labels"])
            batch["targets"] = torch.tensor(flat, dtype=torch.long)
            batch["target_lengths"] = torch.tensor(llens, dtype=torch.long)
        if items[0]["tone_labels"] is not None:
            tlens_y = [len(x["tone_labels"]) for x in items]
            tflat: List[int] = []
            for x in items:
                tflat.extend(x["tone_labels"])
            batch["tone_targets"] = torch.tensor(tflat, dtype=torch.long) if tflat else torch.zeros(0, dtype=torch.long)
            batch["tone_target_lengths"] = torch.tensor(tlens_y, dtype=torch.long)
        return batch


@torch.no_grad()
def run_validation(
    model: FastConformerFongbeCTC,
    val_df: pd.DataFrame,
    vocab: Dict[str, int],
    id2tok: List[str],
    mel_preprocessor: NeMoMelPreprocessorNP,
    device: str,
    data_dir: Path = DATA_DIR_DEFAULT,
    save_logits_path: Optional[Path] = None,
    return_logits: bool = False,
    num_workers: int = 2,
) -> Tuple:
    model.eval()
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.cuda.empty_cache()
    val_amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    ds = FastConformerFongbeDataset(
        val_df,
        vocab,
        mel_preprocessor=mel_preprocessor,
        use_syl_subword=model.use_syl_subword,
        use_tonal_physics=model.use_tonal_physics,
        augment=False,
        with_labels=False,
    )
    batches = dynamic_duration_batches(ds.durations, max_sec=64.0, max_bsz=12, shuffle=False)
    loader = DataLoader(
        ds,
        batch_sampler=batches,
        collate_fn=FastConformerCollate(model.use_tonal_physics),
        num_workers=num_workers,
    )

    preds: Dict[str, str] = {}
    collect_logits = (save_logits_path is not None) or return_logits
    saved_logits: Dict[str, np.ndarray] = {}
    decode_fn = ctc_greedy_decode_syl_subword if model.use_syl_subword else ctc_greedy_decode_atomic

    for batch in loader:
        mel = batch["mel"].to(device, non_blocking=True)
        mlens = batch["mel_lengths"].to(device, non_blocking=True)
        tonal = batch["tonal"].to(device, non_blocking=True) if batch["tonal"] is not None else None
        out_lens = model.compute_output_lengths(batch["mel_lengths"]).cpu().numpy()

        with torch.autocast(device_type="cuda", dtype=val_amp_dtype, enabled=is_cuda):
            logits, _ = model(mel, mel_lengths=mlens, tonal_feats=tonal)

        log_p = F.log_softmax(logits.float(), dim=-1)
        argmax_ids = log_p.argmax(dim=-1).cpu().numpy()
        lp_np = log_p.to(torch.float16).cpu().numpy() if collect_logits else None

        for i, uid in enumerate(batch["ids"]):
            L = min(int(out_lens[i]), argmax_ids.shape[1])
            preds[uid] = decode_fn(argmax_ids[i, :L], id2tok, blank_id=0)
            if collect_logits and lp_np is not None:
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


# =============================================================================
# 5. Clean BatchNorm-Folded QInt8(per_channel=True, reduce_range=True) ONNX Export
# =============================================================================

class _ExportFastConformerTonal(nn.Module):
    def __init__(self, model: FastConformerFongbeCTC):
        super().__init__()
        self.model = model

    def forward(self, mel: torch.Tensor, tonal_feats: torch.Tensor) -> torch.Tensor:
        return self.model(mel, mel_lengths=None, tonal_feats=tonal_feats)[0]


class _ExportFastConformerNoTonal(nn.Module):
    def __init__(self, model: FastConformerFongbeCTC):
        super().__init__()
        self.model = model

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.model(mel, mel_lengths=None, tonal_feats=None)[0]


def export_fastconformer_qint8_onnx(
    model: FastConformerFongbeCTC,
    out_onnx: Path,
    opset: int = 17,
) -> Dict[str, Any]:
    """Fold BatchNorm1d -> Export FP32 opset-17 -> Quantize QInt8(per_channel=True, reduce_range=True)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_model = copy.deepcopy(model).eval().cpu()
    export_model._grad_ckpt = False
    export_model.encoder.pos_enc.onnx_dynamic_pe = True
    # Drop training-only auxiliary heads so ONNX stays ultra-lean
    export_model.inter_ctc_head = None
    export_model.tone_aux_head = None
    n_bn_folded = export_model.encoder.fold_batch_norms_for_export_()

    out_onnx = Path(out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = out_onnx.with_name(out_onnx.stem + "_tmp_fp32.onnx")

    feat_in = export_model.encoder.feat_in
    dummy_mel = torch.randn(1, 300, feat_in, dtype=torch.float32)
    dummy_ton = torch.randn(1, 149, TONAL_FEAT_DIM, dtype=torch.float32)

    try:
        with torch.no_grad():
            if export_model.use_tonal_physics:
                wrapper = _ExportFastConformerTonal(export_model).eval()
                torch.onnx.export(
                    wrapper,
                    (dummy_mel, dummy_ton),
                    str(tmp_fp32),
                    input_names=["mel", "tonal_feats"],
                    output_names=["logits"],
                    dynamic_axes={
                        "mel": {0: "batch", 1: "t_mel"},
                        "tonal_feats": {0: "batch", 1: "t_tonal"},
                        "logits": {0: "batch", 1: "t_out"},
                    },
                    opset_version=opset,
                    dynamo=False,
                )
            else:
                wrapper = _ExportFastConformerNoTonal(export_model).eval()
                torch.onnx.export(
                    wrapper,
                    (dummy_mel,),
                    str(tmp_fp32),
                    input_names=["mel"],
                    output_names=["logits"],
                    dynamic_axes={
                        "mel": {0: "batch", 1: "t_mel"},
                        "logits": {0: "batch", 1: "t_out"},
                    },
                    opset_version=opset,
                    dynamo=False,
                )

        m_proto = onnx.load(str(tmp_fp32), load_external_data=False)
        protect_keys = ("lm_head", "tonal_l0", "tonal_mid", "tonal_25hz", "pre_encode/conv", "pre_encode.conv", "sc_proj")
        excl = [
            n.name
            for n in m_proto.graph.node
            if n.name
            and n.op_type in ("MatMul", "Gemm", "Conv")
            and (
                any(k in n.name.lower() for k in protect_keys)
                or any(any(k in inp.lower() for k in protect_keys) for inp in n.input)
            )
        ]
        excl = list(dict.fromkeys(excl))
        del m_proto

        quantize_dynamic(
            str(tmp_fp32),
            str(out_onnx),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excl,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
            extra_options={"MatMulConstBOnly": True},
        )
        size_mb = out_onnx.stat().st_size / 1e6
        print(
            f"[ONNX QInt8_pc_rr] Exported {out_onnx.name} ({size_mb:.2f} MB) | "
            f"bn_folded={n_bn_folded} | protected_fp32_nodes={len(excl)}",
            flush=True,
        )
        return {"onnx_path": str(out_onnx), "size_mb": round(size_mb, 2), "bn_folded": n_bn_folded, "excluded": len(excl)}
    finally:
        for f in out_onnx.parent.glob(tmp_fp32.name + "*"):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
        del export_model
        gc.collect()


# =============================================================================
# 6. Local CPU Unit Self-Test (Preprocessor Parity + 17L Forward/Backward + V=580)
# =============================================================================

def run_local_self_test(data_dir: Path = DATA_DIR_DEFAULT) -> None:
    print("=== [FastConformer Pure-PyTorch + V=580 Local CPU Unit Test] ===", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    # 1. Pure-NumPy NeMo Mel Preprocessor vs PyTorch STFT + librosa Slaney Mel parity!
    pre = NeMoMelPreprocessorNP(
        sample_rate=16000, window_size=0.025, window_stride=0.01, n_fft=512, features=80, dither=0.0, normalize="per_feature"
    )
    sr = 16000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2.0 * np.pi * 180.0 * t) + 0.15 * np.sin(2.0 * np.pi * 540.0 * t) + 0.02 * np.random.randn(len(t))).astype(np.float32)
    mel_np = pre(wav, sampling_rate=sr)  # (200, 80)
    assert mel_np.shape == (200, 80) and np.all(np.isfinite(mel_np)), f"Bad mel shape: {mel_np.shape}"

    # Cross-check against torch.stft + librosa.filters.mel (exact NeMo FilterbankFeatures math)
    try:
        import librosa

        fb_ref = librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0.0, fmax=8000.0, htk=False, norm="slaney").astype(np.float32)
        fb_diff = float(np.max(np.abs(pre.mel_fb - fb_ref)))
        w_pre = np.concatenate([wav[:1], wav[1:] - 0.97 * wav[:-1]])
        wt = torch.from_numpy(w_pre).unsqueeze(0)
        stft_ref = torch.stft(
            wt, n_fft=512, hop_length=160, win_length=400, center=True,
            window=torch.hann_window(400, periodic=False), return_complex=True, pad_mode="constant",
        )
        pow_ref = (stft_ref.real.pow(2) + stft_ref.imag.pow(2))[0, :, :200]  # (257, 200)
        mel_ref = torch.log(torch.from_numpy(fb_ref) @ pow_ref + NEMO_LOG_ZERO_GUARD)  # (80, 200)
        mu_ref = mel_ref.mean(dim=1, keepdim=True)
        sd_ref = torch.sqrt(((mel_ref - mu_ref) ** 2).sum(dim=1, keepdim=True) / (200.0 - 1.0)) + NEMO_NORM_EPS
        mel_ref_np = ((mel_ref - mu_ref) / sd_ref).transpose(0, 1).numpy()
        mel_max_diff = float(np.max(np.abs(mel_np - mel_ref_np)))
        print(f"  [1/5 NeMo Mel Parity] shape={mel_np.shape} | fb_max_diff={fb_diff:.2e} | mel_max_diff={mel_max_diff:.2e}", flush=True)
        assert fb_diff < 1e-6, f"Slaney mel filterbank mismatch: {fb_diff}"
        assert mel_max_diff < 1e-4, f"NeMo mel parity mismatch: {mel_max_diff}"
    except ImportError:
        print(f"  [1/5 NeMo Mel] shape={mel_np.shape} finite=True (librosa absent for cross-check)", flush=True)

    # 2. Full 17L d=512 PureFastConformerEncoder key & param count audit against verified NeMo keys!
    enc17 = PureFastConformerEncoder(
        feat_in=80, n_layers=17, d_model=512, subsampling="dw_striding",
        subsampling_factor=8, subsampling_conv_channels=256, ff_expansion_factor=4,
        n_heads=8, xscaling=True, untie_biases=True, conv_kernel_size=9, conv_norm_type="batch_norm", use_bias=True,
    )
    sd17 = enc17.state_dict()
    n_params_17 = sum(p.numel() for p in enc17.parameters())
    expected_pre = {
        "pre_encode.conv.0.weight", "pre_encode.conv.0.bias",
        "pre_encode.conv.2.weight", "pre_encode.conv.2.bias",
        "pre_encode.conv.3.weight", "pre_encode.conv.3.bias",
        "pre_encode.conv.5.weight", "pre_encode.conv.5.bias",
        "pre_encode.conv.6.weight", "pre_encode.conv.6.bias",
        "pre_encode.out.weight", "pre_encode.out.bias",
    }
    expected_l0 = {
        "layers.0.norm_feed_forward1.weight", "layers.0.norm_feed_forward1.bias",
        "layers.0.feed_forward1.linear1.weight", "layers.0.feed_forward1.linear1.bias",
        "layers.0.feed_forward1.linear2.weight", "layers.0.feed_forward1.linear2.bias",
        "layers.0.norm_conv.weight", "layers.0.norm_conv.bias",
        "layers.0.conv.pointwise_conv1.weight", "layers.0.conv.pointwise_conv1.bias",
        "layers.0.conv.depthwise_conv.weight", "layers.0.conv.depthwise_conv.bias",
        "layers.0.conv.batch_norm.weight", "layers.0.conv.batch_norm.bias",
        "layers.0.conv.batch_norm.running_mean", "layers.0.conv.batch_norm.running_var",
        "layers.0.conv.batch_norm.num_batches_tracked",
        "layers.0.conv.pointwise_conv2.weight", "layers.0.conv.pointwise_conv2.bias",
        "layers.0.norm_self_att.weight", "layers.0.norm_self_att.bias",
        "layers.0.self_attn.pos_bias_u", "layers.0.self_attn.pos_bias_v",
        "layers.0.self_attn.linear_q.weight", "layers.0.self_attn.linear_q.bias",
        "layers.0.self_attn.linear_k.weight", "layers.0.self_attn.linear_k.bias",
        "layers.0.self_attn.linear_v.weight", "layers.0.self_attn.linear_v.bias",
        "layers.0.self_attn.linear_out.weight", "layers.0.self_attn.linear_out.bias",
        "layers.0.self_attn.linear_pos.weight",
        "layers.0.norm_feed_forward2.weight", "layers.0.norm_feed_forward2.bias",
        "layers.0.feed_forward2.linear1.weight", "layers.0.feed_forward2.linear1.bias",
        "layers.0.feed_forward2.linear2.weight", "layers.0.feed_forward2.linear2.bias",
        "layers.0.norm_out.weight", "layers.0.norm_out.bias",
    }
    assert expected_pre.issubset(sd17.keys()), f"Missing pre_encode keys: {expected_pre - set(sd17.keys())}"
    assert expected_l0.issubset(sd17.keys()), f"Missing layer0 keys: {expected_l0 - set(sd17.keys())}"
    assert len(sd17) == 12 + 17 * 40 == 692, f"Expected exact 692 NeMo tensors, got {len(sd17)}"
    assert "pos_enc.pe" not in sd17, "pos_enc.pe must be non-persistent!"
    print(f"  [2/5 17L NeMo Key Match] tensors={len(sd17)} (exact 692!) | params={n_params_17/1e6:.2f}M (exact 108.76M!)", flush=True)

    # 3. Fit V=580 vocab from real Train_reliable + Train_religious and verify Mode A (12.5 Hz Syl-Subword) fwd+bwd!
    vocab_syl = fit_clean_train_syl_vocab(data_dir=data_dir, top_k=512, train_only=True)
    id2tok_syl = id_to_tok_list(vocab_syl)
    assert len(vocab_syl) == 580

    sample_texts = ["Un nɔ́ ɖu nǔ", "Kɔ́xojí, ɖ'é mɛ !", "Mǐ ná yi gbɛ̀ ń"]
    from syllabify import syllabify as _syl
    for st in sample_texts:
        ids = encode_syl_subword(st, vocab_syl)
        ctc_seq = []
        for x in ids:
            if ctc_seq and ctc_seq[-1] == x:
                ctc_seq.append(0)
            ctc_seq.append(x)
        rec = ctc_greedy_decode_syl_subword(ctc_seq, id2tok_syl, blank_id=0)
        assert _syl(rec) == _syl(st), f"Round-trip failed: {st!r} -> {rec!r}"

    # Full 17L d=512 forward + CTC loss + backward + EMA + BN-fold equivalence check
    model_syl = FastConformerFongbeCTC(
        encoder=enc17, vocab=vocab_syl, use_syl_subword=True, upsample_25hz=False,
        use_tonal_physics=True, use_wls=True, use_inter_ctc=True, use_sc_ctc=True,
    )
    tonal_np = extract_tonal_physics(wav, sr=sr, hop_samples=320)  # (T_50, 12)
    mel_b = torch.stack([torch.from_numpy(mel_np), torch.from_numpy(mel_np)], dim=0)  # (2, 200, 80)
    mlens_b = torch.tensor([200, 160], dtype=torch.long)
    ton_b = torch.stack([torch.from_numpy(tonal_np), torch.from_numpy(tonal_np)], dim=0)
    y0 = encode_syl_subword(sample_texts[0], vocab_syl)
    y1 = encode_syl_subword(sample_texts[1], vocab_syl)
    targets = torch.tensor(y0 + y1, dtype=torch.long)
    tlens = torch.tensor([len(y0), len(y1)], dtype=torch.long)

    model_syl.train()
    opt = torch.optim.AdamW(model_syl.parameters(), lr=1e-4)
    logits, aux = model_syl(mel_b, mel_lengths=mlens_b, tonal_feats=ton_b)
    out_lens = model_syl.compute_output_lengths(mlens_b)
    assert logits.shape == (2, 25, 580), f"Expected (2, 25, 580) at 12.5Hz, got {tuple(logits.shape)}"
    assert out_lens.tolist() == [25, 20], f"Expected [25, 20], got {out_lens.tolist()}"

    ctc_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    n_syl_t = torch.tensor([4.0, 5.0], dtype=torch.float32)
    loss_main = (ctc_fn(lp, targets, out_lens, tlens) / n_syl_t.sqrt()).mean()
    loss_inter = ctc_fn(F.log_softmax(aux["inter_ctc"].float(), dim=-1).transpose(0, 1), targets, out_lens, tlens).mean()
    loss = loss_main + 0.2 * loss_inter
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model_syl.parameters(), 1.0))
    opt.step()
    ema = EMA(model_syl, decay=0.9985, stride=1)
    ema.update(model_syl, force=True)
    print(
        f"  [3/5 17L V=580 Fwd/Bwd] out={tuple(logits.shape)} out_lens={out_lens.tolist()} "
        f"loss={loss.item():.4f} gnorm={gnorm:.3f} aux_keys={sorted(aux.keys())}",
        flush=True,
    )

    # 4. Verify eval B=1 BatchNorm1d fold + dynamic ONNX PE numerical equivalence (zero drift before ONNX!)
    model_syl.eval()
    with torch.no_grad():
        ref_b1, _ = model_syl(mel_b[:1], mel_lengths=None, tonal_feats=ton_b[:1])
        folded = copy.deepcopy(model_syl).eval()
        folded.encoder.pos_enc.onnx_dynamic_pe = True
        n_fold = folded.encoder.fold_batch_norms_for_export_()
        fold_b1, _ = folded(mel_b[:1], mel_lengths=None, tonal_feats=ton_b[:1])
        bn_diff = float((ref_b1 - fold_b1).abs().max().item())
    assert n_fold == 17 and bn_diff < 1e-4, f"BN fold + dynamic PE mismatch: n_fold={n_fold}, max_diff={bn_diff}"
    print(f"  [4/5 BN1d Fold + Dynamic PE] folded={n_fold}/17 layers | B=1 max_abs_diff={bn_diff:.2e}", flush=True)

    # 5. Verify Mode B (--upsample-25hz + 68-token atomic CTC) forward + backward!
    rel_tr = pd.read_csv(data_dir / "Train_reliable.csv", nrows=500)["transcription"].fillna("").tolist()
    vocab_atom = build_atomic_vocab(rel_tr, min_count=1)
    enc_small = PureFastConformerEncoder(feat_in=80, n_layers=2, d_model=512, n_heads=8, conv_kernel_size=9)
    model_25 = FastConformerFongbeCTC(
        encoder=enc_small, vocab=vocab_atom, use_syl_subword=False, upsample_25hz=True, use_tonal_physics=True
    )
    logits25, _ = model_25(mel_b, mel_lengths=mlens_b, tonal_feats=ton_b)
    out_lens25 = model_25.compute_output_lengths(mlens_b)
    assert logits25.shape == (2, 50, len(vocab_atom)), f"Expected (2, 50, {len(vocab_atom)}), got {tuple(logits25.shape)}"
    assert out_lens25.tolist() == [50, 40], f"Expected [50, 40], got {out_lens25.tolist()}"
    ya0 = encode_atomic(sample_texts[0], vocab_atom)
    ya1 = encode_atomic(sample_texts[1], vocab_atom)
    l25 = ctc_fn(
        F.log_softmax(logits25.float(), dim=-1).transpose(0, 1),
        torch.tensor(ya0 + ya1, dtype=torch.long),
        out_lens25,
        torch.tensor([len(ya0), len(ya1)], dtype=torch.long),
    ).mean()
    l25.backward()
    print(
        f"  [5/5 25Hz PixelShuffle Mode] out={tuple(logits25.shape)} out_lens={out_lens25.tolist()} "
        f"V_atom={len(vocab_atom)} loss={l25.item():.4f}",
        flush=True,
    )
    print("train_fastconformer_syl.py: ALL 5 CPU UNIT TESTS PASSED!", flush=True)


# =============================================================================
# 7. Full Production Training Loop (Wave-2 P0 + DDP + EMA + Dual-Slice CV + QInt8 ONNX)
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-PyTorch FastConformer-FR/Multi 17L + V=580 Syl-Subword CTC Trainer")
    ap.add_argument("--self-test", action="store_true", help="Run full local CPU unit test and exit")
    ap.add_argument("--nemo-repo", default="nvidia/stt_fr_fastconformer_hybrid_large_pc", help="HuggingFace NeMo repo (CC-BY-4.0)")
    ap.add_argument("--nemo-filename", default=None, help="Optional explicit .nemo filename inside HF repo")
    ap.add_argument("--local-nemo", default=None, help="Optional local .nemo tarfile path (offline / Kaggle dataset)")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(SRC_DIR.parent / "runs" / "fastconformer_fr_syl580"))
    ap.add_argument("--sources", default="reliable,religious")
    ap.add_argument("--uncertain-csv", default=None)
    ap.add_argument("--rel-weight", type=float, default=None, help="REL sample weight (default 1.50 clean / 2.20 w/ uncertain)")
    ap.add_argument("--p2-weight", type=float, default=0.75)
    ap.add_argument("--p13-weight", type=float, default=0.50)
    ap.add_argument("--include-all-uncertain", action="store_true")
    ap.add_argument("--full-data", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=16.0)

    # Dual tokenizer / frame-rate mode
    ap.add_argument("--use-syl-subword", dest="use_syl_subword", action="store_true", default=True,
                    help="Use V=580 Tone-Fused Syllable-Subword CTC at 12.5 Hz (default ON)")
    ap.add_argument("--no-syl-subword", dest="use_syl_subword", action="store_false",
                    help="Disable syllable-subword and use 68-token atomic CTC (use with --upsample-25hz)")
    ap.add_argument("--syl-top-k", type=int, default=512, help="Top-K toned syllables added to 68 atomic tokens (512 -> V=580)")
    ap.add_argument("--upsample-25hz", action="store_true",
                    help="Add 12.5Hz -> 25Hz PixelShuffle1D upsampler + 68-token atomic CTC")

    # Model & regularization
    ap.add_argument("--num-layers", type=int, default=None, help="Optional evenly-spaced layer pruning (default: all 17L)")
    ap.add_argument("--freeze-bottom-layers", type=int, default=0)
    ap.add_argument("--use-tonal-physics", dest="use_tonal_physics", action="store_true", default=True)
    ap.add_argument("--no-tonal-physics", dest="use_tonal_physics", action="store_false")
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--use-wls", action="store_true", help="Enable SUPERB learnable Weighted Layer Sum")
    ap.add_argument("--use-inter-ctc", action="store_true", help="Enable mid-layer InterCTC + Tone Aux")
    ap.add_argument("--use-sc-ctc", action="store_true", help="Enable Zero-Init Self-Conditioned CTC")

    # Wave-2 P0 loss & optimization
    ap.add_argument("--metric-sqrt-loss", dest="metric_sqrt_loss", action="store_true", default=True,
                    help="Exact score.py 1/sqrt(n_syl) metric-aligned CTC weighting (default ON)")
    ap.add_argument("--no-metric-sqrt-loss", dest="metric_sqrt_loss", action="store_false")
    ap.add_argument("--blank-ent-weight", type=float, default=0.004, help="Hinged active-frame blank-entropy floor weight")
    ap.add_argument("--latent-softmax-uncertain", action="store_true", help="Latent Softmax CTC on uncertain unmarked vowels (atomic mode)")
    ap.add_argument("--kd-teacher-npz", default="", help="Optional 50Hz 1B teacher CSR KD cache (used in --upsample-25hz atomic mode)")
    ap.add_argument("--kd-alpha", type=float, default=0.0)
    ap.add_argument("--kd-temp", type=float, default=2.0)

    # Schedule, batching, hardware, DDP
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-batch-sec", type=float, default=96.0)
    ap.add_argument("--max-bsz", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1.5e-4)
    ap.add_argument("--lr-head", type=float, default=8.0e-4)
    ap.add_argument("--llrd", type=float, default=0.95)
    ap.add_argument("--head-burnin-steps", type=int, default=250)
    ap.add_argument("--aug", dest="aug", action="store_true", default=True)
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--ema-decay", type=float, default=0.9985)
    ap.add_argument("--ema-stride", type=int, default=8)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--vram-frac", type=float, default=0.88)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--probe-every", type=int, default=400)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--save-oof-every-best", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--time-budget-min", type=float, default=0.0)

    # ONNX QInt8 export
    ap.add_argument("--export-onnx", action="store_true", help="Export BatchNorm-folded QInt8(per_channel, reduce_range) ONNX after training")
    ap.add_argument("--export-only", action="store_true", help="Load --resume checkpoint and export QInt8 ONNX without training")
    ap.add_argument("--out-onnx", default=None, help="Optional explicit ONNX output path")
    args = ap.parse_args()

    if args.self_test:
        run_local_self_test(Path(args.data_dir))
        return 0

    # If --upsample-25hz is requested, switch to 68-token atomic CTC unless user explicitly kept both
    if args.upsample_25hz:
        args.use_syl_subword = False

    # Standalone export-only mode (CPU, zero DDP)
    if args.export_only:
        if not args.resume:
            raise ValueError("--export-only requires --resume <path/to/best_ema.pt>")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        enc_cfg = ckpt["encoder_config"]
        c_args = ckpt.get("args", {})
        enc = PureFastConformerEncoder.from_nemo_config(enc_cfg, dropout_override=0.0)
        model = FastConformerFongbeCTC(
            encoder=enc,
            vocab=ckpt["vocab"],
            use_syl_subword=bool(c_args.get("use_syl_subword", True)),
            upsample_25hz=bool(c_args.get("upsample_25hz", False)),
            use_tonal_physics=bool(c_args.get("use_tonal_physics", True)),
            use_wls=bool(c_args.get("use_wls", False)),
            use_inter_ctc=bool(c_args.get("use_inter_ctc", False)),
            use_sc_ctc=bool(c_args.get("use_sc_ctc", False)),
        )
        model.load_state_dict(ckpt["model"], strict=True)
        out_onnx = Path(args.out_onnx) if args.out_onnx else Path(args.resume).with_name("fastconformer_qint8_pc_rr.onnx")
        export_fastconformer_qint8_onnx(model, out_onnx)
        return 0

    # Optional multi-GPU DDP (torchrun --nproc_per_node=2 on Kaggle 2x T4)
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_ddp = local_rank >= 0
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        is_main = rank == 0
    else:
        rank = 0
        world_size = 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_main = True

    is_cuda = device.startswith("cuda")
    has_hw_bf16 = is_cuda and (torch.cuda.get_device_capability(local_rank if is_ddp else 0)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
    use_fp16_scaler = is_cuda and (amp_dtype == torch.float16)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if is_cuda:
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if 0.1 < args.vram_frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(args.vram_frac, local_rank if is_ddp else 0)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[Runtime] device={device} | AMP={amp_dtype} | scaler={use_fp16_scaler} | world_size={world_size} | "
            f"mode={'V=580 Syl-Subword @ 12.5Hz' if args.use_syl_subword else '68-Atomic @ 25Hz PixelShuffle'}",
            flush=True,
        )
    if is_ddp:
        dist.barrier()

    # 1. Build deterministic vocab strictly from clean Train_reliable + Train_religious
    if args.use_syl_subword:
        vocab = fit_clean_train_syl_vocab(data_dir=data_dir, top_k=args.syl_top_k, train_only=True)
        tok_to_tone = build_syl_tone_map(vocab)
        tone_groups: Dict[int, List[int]] = {}
    else:
        rel_all = pd.read_csv(data_dir / "Train_reliable.csv")["transcription"].fillna("").tolist()
        bib_all = pd.read_csv(data_dir / "Train_religious.csv")["transcription"].fillna("").tolist()
        vocab = build_atomic_vocab(rel_all + bib_all, min_count=1)
        _, _, tone_groups, tok_to_tone = build_hierarchical_maps(vocab)
    id2tok = id_to_tok_list(vocab)
    if is_main:
        save_vocab(vocab, out_dir / "vocab.json")

    # 2. Load Wave-2 P0 cleaned training + dual-slice validation DataFrames
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    train_df, val_df = load_training_dataframe(
        data_dir,
        sources,
        args.max_seconds,
        full_data=args.full_data,
        uncertain_csv=args.uncertain_csv,
        p2_weight=args.p2_weight,
        include_all_uncertain=args.include_all_uncertain,
        p13_weight=args.p13_weight,
        rel_weight=args.rel_weight,
    )
    if args.val_limit > 0:
        vg = val_df[val_df["id"].str.startswith("rel_")].head(args.val_limit)
        vb = val_df[val_df["id"].str.startswith("bib_")].head(max(1, args.val_limit // 2))
        val_df = pd.concat([vg, vb], ignore_index=True)

    if is_main:
        n_unc = int(train_df["is_uncertain"].sum()) if "is_uncertain" in train_df.columns else 0
        print(
            f"Vocab V={len(vocab)} | Train: {len(train_df):,} utts ({train_df.duration.sum()/3600:.2f}h, "
            f"clean={len(train_df)-n_unc:,} unc={n_unc:,}) | Val: {len(val_df):,} utts",
            flush=True,
        )

    # 3. Download (rank 0 first in DDP) & load Pure-PyTorch FastConformer from `.nemo` tarfile
    if is_main:
        nemo_path = download_nemo_archive(args.nemo_repo, args.nemo_filename, args.local_nemo)
    if is_ddp:
        dist.barrier()
        if not is_main:
            nemo_path = download_nemo_archive(args.nemo_repo, args.nemo_filename, args.local_nemo)

    encoder, enc_cfg, pre_cfg = inspect_and_load_nemo_encoder(nemo_path, dropout_override=args.dropout)
    mel_preprocessor = NeMoMelPreprocessorNP.from_nemo_config(pre_cfg)

    model = FastConformerFongbeCTC(
        encoder=encoder,
        vocab=vocab,
        use_syl_subword=args.use_syl_subword,
        upsample_25hz=args.upsample_25hz,
        use_tonal_physics=args.use_tonal_physics,
        num_layers=args.num_layers,
        freeze_bottom_layers=args.freeze_bottom_layers,
        layerdrop=args.layerdrop,
        use_wls=args.use_wls,
        use_inter_ctc=args.use_inter_ctc,
        use_sc_ctc=args.use_sc_ctc,
    ).to(device)

    if not args.no_grad_ckpt:
        model.enable_gradient_checkpointing()

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in ckpt["model"].items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(compat_sd, strict=False)
        if is_main:
            print(f"[Resume] Loaded {len(compat_sd)} tensors from {args.resume} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    # 4. LLRD parameter groups + AdamW + Warmup-Cosine LR schedule
    HEAD_KEYS = ("lm_head", "tonal_l0", "tonal_mid", "upsampler", "final_norm", "inter_ctc_head", "tone_aux_head", "sc_proj", "wls_logits")
    n_enc_layers = len(model.encoder.layers)
    param_groups = []
    if args.llrd < 1.0:
        buckets: Dict[float, List[nn.Parameter]] = {}
        head_params: List[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_params.append(p)
                continue
            m = re.search(r"layers\.(\d+)\.", name)
            if m is not None:
                li = int(m.group(1))
                scale = args.llrd ** max(0, n_enc_layers - 1 - li)
            elif "pre_encode" in name:
                scale = args.llrd ** n_enc_layers
            else:
                scale = 1.0
            lr_g = round(args.lr_enc * scale, 10)
            buckets.setdefault(lr_g, []).append(p)
        for lr_g in sorted(buckets.keys(), reverse=True):
            param_groups.append({"params": buckets[lr_g], "lr": lr_g})
        if head_params:
            param_groups.append({"params": head_params, "lr": args.lr_head})
    else:
        enc_p = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in HEAD_KEYS)]
        head_p = [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in HEAD_KEYS)]
        param_groups = [{"params": enc_p, "lr": args.lr_enc}, {"params": head_p, "lr": args.lr_head}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01, betas=(0.9, 0.98))

    kd_store = None
    if (not args.use_syl_subword) and args.upsample_25hz and args.kd_teacher_npz and args.kd_alpha > 0.0 and Path(args.kd_teacher_npz).is_file():
        kd_store = CSRTeacherKDStore(Path(args.kd_teacher_npz))
        if is_main:
            print(f"[25Hz Teacher KD] Loaded {len(kd_store.uids):,} clips (50->25Hz pair-marginalized) | alpha={args.kd_alpha}", flush=True)

    train_ds = FastConformerFongbeDataset(
        train_df,
        vocab=vocab,
        mel_preprocessor=mel_preprocessor,
        use_syl_subword=args.use_syl_subword,
        use_tonal_physics=args.use_tonal_physics,
        augment=args.aug,
        with_labels=True,
        tok_to_tone=tok_to_tone if args.use_inter_ctc else None,
        kd_mode=(kd_store is not None),
    )

    # R4: Fixed epoch normalization constant Z_const for exact score.py 1/sqrt(n_syl) weighting
    _ctc_m = (train_df["soft_kd_only"].values == 0) if "soft_kd_only" in train_df.columns else np.ones(len(train_df), dtype=bool)
    _w_df = train_df["sample_weight"].values[_ctc_m]
    _ns_df = np.maximum(1.0, train_df["n_syl"].values[_ctc_m])
    z_const_sqrt = float(np.sum(_w_df * np.sqrt(_ns_df)) / max(1e-6, np.sum(_w_df))) if len(_w_df) else 5.10
    toks_per_syl_scale = 1.05 if args.use_syl_subword else 2.60

    steps_per_ep = max(1, len(dynamic_duration_batches(train_ds.durations, args.max_batch_sec, args.max_bsz, shuffle=False)) // (args.grad_accum * world_size))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs
    warmup_steps = min(500, max(50, int(0.06 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    ema = EMA(model, decay=args.ema_decay, stride=args.ema_stride) if is_main else None
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16_scaler)
    train_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True) if is_ddp else model

    def _compute_ctc_loss(
        logits_bv: torch.Tensor,
        targets: torch.Tensor,
        out_lens: torch.Tensor,
        target_lens: torch.Tensor,
        eff_w: torch.Tensor,
        is_unc: torch.Tensor,
        n_syl: torch.Tensor,
    ) -> torch.Tensor:
        lp = F.log_softmax(logits_bv.float(), dim=-1).transpose(0, 1)  # (T, B, V)
        ol = out_lens.clamp(max=lp.shape[0])
        if (not args.use_syl_subword) and args.latent_softmax_uncertain and tone_groups and bool(is_unc.any().item()):
            lp_lat = apply_latent_softmax(lp, tone_groups)
            lp_eff = torch.where(is_unc.view(1, -1, 1), lp_lat, lp)
        else:
            lp_eff = lp
        if float(eff_w.sum().item()) <= 1e-6:
            return logits_bv.new_zeros((), dtype=torch.float32)
        with torch.backends.cudnn.flags(enabled=False):
            per_utt = ctc_loss_fn(lp_eff, targets, ol, target_lens)
        if args.metric_sqrt_loss:
            scale = (per_utt / n_syl.float().clamp(min=1.0).sqrt()) / max(1.0, z_const_sqrt)
            loss_v = (scale * eff_w).sum() / eff_w.sum().clamp(min=1e-6) * (z_const_sqrt / toks_per_syl_scale)
        else:
            per_tok = per_utt / target_lens.float().clamp(min=1.0)
            loss_v = (per_tok * eff_w).sum() / eff_w.sum().clamp(min=1e-6)
        if args.blank_ent_weight > 0.0:
            p_b = lp[:, :, 0].exp()
            valid_t = torch.arange(lp.shape[0], device=lp.device).unsqueeze(1) < ol.unsqueeze(0)
            act_m = valid_t & (p_b < 0.98)
            if bool(act_m.any().item()):
                ent = -(lp.exp() * lp).sum(dim=-1)
                loss_v = loss_v + float(args.blank_ent_weight) * F.relu(0.22 - ent)[act_m].mean()
        return loss_v

    def _compute_teacher_kd_25hz(
        student_logits: torch.Tensor,
        batch_ids: Sequence[str],
        out_lens_b: torch.Tensor,
        kd_w_b: torch.Tensor,
        frame_kd_ok_b: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if kd_store is None:
            return None
        T_kd = float(args.kd_temp)
        inv_T = 1.0 / max(0.25, T_kd)
        lp_s = F.log_softmax(student_logits.float() * inv_T, dim=-1)
        tot_loss = student_logits.new_zeros((), dtype=torch.float32)
        tot_w = 0.0
        for i, uid in enumerate(batch_ids):
            if not bool(frame_kd_ok_b[i].item()) or uid not in kd_store:
                continue
            t_lp_np = kd_store.get_dense(uid, blank_id=0)
            L_stu = min(int(out_lens_b[i].item()), student_logits.shape[1])
            if L_stu <= 0 or t_lp_np.shape[0] < 2:
                continue
            # Exact CTC 2-frame pair marginalization (50Hz teacher -> 25Hz student)
            n_pairs = t_lp_np.shape[0] // 2
            p1 = np.exp(np.clip(t_lp_np[0 : 2 * n_pairs : 2], -30.0, 0.0))
            p2 = np.exp(np.clip(t_lp_np[1 : 2 * n_pairs : 2], -30.0, 0.0))
            pb1, pb2 = p1[:, 0:1], p2[:, 0:1]
            p_25 = pb1 * p2 + p1 * pb2 + p1 * p2
            p_25[:, 0:1] = pb1 * pb2
            p_25 = np.clip(p_25, 1e-7, 1.0)
            p_25 /= np.sum(p_25, axis=-1, keepdims=True)
            t_lp_25 = np.log(p_25).astype(np.float32)
            L_use = min(L_stu, t_lp_25.shape[0])
            if L_use <= 0:
                continue
            t_lp = torch.from_numpy(t_lp_25[:L_use]).to(device=student_logits.device, dtype=torch.float32)
            t_soft_lp = F.log_softmax(t_lp * inv_T, dim=-1)
            t_soft_p = t_soft_lp.exp()
            blank_p = t_lp[:, 0].exp()
            fw = torch.where(blank_p > 0.90, torch.full_like(blank_p, 0.35), torch.ones_like(blank_p))
            kl_f = (t_soft_p * (t_soft_lp - lp_s[i, :L_use])).sum(dim=-1)
            wi = float(kd_w_b[i].item())
            tot_loss = tot_loss + (T_kd * T_kd) * wi * ((kl_f * fw).sum() / fw.sum().clamp(min=1.0))
            tot_w += wi
        return (tot_loss / tot_w) if tot_w > 0.0 else None

    # Save run config + preprocessor metadata
    if is_main:
        meta = vars(args).copy()
        meta["vocab_size"] = len(vocab)
        meta["encoder_config"] = model.encoder.config_dict
        meta["preprocessor_config"] = pre_cfg
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    probe_df = None
    if args.probe_every > 0 and len(val_df) > 0:
        pg = val_df[val_df["id"].str.startswith("rel_")]
        pb = val_df[val_df["id"].str.startswith("bib_")]
        probe_df = pd.concat(
            [
                pg.sample(min(100, len(pg)), random_state=args.seed) if len(pg) else pg,
                pb.sample(min(50, len(pb)), random_state=args.seed) if len(pb) else pb,
            ],
            ignore_index=True,
        )

    enc_param_set = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in HEAD_KEYS)]
    best_score = 999.0
    global_step = 0
    t_start = time.time()
    t_last_100 = t_start
    metrics_jsonl = out_dir / "metrics_live.jsonl"

    def _log_jsonl(obj: Dict[str, Any]) -> None:
        with open(metrics_jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        random.seed(args.seed + epoch * 997)
        batches = dynamic_duration_batches(train_ds.durations, args.max_batch_sec, args.max_bsz, shuffle=True)
        if is_ddp:
            n_keep = (len(batches) // (world_size * args.grad_accum)) * (world_size * args.grad_accum)
            batches = batches[rank:n_keep:world_size]

        loader = DataLoader(
            train_ds,
            batch_sampler=batches,
            collate_fn=FastConformerCollate(args.use_tonal_physics),
            num_workers=args.num_workers,
            pin_memory=is_cuda,
            prefetch_factor=3 if args.num_workers > 0 else None,
            persistent_workers=False,
        )
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        run_loss: List[float] = []

        for batch in loader:
            mel = batch["mel"].to(device, non_blocking=True)
            mlens = batch["mel_lengths"].to(device, non_blocking=True)
            tonal = batch["tonal"].to(device, non_blocking=True) if batch["tonal"] is not None else None
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lengths"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)
            is_unc = batch["is_uncertain"].to(device, non_blocking=True)
            soft_kd_only = batch["soft_kd_only"].to(device, non_blocking=True)
            n_syl = batch["n_syl"].to(device, non_blocking=True)
            frame_kd_ok = batch["frame_kd_ok"].to(device, non_blocking=True)
            out_lens = model.compute_output_lengths(batch["mel_lengths"]).to(device)
            enc_lens = model.encoder.pre_encode.calc_out_lengths(batch["mel_lengths"]).to(device)

            burnin_active = args.head_burnin_steps > 0 and global_step < args.head_burnin_steps
            ctc_w = weights * (~soft_kd_only).float()
            inter_ramp = min(1.0, float(global_step + 1) / 300.0)

            sync_now = ((micro + 1) % args.grad_accum == 0)
            ddp_ctx = train_model.no_sync() if (is_ddp and not sync_now) else contextlib.nullcontext()
            with ddp_ctx:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
                    logits, aux = train_model(mel, mel_lengths=mlens, tonal_feats=tonal)
                    loss = _compute_ctc_loss(logits, targets, out_lens, target_lens, ctc_w, is_unc, n_syl)

                    if "inter_ctc" in aux and float(ctc_w.sum().item()) > 1e-6:
                        l_inter = _compute_ctc_loss(aux["inter_ctc"], targets, enc_lens, target_lens, ctc_w, is_unc, n_syl)
                        loss = loss + (0.20 * inter_ramp) * l_inter

                    if "tone_aux" in aux and "tone_targets" in batch and batch["tone_targets"].numel() > 0:
                        tone_targets = batch["tone_targets"].to(device, non_blocking=True)
                        tone_tlens = batch["tone_target_lengths"].to(device, non_blocking=True)
                        clean_m = (~is_unc) & (tone_tlens > 0)
                        if bool(clean_m.any().item()):
                            c_idx = torch.where(clean_m)[0]
                            offs = torch.cat([torch.zeros(1, dtype=torch.long, device=device), tone_tlens.cumsum(0)[:-1]])
                            t_cat = torch.cat([tone_targets[offs[i] : offs[i] + tone_tlens[i]] for i in c_idx.tolist()])
                            t_cl = tone_tlens[c_idx]
                            zt_c = F.log_softmax(aux["tone_aux"][c_idx].float(), dim=-1).transpose(0, 1)
                            with torch.backends.cudnn.flags(enabled=False):
                                lt = ctc_loss_fn(zt_c, t_cat, enc_lens[c_idx].clamp(max=zt_c.shape[0]), t_cl) / t_cl.float().clamp(min=1.0)
                            loss = loss + (0.10 * inter_ramp) * lt.mean()

                    if kd_store is not None and args.kd_alpha > 0.0 and not burnin_active:
                        kd_l = _compute_teacher_kd_25hz(logits, batch["ids"], out_lens, weights, frame_kd_ok)
                        if kd_l is not None:
                            loss = loss + float(args.kd_alpha) * kd_l

                    if not loss.requires_grad:
                        zero_anchor = logits.sum() * 0.0
                        for _av in aux.values():
                            if isinstance(_av, torch.Tensor) and _av.requires_grad:
                                zero_anchor = zero_anchor + _av.sum() * 0.0
                        loss = loss + zero_anchor

                    loss_scaled = loss / float(args.grad_accum)

                if torch.isfinite(loss_scaled):
                    scaler.scale(loss_scaled).backward()
                    run_loss.append(float(loss.item()))
                elif is_ddp:
                    (logits.sum() * 0.0).backward()

            micro += 1
            if micro % args.grad_accum != 0:
                continue

            if use_fp16_scaler:
                scaler.unscale_(optimizer)
            if burnin_active:
                for p in enc_param_set:
                    p.grad = None

            total_gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            if is_main:
                if args.head_burnin_steps > 0 and global_step == args.head_burnin_steps:
                    ema.reset(model)
                    print(f"[Burn-In Complete @ Step {global_step}] Encoder unlocked & EMA reset!", flush=True)
                elif not burnin_active:
                    ema.update(model)

                if global_step % 100 == 0:
                    now = time.time()
                    dt100 = now - t_last_100
                    t_last_100 = now
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else 0.0
                    mean_l = float(np.mean(run_loss)) if run_loss else 0.0
                    print(
                        f"[Ep {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                        f"loss={mean_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} gn={total_gnorm:.2f} "
                        f"vram={vram_gb:.2f}GB dt100={dt100:.0f}s elapsed={(now - t_start)/60:.1f}m",
                        flush=True,
                    )
                    _log_jsonl({"kind": "step", "epoch": epoch, "step": global_step, "loss": round(mean_l, 5), "gn": round(total_gnorm, 4)})
                    run_loss = []
            elif global_step % 100 == 0:
                run_loss = []

            if probe_df is not None and args.probe_every > 0 and (global_step % args.probe_every == 0):
                if is_main:
                    raw_p = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema.shadow}
                    ema.apply_to(model)
                    rep_p, _ = run_validation(model, probe_df, vocab, id2tok, mel_preprocessor, device, data_dir, num_workers=min(2, args.num_workers))
                    sd_p = model.state_dict()
                    for k, v in raw_p.items():
                        sd_p[k].copy_(v.to(device))
                    del raw_p
                    train_model.train()
                    print(
                        f"  [LIVE EMA PROBE Step {global_step}] COMP={rep_p['composite_test_weighted']:.5f} | "
                        f"GEN={rep_p['general']['score']:.5f} | REL={rep_p['religious']['score']:.5f}",
                        flush=True,
                    )
                    _log_jsonl({"kind": "probe", "epoch": epoch, "step": global_step, "comp": rep_p["composite_test_weighted"]})
                if is_ddp:
                    dist.barrier()

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        # End-of-epoch full Dual-Slice Official score.py EMA CV
        if is_main:
            ema.update(model, force=True)
            raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
            if args.save_oof_every_best:
                rep, preds, val_logits = run_validation(
                    model, val_df, vocab, id2tok, mel_preprocessor, device, data_dir,
                    return_logits=True, num_workers=min(2, args.num_workers),
                )
            else:
                rep, preds = run_validation(
                    model, val_df, vocab, id2tok, mel_preprocessor, device, data_dir,
                    num_workers=min(2, args.num_workers),
                )
                val_logits = None
            score_val = rep["composite_test_weighted"]
            if score_val is None:
                score_val = (rep["general"] or rep["religious"])["score"]
            print(f"\n[EPOCH {epoch} EMA CV]\n{format_report(rep)}", flush=True)
            _log_jsonl({"kind": "epoch_ema", "epoch": epoch, "step": global_step, "comp": score_val})

            if score_val < best_score:
                best_score = score_val
                torch.save(
                    {
                        "model": model.state_dict(),
                        "vocab": vocab,
                        "encoder_config": model.encoder.config_dict,
                        "preprocessor_config": pre_cfg,
                        "args": vars(args),
                        "cv": rep,
                        "epoch": epoch,
                    },
                    out_dir / "best_ema.pt",
                )
                (out_dir / "best_cv.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
                pd.DataFrame({"id": list(preds.keys()), "transcription": list(preds.values())}).to_csv(out_dir / "best_val_preds.csv", index=False)
                if val_logits is not None:
                    np.savez(out_dir / "best_val_logits_fp16.npz", **val_logits)
                print(f"*** NEW BEST EMA CV = {best_score:.6f} saved -> {out_dir / 'best_ema.pt'} ***\n", flush=True)
            del val_logits
            model.load_state_dict({k: v.to(device) for k, v in raw_state.items()})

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
        if stop_now or (args.max_steps > 0 and global_step >= args.max_steps):
            break

    if is_main:
        best_ckpt = torch.load(out_dir / "best_ema.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])
        if not (args.save_oof_every_best and (out_dir / "best_val_logits_fp16.npz").exists()):
            run_validation(
                model, val_df, vocab, id2tok, mel_preprocessor, device, data_dir,
                save_logits_path=out_dir / "best_val_logits_fp16.npz",
                num_workers=min(2, args.num_workers),
            )
        print(f"TRAINING COMPLETE | BEST COMPOSITE CV = {best_score:.6f}", flush=True)
        if args.export_onnx:
            tag = "syl580_12p5hz" if args.use_syl_subword else "atom68_25hz"
            out_onnx = Path(args.out_onnx) if args.out_onnx else (out_dir / f"fastconformer_17L_{tag}_qint8_pc_rr.onnx")
            export_fastconformer_qint8_onnx(model, out_onnx)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
