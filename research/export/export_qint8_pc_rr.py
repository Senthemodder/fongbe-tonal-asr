#!/usr/bin/env python3
"""Universal CPU-Only `QInt8(per_channel=True, reduce_range=True)` ONNX Exporter & Verifier.

Unlocks FREE ~2.0x 1-Core CPU Speedup (R3 Breakthrough #1: native U8S8 AVX-512 VNNI / AVX-VNNI
throughput + 100% AVX2 16-bit accumulator overflow safety via 7-bit reduce_range=True) on ALL
existing and Wave-2 Fongbe ASR checkpoints:
  - `m1`  : MelOmniASR (legacy 6ch `tonal_sidecar` AND `M1v2` 12ch FiLM/WLS/SC18, 24L/16L)
  - `m3`  : Raw OmniASR-300M (24L/18L/16L + L0/L8 VoicingGatedTonalFiLM + WLS + SC18 + right-pad)
  - `m2`  : Legacy Raw OmniASR (24L + 6ch `tonal_sidecar`)
  - `t2`  : w2v-BERT-2.0 (`facebook/w2v-bert-2.0` 24L/16L/14L/12L + optional L2 stride-2 + FiLM + WLS)
  - Direct `--fp32-onnx` mode: re-quantizes any existing FP32 ONNX graph directly to `QInt8_pc_rr`!

FP32 Boundary Protection (prevents tonal PTQ drift):
  - Quantizes ONLY Transformer/Conformer linear `MatMul`/`Gemm` weights (`op_types_to_quantize=["MatMul","Gemm"]`).
  - Explicitly excludes `subsampling`, `mel_frontend`, `feature_projection`, `lm_head`, `ctc_head`,
    `tonal_*`, `sc18_proj`, `wls_logits`, and `down` in FP32 via `nodes_to_exclude`.

Built-in 1-Core `onnxruntime` Verifier:
  - Measures exact steady-state 1-core latency / RTF, cosine parity (`cos > 0.998` hard gate!),
    relative L2 error, log-softmax MAE, argmax frame agreement, model size (MB), optional
    side-by-side speedup vs legacy `QUInt8`, and zero-PyTorch isolated subprocess Peak RSS.
"""
from __future__ import annotations

import os
import sys

# STRICT CPU-ONLY & 1-THREAD HARDWARE GUARD (set BEFORE numpy / torch / ort imports!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("ONNXRUNTIME_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", r"./.cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")


def _set_below_normal_priority() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(),
                0x00004000,  # BELOW_NORMAL_PRIORITY_CLASS
            )
        except Exception:
            pass


_set_below_normal_priority()

import argparse
import gc
import json
import math
import re
import shutil
import tempfile
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR_DEFAULT = ROOT_DIR / "data"
for _p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tonal_physics import TONAL_FEAT_DIM, extract_tonal_physics  # noqa: E402


# ---------------------------------------------------------------------------
# Priority & Thread Discipline
# ---------------------------------------------------------------------------
def configure_cpu_limits(threads: int = 1, low_priority: bool = True) -> None:
    t = max(1, int(threads))
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "ONNXRUNTIME_NUM_THREADS",
    ):
        os.environ[k] = str(t)
    torch.set_num_threads(t)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    if low_priority:
        _set_below_normal_priority()


def _require_onnx_ort() -> Tuple[Any, Any, Any, Any]:
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError(
            "onnx and onnxruntime are required for ONNX export/quantization/verification "
            f"(missing dependency: {exc}). Run on G16/Aspire fongbe_venv or install onnx + onnxruntime."
        ) from exc
    return onnx, ort, QuantType, quantize_dynamic


# ---------------------------------------------------------------------------
# Exact Legacy v1 6-ch Tonal Extractor (for legacy M1/M2 parity)
# ---------------------------------------------------------------------------
def extract_tonal_v1_6ch(
    wav: np.ndarray, sr: int = 16000, hop_samples: int = 320, win_samples: int = 640
) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if len(x) < win_samples:
        x = np.pad(x, (0, win_samples - len(x)))
    n_frames = 1 + (len(x) - win_samples) // hop_samples
    if n_frames <= 0:
        return np.zeros((1, 6), dtype=np.float32)
    s = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, win_samples), strides=(hop_samples * s, s)
    )
    fzm = frames - frames.mean(axis=1, keepdims=True)
    energy = np.mean(fzm * fzm, axis=1) + 1e-8
    log_e = np.log(energy)
    log_e_z = np.clip((log_e - float(np.mean(log_e))) / (float(np.std(log_e)) + 1e-6), -4.0, 4.0)
    win = np.hanning(win_samples).astype(np.float32)
    n_fft = 1 << (2 * win_samples - 1).bit_length()
    spec = np.fft.rfft(fzm * win[None, :], n=n_fft, axis=1)
    acf = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft, axis=1)
    lag_min, lag_max = max(1, int(sr / 480.0)), min(win_samples - 2, int(sr / 65.0))
    nacf = acf[:, lag_min : lag_max + 1] / (acf[:, 0] + 1e-8)[:, None]
    best_rel = np.argmax(nacf, axis=1)
    peak_val = nacf[np.arange(n_frames), best_rel]
    lag = (lag_min + best_rel).astype(np.float32)
    interior = (best_rel > 0) & (best_rel < nacf.shape[1] - 1)
    if np.any(interior):
        idx = np.where(interior)[0]
        k = best_rel[idx]
        ym, y0, yp = nacf[idx, k - 1], nacf[idx, k], nacf[idx, k + 1]
        den = ym - 2.0 * y0 + yp
        lag[idx] += np.clip(np.where(np.abs(den) > 1e-6, 0.5 * (ym - yp) / den, 0.0), -0.5, 0.5)
    f0 = sr / np.maximum(lag, 1.0)
    voicing = np.clip(peak_val, 0.0, 1.0)
    voiced = (voicing > 0.35) & (log_e > float(np.percentile(log_e, 95)) - 6.0) & (energy > 1e-6)
    log_f0 = np.log(np.clip(f0, 65.0, 480.0))
    if np.sum(voiced) >= 5:
        v = log_f0[voiced]
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826 + 0.05
        log_f0_z = np.where(voiced, np.clip((log_f0 - med) / mad, -3.5, 3.5), 0.0)
    else:
        log_f0_z = np.zeros(n_frames, dtype=np.float32)
    d_f0 = np.zeros(n_frames, dtype=np.float32)
    dd_f0 = np.zeros(n_frames, dtype=np.float32)
    d_e = np.zeros(n_frames, dtype=np.float32)
    if n_frames >= 3:
        vb = voiced[2:] & voiced[:-2]
        d_f0[1:-1] = np.where(vb, np.clip(0.5 * (log_f0_z[2:] - log_f0_z[:-2]), -3.0, 3.0), 0.0)
        dd_f0[1:-1] = np.where(
            vb, np.clip(log_f0_z[2:] - 2.0 * log_f0_z[1:-1] + log_f0_z[:-2], -3.0, 3.0), 0.0
        )
        d_e[1:-1] = np.clip(0.5 * (log_e_z[2:] - log_e_z[:-2]), -3.0, 3.0)
    return np.stack([log_f0_z, d_f0, dd_f0, voicing, log_e_z, d_e], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX-Safe Export Wrappers (Unconditional Dynamic F.interpolate -> Zero Trace Bugs!)
# ---------------------------------------------------------------------------
class ExportTonalPhysicsResidual(nn.Module):
    """Exact M1/M2 TonalPhysicsResidual with unconditional dynamic F.interpolate for ONNX."""

    def __init__(self, d_model: int, in_ch: int = 6, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden, d_model)

    def forward(self, tonal_feats: torch.Tensor, target_len: int) -> torch.Tensor:
        x = tonal_feats.transpose(1, 2)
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


class ExportVoicingGatedTonalFiLM(nn.Module):
    """Exact M3/T2 VoicingGatedTonalFiLM with unconditional dynamic F.interpolate for ONNX."""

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
            self.gate_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.register_parameter("gate_alpha", None)

    def forward(self, h: torch.Tensor, tonal_feats: torch.Tensor) -> torch.Tensor:
        target_len = h.shape[1]
        x = tonal_feats.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        v_gate = x[:, 4:5, :].transpose(1, 2).clamp(0.0, 1.0)
        ms = torch.cat([F.gelu(self.c3(x)), F.gelu(self.c5(x)), F.gelu(self.c9(x))], dim=1)
        feat = self.mix(ms).transpose(1, 2)
        gamma, beta = self.proj(feat).chunk(2, dim=-1)
        delta = h * (0.5 * v_gate * torch.tanh(gamma)) + beta
        if self.gate_alpha is not None:
            return h + torch.tanh(self.gate_alpha).to(dtype=h.dtype) * delta
        return h + delta


class ExportMelFrontEnd(nn.Module):
    """Standalone exact copy of `MelFrontEnd` (no circular training imports)."""

    def __init__(self, d_model: int = 1024, stride_mel: int = 2):
        super().__init__()
        self.stride_mel = int(stride_mel)
        s2 = 2 if self.stride_mel == 4 else 1
        self.net = nn.Sequential(
            nn.Conv1d(80, 512, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(512, d_model, kernel_size=5, stride=s2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.net(mel.transpose(1, 2)).transpose(1, 2)
        return self.norm(h)


def _compute_tap_indices(n_L: int, mid_inject_idx_override: Optional[int] = None) -> Tuple[int, int, int, List[int]]:
    default_mid = max(1, n_L // 3)
    mid_inject_idx = (
        int(mid_inject_idx_override)
        if (mid_inject_idx_override is not None and 0 <= int(mid_inject_idx_override) < n_L)
        else default_mid
    )
    inter_base_idx = max(2, n_L // 2 - 1)
    inter_atom_idx = max(3, (3 * n_L) // 4 - 1)
    wls_taps = sorted(
        set(
            [
                default_mid - 1,
                inter_base_idx,
                max(0, (2 * n_L) // 3 - 1),
                max(0, (5 * n_L) // 6 - 1),
                n_L - 1,
            ]
        )
    )
    return mid_inject_idx, inter_base_idx, inter_atom_idx, wls_taps


def _is_dead_zero_gate_film(sd: Dict[str, torch.Tensor], prefix: str, tol: float = 1e-7) -> bool:
    """Return True if a zero-gated FiLM module has |gate_alpha| < tol (identically zero delta -> skip export!)."""
    gk = f"{prefix}.gate_alpha"
    if gk not in sd:
        return False
    return float(sd[gk].detach().float().abs().max().item()) < float(tol)


class ExportRawOmniASR(nn.Module):
    """Unified exact inference graph for M3 (CleanFast 24L/18L/16L) & Legacy M2."""

    def __init__(
        self,
        vocab_size: int,
        num_layers: int = 24,
        has_tonal_sidecar: bool = False,
        has_tonal_l0: bool = True,
        has_tonal_mid: bool = True,
        tonal_in_ch: int = TONAL_FEAT_DIM,
        tonal_hidden: int = 128,
        has_wls: bool = True,
        has_sc18: bool = True,
        has_down: bool = False,
        stride2_after: int = -1,
        model_id: str = "hf-audio/omniasr-ctc-300m-v2",
        local_files_only: bool = True,
    ):
        super().__init__()
        from transformers import AutoConfig, OmniASRForCTC

        cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
        base = OmniASRForCTC(cfg)
        self.encoder = base.model.audio_tower
        if num_layers < len(self.encoder.layers):
            self.encoder.layers = nn.ModuleList(list(self.encoder.layers)[:num_layers])
            self.encoder.config.num_hidden_layers = num_layers
        self.d_model = int(self.encoder.config.hidden_size)
        self.vocab_size = int(vocab_size)
        self.tonal_in_ch = int(tonal_in_ch)
        self.stride2_after = int(stride2_after)

        n_L = len(self.encoder.layers)
        self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, self.wls_taps = _compute_tap_indices(n_L)

        self.tonal_sidecar = ExportTonalPhysicsResidual(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_sidecar else None
        self.tonal_l0 = ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_l0 else None
        self.tonal_mid = ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_mid else None
        self.use_tonal = any(m is not None for m in (self.tonal_sidecar, self.tonal_l0, self.tonal_mid))
        self.down = (
            nn.Sequential(
                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, stride=2, padding=1, groups=self.d_model),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=1),
                nn.GELU(),
            )
            if has_down
            else None
        )
        self.wls_logits = nn.Parameter(torch.zeros(len(self.wls_taps), dtype=torch.float32)) if has_wls else None
        self.sc18_proj = nn.Linear(self.vocab_size, self.d_model) if has_sc18 else None
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

    def forward(self, input_values: torch.Tensor, tonal_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_in = input_values.unsqueeze(1) if input_values.ndim == 2 else input_values
        h = self.encoder.subsampling(x_in)
        h = self.encoder.encode_positions(h)
        if self.tonal_l0 is not None and tonal_feats is not None:
            h = self.tonal_l0(h, tonal_feats)
        tapped: List[torch.Tensor] = []
        for li, layer in enumerate(self.encoder.layers):
            if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                h = self.tonal_mid(h, tonal_feats)
            h = layer(h, attention_mask=None)
            if self.down is not None and li == self.stride2_after:
                h = self.down(h.transpose(1, 2)).transpose(1, 2)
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
        if self.tonal_sidecar is not None and tonal_feats is not None:
            h = h + self.tonal_sidecar(tonal_feats, target_len=h.shape[1])
        return self.lm_head(h)


class ExportMelOmniASR(nn.Module):
    """Unified exact inference graph for M1 & M1v2 MelOmniASR (supports 6ch sidecar OR 12ch FiLM/WLS/SC18)."""

    def __init__(
        self,
        vocab_size: int,
        stride_mel: int = 2,
        num_layers: int = 24,
        has_tonal_sidecar: bool = True,
        has_tonal_l0: bool = False,
        has_tonal_mid: bool = False,
        tonal_in_ch: int = 6,
        tonal_hidden: int = 128,
        has_wls: bool = False,
        has_sc18: bool = False,
        model_id: str = "hf-audio/omniasr-ctc-300m-v2",
        local_files_only: bool = True,
    ):
        super().__init__()
        from transformers import AutoConfig, OmniASRForCTC

        cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
        base = OmniASRForCTC(cfg)
        tower = base.model.audio_tower
        if num_layers < len(tower.layers):
            tower.layers = nn.ModuleList(list(tower.layers)[:num_layers])
        self.d_model = int(tower.config.hidden_size)
        self.vocab_size = int(vocab_size)
        self.stride_mel = int(stride_mel)
        self.tonal_in_ch = int(tonal_in_ch)

        n_L = len(tower.layers)
        self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, self.wls_taps = _compute_tap_indices(n_L)

        self.mel_frontend = ExportMelFrontEnd(self.d_model, stride_mel=stride_mel)
        self.encode_positions = tower.encode_positions
        self.layers = tower.layers
        self.layer_norm = tower.layer_norm
        self.tonal_sidecar = ExportTonalPhysicsResidual(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_sidecar else None
        self.tonal_l0 = ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_l0 else None
        self.tonal_mid = ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden) if has_tonal_mid else None
        self.use_tonal = any(m is not None for m in (self.tonal_sidecar, self.tonal_l0, self.tonal_mid))
        self.wls_logits = nn.Parameter(torch.zeros(len(self.wls_taps), dtype=torch.float32)) if has_wls else None
        self.sc18_proj = nn.Linear(self.vocab_size, self.d_model) if has_sc18 else None
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

    def forward(self, mel: torch.Tensor, tonal_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.mel_frontend(mel)
        h = self.encode_positions(h)
        if self.tonal_l0 is not None and tonal_feats is not None:
            h = self.tonal_l0(h, tonal_feats)
        tapped: List[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                h = self.tonal_mid(h, tonal_feats)
            h = layer(h, attention_mask=None)
            if li == self.inter_atom_idx and self.sc18_proj is not None:
                z18 = self.lm_head(self.layer_norm(h))
                h = h + self.sc18_proj(F.softmax(z18, dim=-1))
            if self.wls_logits is not None and li in self.wls_taps:
                tapped.append(h)
        if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
            w = F.softmax(self.wls_logits, dim=0)
            h_mix = tapped[0] * w[0]
            for ti in range(1, len(tapped)):
                h_mix = h_mix + tapped[ti] * w[ti]
            h = self.layer_norm(h_mix)
        else:
            h = self.layer_norm(h)
        if self.tonal_sidecar is not None and tonal_feats is not None:
            h = h + self.tonal_sidecar(tonal_feats, target_len=h.shape[1])
        return self.lm_head(h)


class ExportW2VBertT2(nn.Module):
    """Exact ONNX-exportable wrapper for `T2` w2v-BERT-2.0 (`24L`/`16L`/`14L`/`12L`).

    Supports BOTH legacy post-encoder `T2`/`T2v2` checkpoints AND new `T2v3` zero-gated Pre-L0 + Mid-L8
    + Post-Encoder tonal injection (+ optional Wave-2B L2 stride-2 Conv1d downsampler & SC-CTC) bit-for-bit!
    """

    def __init__(
        self,
        vocab_size: int,
        num_layers: int = 24,
        has_tonal_pre_l0: bool = False,
        has_tonal_l0: bool = True,
        has_tonal_mid: bool = False,
        tonal_pre_zero_gate: bool = False,
        tonal_mid_zero_gate: bool = False,
        tonal_l0_zero_gate: bool = False,
        tonal_in_ch: int = TONAL_FEAT_DIM,
        tonal_hidden: int = 128,
        has_wls: bool = True,
        has_sc18: bool = False,
        has_down: bool = False,
        stride2_after: int = 1,
        has_adapter: bool = False,
        tonal_mode: str = "post_encoder",  # "post_encoder" (legacy T2/T2v2) or "in_loop" (T2v3 / Wave-2B)
        tonal_l0_post_encoder: Optional[bool] = None,
        mid_inject_idx_override: Optional[int] = None,
        model_id: str = "facebook/w2v-bert-2.0",
        local_files_only: bool = True,
        config_override: Optional[Any] = None,
    ):
        super().__init__()
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

        if config_override is not None:
            cfg = config_override
        else:
            cfg = Wav2Vec2BertConfig.from_pretrained(model_id, local_files_only=local_files_only)
        cfg.num_hidden_layers = int(num_layers)
        cfg.add_adapter = bool(has_adapter)
        cfg.attention_dropout = 0.0
        cfg.hidden_dropout = 0.0
        cfg.feat_proj_dropout = 0.0
        cfg.layerdrop = 0.0
        cfg.apply_spec_augment = False
        cfg.mask_time_prob = 0.0
        cfg.mask_feature_prob = 0.0

        self.encoder = Wav2Vec2BertModel(cfg)
        self.d_model = int(cfg.hidden_size)
        self.vocab_size = int(vocab_size)
        self.tonal_in_ch = int(tonal_in_ch)
        self.tonal_mode = str(tonal_mode)
        self.tonal_l0_post_encoder = (
            bool(tonal_l0_post_encoder)
            if tonal_l0_post_encoder is not None
            else (bool(has_tonal_pre_l0) or self.tonal_mode == "post_encoder")
        )
        self.stride2_after = int(stride2_after)

        n_L = len(self.encoder.encoder.layers)
        self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, self.wls_taps = _compute_tap_indices(
            n_L, mid_inject_idx_override=mid_inject_idx_override
        )

        self.tonal_pre_l0 = (
            ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden, zero_gate=tonal_pre_zero_gate)
            if has_tonal_pre_l0
            else None
        )
        self.tonal_l0 = (
            ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden, zero_gate=tonal_l0_zero_gate)
            if has_tonal_l0
            else None
        )
        self.tonal_mid = (
            ExportVoicingGatedTonalFiLM(self.d_model, in_ch=tonal_in_ch, hidden=tonal_hidden, zero_gate=tonal_mid_zero_gate)
            if has_tonal_mid
            else None
        )
        self.use_tonal = any(m is not None for m in (self.tonal_pre_l0, self.tonal_l0, self.tonal_mid))
        self.down = (
            nn.Sequential(
                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, stride=2, padding=1, groups=self.d_model),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=1),
                nn.GELU(),
            )
            if has_down
            else None
        )
        self.wls_logits = nn.Parameter(torch.zeros(len(self.wls_taps), dtype=torch.float32)) if has_wls else None
        self.sc18_proj = nn.Linear(self.vocab_size, self.d_model) if has_sc18 else None
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

    def forward(
        self,
        input_features: torch.Tensor,
        tonal_feats: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self.down is None
            and self.tonal_mode == "post_encoder"
            and self.sc18_proj is None
            and self.tonal_pre_l0 is None
            and self.tonal_mid is None
        ):
            # Bit-for-bit parity with legacy post-encoder T2/T2v2 checkpoints!
            need_hs = self.wls_logits is not None
            out = self.encoder(
                input_features=input_features,
                attention_mask=attention_mask,
                output_hidden_states=need_hs,
                return_dict=True,
            )
            h = out.last_hidden_state
            if self.wls_logits is not None and out.hidden_states is not None:
                hs = out.hidden_states
                tapped = [hs[ti + 1] for ti in self.wls_taps if (ti + 1) < len(hs)]
                if len(tapped) == len(self.wls_taps):
                    w = F.softmax(self.wls_logits, dim=0)
                    h_mix = tapped[0] * w[0]
                    for ti in range(1, len(tapped)):
                        h_mix = h_mix + tapped[ti] * w[ti]
                    h = h_mix
            if self.tonal_l0 is not None and tonal_feats is not None:
                h = self.tonal_l0(h, tonal_feats)
            return self.lm_head(h)

        # In-loop Conformer path (supports T2v3 Pre-L0 + Mid-L8 + Post-Encoder FiLM, stride-2, SC-CTC, & mask!)
        h, _ = self.encoder.feature_projection(input_features)
        enc = self.encoder.encoder
        conv_attention_mask = attention_mask
        if attention_mask is not None:
            h = h.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        attn_mask_4d = _build_w2vbert_attention_mask(enc.config, h, attention_mask)
        pos_emb = enc.embed_positions(h) if getattr(enc, "embed_positions", None) is not None else None

        if self.tonal_pre_l0 is not None and tonal_feats is not None:
            h = self.tonal_pre_l0(h, tonal_feats)
            if conv_attention_mask is not None:
                h = h.masked_fill(~conv_attention_mask.bool().unsqueeze(-1), 0.0)
        elif (not self.tonal_l0_post_encoder) and self.tonal_l0 is not None and tonal_feats is not None:
            # Legacy Wave-2B in_loop mode (without separate tonal_pre_l0)
            h = self.tonal_l0(h, tonal_feats)
            if conv_attention_mask is not None:
                h = h.masked_fill(~conv_attention_mask.bool().unsqueeze(-1), 0.0)

        tapped = []
        for li, layer in enumerate(enc.layers):
            if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                h_mid = self.tonal_mid(h, tonal_feats)
                if conv_attention_mask is not None:
                    h = torch.where(conv_attention_mask.bool().unsqueeze(-1), h_mid, h)
                else:
                    h = h_mid
            layer_out = layer(
                h,
                attention_mask=attn_mask_4d,
                relative_position_embeddings=pos_emb,
                conv_attention_mask=conv_attention_mask,
            )
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            if self.down is not None and li == self.stride2_after:
                h = self.down(h.transpose(1, 2)).transpose(1, 2)
                if conv_attention_mask is not None:
                    conv_attention_mask = (
                        F.max_pool1d(conv_attention_mask.float().unsqueeze(1), kernel_size=3, stride=2, padding=1).squeeze(1) > 0.5
                    ).to(dtype=conv_attention_mask.dtype)[:, : h.shape[1]]
                    h = h.masked_fill(~conv_attention_mask.bool().unsqueeze(-1), 0.0)
                    attn_mask_4d = _build_w2vbert_attention_mask(enc.config, h, conv_attention_mask)
                if getattr(enc, "embed_positions", None) is not None:
                    pos_emb = enc.embed_positions(h)
            if li == self.inter_atom_idx and self.sc18_proj is not None:
                z18 = self.lm_head(h)
                h = h + self.sc18_proj(F.softmax(z18, dim=-1))
            if self.wls_logits is not None and li in self.wls_taps:
                tapped.append(h)

        if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
            w = F.softmax(self.wls_logits, dim=0)
            h_mix = tapped[0] * w[0]
            for ti in range(1, len(tapped)):
                h_mix = h_mix + tapped[ti] * w[ti]
            h = h_mix
        if getattr(self.encoder, "intermediate_ffn", None) is not None:
            h = h + 0.5 * self.encoder.intermediate_ffn(h)
        if getattr(self.encoder, "adapter", None) is not None:
            h = self.encoder.adapter(h, attention_mask=conv_attention_mask)
        if self.tonal_l0_post_encoder and self.tonal_l0 is not None and tonal_feats is not None:
            h = self.tonal_l0(h, tonal_feats)
        return self.lm_head(h)


class _NoTonalWrap(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x, None)


# ---------------------------------------------------------------------------
# Checkpoint Auto-Detection & Strict Inference Weight Loading
# ---------------------------------------------------------------------------
TRAINING_ONLY_PREFIXES = (
    "inter12_base_head.",
    "inter18_atom_head.",
    "tone_aux_head.",
    "_teacher_subsampling.",
)


def detect_arch_from_sd(sd: Dict[str, torch.Tensor]) -> str:
    if any(k.startswith("encoder.feature_projection.") or k.startswith("encoder.encoder.layers.") for k in sd):
        return "t2"
    if any(k.startswith("mel_frontend.") for k in sd):
        return "m1"
    if any(k.startswith("tonal_l0.") or k.startswith("tonal_mid.") for k in sd) or ("wls_logits" in sd) or ("sc18_proj.weight" in sd):
        return "m3"
    if any(k.startswith("tonal_sidecar.") for k in sd):
        return "m2"
    return "m3"


def infer_num_layers(sd: Dict[str, torch.Tensor]) -> int:
    max_idx = -1
    for k in sd:
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", k)
        if m is not None:
            max_idx = max(max_idx, int(m.group(1)))
    return (max_idx + 1) if max_idx >= 0 else 24


def build_export_model(
    ckpt: dict,
    arch_req: str = "auto",
    model_id: Optional[str] = None,
    local_files_only: bool = True,
    config_override: Optional[Any] = None,
) -> Tuple[nn.Module, str, Dict[str, Any]]:
    """Construct exact inference-only PyTorch module from any M1 / M2 / M3 / T2 checkpoint."""
    sd = ckpt["model"] if "model" in ckpt else ckpt
    m_args = dict(ckpt.get("args") or {})
    vocab = ckpt.get("vocab") or {}
    vocab_size = int(sd["lm_head.weight"].shape[0]) if "lm_head.weight" in sd else len(vocab)
    arch = detect_arch_from_sd(sd) if arch_req == "auto" else arch_req.lower()
    if arch in ("w2vbert", "w2vbert_600m", "m4"):
        arch = "t2"
    num_layers = infer_num_layers(sd)

    has_sidecar = "tonal_sidecar.net.0.weight" in sd
    has_pre_l0 = "tonal_pre_l0.c3.weight" in sd
    has_l0 = "tonal_l0.c3.weight" in sd
    has_mid = "tonal_mid.c3.weight" in sd
    has_wls = "wls_logits" in sd
    has_sc18 = "sc18_proj.weight" in sd
    has_down = any(k.startswith("down.") for k in sd)

    # B2-2 fix: Prune dead zero-gated FiLM modules whose |gate_alpha| < 1e-7 (exact zero delta -> zero CPU waste!)
    dead_pre_l0 = has_pre_l0 and _is_dead_zero_gate_film(sd, "tonal_pre_l0", tol=1e-7)
    dead_mid = has_mid and _is_dead_zero_gate_film(sd, "tonal_mid", tol=1e-7)
    dead_l0 = has_l0 and _is_dead_zero_gate_film(sd, "tonal_l0", tol=1e-7)
    pruned_dead_film: List[str] = []
    if dead_pre_l0:
        pruned_dead_film.append("tonal_pre_l0")
    if dead_mid:
        pruned_dead_film.append("tonal_mid")
    if dead_l0:
        pruned_dead_film.append("tonal_l0")

    if has_pre_l0:
        tonal_ch = int(sd["tonal_pre_l0.c3.weight"].shape[1])
        tonal_hid = int(sd["tonal_pre_l0.c3.weight"].shape[0]) * 2
    elif has_l0:
        tonal_ch = int(sd["tonal_l0.c3.weight"].shape[1])
        tonal_hid = int(sd["tonal_l0.c3.weight"].shape[0]) * 2
    elif has_mid:
        tonal_ch = int(sd["tonal_mid.c3.weight"].shape[1])
        tonal_hid = int(sd["tonal_mid.c3.weight"].shape[0]) * 2
    elif has_sidecar:
        tonal_ch = int(sd["tonal_sidecar.net.0.weight"].shape[1])
        tonal_hid = int(sd["tonal_sidecar.net.0.weight"].shape[0])
    else:
        tonal_ch, tonal_hid = 0, 128

    t_mode = "in_loop"
    mid_inject_override = m_args.get("mid_inject_idx")
    if arch == "t2":
        mid = model_id or str(m_args.get("pretrained_id") or "facebook/w2v-bert-2.0")
        has_adapter = any(k.startswith("encoder.adapter.") for k in sd)
        s2_after = int(m_args.get("stride2_after", 1))
        pre_l0_zg = "tonal_pre_l0.gate_alpha" in sd
        mid_zg = "tonal_mid.gate_alpha" in sd
        l0_zg = "tonal_l0.gate_alpha" in sd
        # Use in_loop for T2v3 (has_pre_l0 / tonal_in_loop) or Wave-2B (has_down / has_sc18); else legacy post_encoder
        t_mode = "in_loop" if (has_down or has_sc18 or has_pre_l0 or m_args.get("tonal_in_loop", False)) else "post_encoder"
        tonal_hop_samples = int(m_args.get("tonal_hop_samples", 320 if has_pre_l0 else 640))
        export_pre_l0 = has_pre_l0 and (t_mode == "in_loop") and (not dead_pre_l0)
        export_mid = has_mid and (t_mode == "in_loop") and (not dead_mid)
        export_l0 = has_l0 and (not dead_l0)
        # Preserve post-encoder placement of tonal_l0 for T2v3 even when dead tonal_pre_l0 is pruned!
        l0_is_post = bool(has_pre_l0 or (t_mode == "post_encoder"))
        if pruned_dead_film:
            print(f"[Export B2-2] Skipping dead zero-gate FiLM module(s) (|gate_alpha|<1e-7): {pruned_dead_film}", flush=True)
        model = ExportW2VBertT2(
            vocab_size=vocab_size,
            num_layers=num_layers,
            has_tonal_pre_l0=export_pre_l0,
            has_tonal_l0=export_l0,
            has_tonal_mid=export_mid,
            tonal_pre_zero_gate=pre_l0_zg,
            tonal_mid_zero_gate=mid_zg,
            tonal_l0_zero_gate=l0_zg,
            tonal_in_ch=tonal_ch or TONAL_FEAT_DIM,
            tonal_hidden=tonal_hid,
            has_wls=has_wls,
            has_sc18=has_sc18,
            has_down=has_down,
            stride2_after=s2_after,
            has_adapter=has_adapter,
            tonal_mode=t_mode,
            tonal_l0_post_encoder=l0_is_post,
            mid_inject_idx_override=mid_inject_override,
            model_id=mid,
            local_files_only=local_files_only,
            config_override=config_override,
        )
        input_mode = "w2vbert_mel"
        right_pad = 0
        # NOTE: legacy post_encoder T2/T2v2 checkpoints allocated unused tonal_mid,
        # dead zero-gate FiLM modules are pruned cleanly, and HF Wav2Vec2BertModel carries masked_spec_embed!
        extra_allowed_list: List[str] = ["encoder.masked_spec_embed"]
        if t_mode == "post_encoder" or dead_mid:
            extra_allowed_list.append("tonal_mid.")
        if dead_pre_l0:
            extra_allowed_list.append("tonal_pre_l0.")
        if dead_l0:
            extra_allowed_list.append("tonal_l0.")
        extra_allowed: Tuple[str, ...] = tuple(dict.fromkeys(extra_allowed_list))
    elif arch == "m1":
        mid = model_id or str(m_args.get("model_id") or "hf-audio/omniasr-ctc-300m-v2")
        stride_mel = int(m_args.get("stride_mel", 2))
        tonal_hop_samples = int(m_args.get("tonal_hop_samples", 320))
        model = ExportMelOmniASR(
            vocab_size=vocab_size,
            stride_mel=stride_mel,
            num_layers=num_layers,
            has_tonal_sidecar=has_sidecar,
            has_tonal_l0=has_l0 and (not dead_l0),
            has_tonal_mid=has_mid and (not dead_mid),
            tonal_in_ch=tonal_ch or 6,
            tonal_hidden=tonal_hid,
            has_wls=has_wls,
            has_sc18=has_sc18,
            model_id=mid,
            local_files_only=local_files_only,
        )
        input_mode = "mel80"
        right_pad = 0
        extra_allowed = tuple(f"{p}." for p in pruned_dead_film)
    elif arch in ("m2", "m3"):
        mid = model_id or str(m_args.get("pretrained_id") or "hf-audio/omniasr-ctc-300m-v2")
        s2_after = int(m_args.get("stride2_after", -1))
        tonal_hop_samples = int(m_args.get("tonal_hop_samples", 320))
        model = ExportRawOmniASR(
            vocab_size=vocab_size,
            num_layers=num_layers,
            has_tonal_sidecar=has_sidecar,
            has_tonal_l0=has_l0 and (not dead_l0),
            has_tonal_mid=has_mid and (not dead_mid),
            tonal_in_ch=tonal_ch or (TONAL_FEAT_DIM if arch == "m3" else 6),
            tonal_hidden=tonal_hid,
            has_wls=has_wls,
            has_sc18=has_sc18,
            has_down=has_down,
            stride2_after=s2_after,
            model_id=mid,
            local_files_only=local_files_only,
        )
        input_mode = "raw"
        right_pad = int(m_args.get("right_pad_samples", 480 if arch == "m3" else 0))
        extra_allowed = tuple(f"{p}." for p in pruned_dead_film)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    filtered_sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
    allowed_prefixes = TRAINING_ONLY_PREFIXES + extra_allowed
    bad_unexpected = [k for k in unexpected if not k.startswith(allowed_prefixes)]
    if missing:
        raise RuntimeError(f"[{arch}] Missing inference keys in load_state_dict: {missing[:10]}")
    if bad_unexpected:
        raise RuntimeError(f"[{arch}] Unexpected non-aux keys in checkpoint: {bad_unexpected[:10]}")

    model.eval().cpu()
    info = {
        "arch": arch,
        "input_mode": input_mode,
        "num_layers": num_layers,
        "vocab_size": vocab_size,
        "use_tonal": bool(model.use_tonal),
        "tonal_dim": int(tonal_ch if model.use_tonal else 0),
        "tonal_hop_samples": int(tonal_hop_samples),
        "tonal_mode": str(t_mode),
        "tonal_voiced_median": bool(m_args.get("tonal_voiced_median", False)),
        "has_tonal_pre_l0": bool(getattr(model, "tonal_pre_l0", None) is not None),
        "has_tonal_mid": bool(getattr(model, "tonal_mid", None) is not None),
        "mid_inject_idx": int(getattr(model, "mid_inject_idx", max(1, num_layers // 3))),
        "pruned_dead_film": pruned_dead_film,
        "right_pad_samples": int(right_pad),
        "has_wls": bool(has_wls),
        "has_sc18": bool(has_sc18),
        "has_down": bool(has_down),
        "dropped_training_aux_keys": sorted(unexpected),
    }
    return model, arch, info


# ---------------------------------------------------------------------------
# Optional Offline SmoothQuant (Zero Extra Runtime Ops: Folded Into LN + Linear!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fold_smoothquant_ln_linear(
    ln: nn.LayerNorm,
    linears: Sequence[nn.Linear],
    act_absmax: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Fold SmoothQuant channel scales `s = act_max^a / w_max^(1-a)` into LayerNorm & following Linears.

    Exact algebraic identity: `(LN(x) / s) @ (W * s)^T + b == LN(x) @ W^T + b` (zero extra ONNX ops!).
    """
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0 or not linears or ln.weight is None:
        return torch.ones_like(act_absmax)
    w_max = torch.zeros_like(act_absmax, dtype=torch.float32)
    for lin in linears:
        w_max = torch.maximum(w_max, lin.weight.detach().float().abs().amax(dim=0))
    act_s = act_absmax.detach().float().clamp(min=1e-5)
    w_s = w_max.clamp(min=1e-5)
    scales = (act_s.pow(a) / w_s.pow(1.0 - a)).clamp(min=1e-4, max=1e4)
    ln.weight.div_(scales.to(ln.weight.dtype))
    if ln.bias is not None:
        ln.bias.div_(scales.to(ln.bias.dtype))
    for lin in linears:
        lin.weight.mul_(scales.to(lin.weight.dtype).unsqueeze(0))
    return scales


# ---------------------------------------------------------------------------
# FP32 Boundary Protection & QInt8(per_channel=True, reduce_range=True) Quantization
# ---------------------------------------------------------------------------
DEFAULT_FP32_PROTECT_PATTERNS: Tuple[str, ...] = (
    "subsampling",
    "mel_frontend",
    "feature_projection",
    "lm_head",
    "ctc_head",
    "tonal_",
    "sc18_proj",
    "sc18",
    "wls_logits",
    "wls",
    "down",
)


def find_fp32_protected_nodes(
    onnx_fp32_path: Path,
    extra_patterns: Sequence[str] = (),
) -> Tuple[List[str], Dict[str, int]]:
    """Inspect FP32 ONNX graph and collect every `MatMul`/`Gemm`/`Conv` in FP32-protected modules."""
    onnx, _, _, _ = _require_onnx_ort()
    model_proto = onnx.load(str(onnx_fp32_path), load_external_data=False)
    patterns = tuple(p.lower() for p in (DEFAULT_FP32_PROTECT_PATTERNS + tuple(extra_patterns)))

    protected: List[str] = []
    stats = {"total_matmul_gemm": 0, "total_conv": 0, "protected_matmul_gemm": 0, "protected_conv": 0}
    for node in model_proto.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            stats["total_matmul_gemm"] += 1
        elif node.op_type == "Conv":
            stats["total_conv"] += 1
        else:
            continue
        fields = [node.name or ""] + list(node.input) + list(node.output)
        joined = " ".join(fields).lower()
        if any(pat in joined for pat in patterns):
            if node.name:
                protected.append(node.name)
            if node.op_type in ("MatMul", "Gemm"):
                stats["protected_matmul_gemm"] += 1
            else:
                stats["protected_conv"] += 1

    return list(dict.fromkeys(protected)), stats


def quantize_fp32_to_qint8_pc_rr(
    fp32_onnx: Path,
    out_onnx: Path,
    *,
    extra_exclude: Sequence[str] = (),
    reduce_range: bool = True,
    per_channel: bool = True,
) -> Dict[str, Any]:
    """Quantize FP32 ONNX -> `QInt8(per_channel=True, reduce_range=True)` (`U8S8` native VNNI!)."""
    _, _, QuantType, quantize_dynamic = _require_onnx_ort()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    if out_onnx.exists():
        out_onnx.unlink()

    excl_nodes, stats = find_fp32_protected_nodes(fp32_onnx, extra_patterns=extra_exclude)
    t0 = time.perf_counter()
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(out_onnx),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=bool(per_channel),
        reduce_range=bool(reduce_range),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=excl_nodes,
        extra_options={"MatMulConstBOnly": True},
    )
    dt = time.perf_counter() - t0
    sz = int(out_onnx.stat().st_size)
    return {
        "quant_mode": f"QInt8_pc={'1' if per_channel else '0'}_rr={'1' if reduce_range else '0'}",
        "quantize_s": round(dt, 2),
        "size_bytes": sz,
        "size_mb": round(sz / 1e6, 2),
        "protected_nodes_count": len(excl_nodes),
        "graph_stats": stats,
        "protected_nodes": excl_nodes,
    }


class _PointwiseConv1dAsLinear(nn.Module):
    """Exact bit-for-bit replacement of kernel_size=1 Conv1d with nn.Linear (MatMul) so QInt8_pc_rr quantizes it!"""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.proj = nn.Linear(conv.in_channels, conv.out_channels, bias=(conv.bias is not None))
        with torch.no_grad():
            self.proj.weight.copy_(conv.weight.detach().squeeze(-1))
            if conv.bias is not None and self.proj.bias is not None:
                self.proj.bias.copy_(conv.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


def replace_pointwise_conv1d_with_linear(model: nn.Module) -> int:
    """Convert encoder 1x1 pointwise Conv1d modules (e.g. Conformer pointwise_conv1/2) to Linear/MatMul.

    Leaves FP32-protected boundary modules (`tonal_*`, `mel_frontend`, `subsampling`, `lm_head`) untouched!
    Unlocks ~217 MB free QInt8 size reduction + faster U8S8 1-core RTF on 24L w2v-BERT-2.0.
    """
    n_conv = 0
    for name, mod in list(model.named_modules()):
        if not name or not isinstance(mod, nn.Conv1d):
            continue
        low = name.lower()
        if any(pat in low for pat in DEFAULT_FP32_PROTECT_PATTERNS):
            continue
        if (
            mod.kernel_size == (1,)
            and mod.stride == (1,)
            and mod.padding == (0,)
            and mod.dilation == (1,)
            and mod.groups == 1
        ):
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], _PointwiseConv1dAsLinear(mod))
            n_conv += 1
    return n_conv


def export_model_to_fp32_onnx(
    model: nn.Module,
    info: Dict[str, Any],
    out_fp32: Path,
    opset: int = 17,
) -> float:
    """Export clean dynamic B=1 FP32 ONNX graph (deliberately mismatched dummy tonal length!)."""
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    for f in out_fp32.parent.glob(out_fp32.name + "*"):
        f.unlink(missing_ok=True)

    in_mode = info["input_mode"]
    use_tonal = bool(info["use_tonal"])
    tonal_dim = int(info["tonal_dim"])

    if in_mode == "raw":
        dummy_in = torch.randn(1, 1, 48000, dtype=torch.float32)
        in_name, dyn_dim = "input_values", 2
    elif in_mode == "w2vbert_mel":
        dummy_in = torch.randn(1, 150, 160, dtype=torch.float32)
        in_name, dyn_dim = "input_features", 1
    else:
        dummy_in = torch.randn(1, 300, 80, dtype=torch.float32)
        in_name, dyn_dim = "mel", 1

    t0 = time.perf_counter()
    with torch.no_grad():
        if use_tonal:
            # Deliberately pick dummy_tonal length (137) != encoder output length (~149/150)
            # so dynamic F.interpolate is unconditionally traced into ONNX!
            dummy_tonal = torch.randn(1, 137, tonal_dim, dtype=torch.float32)
            torch.onnx.export(
                model.eval(),
                (dummy_in, dummy_tonal),
                str(out_fp32),
                input_names=[in_name, "tonal_feats"],
                output_names=["logits"],
                dynamic_axes={
                    in_name: {0: "b", dyn_dim: "t"},
                    "tonal_feats": {0: "b", 1: "tt"},
                    "logits": {0: "b", 1: "ot"},
                },
                opset_version=int(opset),
                dynamo=False,
            )
        else:
            torch.onnx.export(
                _NoTonalWrap(model).eval(),
                (dummy_in,),
                str(out_fp32),
                input_names=[in_name],
                output_names=["logits"],
                dynamic_axes={
                    in_name: {0: "b", dyn_dim: "t"},
                    "logits": {0: "b", 1: "ot"},
                },
                opset_version=int(opset),
                dynamo=False,
            )
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Built-In 1-Core ORT Speed & Cosine-Parity Verifier (`cos > 0.998`)
# ---------------------------------------------------------------------------
def _log_softmax_np(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    sh = z - m
    return sh - np.log(np.sum(np.exp(sh), axis=-1, keepdims=True) + np.float32(1e-12))


def compute_parity_metrics(ref_logits: np.ndarray, test_logits: np.ndarray) -> Dict[str, float]:
    """Compute exact frame cosine similarity, rel-L2, log-softmax MAE, and argmax agreement."""
    a = np.asarray(ref_logits, dtype=np.float64).reshape(-1, ref_logits.shape[-1])
    b = np.asarray(test_logits, dtype=np.float64).reshape(-1, test_logits.shape[-1])
    T = min(a.shape[0], b.shape[0])
    a, b = a[:T], b[:T]

    # Global cosine & frame-wise mean/min cosine
    af, bf = a.ravel(), b.ravel()
    cos_global = float(np.dot(af, bf) / max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-12))
    dot_f = np.sum(a * b, axis=-1)
    n_f = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    cos_frames = dot_f / n_f
    rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))

    lp_a = _log_softmax_np(a.astype(np.float32))
    lp_b = _log_softmax_np(b.astype(np.float32))
    lp_mae = float(np.mean(np.abs(lp_a - lp_b)))
    argmax_agree = float(np.mean(np.argmax(a, axis=-1) == np.argmax(b, axis=-1)))

    return {
        "cos_global": cos_global,
        "cos_frame_mean": float(np.mean(cos_frames)),
        "cos_frame_min": float(np.min(cos_frames)),
        "rel_l2": rel_l2,
        "logp_mae": lp_mae,
        "argmax_agree": argmax_agree,
    }


def make_1core_ort_session(onnx_path: Path, pin_core: int = -1) -> Any:
    _, ort, _, _ = _require_onnx_ort()
    if pin_core >= 0:
        try:
            import psutil
            psutil.Process(os.getpid()).cpu_affinity([int(pin_core)])
        except Exception:
            pass
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.add_session_config_entry("session.set_denormal_as_zero", "1")
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _measure_pure_ort_rss_gb(onnx_path: Path, sample_feed_shapes: Dict[str, Tuple[int, ...]]) -> Tuple[float, float]:
    """Measure true zero-PyTorch Peak RSS (GB) in a clean child subprocess."""
    shape_code = ", ".join(f"{k!r}: np.zeros({tuple(v)!r}, np.float32)" for k, v in sample_feed_shapes.items())
    probe = (
        "import os, psutil, numpy as np, onnxruntime as ort; "
        "os.environ['CUDA_VISIBLE_DEVICES']=''; "
        "o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1; "
        "o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL; "
        "o.add_session_config_entry('session.intra_op.allow_spinning','0'); "
        "o.add_session_config_entry('session.inter_op.allow_spinning','0'); "
        "o.add_session_config_entry('session.set_denormal_as_zero','1'); "
        f"s=ort.InferenceSession(r'{onnx_path}', sess_options=o, providers=['CPUExecutionProvider']); "
        "p=psutil.Process(); r0=p.memory_info().rss; "
        f"_=s.run(None, {{{shape_code}}}); "
        "r1=p.memory_info().rss; print(f'{r0},{r1}')"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", probe],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", ONNXRUNTIME_NUM_THREADS="1"),
        text=True,
    ).strip().splitlines()[-1]
    r0, r1 = [int(x) for x in out.split(",")]
    return round(r0 / 1e9, 3), round(max(r0, r1) / 1e9, 3)


def verify_qint8_onnx(
    qint8_onnx: Path,
    *,
    ref_pt_model: Optional[nn.Module] = None,
    ref_fp32_onnx: Optional[Path] = None,
    baseline_quint8_onnx: Optional[Path] = None,
    test_feeds: Sequence[Tuple[Dict[str, np.ndarray], float]],  # list of (feed_dict, audio_sec)
    cos_threshold: float = 0.998,
    pin_core: int = -1,
    measure_rss: bool = True,
) -> Dict[str, Any]:
    """1-core ORT speed & cosine-parity verifier (`cos > 0.998` gate!)."""
    if not test_feeds:
        raise ValueError("verify_qint8_onnx requires at least 1 test feed")

    # 1. Obtain FP32 reference logits + FP32 1-core latency
    ref_outs: List[np.ndarray] = []
    t_ref0 = time.perf_counter()
    if ref_fp32_onnx is not None and ref_fp32_onnx.is_file():
        sess_ref = make_1core_ort_session(ref_fp32_onnx, pin_core=pin_core)
        for feed, _ in test_feeds:
            ref_outs.append(sess_ref.run(None, feed)[0].astype(np.float32))
        del sess_ref
    elif ref_pt_model is not None:
        ref_pt_model.eval().cpu()
        with torch.inference_mode():
            for feed, _ in test_feeds:
                vals = [torch.from_numpy(v) for v in feed.values()]
                out = ref_pt_model(*vals) if len(vals) > 1 else ref_pt_model(vals[0])
                ref_outs.append(out.numpy().astype(np.float32))
    else:
        raise ValueError("Provide either ref_pt_model or ref_fp32_onnx for cosine parity verification")
    t_ref_s = time.perf_counter() - t_ref0
    gc.collect()

    # 2. Run QInt8_pc_rr on 1 core (warmup 1 call, then timed steady pass)
    t_ld0 = time.perf_counter()
    sess_q = make_1core_ort_session(qint8_onnx, pin_core=pin_core)
    t_load_s = time.perf_counter() - t_ld0
    _ = sess_q.run(None, test_feeds[0][0])

    q_outs: List[np.ndarray] = []
    tot_audio_s = sum(max(0.01, float(dur)) for _, dur in test_feeds)
    t_q0 = time.perf_counter()
    for feed, _ in test_feeds:
        q_outs.append(sess_q.run(None, feed)[0].astype(np.float32))
    t_q_s = time.perf_counter() - t_q0
    del sess_q
    gc.collect()

    # 3. Optional head-to-head vs legacy QUInt8_pt baseline on the exact same inputs!
    t_u8_s = None
    speedup_vs_quint8 = None
    if baseline_quint8_onnx is not None and baseline_quint8_onnx.is_file():
        sess_u8 = make_1core_ort_session(baseline_quint8_onnx, pin_core=pin_core)
        _ = sess_u8.run(None, test_feeds[0][0])
        t_u0 = time.perf_counter()
        for feed, _ in test_feeds:
            _ = sess_u8.run(None, feed)
        t_u8_s = time.perf_counter() - t_u0
        speedup_vs_quint8 = round(t_u8_s / max(t_q_s, 1e-6), 3)
        del sess_u8
        gc.collect()

    # 4. Aggregate parity metrics across all clips
    metrics = [compute_parity_metrics(r, q) for r, q in zip(ref_outs, q_outs)]
    cos_global_mean = float(np.mean([m["cos_global"] for m in metrics]))
    cos_global_min = float(np.min([m["cos_global"] for m in metrics]))
    cos_frame_mean = float(np.mean([m["cos_frame_mean"] for m in metrics]))
    rel_l2_mean = float(np.mean([m["rel_l2"] for m in metrics]))
    logp_mae_mean = float(np.mean([m["logp_mae"] for m in metrics]))
    argmax_agree = float(np.mean([m["argmax_agree"] for m in metrics]))

    rss_load_gb = rss_peak_gb = None
    if measure_rss:
        try:
            shapes = {k: tuple(v.shape) for k, v in test_feeds[0][0].items()}
            rss_load_gb, rss_peak_gb = _measure_pure_ort_rss_gb(qint8_onnx, shapes)
        except Exception:
            pass

    passed = (cos_global_mean > cos_threshold) and (cos_frame_mean > cos_threshold)
    report = {
        "n_items": len(test_feeds),
        "audio_s": round(tot_audio_s, 2),
        "size_mb": round(qint8_onnx.stat().st_size / 1e6, 2),
        "ort_load_s": round(t_load_s, 3),
        "qint8_infer_s": round(t_q_s, 3),
        "qint8_ms_per_item": round(t_q_s * 1e3 / len(test_feeds), 2),
        "qint8_rtf_1core": round(t_q_s / max(tot_audio_s, 1e-6), 4),
        "ref_infer_s": round(t_ref_s, 3),
        "speedup_vs_ref": round(t_ref_s / max(t_q_s, 1e-6), 3),
        "quint8_infer_s": round(t_u8_s, 3) if t_u8_s is not None else None,
        "speedup_vs_quint8": speedup_vs_quint8,
        "cos_global_mean": round(cos_global_mean, 6),
        "cos_global_min": round(cos_global_min, 6),
        "cos_frame_mean": round(cos_frame_mean, 6),
        "rel_l2_mean": round(rel_l2_mean, 5),
        "logp_mae_mean": round(logp_mae_mean, 5),
        "argmax_agree_pct": round(100.0 * argmax_agree, 2),
        "cos_threshold": float(cos_threshold),
        "cos_gate_passed": bool(passed),
        "pure_ort_rss_load_gb": rss_load_gb,
        "pure_ort_rss_peak_gb": rss_peak_gb,
    }
    return report


def _build_feeds_from_val_clips(
    info: Dict[str, Any],
    data_dir: Path,
    n_clips: int = 12,
    seed: int = 42,
) -> List[Tuple[Dict[str, np.ndarray], float]]:
    """Build real validation audio feeds if `data_dir` has audio, else deterministic synthetic feeds."""
    in_mode = info["input_mode"]
    tonal_dim = int(info["tonal_dim"])
    right_pad = int(info["right_pad_samples"])
    in_name = "input_values" if in_mode == "raw" else ("input_features" if in_mode == "w2vbert_mel" else "mel")

    wav_list: List[Tuple[np.ndarray, int]] = []
    rel_csv = data_dir / "Train_reliable.csv"
    if rel_csv.is_file():
        try:
            import pandas as pd
            import soundfile as sf

            df = pd.read_csv(rel_csv)
            vg = df[df["recommended_validation"] == 1] if "recommended_validation" in df.columns else df
            idx = np.linspace(0, len(vg) - 1, min(n_clips, len(vg)), dtype=int)
            for _, row in vg.iloc[idx].iterrows():
                wp = data_dir / str(row["audio_path"])
                if wp.is_file():
                    w, sr = sf.read(str(wp), dtype="float32")
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    wav_list.append((w, int(sr)))
        except Exception:
            wav_list = []

    if not wav_list:
        # Deterministic realistic speech-band synthetic waveforms (4.0s .. 8.0s)
        rng = np.random.default_rng(seed)
        for k in range(max(1, n_clips)):
            dur = 4.0 + 1.0 * (k % 5)
            n_s = int(dur * 16000)
            t = np.arange(n_s, dtype=np.float32) / 16000.0
            f0 = 140.0 + 35.0 * np.sin(2.0 * np.pi * 1.5 * t)
            w = (0.25 * np.sin(2.0 * np.pi * np.cumsum(f0) / 16000.0) + 0.05 * rng.standard_normal(n_s)).astype(np.float32)
            wav_list.append((w, 16000))

    feeds: List[Tuple[Dict[str, np.ndarray], float]] = []
    w2v_fe = None
    if in_mode == "w2vbert_mel":
        from w2vbert_featurizer_np import PureNumpyW2VBertFeaturizer
        w2v_fe = PureNumpyW2VBertFeaturizer()
    elif in_mode == "mel80":
        from mel_features import extract_log_mel_80

    for w, sr in wav_list:
        dur = float(len(w)) / float(sr)
        if in_mode == "raw":
            mu = float(np.mean(w))
            sd = float(np.std(w)) + 1e-7
            x = ((w - mu) / sd).astype(np.float32)
            if right_pad > 0:
                x = np.pad(x, (0, right_pad), mode="constant")
            x_arr = x[None, None, :].astype(np.float32)
        elif in_mode == "w2vbert_mel":
            x_feat, x_mask = w2v_fe(w, sampling_rate=sr, return_attention_mask=True)
            valid_len = max(1, int(np.sum(x_mask)))
            # Bug #3 fix: strip odd-frame +1.0 half-padded tail slot (0.0 diff vs masked length L!)
            x_arr = x_feat[:valid_len][None, :, :].astype(np.float32)
        else:
            x_arr = extract_log_mel_80(w, sr=sr)[None, :, :].astype(np.float32)

        feed: Dict[str, np.ndarray] = {in_name: x_arr}
        if tonal_dim > 0:
            hop = int(info.get("tonal_hop_samples", 640 if in_mode == "w2vbert_mel" else 320))
            v_med = bool(info.get("tonal_voiced_median", False))
            tf = (
                extract_tonal_physics(w, sr=sr, hop_samples=hop, voiced_median_only=v_med)
                if tonal_dim == 12
                else extract_tonal_v1_6ch(w, sr=sr, hop_samples=hop)
            )
            feed["tonal_feats"] = tf[None, :, :].astype(np.float32)
        feeds.append((feed, dur))
    return feeds


# ---------------------------------------------------------------------------
# Self-Test (Runs Pure-PyTorch Graph + SmoothQuant Tests Locally; Full ORT QInt8 If Installed!)
# ---------------------------------------------------------------------------
def self_test() -> Dict[str, Any]:
    configure_cpu_limits(threads=1, low_priority=True)
    torch.manual_seed(0)

    # 1. Architecture auto-detection across M1, M2, M3, T2
    assert detect_arch_from_sd({"mel_frontend.net.0.weight": torch.zeros(1)}) == "m1"
    assert detect_arch_from_sd({"encoder.feature_projection.projection.weight": torch.zeros(1)}) == "t2"
    assert detect_arch_from_sd({"tonal_l0.c3.weight": torch.zeros(1), "wls_logits": torch.zeros(5)}) == "m3"
    assert detect_arch_from_sd({"tonal_sidecar.net.0.weight": torch.zeros(1)}) == "m2"
    assert infer_num_layers({"encoder.encoder.layers.15.ffn1.weight": torch.zeros(1)}) == 16
    assert infer_num_layers({"layers.23.final_layer_norm.weight": torch.zeros(1)}) == 24

    # 2. Verify ExportW2VBertT2 exact forward on lightweight 2-layer Wav2Vec2BertConfig (zero downloads!)
    from transformers import Wav2Vec2BertConfig

    tiny_cfg = Wav2Vec2BertConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        feature_projection_input_dim=160,
        conv_depthwise_kernel_size=7,
        add_adapter=False,
    )
    t2_post = ExportW2VBertT2(
        vocab_size=68,
        num_layers=2,
        has_tonal_l0=True,
        has_wls=True,
        tonal_hidden=32,
        tonal_mode="post_encoder",
        config_override=tiny_cfg,
    ).eval()
    x_feat = torch.randn(1, 40, 160)
    x_ton = torch.randn(1, 37, TONAL_FEAT_DIM)  # Deliberate mismatched length -> tests dynamic F.interpolate!
    with torch.no_grad():
        y_t2 = t2_post(x_feat, x_ton)
    assert tuple(y_t2.shape) == (1, 40, 68) and torch.isfinite(y_t2).all()

    # Also test T2v3 zero-gated Pre-L0 + Mid-L8 + Post-Encoder T2 wrapper!
    t2_v3 = ExportW2VBertT2(
        vocab_size=68,
        num_layers=2,
        has_tonal_pre_l0=True,
        has_tonal_l0=True,
        has_tonal_mid=True,
        tonal_pre_zero_gate=True,
        tonal_mid_zero_gate=True,
        has_wls=True,
        tonal_hidden=32,
        tonal_mode="in_loop",
        config_override=tiny_cfg,
    ).eval()
    with torch.no_grad():
        y_v3 = t2_v3(x_feat, x_ton)
    assert tuple(y_v3.shape) == (1, 40, 68) and torch.isfinite(y_v3).all()

    # Also test Wave-2B in-loop stride-2 (50Hz -> 25Hz) T2 wrapper!
    t2_s2 = ExportW2VBertT2(
        vocab_size=68,
        num_layers=2,
        has_tonal_l0=True,
        has_tonal_mid=True,
        has_wls=False,
        has_down=True,
        stride2_after=0,
        tonal_hidden=32,
        tonal_mode="in_loop",
        config_override=tiny_cfg,
    ).eval()
    with torch.no_grad():
        y_s2 = t2_s2(x_feat, x_ton)
    assert tuple(y_s2.shape) == (1, 20, 68) and torch.isfinite(y_s2).all()

    # 3. Verify offline SmoothQuant LayerNorm->Linear folding algebraic invariance (< 1e-5!)
    ln = nn.LayerNorm(64)
    lin1 = nn.Linear(64, 128)
    lin2 = nn.Linear(64, 64)
    x_sq = torch.randn(1, 32, 64) * 3.0
    with torch.no_grad():
        h0 = ln(x_sq)
        o1_ref, o2_ref = lin1(h0), lin2(h0)
        act_max = h0.abs().amax(dim=(0, 1))
        fold_smoothquant_ln_linear(ln, [lin1, lin2], act_max, alpha=0.5)
        h1 = ln(x_sq)
        o1_sq, o2_sq = lin1(h1), lin2(h1)
        sq_err = max(float((o1_ref - o1_sq).abs().max()), float((o2_ref - o2_sq).abs().max()))
    assert sq_err < 1e-4, f"SmoothQuant folding broke equivalence: {sq_err}"

    # 4. Verify cosine-parity verifier math
    rng = np.random.default_rng(0)
    ref_l = rng.standard_normal((1, 80, 68)).astype(np.float32) * 3.0
    noisy_l = ref_l + rng.standard_normal(ref_l.shape).astype(np.float32) * 0.05
    pm = compute_parity_metrics(ref_l, noisy_l)
    assert pm["cos_global"] > 0.998 and pm["cos_frame_mean"] > 0.998

    # 5. Live ORT QInt8_pc_rr export + speed & cosine parity test if onnx + onnxruntime are installed!
    ort_live = None
    try:
        _require_onnx_ort()
        has_ort = True
    except RuntimeError:
        has_ort = False

    if has_ort:
        class _MiniBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.mel_frontend = nn.Linear(64, 128)
                self.layers = nn.Sequential(
                    nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128),
                    nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128),
                )
                self.lm_head = nn.Linear(128, 68)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lm_head(self.layers(self.mel_frontend(x)))

        mb = _MiniBlock().eval()
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = Path(tmp) / "mini_fp32.onnx"
            q8_p = Path(tmp) / "mini_qint8_pc_rr.onnx"
            dummy = torch.randn(1, 100, 64)
            torch.onnx.export(
                mb, (dummy,), str(fp32_p),
                input_names=["x"], output_names=["logits"],
                dynamic_axes={"x": {0: "b", 1: "t"}, "logits": {0: "b", 1: "t"}},
                opset_version=17, dynamo=False,
            )
            q_info = quantize_fp32_to_qint8_pc_rr(fp32_p, q8_p)
            assert q_info["protected_nodes_count"] >= 2  # mel_frontend + lm_head protected!
            feeds = [({"x": np.random.default_rng(i).standard_normal((1, 120, 64)).astype(np.float32)}, 2.4) for i in range(4)]
            ver = verify_qint8_onnx(q8_p, ref_fp32_onnx=fp32_p, test_feeds=feeds, cos_threshold=0.998, measure_rss=False)
            assert ver["cos_gate_passed"], f"QInt8_pc_rr cosine gate failed: {ver}"
            ort_live = {"size_mb": q_info["size_mb"], "protected": q_info["protected_nodes_count"], "cos_global": ver["cos_global_mean"], "speedup_vs_fp32": ver["speedup_vs_ref"]}

    report = {
        "arch_detect": "PASS",
        "t2_w2vbert_50hz_shape": list(y_t2.shape),
        "t2_w2vbert_stride2_25hz_shape": list(y_s2.shape),
        "smoothquant_fold_max_err": round(sq_err, 8),
        "parity_metric_cos": round(pm["cos_global"], 6),
        "ort_installed_locally": has_ort,
        "ort_live_qint8_pc_rr": ort_live,
    }
    print(f"[PASS] export_qint8_pc_rr self_test: {json.dumps(report)}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export M1/M2/M3/T2 PyTorch checkpoint (or FP32 ONNX) -> QInt8(per_channel=True, reduce_range=True) ONNX."
    )
    ap.add_argument("--ckpt", default=None, help="Input PyTorch checkpoint (.pt) for M1/M2/M3/T2")
    ap.add_argument("--fp32-onnx", default=None, help="Directly re-quantize an existing FP32 ONNX graph")
    ap.add_argument("--out-onnx", default=None, help="Output QInt8_pc_rr ONNX path")
    ap.add_argument("--arch", default="auto", choices=["auto", "m1", "m2", "m3", "t2", "w2vbert"])
    ap.add_argument("--model-id", default=None, help="Optional HF model config ID override")
    ap.add_argument("--allow-online", action="store_true", help="Allow HF config download if not cached locally")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-reduce-range", action="store_true", help="Disable AVX2 reduce_range (not recommended for legacy AVX2)")
    ap.add_argument("--extra-exclude", nargs="*", default=[], help="Extra node name substrings to keep FP32")
    ap.add_argument("--keep-fp32", action="store_true", help="Keep intermediate FP32 ONNX file")
    ap.add_argument("--verify-clips", type=int, default=10, help="Number of clips for 1-core ORT cosine+speed gate (0=skip)")
    ap.add_argument("--cos-threshold", type=float, default=0.998, help="Hard cosine-similarity pass gate")
    ap.add_argument("--compare-quint8", default=None, help="Optional legacy QUInt8 ONNX path for head-to-head speedup check")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--pin-core", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=2, help="PyTorch threads during FP32 export (ORT verify is ALWAYS 1-core)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in architecture, SmoothQuant & ORT verification self-test")
    args = ap.parse_args()

    if args.self_test or (not args.ckpt and not args.fp32_onnx):
        self_test()
        return 0

    configure_cpu_limits(threads=args.threads, low_priority=True)
    _require_onnx_ort()

    if args.allow_online:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    if args.fp32_onnx:
        fp32_path = Path(args.fp32_onnx).resolve()
        out_onnx = Path(args.out_onnx) if args.out_onnx else fp32_path.with_name(fp32_path.stem + "_qint8_pc_rr.onnx")
        q_info = quantize_fp32_to_qint8_pc_rr(
            fp32_path,
            out_onnx,
            extra_exclude=args.extra_exclude,
            reduce_range=not args.no_reduce_range,
            per_channel=True,
        )
        print(f"[QInt8_pc_rr] {fp32_path.name} -> {out_onnx} ({q_info['size_mb']:.2f} MB, protected={q_info['protected_nodes_count']})", flush=True)
        if args.verify_clips > 0:
            sess_probe = make_1core_ort_session(fp32_path, pin_core=args.pin_core)
            rng = np.random.default_rng(0)
            feeds = []
            for _ in range(args.verify_clips):
                fd = {}
                for inp in sess_probe.get_inputs():
                    shp = [d if isinstance(d, int) and d > 0 else (1 if i == 0 else 200) for i, d in enumerate(inp.shape)]
                    fd[inp.name] = rng.standard_normal(shp).astype(np.float32)
                feeds.append((fd, 4.0))
            del sess_probe
            ver = verify_qint8_onnx(
                out_onnx,
                ref_fp32_onnx=fp32_path,
                baseline_quint8_onnx=Path(args.compare_quint8) if args.compare_quint8 else None,
                test_feeds=feeds,
                cos_threshold=args.cos_threshold,
                pin_core=args.pin_core,
            )
            print(f"[VERIFY 1-CORE] {json.dumps(ver, indent=2)}", flush=True)
            if not ver["cos_gate_passed"]:
                return 2
        return 0

    ckpt_path = Path(args.ckpt).resolve()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model, arch, info = build_export_model(
        ckpt,
        arch_req=args.arch,
        model_id=args.model_id,
        local_files_only=not args.allow_online,
    )
    del ckpt
    gc.collect()

    out_onnx = Path(args.out_onnx) if args.out_onnx else (
        ROOT_DIR / "artifacts" / "onnx" / f"{arch}_{info['num_layers']}L_qint8_pc_rr.onnx"
    )
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    n_pw = replace_pointwise_conv1d_with_linear(model)
    if n_pw > 0:
        print(f"[Pointwise1x1->Linear] Converted {n_pw} encoder 1x1 Conv1d ops -> Linear/MatMul for QInt8_pc_rr!", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_fp32_{out_onnx.stem}_", dir=str(out_onnx.parent)))
    tmp_fp32 = tmp_dir / (out_onnx.stem + "_tmp_fp32.onnx")

    t_exp = export_model_to_fp32_onnx(model, info, tmp_fp32, opset=args.opset)
    print(f"[FP32 ONNX] {tmp_fp32.name} ({tmp_fp32.stat().st_size/1e6:.1f} MB) in {t_exp:.1f}s | info={info}", flush=True)

    try:
        q_info = quantize_fp32_to_qint8_pc_rr(
            tmp_fp32,
            out_onnx,
            extra_exclude=args.extra_exclude,
            reduce_range=not args.no_reduce_range,
            per_channel=True,
        )
        print(
            f"[QInt8_pc_rr] {out_onnx} ({q_info['size_mb']:.2f} MB) in {q_info['quantize_s']:.1f}s | "
            f"protected={q_info['protected_nodes_count']} ops ({q_info['graph_stats']})",
            flush=True,
        )

        ver_report = None
        if args.verify_clips > 0:
            feeds = _build_feeds_from_val_clips(info, Path(args.data_dir), n_clips=args.verify_clips)
            ver_report = verify_qint8_onnx(
                out_onnx,
                ref_fp32_onnx=tmp_fp32,
                baseline_quint8_onnx=Path(args.compare_quint8) if args.compare_quint8 else None,
                test_feeds=feeds,
                cos_threshold=args.cos_threshold,
                pin_core=args.pin_core,
            )
            print(f"[VERIFY 1-CORE] {json.dumps(ver_report, indent=2)}", flush=True)
    finally:
        if not args.keep_fp32:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Write sibling .meta.json (auto-discovered by infer_cpu_seq.py!)
    meta_out = out_onnx.with_suffix(".meta.json")
    meta_payload = {
        "ckpt": str(ckpt_path),
        "onnx": str(out_onnx),
        "quant_mode": q_info["quant_mode"],
        "model_info": info,
        "export_info": {k: v for k, v in q_info.items() if k != "protected_nodes"},
        "verify_report": ver_report,
    }
    meta_out.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    print(f"[META] Wrote {meta_out}", flush=True)

    if ver_report is not None and not ver_report["cos_gate_passed"]:
        print(f"[FAIL] Cosine parity {ver_report['cos_global_mean']} <= {args.cos_threshold}!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
