#!/usr/bin/env python
"""Qwen3-ASR-0.6B AuT 18L Audio Encoder CTC Trainer & QInt8 ONNX Exporter for Fongbe.

Verified HuggingFace specs (`Qwen/Qwen3-ASR-0.6B`, license `Apache-2.0`, commercial-compliant):
  - Config path   : `thinker_config.audio_config` (`model_type="qwen3_asr_audio_encoder"`)
  - Architecture  : 18L Pre-LN Transformer (`d_model=896`, `encoder_attention_heads=14`,
                    `head_dim=64`, `encoder_ffn_dim=3584`, `activation_function="gelu"`),
                    3x Conv2d(k=3, s=2, p=1, hidden=480) + Linear(7680->896, bias=False)
                    applied per 100-frame (1.0s) mel chunk (`n_window=50` -> `2*n_window=100`
                    -> 13 frames/chunk = ~12.5-13 Hz), chunk-local `SinusoidsPositionEmbedding`
                    (`max_source_positions=1500`), and `n_window_infer=800` (104-frame = 8.0s)
                    block-diagonal windowed self-attention.
  - Audio frontend: Whisper 128-bin Slaney log-mel (`sr=16000, n_fft=400, hop_length=160,
                    n_mels=128, dither=0.0`) implemented in pure NumPy (max diff < 1e-7 vs HF).
  - Weight prefix : `thinker.audio_tower.*` (`301` tensors = `186.38M` total; `184.65M`
                    core encoder excluding LLM adapter `proj1`/`proj2`). Loaded selectively
                    via `safetensors.safe_open` mmap so the 0.4B LLM decoder NEVER enters RAM!
  - Dual CTC modes:
      1. `--mode syl12` (default): `V=580` Tone-Fused Syllable-Subword CTC (`68` atomic +
         Top-512 train-only syllables) at native `12.5-13 Hz` (`0.00%` CTC impossibility).
      2. `--mode atomic25`: `12.5->25 Hz` (2x) PixelShuffle1D upsampler + 12ch Boersma F0 FiLM
         + `68`-token Atomic Vowel+Tone CTC (compatible with 50Hz/25Hz 1B teacher Frame-KL KD!).
  - Wave-2 P0 fixes wired: `load_training_dataframe` (`rel_weight=2.20`), `augment_waveform`
    (VTLP+FieldMic+KD-sync flag), `1/sqrt(n_syl)` metric-aligned CTC loss + hinged blank-entropy
    floor, EMA, official Dual-Slice `score.py` CV, Kaggle `2x T4` DDP (`fp16+GradScaler` on
    sm<80 / `bf16` on sm>=80), `--time-budget-min`, and `QInt8(per_channel=True, reduce_range=True)`
    ONNX opset-17 export protecting conv frontend, tonal FiLM, upsampler & CTC head in FP32.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from dataclasses import dataclass
import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

if sys.platform == "win32" and Path("D:/AI-3D-Studio").exists():
    os.environ.setdefault("HF_HOME", r"./.cache/huggingface")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = SRC_DIR.parent / "data"
for _p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_cv import evaluate_predictions, format_report  # noqa: E402
from syllabify import VOWELS as SYL_VOWELS, syllabify  # noqa: E402
from tonal_physics import TONAL_FEAT_DIM, extract_tonal_physics  # noqa: E402
from tonal_tokenizer import (  # noqa: E402
    DIGIT_TO_MARK,
    atomic_tokens_to_plain,
    build_atomic_vocab,
    ctc_greedy_decode,
    encode_atomic,
)
from train_fongbe_ctc import (  # noqa: E402
    CSRTeacherKDStore,
    EMA,
    VoicingGatedTonalFiLM,
    _align_tonal_1d,
    augment_waveform,
    build_stratified_probe_df,
    chain_rule_sparse_kd_kl,
    compute_rel_no_hdr_score,
    dynamic_duration_batches,
    load_training_dataframe,
)


# =============================================================================
# 1. Pure-NumPy 128-bin Whisper / Qwen3-ASR Log-Mel Frontend (Exact HF Parity)
# =============================================================================

WHISPER_SR = 16000
WHISPER_N_FFT = 400
WHISPER_HOP = 160
WHISPER_N_MELS = 128


def _slaney_hz_to_mel(freq: Any) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    min_log_hz, min_log_mel = 1000.0, 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * f / 200.0
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) * logstep,
        mels,
    )


def _slaney_mel_to_hz(mels: Any) -> np.ndarray:
    m = np.asarray(mels, dtype=np.float64)
    min_log_hz, min_log_mel = 1000.0, 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * m / 3.0
    return np.where(
        m >= min_log_mel,
        min_log_hz * np.exp(logstep * np.maximum(m - min_log_mel, 0.0)),
        freq,
    )


def build_whisper_mel_filters(
    sr: int = WHISPER_SR,
    n_fft: int = WHISPER_N_FFT,
    n_mels: int = WHISPER_N_MELS,
) -> np.ndarray:
    """Exact Slaney-scale, Slaney-area-normalized mel filter bank matching HF WhisperFeatureExtractor."""
    n_freqs = n_fft // 2 + 1
    mel_min = float(_slaney_hz_to_mel(0.0))
    mel_max = float(_slaney_hz_to_mel(sr / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _slaney_mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr // 2, n_freqs, dtype=np.float64)
    fdiff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / fdiff[:-1]
    up = slopes[:, 2:] / fdiff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= enorm[None, :]
    return fb  # float64 (201, 128)


_WHISPER_MEL_FB64 = build_whisper_mel_filters(WHISPER_SR, WHISPER_N_FFT, WHISPER_N_MELS)
_WHISPER_HANN64 = np.hanning(WHISPER_N_FFT + 1)[:-1].astype(np.float64)  # periodic Hann


def extract_whisper_log_mel_128(
    wav: np.ndarray,
    sr: int = WHISPER_SR,
    n_fft: int = WHISPER_N_FFT,
    hop_length: int = WHISPER_HOP,
) -> np.ndarray:
    """Pure-NumPy 128-bin Whisper/Qwen3-ASR log-mel extractor -> float32 (T_100hz, 128).

    Matches `transformers.WhisperFeatureExtractor(feature_size=128, n_fft=400, hop_length=160,
    sampling_rate=16000, dither=0.0)` to < 1e-7 max abs diff against HF NumPy reference!
    Dynamic length (NEVER pads to 30 seconds!).
    """
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if x.size == 0:
        return np.zeros((1, WHISPER_N_MELS), dtype=np.float32)

    pad = n_fft // 2
    if x.size <= pad:
        xp = np.pad(x, (pad, pad), mode="constant")
    else:
        xp = np.pad(x, (pad, pad), mode="reflect")

    n_frames_stft = 1 + (xp.size - n_fft) // hop_length
    # Drop final frame exactly matching Whisper `stft[..., :-1]` -> exact `len(x) // hop_length`
    n_use = max(1, n_frames_stft - 1)
    stride = xp.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        xp,
        shape=(n_use, n_fft),
        strides=(hop_length * stride, stride),
    )
    spec = np.fft.rfft(frames * _WHISPER_HANN64[None, :], n=n_fft, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag  # (T, 201)
    mel = power @ _WHISPER_MEL_FB64  # (T, 128)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


# =============================================================================
# 2. Dual Tokenizer: V=580 Tone-Fused Syllable-Subword CTC & V=68 Atomic CTC
# =============================================================================

SYL_PREFIX = "\u2581"  # '▁' distinguishes whole-syllable tokens from atomic fallback chars


def syl_token_to_plain(syl: str) -> str:
    """Invert official `syllabify()` on a single syllable (e.g. 'nɔ1' -> 'nɔ́', 'gbɛ3' -> 'gbɛ̌')."""
    if not syl:
        return ""
    base = re.sub(r"[0-9]", "", syl)
    digits = re.sub(r"[^0-9]", "", syl)
    if not digits or not base:
        return unicodedata.normalize("NFC", base)
    marks = "".join(DIGIT_TO_MARK[d] for d in digits if d in DIGIT_TO_MARK)
    if not marks:
        return unicodedata.normalize("NFC", base)
    # In syllabify.py, tone attaches to the vowel nucleus (at most 1 vowel per syllable),
    # or to the final syllabic consonant if the syllable has no vowel (e.g. 'n1' -> 'ń').
    chars = list(base)
    target_idx = -1
    for i in range(len(chars) - 1, -1, -1):
        if chars[i] in SYL_VOWELS:
            target_idx = i
            break
    if target_idx < 0:
        target_idx = len(chars) - 1
    chars[target_idx] = chars[target_idx] + marks
    return unicodedata.normalize("NFC", "".join(chars))


class ToneFusedSyllableTokenizer:
    """Self-contained lossless V=580 (68 atomic + Top-512 syllables) CTC tokenizer for 12.5Hz encoders.

    Automatically delegates to `syl_subword_tokenizer.py` if present in `src/` with compatible API,
    otherwise uses this exact built-in implementation verified against official `data/syllabify.py`.
    """

    def __init__(self, vocab: Dict[str, int], atomic_vocab: Optional[Dict[str, int]] = None, mode: str = "syl12"):
        self.vocab = dict(vocab)
        self.mode = mode
        self.blank_id = int(self.vocab.get("[PAD]", 0))
        self.unk_id = int(self.vocab.get("[UNK]", 1))
        self.sep_id = int(self.vocab.get("|", self.unk_id))
        self.id_to_tok: List[str] = [""] * len(self.vocab)
        for tok, idx in self.vocab.items():
            self.id_to_tok[idx] = tok
        if atomic_vocab is not None:
            self.atomic_vocab = dict(atomic_vocab)
        else:
            self.atomic_vocab = {k: v for k, v in self.vocab.items() if not k.startswith(SYL_PREFIX)}

    def __len__(self) -> int:
        return len(self.vocab)

    @classmethod
    def build_from_texts(
        cls,
        train_texts: Sequence[str],
        atomic_vocab: Dict[str, int],
        top_k_syls: int = 512,
        min_syl_count: int = 2,
    ) -> "ToneFusedSyllableTokenizer":
        """Build leak-free V = len(atomic_vocab) + top_k_syls vocabulary from TRAIN texts only."""
        cnt: Counter[str] = Counter()
        for txt in train_texts:
            s = syllabify(txt or "")
            if s:
                cnt.update(s.split())
        ranked = sorted(
            ((syl, c) for syl, c in cnt.items() if c >= min_syl_count),
            key=lambda kv: (-kv[1], kv[0]),
        )
        vocab = dict(atomic_vocab)
        next_id = len(vocab)
        added = 0
        for syl, _ in ranked:
            if added >= top_k_syls:
                break
            key = SYL_PREFIX + syl
            if key not in vocab:
                vocab[key] = next_id
                next_id += 1
                added += 1
        return cls(vocab=vocab, atomic_vocab=atomic_vocab, mode="syl12")

    @classmethod
    def from_atomic_vocab(cls, atomic_vocab: Dict[str, int]) -> "ToneFusedSyllableTokenizer":
        return cls(vocab=atomic_vocab, atomic_vocab=atomic_vocab, mode="atomic25")

    def encode(self, text: str) -> List[int]:
        if self.mode == "atomic25":
            return encode_atomic(text, self.vocab)
        syl_str = syllabify(text or "")
        if not syl_str:
            return []
        ids: List[int] = []
        prev_was_atomic = False
        for syl in syl_str.split():
            whole_key = SYL_PREFIX + syl
            whole_id = self.vocab.get(whole_key)
            if whole_id is not None:
                ids.append(whole_id)
                prev_was_atomic = False
            else:
                if prev_was_atomic and self.sep_id != self.unk_id:
                    ids.append(self.sep_id)
                plain_s = syl_token_to_plain(syl)
                atom_ids = encode_atomic(plain_s, self.atomic_vocab)
                if atom_ids:
                    ids.extend(atom_ids)
                    prev_was_atomic = True
        return ids

    def decode_ids(self, id_seq: Sequence[int]) -> str:
        """CTC collapse (dedup repeats, drop blank) -> plain NFC Fongbe text."""
        if self.mode == "atomic25":
            return ctc_greedy_decode(id_seq, self.id_to_tok, blank_id=self.blank_id)
        collapsed: List[str] = []
        prev = -1
        for raw_idx in id_seq:
            idx = int(raw_idx)
            if idx != prev and idx != self.blank_id:
                if 0 <= idx < len(self.id_to_tok):
                    collapsed.append(self.id_to_tok[idx])
            prev = idx

        pieces: List[str] = []
        atom_buf: List[str] = []

        def _flush_atoms() -> None:
            if atom_buf:
                txt = atomic_tokens_to_plain(atom_buf)
                if txt:
                    pieces.append(txt)
                atom_buf.clear()

        for tok in collapsed:
            if not tok or tok in ("[PAD]", "[UNK]", "<pad>", "<unk>", "<s>", "</s>"):
                continue
            if tok.startswith(SYL_PREFIX):
                _flush_atoms()
                plain_s = syl_token_to_plain(tok[len(SYL_PREFIX) :])
                if plain_s:
                    pieces.append(plain_s)
            elif tok == "|":
                _flush_atoms()
            else:
                atom_buf.append(tok)
        _flush_atoms()
        return unicodedata.normalize("NFC", " ".join(pieces)).strip()


def build_tokenizer(
    mode: str,
    train_texts: Sequence[str],
    all_atomic_texts: Sequence[str],
    top_k_syls: int = 512,
    min_syl_count: int = 2,
) -> Any:
    """Build either `syl12` (V=580, using `syl_subword_tokenizer.py` if available) or `atomic25` (V=68)."""
    atomic_vocab = build_atomic_vocab(all_atomic_texts, min_count=1)
    if mode == "atomic25":
        return ToneFusedSyllableTokenizer.from_atomic_vocab(atomic_vocab)

    # Optional external `src/syl_subword_tokenizer.py` integration if present in workspace
    try:
        import syl_subword_tokenizer as ext_syl  # type: ignore

        if hasattr(ext_syl, "SyllableSubwordTokenizer"):
            tok_cls = ext_syl.SyllableSubwordTokenizer
            if hasattr(tok_cls, "build"):
                tok = tok_cls.build(train_texts, top_k=top_k_syls)
                if hasattr(tok, "vocab") and hasattr(tok, "encode") and hasattr(tok, "decode_ids"):
                    print(f"[Tokenizer] Loaded external syl_subword_tokenizer.SyllableSubwordTokenizer (V={len(tok.vocab)})", flush=True)
                    return tok
    except Exception:
        pass

    tok = ToneFusedSyllableTokenizer.build_from_texts(
        train_texts=train_texts,
        atomic_vocab=atomic_vocab,
        top_k_syls=top_k_syls,
        min_syl_count=min_syl_count,
    )
    return tok


# =============================================================================
# 3. Standalone Pure-PyTorch Qwen3-ASR-0.6B AuT Audio Encoder (Zero LLM RAM!)
# =============================================================================

@dataclass
class Qwen3AuTConfig:
    """Exact verified `thinker_config.audio_config` defaults for `Qwen/Qwen3-ASR-0.6B`."""

    num_mel_bins: int = 128
    downsample_hidden_size: int = 480
    d_model: int = 896
    encoder_layers: int = 18
    encoder_attention_heads: int = 14
    encoder_ffn_dim: int = 3584
    max_source_positions: int = 1500
    n_window: int = 50
    n_window_infer: int = 800
    conv_chunksize: int = 500
    output_dim: int = 1024
    dropout: float = 0.0
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    activation_function: str = "gelu"
    scale_embedding: bool = False

    @classmethod
    def from_hf_dict(cls, raw_cfg: Dict[str, Any]) -> "Qwen3AuTConfig":
        ac = raw_cfg.get("thinker_config", {}).get("audio_config", raw_cfg.get("audio_config", raw_cfg))
        valid = {f for f in cls.__dataclass_fields__}
        kw = {k: ac[k] for k in valid if k in ac and ac[k] is not None}
        if "encoder_layers" not in kw and "num_hidden_layers" in ac:
            kw["encoder_layers"] = int(ac["num_hidden_layers"])
        return cls(**kw)


def qwen3_feat_out_len(input_lengths: torch.Tensor, chunk_len: int = 100) -> torch.Tensor:
    """Exact Qwen3-ASR 3x Conv2d(k=3,s=2,p=1) per-chunk output length.

    Algebraically identical to official `_get_feat_extract_output_lengths` for ALL L >= 0,
    with ZERO negative integer division (100% consistent across Python, PyTorch, and ONNX Div!).
    For chunk_len=100: 100 -> 13, 800 -> 104, 1850 -> 241.
    """
    frames_per_chunk = (chunk_len + 7) // 8  # 13 for chunk_len=100
    n_full = torch.div(input_lengths, chunk_len, rounding_mode="trunc")
    leave = input_lengths - n_full * chunk_len
    tail = torch.div(leave + 7, 8, rounding_mode="trunc")
    return n_full * frames_per_chunk + tail


class SinusoidsPositionEmbedding(nn.Module):
    """Exact Qwen3-ASR / Whisper sinusoidal positional embedding (non-persistent buffer)."""

    def __init__(self, length: int, channels: int, max_timescale: float = 10000.0):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError(f"SinusoidsPositionEmbedding requires even channels, got {channels}")
        log_inc = math.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_inc * torch.arange(channels // 2, dtype=torch.float32))
        scaled_time = torch.arange(length, dtype=torch.float32).unsqueeze(1) * inv_timescales.unsqueeze(0)
        pe = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)
        self.register_buffer("positional_embedding", pe, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        return self.positional_embedding[:seqlen, :]


class Qwen3AuTAttention(nn.Module):
    """Exact `Qwen3ASRAudioAttention` weight layout (`q_proj`, `k_proj`, `v_proj`, `out_proj`, bias=True)."""

    def __init__(self, config: Qwen3AuTConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(f"d_model={self.embed_dim} not divisible by num_heads={self.num_heads}")
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = float(config.attention_dropout)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.onnx_export_mode = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.onnx_export_mode:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            if attention_mask is not None:
                scores = scores + attention_mask
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v)
        else:
            drop_p = self.attention_dropout if self.training else 0.0
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=drop_p, is_causal=False, scale=self.scaling
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(attn_out)


class Qwen3AuTEncoderLayer(nn.Module):
    """Exact `Qwen3ASRAudioEncoderLayer` Pre-LN Transformer block."""

    def __init__(self, config: Qwen3AuTConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = Qwen3AuTAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = float(config.dropout)
        self.activation_dropout = float(config.activation_dropout)
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim, bias=True)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim, bias=True)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.self_attn_layer_norm(hidden_states)
        h = self.self_attn(h, attention_mask=attention_mask)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        hidden_states = residual + h

        residual = hidden_states
        h = self.final_layer_norm(hidden_states)
        h = F.gelu(self.fc1(h))
        if self.activation_dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.activation_dropout, training=True)
        h = self.fc2(h)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        hidden_states = residual + h

        if hidden_states.dtype == torch.float16:
            clamp_val = torch.finfo(hidden_states.dtype).max - 1000.0
            hidden_states = torch.clamp(hidden_states, min=-clamp_val, max=clamp_val)
        return hidden_states


class Qwen3AuTEncoder(nn.Module):
    """Standalone Pure-PyTorch `Qwen3-ASR` AuT Audio Encoder (`thinker.audio_tower.*`).

    Reproduces official `Qwen3ASRAudioEncoder` to < 1e-6 across arbitrary multi-window
    variable-length batches while eliminating ragged `pad_sequence` / boolean indexing so it
    exports cleanly to opset-17 dynamic-shape ONNX!
    """

    WEIGHT_PREFIX = "thinker.audio_tower."

    def __init__(
        self,
        config: Qwen3AuTConfig,
        num_layers: Optional[int] = None,
        use_llm_proj: bool = False,
    ):
        super().__init__()
        self.config = config
        self.num_mel_bins = config.num_mel_bins
        self.d_model = config.d_model
        self.n_window = config.n_window
        self.chunk_len = config.n_window * 2  # 100 mel frames = 1.0s
        self.frames_per_chunk = (self.chunk_len + 7) // 8  # 13 frames/chunk
        self.window_aftercnn = self.frames_per_chunk * max(1, config.n_window_infer // self.chunk_len)  # 104 frames = 8.0s
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.use_llm_proj = bool(use_llm_proj)
        self.out_dim = config.output_dim if self.use_llm_proj else config.d_model

        total_l = config.encoder_layers
        eff_l = int(num_layers) if (num_layers is not None and 0 < num_layers < total_l) else total_l
        if eff_l < total_l:
            self.keep_layer_indices = np.linspace(0, total_l - 1, eff_l).round().astype(int).tolist()
        else:
            self.keep_layer_indices = list(range(total_l))

        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, kernel_size=3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, kernel_size=3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, kernel_size=3, stride=2, padding=1)
        freq_out = ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2)  # 16 for 128 mels
        self.conv_out = nn.Linear(config.downsample_hidden_size * freq_out, config.d_model, bias=False)
        self.positional_embedding = SinusoidsPositionEmbedding(config.max_source_positions, config.d_model)
        self.layers = nn.ModuleList([Qwen3AuTEncoderLayer(config) for _ in range(len(self.keep_layer_indices))])
        self.ln_post = nn.LayerNorm(config.d_model)
        if self.use_llm_proj:
            self.proj1 = nn.Linear(config.d_model, config.d_model, bias=True)
            self.proj2 = nn.Linear(config.d_model, config.output_dim, bias=True)
        else:
            self.proj1 = None
            self.proj2 = None
        self.onnx_export_mode = False

    def set_onnx_export_mode(self, enabled: bool) -> None:
        self.onnx_export_mode = bool(enabled)
        for layer in self.layers:
            layer.self_attn.onnx_export_mode = bool(enabled)

    def compute_output_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        return qwen3_feat_out_len(mel_lengths, chunk_len=self.chunk_len).clamp(min=1)

    def forward_stem(self, mel: torch.Tensor, mel_lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run chunked 3x Conv2d + conv_out + chunk-local SinusoidsPE.

        Args:
            mel: `(B, T_mel, 128)` Whisper log-mel spectrogram.
            mel_lengths: optional `(B,)` valid frame counts.
        Returns:
            `(h, out_lens)` where `h` is `(B, T_out, d_model)` and `out_lens` is `(B,)` or `None`.
        """
        bsz, t_mel, _ = mel.shape
        rem = t_mel % self.chunk_len
        pad_t = (self.chunk_len - rem) % self.chunk_len
        zeros_pad = mel.new_zeros((bsz, pad_t, self.num_mel_bins))
        mel_p = torch.cat([mel, zeros_pad], dim=1)  # (B, n_chunks * 100, 128)

        n_chunks = mel_p.shape[1] // self.chunk_len
        # Reshape (B, n_chunks, 100, 128) -> (B * n_chunks, 1, 128, 100)
        x = mel_p.reshape(bsz * n_chunks, self.chunk_len, self.num_mel_bins).transpose(1, 2).unsqueeze(1)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        bc, c_ch, f_ch, t_ch = x.shape  # t_ch == self.frames_per_chunk (13)
        # Official permute order: (bc, t, c, f) flattened to c * f (NOT f * c!)
        x = x.permute(0, 3, 1, 2).contiguous().reshape(bc, t_ch, c_ch * f_ch)
        x = self.conv_out(x) * self.embed_scale

        pos = self.positional_embedding.positional_embedding[: self.frames_per_chunk, :].unsqueeze(0).to(dtype=x.dtype, device=x.device)
        x = x + pos
        h = x.reshape(bsz, n_chunks * self.frames_per_chunk, self.d_model)

        if mel_lengths is not None:
            out_lens: Optional[torch.Tensor] = self.compute_output_lengths(mel_lengths).to(h.device)
            max_out = int(out_lens.max().item())
            h = h[:, :max_out, :]
        else:
            out_len_scalar = (t_mel // self.chunk_len) * self.frames_per_chunk + (rem + 7) // 8
            h = h[:, :out_len_scalar, :]
            out_lens = None
        return h, out_lens

    def build_window_attention_mask(
        self,
        seq_len: Any,
        out_lens: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build exact 104-frame (8.0s) block-diagonal windowed attention mask `(B|1, 1, T, T)`."""
        idx = torch.arange(seq_len, device=device, dtype=torch.long)
        win_id = torch.div(idx, self.window_aftercnn, rounding_mode="trunc")
        same_win = win_id.unsqueeze(1) == win_id.unsqueeze(0)  # (T, T)
        neg_val = -1e4 if dtype == torch.float16 else -1e9
        if out_lens is None or self.onnx_export_mode:
            mask = torch.where(same_win, torch.zeros((), device=device, dtype=dtype), torch.full((), neg_val, device=device, dtype=dtype))
            return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)

        valid_k = idx.unsqueeze(0) < out_lens.unsqueeze(1)  # (B, T)
        allow = same_win.unsqueeze(0) & valid_k.unsqueeze(1)  # (B, T, T)
        # Unmask key=0 ONLY for padded queries (~valid_q) so valid Window>=1 queries never see key=0!
        pad_q_fix = (~valid_k).unsqueeze(2) & (idx.view(1, 1, -1) == 0)
        allow = allow | pad_q_fix
        mask = torch.where(allow, torch.zeros((), device=device, dtype=dtype), torch.full((), neg_val, device=device, dtype=dtype))
        return mask.unsqueeze(1)  # (B, 1, T, T)

    @classmethod
    def load_audio_tower_state_dict(
        cls,
        model_id_or_path: str,
        keep_layer_indices: Sequence[int],
        use_llm_proj: bool = False,
    ) -> Tuple[Qwen3AuTConfig, Dict[str, torch.Tensor]]:
        """Stream ONLY `thinker.audio_tower.*` weights via safetensors mmap (zero LLM RAM!)."""
        from safetensors import safe_open

        p = Path(model_id_or_path)
        cfg_path: Optional[Path] = None
        shard_files: List[Path] = []
        index_map: Optional[Dict[str, str]] = None

        if p.is_file() and p.suffix == ".safetensors":
            shard_files = [p]
            if (p.parent / "config.json").is_file():
                cfg_path = p.parent / "config.json"
        elif p.is_dir():
            if (p / "config.json").is_file():
                cfg_path = p / "config.json"
            if (p / "model.safetensors").is_file():
                shard_files = [p / "model.safetensors"]
            elif (p / "model.safetensors.index.json").is_file():
                idx_obj = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))
                index_map = idx_obj.get("weight_map", {})
                needed = sorted({v for k, v in index_map.items() if k.startswith(cls.WEIGHT_PREFIX)})
                shard_files = [p / f for f in needed]
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(repo_id=model_id_or_path, filename="config.json"))
            try:
                st_path = Path(hf_hub_download(repo_id=model_id_or_path, filename="model.safetensors"))
                shard_files = [st_path]
            except Exception:
                idx_path = Path(hf_hub_download(repo_id=model_id_or_path, filename="model.safetensors.index.json"))
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                index_map = idx_obj.get("weight_map", {})
                needed = sorted({v for k, v in index_map.items() if k.startswith(cls.WEIGHT_PREFIX)})
                shard_files = [Path(hf_hub_download(repo_id=model_id_or_path, filename=f)) for f in needed]

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if (cfg_path and cfg_path.is_file()) else {}
        cfg = Qwen3AuTConfig.from_hf_dict(raw_cfg) if raw_cfg else Qwen3AuTConfig()

        # Map original layer index -> pruned local index
        layer_remap = {orig_i: new_i for new_i, orig_i in enumerate(keep_layer_indices)}
        layer_re = re.compile(r"^layers\.(\d+)\.(.+)$")

        audio_sd: Dict[str, torch.Tensor] = {}
        for sf_path in shard_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for full_k in f.keys():
                    if not full_k.startswith(cls.WEIGHT_PREFIX):
                        continue
                    rel_k = full_k[len(cls.WEIGHT_PREFIX) :]
                    if not use_llm_proj and (rel_k.startswith("proj1.") or rel_k.startswith("proj2.")):
                        continue
                    m = layer_re.match(rel_k)
                    if m is not None:
                        orig_i = int(m.group(1))
                        if orig_i not in layer_remap:
                            continue
                        rel_k = f"layers.{layer_remap[orig_i]}.{m.group(2)}"
                    audio_sd[rel_k] = f.get_tensor(full_k).float()

        return cfg, audio_sd


# =============================================================================
# 4. Intra-80ms Slope-Preserving Tonal F0 FiLM & 2x PixelShuffle1D Upsampler
# =============================================================================

class Tonal12HzBridgeFiLM(nn.Module):
    """ONNX-safe 50Hz -> target-rate Voicing-Gated Tonal FiLM preserving intra-80ms rising slopes!

    Computes static-stride AvgPool(4) + MaxPool(4) + 60-80ms ΔF0 slope at 50Hz BEFORE linear
    interpolation to `target_len` (13Hz or 26Hz), then applies zero-initialized `VoicingGatedTonalFiLM`
    (exact identity `gamma=0, beta=0 -> h_out = h` at step 0, 100% opset-17 ONNX safe).
    """

    def __init__(self, d_model: int, in_ch: int = TONAL_FEAT_DIM, hidden: int = 128):
        super().__init__()
        self.in_ch = in_ch
        # 12 avg + 5 max (semi_g, semi_l, d_semi, dd_semi, voicing) + 2 intra-80ms delta F0 = 19 ch
        self.film = VoicingGatedTonalFiLM(d_model=d_model, in_ch=in_ch + 7, hidden=hidden)

    def forward(
        self,
        h: torch.Tensor,
        tonal_feats: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # tonal_feats: (B, T_50hz, 12)
        x = tonal_feats.transpose(1, 2)  # (B, 12, T_50hz)
        x_p = F.pad(x, (0, 3), mode="constant", value=0.0)  # always length >= 4
        x_avg = F.avg_pool1d(x_p, kernel_size=4, stride=1)  # (B, 12, T_50hz)
        x_max = F.max_pool1d(x_p[:, :5, :], kernel_size=4, stride=1)  # (B, 5, T_50hz)
        x_slope = x_p[:, :2, 3:] - x_p[:, :2, :-3]  # (B, 2, T_50hz) intra-80ms rising slope
        enriched = torch.cat([x_avg, x_max, x_slope], dim=1).transpose(1, 2)  # (B, T_50hz, 19)
        return self.film(h, enriched, valid_mask=valid_mask)


class PixelShuffle1DUpsampler(nn.Module):
    """Fast 2x temporal upsampler (12.5/13Hz -> 25/26Hz) for Atomic-68 CTC & 1B Frame-KL KD!

    Adds only ~1.6M params (~1.6 MB) and <0.002 RTF while dropping 12.5Hz atomic-char CTC
    impossibility from 7.44% -> 0.00% and keeping the entire 18L encoder at blazing 12.5-13 Hz.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.expand = nn.Linear(d_model, d_model * 2, bias=True)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h: torch.Tensor,
        valid_mask_25: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: (B, T, D) -> (B, 2*T, D)
        bsz, t_len, d_model = h.shape
        up = self.expand(h).reshape(bsz, t_len * 2, d_model)
        if valid_mask_25 is not None:
            # Zero expand.bias at padded positions BEFORE dw_conv so padding never bleeds into final valid frame!
            up = up.masked_fill(~valid_mask_25.bool().unsqueeze(-1), 0.0)
        conv_h = self.pw_conv(F.gelu(self.dw_conv(up.transpose(1, 2)))).transpose(1, 2)
        return self.norm(up + conv_h)


class Qwen3AuTFongbeCTC(nn.Module):
    """Complete Fongbe Tonal CTC Model built on standalone Qwen3-ASR-0.6B AuT 18L Encoder."""

    def __init__(
        self,
        vocab: Dict[str, int],
        mode: str = "syl12",
        config: Optional[Qwen3AuTConfig] = None,
        model_id: str = "Qwen/Qwen3-ASR-0.6B",
        num_layers: Optional[int] = None,
        use_llm_proj: bool = False,
        use_tonal_physics: bool = True,
        use_wls: bool = False,
        use_sc_ctc: bool = False,
        use_sc_norm: bool = True,
        layerdrop: float = 0.0,
        dropout: float = 0.1,
        freeze_conv_stem: bool = False,
        freeze_bottom_layers: int = 0,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.vocab = dict(vocab)
        self.vocab_size = len(vocab)
        self.mode = mode  # "syl12" or "atomic25"
        self.use_tonal_physics = bool(use_tonal_physics)
        self.use_wls = bool(use_wls)
        self.use_sc_ctc = bool(use_sc_ctc)
        self.layerdrop = float(layerdrop)
        self.gradient_checkpointing = False
        self.ckpt_first_k = 999
        self.onnx_export_mode = False

        if load_pretrained:
            # First resolve config & layer selection, then stream ONLY audio_tower weights
            tmp_cfg = config or Qwen3AuTConfig()
            total_l = tmp_cfg.encoder_layers
            eff_l = int(num_layers) if (num_layers is not None and 0 < num_layers < total_l) else total_l
            keep_idx = (
                np.linspace(0, total_l - 1, eff_l).round().astype(int).tolist()
                if eff_l < total_l
                else list(range(total_l))
            )
            loaded_cfg, audio_sd = Qwen3AuTEncoder.load_audio_tower_state_dict(
                model_id_or_path=model_id,
                keep_layer_indices=keep_idx,
                use_llm_proj=use_llm_proj,
            )
            # Re-verify keep_idx if loaded_cfg.encoder_layers differed from default 18 (e.g. 1.7B = 24L)
            if loaded_cfg.encoder_layers != total_l and (num_layers is None or num_layers > total_l):
                eff_l2 = int(num_layers) if (num_layers is not None and 0 < num_layers < loaded_cfg.encoder_layers) else loaded_cfg.encoder_layers
                keep_idx2 = (
                    np.linspace(0, loaded_cfg.encoder_layers - 1, eff_l2).round().astype(int).tolist()
                    if eff_l2 < loaded_cfg.encoder_layers
                    else list(range(loaded_cfg.encoder_layers))
                )
                loaded_cfg, audio_sd = Qwen3AuTEncoder.load_audio_tower_state_dict(
                    model_id_or_path=model_id,
                    keep_layer_indices=keep_idx2,
                    use_llm_proj=use_llm_proj,
                )
            loaded_cfg.dropout = 0.05
            loaded_cfg.attention_dropout = 0.05
            self.encoder = Qwen3AuTEncoder(loaded_cfg, num_layers=num_layers, use_llm_proj=use_llm_proj)
            missing, unexpected = self.encoder.load_state_dict(audio_sd, strict=False)
            if missing:
                raise RuntimeError(f"Missing audio_tower keys when loading {model_id}: {missing[:10]}")
            enc_m = sum(p.numel() for p in self.encoder.parameters()) / 1e6
            print(
                f"[Qwen3-AuT] Loaded {len(audio_sd)} audio_tower tensors ({enc_m:.2f}M params, "
                f"{len(self.encoder.layers)}L, d={self.encoder.d_model}, unexpected={len(unexpected)}) "
                f"from {model_id} (LLM decoder skipped!)",
                flush=True,
            )
        else:
            cfg = config or Qwen3AuTConfig()
            self.encoder = Qwen3AuTEncoder(cfg, num_layers=num_layers, use_llm_proj=use_llm_proj)

        self.d_model = self.encoder.d_model
        self.out_dim = self.encoder.out_dim
        n_l = len(self.encoder.layers)
        self.mid_inject_idx = max(1, n_l // 3)          # L6 in 18L
        self.sc_inject_idx = max(2, (3 * n_l) // 4 - 1)  # L12 in 18L
        self.wls_taps = sorted({
            max(0, self.mid_inject_idx - 1),
            max(0, n_l // 2 - 1),
            max(0, (2 * n_l) // 3 - 1),
            max(0, (5 * n_l) // 6 - 1),
            n_l - 1,
        })
        self.protected_layers = set(self.wls_taps) | {0, 1, self.mid_inject_idx, self.sc_inject_idx, n_l - 1}

        if freeze_conv_stem:
            for mod in (self.encoder.conv2d1, self.encoder.conv2d2, self.encoder.conv2d3, self.encoder.conv_out):
                for p in mod.parameters():
                    p.requires_grad = False
        if freeze_bottom_layers > 0:
            for li in range(min(freeze_bottom_layers, n_l)):
                for p in self.encoder.layers[li].parameters():
                    p.requires_grad = False

        # Multi-depth Boersma F0 FiLM (L0 + Mid L6, preserving intra-80ms rising-tone slopes!)
        self.tonal_l0 = Tonal12HzBridgeFiLM(self.d_model, in_ch=TONAL_FEAT_DIM) if self.use_tonal_physics else None
        self.tonal_mid = Tonal12HzBridgeFiLM(self.d_model, in_ch=TONAL_FEAT_DIM) if self.use_tonal_physics else None

        # Optional SUPERB learnable Weighted Layer Sum (identity at step 0)
        if self.use_wls:
            init_w = [-4.0] * (len(self.wls_taps) - 1) + [4.0]
            self.wls_logits = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
        else:
            self.wls_logits = None

        # Optional Zero-Init Self-Conditioned CTC at 3/4 depth (B3-H2: Pre-LN sc_norm prevents unnormalized logit spikes!)
        if self.use_sc_ctc:
            self.sc_norm = nn.LayerNorm(self.d_model) if bool(use_sc_norm) else None
            self.sc_head = nn.Linear(self.d_model, self.vocab_size)
            self.sc_proj = nn.Linear(self.vocab_size, self.d_model)
            nn.init.zeros_(self.sc_proj.weight)
            nn.init.zeros_(self.sc_proj.bias)
        else:
            self.sc_norm = None
            self.sc_head = None
            self.sc_proj = None

        # Mode-specific temporal upsampler (12.5/13Hz -> 25/26Hz) + 25Hz F0 FiLM for atomic25
        if self.mode == "atomic25":
            self.upsampler = PixelShuffle1DUpsampler(self.out_dim)
            self.tonal_25hz = VoicingGatedTonalFiLM(self.out_dim, in_ch=TONAL_FEAT_DIM) if self.use_tonal_physics else None
        else:
            self.upsampler = None
            self.tonal_25hz = None

        self.dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(self.out_dim, self.vocab_size)

    def set_onnx_export_mode(self, enabled: bool) -> None:
        self.onnx_export_mode = bool(enabled)
        self.encoder.set_onnx_export_mode(enabled)

    def compute_output_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        base_lens = self.encoder.compute_output_lengths(mel_lengths)
        if self.mode == "atomic25":
            return base_lens * 2
        return base_lens

    def compute_sc_output_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        """Exact native 12.5-13Hz sequence length at `sc_inject_idx` (identical for syl12 & atomic25)."""
        return self.encoder.compute_output_lengths(mel_lengths)

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: Optional[torch.Tensor] = None,
        tonal_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            mel: `(B, T_mel, 128)` Whisper 128-bin log-mel.
            mel_lengths: optional `(B,)` valid mel lengths.
            tonal_feats: optional `(B, T_50hz, 12)` Boersma tonal physics features.
        Returns:
            `(logits, aux_dict)` where `logits` is `(B, T_out, vocab_size)`.
        """
        h, out_lens = self.encoder.forward_stem(mel, mel_lengths=mel_lengths)
        bsz, seq_len, d_model = h.shape

        vm12 = (
            (torch.arange(seq_len, device=h.device).unsqueeze(0) < out_lens.unsqueeze(1))
            if (mel_lengths is not None and out_lens is not None and not self.onnx_export_mode)
            else None
        )
        if vm12 is not None:
            h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

        # L0 Tonal F0 FiLM injection before Layer 0 (B4-1: masked to stop padding bleed!)
        if self.tonal_l0 is not None and tonal_feats is not None:
            h = self.tonal_l0(h, tonal_feats, valid_mask=vm12)
            if vm12 is not None:
                h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

        # SpecAugment (time + channel masking on stem embeddings during training)
        if self.training and not self.onnx_export_mode:
            lens_list = out_lens.detach().cpu().tolist() if out_lens is not None else [seq_len] * bsz
            for b in range(bsz):
                vt = min(seq_len, int(lens_list[b]))
                if vt > 12:
                    for _ in range(2):
                        w = random.randint(1, max(1, int(vt * 0.06)))
                        s = random.randint(0, max(0, vt - w))
                        h[b, s : s + w, :] = 0.0
                if d_model >= 64:
                    c = random.randint(0, d_model - 32)
                    h[b, :, c : c + 32] = 0.0
            if vm12 is not None:
                h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

        attn_mask = self.encoder.build_window_attention_mask(
            seq_len=seq_len,
            out_lens=out_lens if (mel_lengths is not None and not self.onnx_export_mode) else None,
            device=h.device,
            dtype=h.dtype,
        )

        aux: Dict[str, torch.Tensor] = {}
        wls_states: List[torch.Tensor] = []

        for li, layer in enumerate(self.encoder.layers):
            if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                h = self.tonal_mid(h, tonal_feats, valid_mask=vm12)
                if vm12 is not None:
                    h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

            if (
                self.training
                and not self.onnx_export_mode
                and self.layerdrop > 0.0
                and li not in self.protected_layers
                and random.random() < self.layerdrop
            ):
                continue

            if self.gradient_checkpointing and self.training and not self.onnx_export_mode and li < self.ckpt_first_k:
                h = torch.utils.checkpoint.checkpoint(
                    lambda x, m=attn_mask, lyr=layer: lyr(x, attention_mask=m),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(h, attention_mask=attn_mask)

            if li == self.sc_inject_idx and self.sc_head is not None and self.sc_proj is not None:
                h_sc = self.sc_norm(h) if self.sc_norm is not None else h
                sc_logits = self.sc_head(h_sc)
                if self.training and not self.onnx_export_mode:
                    aux["sc_logits"] = sc_logits
                sc_probs = F.softmax(sc_logits.float(), dim=-1).to(h.dtype)
                h = h + self.sc_proj(sc_probs)
                if vm12 is not None:
                    h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

            if self.wls_logits is not None and li in self.wls_taps:
                wls_states.append(h)

        if self.wls_logits is not None and len(wls_states) == len(self.wls_taps):
            w = F.softmax(self.wls_logits.float(), dim=0).to(h.dtype)
            h = sum(w[i] * wls_states[i] for i in range(len(wls_states)))

        h = self.encoder.ln_post(h)
        if self.encoder.proj1 is not None and self.encoder.proj2 is not None:
            h = self.encoder.proj2(F.gelu(self.encoder.proj1(h)))
        if vm12 is not None:
            h = h.masked_fill(~vm12.unsqueeze(-1), 0.0)

        if self.upsampler is not None:
            vm25 = (
                (torch.arange(h.shape[1] * 2, device=h.device).unsqueeze(0) < (out_lens * 2).unsqueeze(1))
                if (vm12 is not None and out_lens is not None)
                else None
            )
            h = self.upsampler(h, valid_mask_25=vm25)
            if vm25 is not None:
                h = h.masked_fill(~vm25.unsqueeze(-1), 0.0)
            if self.tonal_25hz is not None and tonal_feats is not None:
                h = self.tonal_25hz(h, tonal_feats, valid_mask=vm25)
                if vm25 is not None:
                    h = h.masked_fill(~vm25.unsqueeze(-1), 0.0)

        logits = self.lm_head(self.dropout(h))
        return logits, aux


def compute_sc_ctc_aux_loss(
    sc_logits: torch.Tensor,
    targets: torch.Tensor,
    sc_out_lens: torch.Tensor,
    target_lens: torch.Tensor,
    ctc_w: torch.Tensor,
    n_syl: torch.Tensor,
    ctc_loss_fn: nn.Module,
    z_const_sqrt: float,
    loss_norm_div: float,
    blank_ent_weight: float = 0.0,
    w_denom: Optional[float] = None,
    max_ctc_fill_ratio: float = 0.85,
) -> Optional[torch.Tensor]:
    """Bug #4 + B3-H2 fix: Compute auxiliary SC-CTC loss cleanly for BOTH `syl12` AND `atomic25` modes.

    Uses native 12.5-13Hz `sc_out_lens` (never upsampled 25Hz `out_lens`) and masks out impossible OR
    ultra-tight clips where `min_ctc_len > max_ctc_fill_ratio * sc_out_lens` (default 0.85).
    """
    bsz = sc_logits.shape[0]
    device = sc_logits.device
    ol_all = sc_out_lens.to(device=device, dtype=torch.long).clamp(max=sc_logits.shape[1])
    tl_cpu = target_lens.detach().cpu().tolist()
    tgt_cpu = targets.detach().cpu().tolist()
    min_req: List[int] = []
    pos = 0
    for tl in tl_cpu:
        seq = tgt_cpu[pos : pos + tl]
        pos += tl
        n_rep = sum(1 for j in range(1, len(seq)) if seq[j] == seq[j - 1])
        min_req.append(tl + n_rep)
    min_req_t = torch.tensor(min_req, device=device, dtype=torch.long)
    ok_mask = (
        (ctc_w > 0.0)
        & (target_lens > 0)
        & (ol_all >= min_req_t)
        & (min_req_t.float() <= float(max_ctc_fill_ratio) * ol_all.float())
    )
    if not bool(ok_mask.any().item()):
        return None

    ok_idx = torch.where(ok_mask)[0]
    if ok_idx.numel() == bsz:
        sc_sub = sc_logits
        ol_sub = ol_all
        t_sub = targets
        tl_sub = target_lens
        w_sub = ctc_w
        ns_sub = n_syl
    else:
        offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=device), target_lens.cumsum(0)[:-1]])
        t_slices = [targets[offsets[i] : offsets[i] + target_lens[i]] for i in ok_idx.tolist()]
        sc_sub = sc_logits[ok_idx]
        ol_sub = ol_all[ok_idx]
        t_sub = torch.cat(t_slices)
        tl_sub = target_lens[ok_idx]
        w_sub = ctc_w[ok_idx]
        ns_sub = n_syl[ok_idx]

    lp = F.log_softmax(sc_sub.float(), dim=-1).transpose(0, 1)  # (T_sc, B_ok, V)
    with torch.backends.cudnn.flags(enabled=False):
        per_utt = ctc_loss_fn(lp, t_sub, ol_sub, tl_sub)
    # B1-4 + B2-1 fix: keep / z_const_sqrt intact (no * z_const_sqrt cancel!) and normalize by epoch w_denom!
    denom = float(w_denom) if (w_denom is not None and w_denom > 0.0) else w_sub.sum().clamp(min=1e-6)
    scale = (per_utt / ns_sub.float().clamp(min=1.0).sqrt()) / max(1.0, float(z_const_sqrt))
    loss_v = (scale * w_sub).sum() / denom / float(loss_norm_div)
    if blank_ent_weight > 0.0:
        p_b = lp[:, :, 0].exp()
        valid_t = torch.arange(lp.shape[0], device=lp.device).unsqueeze(1) < ol_sub.unsqueeze(0)
        act_m = valid_t & (p_b < 0.98)
        if bool(act_m.any().item()):
            ent = -(lp.exp() * lp).sum(dim=-1)
            loss_v = loss_v + float(blank_ent_weight) * F.relu(0.22 - ent)[act_m].mean()
    return loss_v


# =============================================================================
# 5. Dataset, Collate & Timestamp-Locked 50Hz -> 25/26Hz 1B Teacher KD
# =============================================================================

class Qwen3AuTFongbeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        use_tonal_physics: bool = True,
        augment: bool = False,
        with_labels: bool = True,
        kd_mode: bool = False,
        speed_perturb_high: bool = False,
        tonal_voiced_median: bool = False,
    ):
        self.ids = df["id"].astype(str).tolist()
        self.wavs = df["wav"].tolist()
        self.durations = df["duration"].astype(float).tolist() if "duration" in df.columns else [8.0] * len(df)
        self.texts = (
            df["transcription"].fillna("").astype(str).tolist()
            if (with_labels and "transcription" in df.columns)
            else None
        )
        self.weights = df["sample_weight"].astype(float).tolist() if "sample_weight" in df.columns else [1.0] * len(df)
        self.soft_kd_only = df["soft_kd_only"].astype(int).tolist() if "soft_kd_only" in df.columns else [0] * len(df)
        self.n_syls = df["n_syl"].astype(float).tolist() if "n_syl" in df.columns else [10.0] * len(df)
        self.is_rel = (
            df["is_religious"].astype(int).tolist()
            if "is_religious" in df.columns
            else [int(str(u).startswith("bib_")) for u in self.ids]
        )
        self.tokenizer = tokenizer
        self.use_tonal_physics = bool(use_tonal_physics)
        self.augment = bool(augment)
        self.kd_mode = bool(kd_mode)
        self.speed_perturb_high = bool(speed_perturb_high)
        self.tonal_voiced_median = bool(tonal_voiced_median)

    def __len__(self) -> int:
        return len(self.wavs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w, sr = sf.read(self.wavs[idx], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        speed_changed = False
        w_tonal = w
        speed_factor = 1.0
        if self.augment:
            w, speed_changed, w_tonal, speed_factor = augment_waveform(
                w,
                sr=sr,
                allow_speed_perturb=True,
                speed_prob=0.25 if self.kd_mode else 0.45,
                speed_perturb_high=self.speed_perturb_high,
                vtlp_prob=0.50,
                field_mic_aug=True,
                is_religious=bool(self.is_rel[idx]),
                return_tonal_meta=True,
            )
        mel = extract_whisper_log_mel_128(w, sr=WHISPER_SR)
        if self.use_tonal_physics:
            fmax_eff = min(700.0, 480.0 * float(speed_factor))
            tonal = extract_tonal_physics(
                w_tonal,
                sr=WHISPER_SR,
                hop_samples=320,
                fmax=fmax_eff,
                voiced_median_only=self.tonal_voiced_median,
            )
            # R6: F0-Sidecar modality dropout (p=0.15)
            if self.augment and random.random() < 0.15:
                tonal = np.zeros_like(tonal)
        else:
            tonal = None

        labels = self.tokenizer.encode(self.texts[idx]) if self.texts is not None else None
        return {
            "id": self.ids[idx],
            "mel": mel,
            "tonal": tonal,
            "labels": labels,
            "weight": self.weights[idx],
            "soft_kd_only": self.soft_kd_only[idx],
            "n_syl": self.n_syls[idx],
            "frame_kd_ok": 0 if speed_changed else 1,
        }


class CollateQwen3AuT:
    """Picklable top-level collate function safe for Windows/Linux spawn DataLoader workers.

    B4-1 fix: Aligns each clip's tonal features per-clip to `4 * qwen3_feat_out_len(mel_len_i)` BEFORE
    batch zero-padding so downstream `Tonal12HzBridgeFiLM` (ratio 4:1) and `tonal_25hz` (ratio 2:1)
    sample identical interpolation coordinates regardless of batch padding (eliminates B=1 vs B=2 KL=0.343!).
    """

    def __init__(self, use_tonal_physics: bool, chunk_len: int = 100):
        self.use_tonal_physics = bool(use_tonal_physics)
        self.chunk_len = int(chunk_len)

    def __call__(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(items)
        mlens = [x["mel"].shape[0] for x in items]
        max_m = max(mlens)
        mel = torch.zeros((bsz, max_m, WHISPER_N_MELS), dtype=torch.float32)
        for i, x in enumerate(items):
            mel[i, : mlens[i]] = torch.from_numpy(x["mel"])

        tonal = None
        if self.use_tonal_physics and items[0]["tonal"] is not None:
            t12_lens = [
                max(1, int(qwen3_feat_out_len(torch.tensor(ml, dtype=torch.long), chunk_len=self.chunk_len).item()))
                for ml in mlens
            ]
            tonal_target_lens = [4 * t12 for t12 in t12_lens]
            max_t = max(tonal_target_lens)
            t_dim = items[0]["tonal"].shape[1]
            tonal = torch.zeros((bsz, max_t, t_dim), dtype=torch.float32)
            for i, x in enumerate(items):
                t_len_i = tonal_target_lens[i]
                tonal[i, :t_len_i] = _align_tonal_1d(x["tonal"], t_len_i)

        batch: Dict[str, Any] = {
            "ids": [x["id"] for x in items],
            "mel": mel,
            "mel_lengths": torch.tensor(mlens, dtype=torch.long),
            "tonal": tonal,
            "weights": torch.tensor([x["weight"] for x in items], dtype=torch.float32),
            "soft_kd_only": torch.tensor([x["soft_kd_only"] for x in items], dtype=torch.bool),
            "n_syl": torch.tensor([x["n_syl"] for x in items], dtype=torch.float32),
            "frame_kd_ok": torch.tensor([x["frame_kd_ok"] for x in items], dtype=torch.bool),
        }
        if items[0]["labels"] is not None:
            llens = [len(x["labels"]) for x in items]
            flat: List[int] = []
            for x in items:
                flat.extend(x["labels"])
            batch["targets"] = torch.tensor(flat, dtype=torch.long) if flat else torch.zeros(0, dtype=torch.long)
            batch["target_lengths"] = torch.tensor(llens, dtype=torch.long)
        return batch


def align_teacher_50hz_to_student_26hz(t_lp_50hz: np.ndarray, target_len: int) -> np.ndarray:
    """Timestamp-locked CTC 2-frame marginalization aligning 50Hz 1B teacher -> 25/26Hz student!

    Eliminates cumulative drift between 50Hz (50 f/s) teacher and Qwen3 2x-upsampled 26Hz (26 f/s)
    student across long 18s utterances by pairing exact wall-clock frames around `k * (T_50 / target_len)`.
    """
    t50 = int(t_lp_50hz.shape[0])
    if t50 <= 0 or target_len <= 0:
        return np.zeros((0, t_lp_50hz.shape[1]), dtype=np.float32)
    if t50 == target_len:
        return t_lp_50hz.astype(np.float32)
    ratio = float(t50) / float(target_len)
    if ratio >= 1.4:
        starts = np.clip(np.floor(np.arange(target_len, dtype=np.float64) * ratio).astype(np.int64), 0, t50 - 1)
        ends = np.clip(starts + 1, 0, t50 - 1)
        p1 = np.exp(np.clip(t_lp_50hz[starts], -30.0, 0.0))
        p2 = np.exp(np.clip(t_lp_50hz[ends], -30.0, 0.0))
        pb1, pb2 = p1[:, 0:1], p2[:, 0:1]
        p_merged = pb1 * p2 + p1 * pb2 + p1 * p2
        p_merged[:, 0:1] = pb1 * pb2
        p_merged = np.clip(p_merged, 1e-7, 1.0)
        p_merged /= np.sum(p_merged, axis=-1, keepdims=True)
        return np.log(p_merged).astype(np.float32)
    idx = np.clip(np.round(np.linspace(0, t50 - 1, target_len)).astype(np.int64), 0, t50 - 1)
    return t_lp_50hz[idx].astype(np.float32)


def align_teacher_50hz_to_student_26hz_with_support(
    t_lp_50hz: np.ndarray,
    t_sup_50hz: np.ndarray,
    target_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Timestamp-locked 50Hz -> 25/26Hz CTC pair marginalization preserving exact sparse support."""
    t50 = int(t_lp_50hz.shape[0])
    v_dim = int(t_lp_50hz.shape[1])
    if t50 <= 0 or target_len <= 0:
        return np.zeros((0, v_dim), dtype=np.float32), np.zeros((0, v_dim), dtype=bool)
    if t50 == target_len:
        sup_out = np.asarray(t_sup_50hz, dtype=bool).copy()
        sup_out[:, 0] = True
        return t_lp_50hz.astype(np.float32), sup_out

    ratio = float(t50) / float(target_len)
    if ratio >= 1.4:
        starts = np.clip(np.floor(np.arange(target_len, dtype=np.float64) * ratio).astype(np.int64), 0, t50 - 1)
        ends = np.clip(starts + 1, 0, t50 - 1)
        p1 = np.exp(np.clip(t_lp_50hz[starts], -30.0, 0.0))
        p2 = np.exp(np.clip(t_lp_50hz[ends], -30.0, 0.0))
        pb1, pb2 = p1[:, 0:1], p2[:, 0:1]
        p_merged = pb1 * p2 + p1 * pb2 + p1 * p2
        p_merged[:, 0:1] = pb1 * pb2
        p_merged = np.clip(p_merged, 1e-12, 1.0)
        p_merged /= np.sum(p_merged, axis=-1, keepdims=True)
        sup_out = (t_sup_50hz[starts] | t_sup_50hz[ends]).astype(bool)
        sup_out[:, 0] = True
        return np.log(p_merged).astype(np.float32), sup_out

    idx = np.clip(np.round(np.linspace(0, t50 - 1, target_len)).astype(np.int64), 0, t50 - 1)
    sup_out = t_sup_50hz[idx].astype(bool).copy()
    sup_out[:, 0] = True
    return t_lp_50hz[idx].astype(np.float32), sup_out


# =============================================================================
# 6. Official Dual-Slice Evaluation & QInt8(per_channel=True, reduce_range=True) ONNX Export
# =============================================================================

@torch.no_grad()
def evaluate_model(
    model: Qwen3AuTFongbeCTC,
    val_df: pd.DataFrame,
    tokenizer: Any,
    device: str,
    data_dir: Path,
    amp_dtype: torch.dtype,
    num_workers: int = 2,
    save_logits_path: Optional[Path] = None,
    return_logits: bool = False,
    tonal_voiced_median: bool = False,
) -> Tuple:
    model.eval()
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.cuda.empty_cache()

    ds = Qwen3AuTFongbeDataset(
        val_df,
        tokenizer=tokenizer,
        use_tonal_physics=model.use_tonal_physics,
        augment=False,
        with_labels=False,
        tonal_voiced_median=tonal_voiced_median,
    )
    batches = dynamic_duration_batches(ds.durations, max_sec=72.0, max_bsz=14, shuffle=False)
    loader = DataLoader(
        ds,
        batch_sampler=batches,
        collate_fn=CollateQwen3AuT(model.use_tonal_physics),
        num_workers=num_workers,
    )

    preds: Dict[str, str] = {}
    collect_logits = (save_logits_path is not None) or return_logits
    saved_logits: Dict[str, np.ndarray] = {}

    for batch in loader:
        mel = batch["mel"].to(device, non_blocking=True)
        mlens = batch["mel_lengths"].to(device, non_blocking=True)
        tonal = batch["tonal"].to(device, non_blocking=True) if batch["tonal"] is not None else None
        out_lens = model.compute_output_lengths(batch["mel_lengths"]).cpu().numpy()

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
            logits, _ = model(mel, mel_lengths=mlens, tonal_feats=tonal)

        log_p = F.log_softmax(logits.float(), dim=-1)
        argmax_ids = log_p.argmax(dim=-1).cpu().numpy()
        lp_np = log_p.to(torch.float16).cpu().numpy() if collect_logits else None

        for i, uid in enumerate(batch["ids"]):
            L = min(int(out_lens[i]), int(argmax_ids.shape[1]))
            preds[uid] = tokenizer.decode_ids(argmax_ids[i, :L])
            if collect_logits and lp_np is not None:
                saved_logits[uid] = lp_np[i, :L]

    if save_logits_path is not None:
        save_logits_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_logits_path, **saved_logits)

    if is_cuda:
        torch.cuda.empty_cache()

    rep = evaluate_predictions(preds, data_dir=data_dir, syllabified=False)
    if return_logits:
        return rep, preds, saved_logits
    return rep, preds


class _ExportWithTonal(nn.Module):
    def __init__(self, m: Qwen3AuTFongbeCTC):
        super().__init__()
        self.m = m

    def forward(self, mel: torch.Tensor, tonal_feats: torch.Tensor) -> torch.Tensor:
        return self.m(mel, mel_lengths=None, tonal_feats=tonal_feats)[0]


class _ExportNoTonal(nn.Module):
    def __init__(self, m: Qwen3AuTFongbeCTC):
        super().__init__()
        self.m = m

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.m(mel, mel_lengths=None, tonal_feats=None)[0]


def export_qwen3_aut_onnx(
    model: Qwen3AuTFongbeCTC,
    out_onnx: Path,
    quantize: bool = True,
    verify_ort: bool = True,
) -> Dict[str, Any]:
    """Export opset-17 ONNX + `QInt8(per_channel=True, reduce_range=True)` protecting conv stem & head in FP32."""
    import onnx

    out_onnx = Path(out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = out_onnx.with_name(out_onnx.stem + "_tmp_fp32.onnx")

    model.eval().cpu()
    model.gradient_checkpointing = False
    model.set_onnx_export_mode(True)

    # Trace with non-multiple-of-100 T_mel=237 so dynamic padding & slicing are always active in the graph!
    dummy_mel = torch.randn(1, 237, WHISPER_N_MELS, dtype=torch.float32)
    dummy_tonal = torch.randn(1, 118, TONAL_FEAT_DIM, dtype=torch.float32) if model.use_tonal_physics else None

    with torch.no_grad():
        if model.use_tonal_physics:
            wrapper: nn.Module = _ExportWithTonal(model).eval()
            torch.onnx.export(
                wrapper,
                (dummy_mel, dummy_tonal),
                str(tmp_fp32),
                input_names=["mel", "tonal_feats"],
                output_names=["logits"],
                dynamic_axes={
                    "mel": {0: "b", 1: "t"},
                    "tonal_feats": {0: "b", 1: "tt"},
                    "logits": {0: "b", 1: "ot"},
                },
                opset_version=17,
                dynamo=False,
            )
        else:
            wrapper = _ExportNoTonal(model).eval()
            torch.onnx.export(
                wrapper,
                (dummy_mel,),
                str(tmp_fp32),
                input_names=["mel"],
                output_names=["logits"],
                dynamic_axes={"mel": {0: "b", 1: "t"}, "logits": {0: "b", 1: "ot"}},
                opset_version=17,
                dynamo=False,
            )

    m_proto = onnx.load(str(tmp_fp32))
    # Protect conv2d frontend + conv_out, tonal FiLM, PixelShuffle upsampler, SC-CTC & CTC head in FP32!
    # (B4-1 fix: adding `conv_out` prevents stem projection PTQ drift while all 18L Transformer MatMul/Gemm stay QInt8_pc_rr!)
    PROTECT_KEYS = ("conv2d1", "conv2d2", "conv2d3", "conv_out", "tonal_", "upsampler", "lm_head", "sc_head", "sc_proj")
    excl_nodes = [
        n.name
        for n in m_proto.graph.node
        if n.name and any(k in n.name.lower() for k in PROTECT_KEYS)
    ]

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(tmp_fp32),
            str(out_onnx),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excl_nodes,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
        )
        for f in out_onnx.parent.glob(tmp_fp32.name + "*"):
            f.unlink(missing_ok=True)
    else:
        tmp_fp32.replace(out_onnx)

    size_mb = out_onnx.stat().st_size / 1e6
    info: Dict[str, Any] = {
        "onnx_path": str(out_onnx),
        "size_mb": round(size_mb, 3),
        "quantized": quantize,
        "protected_nodes": len(excl_nodes),
    }

    if verify_ort:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        checks = []
        # Verify multiple dynamic lengths including <100, exact 100, >100, and multi-window >800!
        for t_test in (85, 100, 137, 250, 860):
            tm = torch.randn(1, t_test, WHISPER_N_MELS, dtype=torch.float32)
            tt = torch.randn(1, max(4, t_test // 2), TONAL_FEAT_DIM, dtype=torch.float32) if model.use_tonal_physics else None
            with torch.no_grad():
                pt_out = wrapper(tm, tt).numpy() if model.use_tonal_physics else wrapper(tm).numpy()
            feed = {"mel": tm.numpy()}
            if model.use_tonal_physics and tt is not None:
                feed["tonal_feats"] = tt.numpy()
            ort_out = sess.run(["logits"], feed)[0]
            assert pt_out.shape == ort_out.shape, f"Shape mismatch at T={t_test}: {pt_out.shape} vs {ort_out.shape}"
            cos = float(
                np.dot(pt_out.ravel(), ort_out.ravel())
                / (np.linalg.norm(pt_out.ravel()) * np.linalg.norm(ort_out.ravel()) + 1e-8)
            )
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            checks.append({"T_mel": t_test, "T_out": int(ort_out.shape[1]), "cos": round(cos, 6), "max_diff": round(max_diff, 5)})
        info["ort_checks"] = checks

    model.set_onnx_export_mode(False)
    print(
        f"[ONNX] Exported {'QInt8_pc_rr' if quantize else 'FP32'} -> {out_onnx} "
        f"({size_mb:.2f} MB | protected_fp32_nodes={len(excl_nodes)})",
        flush=True,
    )
    return info


# =============================================================================
# 7. Training Entrypoint (Single GPU RTX 5060 bf16 + Kaggle 2x T4 DDP fp16)
# =============================================================================

def run_self_test(data_dir: Path) -> None:
    """Comprehensive zero-download local unit test verifying frontend, tokenizers, fwd/bwd & ONNX."""
    print("=== Qwen3-ASR-0.6B AuT Builder Self-Test ===", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    # 1. Pure-NumPy 128-mel parity & speed check
    rng = np.random.default_rng(123)
    wav8 = (rng.standard_normal(16000 * 8) * 0.1).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(10):
        mel8 = extract_whisper_log_mel_128(wav8)
    mel_rtf = (time.perf_counter() - t0) / (10 * 8.0)
    assert mel8.shape == (800, 128) and np.all(np.isfinite(mel8)), f"Bad mel8 shape: {mel8.shape}"
    hf_parity_str = "skipped (transformers unavailable)"
    try:
        from transformers import WhisperFeatureExtractor

        fe = WhisperFeatureExtractor(feature_size=128, n_fft=400, hop_length=160, sampling_rate=16000, chunk_length=30, dither=0.0)
        ref_np = fe._np_extract_fbank_features(wav8[None, :], device="cpu")[0].T
        ref_pt = fe._torch_extract_fbank_features(wav8[None, :], device="cpu")[0].T
        d_np = float(np.max(np.abs(mel8 - ref_np)))
        d_pt = float(np.max(np.abs(mel8 - ref_pt)))
        assert d_np < 1e-5 and d_pt < 1e-4, f"Mel parity fail: d_np={d_np} d_pt={d_pt}"
        hf_parity_str = f"diff_np={d_np:.2e}, diff_torch={d_pt:.2e}"
    except ImportError:
        pass
    print(f"[1/5] 128-mel OK: shape={mel8.shape} RTF={mel_rtf:.5f} ({hf_parity_str})", flush=True)

    # 2. Tone-Fused Syllable-Subword Tokenizer (V=580) round-trip verification
    sample_texts = [
        "Un nɔ́ ɖu nǔ ɖò kɔ́xojí mɛ",
        "Mǐ ná yi gbɛ̀ ń bɔ axɔ́sú ɔ́ wá",
        "Azɔ̌mɛ 2026 nyí xwè ɖagbe",
        "Mawu ɖɔ ɖɔ weziza ní tɔ́n bɔ weziza tɔ́n",
    ]
    if (data_dir / "Train_reliable.csv").is_file() and (data_dir / "Train_religious.csv").is_file():
        rel_df = pd.read_csv(data_dir / "Train_reliable.csv")
        bib_df = pd.read_csv(data_dir / "Train_religious.csv")
        tr_txts = (
            rel_df[rel_df["recommended_validation"] == 0]["transcription"].fillna("").tolist()
            + bib_df[bib_df["book"] != "1KI"]["transcription"].fillna("").tolist()
        )
        all_txts = rel_df["transcription"].fillna("").tolist() + bib_df["transcription"].fillna("").tolist()
        val_txts = (
            rel_df[rel_df["recommended_validation"] == 1]["transcription"].fillna("").tolist()[:1000]
            + bib_df[bib_df["book"] == "1KI"]["transcription"].fillna("").tolist()[:500]
        )
        tok_syl = build_tokenizer("syl12", train_texts=tr_txts, all_atomic_texts=all_txts, top_k_syls=512)
        tok_atom = build_tokenizer("atomic25", train_texts=tr_txts, all_atomic_texts=all_txts)
        # Check exact V=580 & V=68 + round-trip on 1,500 real val utterances!
        mismatches = 0
        whole_hits, total_syls = 0, 0
        for t in val_txts:
            ref_s = syllabify(t)
            if not ref_s:
                continue
            for s in ref_s.split():
                total_syls += 1
                if (SYL_PREFIX + s) in tok_syl.vocab:
                    whole_hits += 1
            ids = tok_syl.encode(t)
            sim_ctc: List[int] = []
            for x in ids:
                if sim_ctc and sim_ctc[-1] == x:
                    sim_ctc.append(0)
                sim_ctc.append(x)
            rec_s = syllabify(tok_syl.decode_ids(sim_ctc))
            if rec_s != ref_s:
                mismatches += 1
        cov = 100.0 * whole_hits / max(1, total_syls)
        print(
            f"[2/5] Tokenizers OK: syl12 V={len(tok_syl)} (real val whole-syl cov={cov:.2f}%, "
            f"round-trip mismatches={mismatches}/{len(val_txts)}) | atomic25 V={len(tok_atom)}",
            flush=True,
        )
        assert len(tok_syl) == 580, f"Expected V=580, got {len(tok_syl)}"
        assert len(tok_atom) == 68, f"Expected V=68, got {len(tok_atom)}"
        assert mismatches == 0, f"Tokenizer round-trip mismatches: {mismatches}"
    else:
        tok_syl = build_tokenizer("syl12", train_texts=sample_texts, all_atomic_texts=sample_texts, top_k_syls=64, min_syl_count=1)
        tok_atom = build_tokenizer("atomic25", train_texts=sample_texts, all_atomic_texts=sample_texts)
        for t in sample_texts:
            assert syllabify(tok_syl.decode_ids(tok_syl.encode(t))) == syllabify(t)
        print(f"[2/5] Synthetic tokenizers OK: syl12 V={len(tok_syl)} | atomic25 V={len(tok_atom)}", flush=True)

    # 3. Verify exact 18L Qwen3-ASR-0.6B full parameter count matches verified HF safetensors header!
    full_enc = Qwen3AuTEncoder(Qwen3AuTConfig(), num_layers=18, use_llm_proj=True)
    full_params = sum(p.numel() for p in full_enc.parameters())
    core_enc = Qwen3AuTEncoder(Qwen3AuTConfig(), num_layers=18, use_llm_proj=False)
    core_params = sum(p.numel() for p in core_enc.parameters())
    assert full_params == 186_376_192, f"Param count mismatch vs HF safetensors (186,376,192): {full_params}"
    del full_enc, core_enc
    print(f"[3/5] Exact 18L param parity vs HF safetensors: full={full_params:,} (186.38M), core_no_llm_proj={core_params:,} (184.65M)", flush=True)

    # 4. Forward + 1/sqrt(n_syl) CTC Loss + Backward + EMA + 50Hz->26Hz KD on tiny-dim synthetic AuT (both modes!)
    tiny_cfg = Qwen3AuTConfig(
        num_mel_bins=128,
        downsample_hidden_size=32,
        d_model=64,
        encoder_layers=3,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        max_source_positions=1500,
        n_window=50,
        n_window_infer=800,
    )
    ctc_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    mel_b = torch.randn(2, 237, 128)
    mlens_b = torch.tensor([137, 237], dtype=torch.long)
    tonal_b = torch.randn(2, 118, TONAL_FEAT_DIM)
    n_syl_b = torch.tensor([6.0, 9.0], dtype=torch.float32)

    for mode_name, tok_obj in (("syl12", tok_syl), ("atomic25", tok_atom)):
        m = Qwen3AuTFongbeCTC(
            vocab=tok_obj.vocab,
            mode=mode_name,
            config=tiny_cfg,
            use_tonal_physics=True,
            use_wls=True,
            use_sc_ctc=True,
            load_pretrained=False,
        )
        m.train()
        logits, aux = m(mel_b, mel_lengths=mlens_b, tonal_feats=tonal_b)
        out_lens = m.compute_output_lengths(mlens_b)
        exp_t = int(out_lens.max().item())
        assert logits.shape == (2, exp_t, len(tok_obj)), f"{mode_name} bad shape {logits.shape} vs {(2, exp_t, len(tok_obj))}"
        y0 = tok_obj.encode(sample_texts[0])
        y1 = tok_obj.encode(sample_texts[1])
        targets = torch.tensor(y0 + y1, dtype=torch.long)
        tlens = torch.tensor([len(y0), len(y1)], dtype=torch.long)
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        per_utt = ctc_fn(lp, targets, out_lens, tlens)
        loss = (per_utt / n_syl_b.sqrt()).mean()
        if mode_name == "atomic25":
            fake_t50 = np.log(np.full((118, 68), 1.0 / 68.0, dtype=np.float32))
            aligned = align_teacher_50hz_to_student_26hz(fake_t50, int(out_lens[1].item()))
            assert aligned.shape == (int(out_lens[1].item()), 68)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        assert math.isfinite(float(loss.item())) and math.isfinite(gn) and gn > 0.0
        ema = EMA(m, decay=0.9985, stride=1)
        ema.update(m)
        ema.apply_to(m)
        print(f"[4/5] Mode={mode_name:8s} fwd/bwd/EMA OK: mel={tuple(mel_b.shape)} -> logits={tuple(logits.shape)} loss={loss.item():.3f} gn={gn:.3f}", flush=True)

        # 5. Dynamic-length ONNX export + QInt8(per_channel=True, reduce_range=True) verification!
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                onnx_p = Path(td) / f"qwen3_aut_{mode_name}_qint8.onnx"
                rep = export_qwen3_aut_onnx(m, onnx_p, quantize=True, verify_ort=True)
                min_cos = min(c["cos"] for c in rep["ort_checks"])
                assert min_cos > 0.99, f"ORT parity too low: {rep['ort_checks']}"
                print(f"[5/5] Mode={mode_name:8s} ONNX QInt8_pc_rr OK: {rep['size_mb']:.2f}MB | 5 dynamic lengths min_cos={min_cos:.6f}", flush=True)
        except ImportError as e:
            print(f"[5/5] Mode={mode_name:8s} ONNX check skipped (missing package in active python: {e})", flush=True)

    print("=== ALL SELF-TESTS PASSED! ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & Export Qwen3-ASR-0.6B AuT 18L CTC Encoder for Fongbe")
    ap.add_argument("--self-test", action="store_true", help="Run zero-download local unit test (mel, V=580, fwd/bwd, ONNX)")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--model-id", default="Qwen/Qwen3-ASR-0.6B", help="HF repo id or local dir / .safetensors path")
    ap.add_argument("--mode", default="syl12", choices=["syl12", "atomic25"], help="syl12=V580 @ 12.5-13Hz | atomic25=V68 @ 25-26Hz")
    ap.add_argument("--top-k-syls", type=int, default=512, help="Top-K train-only syllables for syl12 mode (512 -> V=580)")
    ap.add_argument("--min-syl-count", type=int, default=2, help="Minimum train count for syllable inclusion")
    ap.add_argument("--num-layers", type=int, default=18, help="AuT encoder layers (default 18; <18 uses DONDO pruning)")
    ap.add_argument("--use-llm-proj", action="store_true", help="Keep proj1/proj2 896->1024 adapter (default off to stay ~186MB)")
    ap.add_argument("--use-tonal-physics", action="store_true", help="Enable 12ch Boersma F0 FiLM at L0 + L6 (+ 25Hz in atomic25)")
    ap.add_argument("--use-wls", action="store_true", help="Enable SUPERB learnable Weighted Layer Sum")
    ap.add_argument("--use-sc-ctc", action="store_true", help="Enable Zero-Init Self-Conditioned CTC at L12")
    ap.add_argument("--sources", default="reliable,religious")
    ap.add_argument("--uncertain-csv", default=None)
    ap.add_argument("--p2-weight", type=float, default=0.75)
    ap.add_argument("--p13-weight", type=float, default=0.50)
    ap.add_argument("--include-all-uncertain", action="store_true")
    ap.add_argument("--rel-weight", type=float, default=2.20, help="Wave-2 P0 REL sample weight (default 2.20)")
    ap.add_argument("--full-data", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=18.5)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-batch-sec", type=float, default=72.0)
    ap.add_argument("--max-bsz", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--lr-enc", type=float, default=8e-5)
    ap.add_argument("--lr-head", type=float, default=6e-4)
    ap.add_argument("--llrd", type=float, default=0.95, help="Layer-wise LR decay across 18 AuT layers (1.0=off)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--enc-dropout", type=float, default=0.05, help="Encoder residual/FFN dropout (restored cleanly on --resume!)")
    ap.add_argument("--attn-dropout", type=float, default=0.05, help="Encoder self-attention dropout (restored cleanly on --resume!)")
    ap.add_argument("--blank-ent-weight", type=float, default=0.004, help="Hinged active-frame blank-entropy floor")
    ap.add_argument("--sc-ctc-weight", type=float, default=0.05, help="Auxiliary SC-CTC loss weight when --use-sc-ctc (default 0.05)")
    ap.add_argument("--freeze-conv-stem", action="store_true")
    ap.add_argument("--freeze-bottom-layers", type=int, default=0)
    ap.add_argument("--head-burnin-steps", type=int, default=150, help="Warm up head/FiLM before unfreezing pretrained AuT")
    ap.add_argument("--ckpt-first-k", type=int, default=18, help="Gradient checkpoint first K layers (0=off)")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--use-8bit-adamw", action="store_true", help="Use PureTorchAdamW8bit if available in src/turbo20")
    ap.add_argument("--aug", action="store_true", help="Enable Wave-2 VTLP+FieldMic+Speed waveform augmentation")
    ap.add_argument("--speed-perturb-high", action="store_true", help="Enable 1.15x/1.20x fast-speech speed perturbation")
    ap.add_argument("--tonal-voiced-median", action="store_true", default=False, help="Apply 3-frame F0 median ONLY on voiced frames (default False for legacy ckpt parity)")
    ap.add_argument("--ema-decay", type=float, default=0.9985)
    ap.add_argument("--ema-stride", type=int, default=8)
    ap.add_argument("--kd-teacher-npz", default="", help="Optional 50Hz 1B teacher CSR Top-8 KD cache (atomic25 mode)")
    ap.add_argument("--kd-alpha", type=float, default=0.0)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--probe-every", type=int, default=400)
    ap.add_argument("--save-oof-every-best", action="store_true")
    ap.add_argument("--time-budget-min", type=float, default=0.0, help="Graceful stop after N minutes (for Kaggle 12h sessions)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--vram-frac", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--export-onnx", action="store_true", help="Auto-export QInt8(per_channel=True, reduce_range=True) ONNX")
    ap.add_argument("--export-only", action="store_true", help="Load --resume checkpoint on CPU and export ONNX only")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.self_test:
        run_self_test(data_dir)
        return

    if not args.out_dir:
        ap.error("--out-dir is required unless --self-test is passed.")
    out_dir = Path(args.out_dir)

    if args.export_only:
        if not args.resume:
            ap.error("--export-only requires --resume <ckpt.pt>")
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        ck_args = ckpt.get("args", {})
        vocab = ckpt["vocab"]
        cfg = Qwen3AuTConfig.from_hf_dict(ckpt.get("aut_config", {}))
        model = Qwen3AuTFongbeCTC(
            vocab=vocab,
            mode=ck_args.get("mode", args.mode),
            config=cfg,
            num_layers=ck_args.get("num_layers", args.num_layers),
            use_llm_proj=bool(ck_args.get("use_llm_proj", args.use_llm_proj)),
            use_tonal_physics=bool(ck_args.get("use_tonal_physics", args.use_tonal_physics)),
            use_wls=bool(ck_args.get("use_wls", args.use_wls)),
            use_sc_ctc=bool(ck_args.get("use_sc_ctc", args.use_sc_ctc)),
            use_sc_norm=("sc_norm.weight" in ckpt["model"]),
            load_pretrained=False,
        )
        model.load_state_dict(ckpt["model"], strict=True)
        out_onnx = out_dir / f"qwen3_aut_{len(model.encoder.layers)}L_{model.mode}_qint8.onnx"
        export_qwen3_aut_onnx(model, out_onnx, quantize=True, verify_ort=True)
        return

    # --- Multi-GPU DDP Setup (e.g. Kaggle 2x T4 via `torchrun --nproc_per_node=2`) ---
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

    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    if is_cuda and 0.1 < args.vram_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, local_rank if is_ddp else 0)
    if is_main:
        print(
            f"[Runtime] Qwen3-AuT mode={args.mode} | device={device} | AMP={amp_dtype} | "
            f"scaler={use_fp16_scaler} | world_size={world_size} | rel_weight={args.rel_weight}",
            flush=True,
        )

    # --- Load Wave-2 P0 Data & Build Leak-Free Tokenizer ---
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

    rel_all = pd.read_csv(data_dir / "Train_reliable.csv")["transcription"].fillna("").tolist()
    bib_all = pd.read_csv(data_dir / "Train_religious.csv")["transcription"].fillna("").tolist()

    # Leak-free train-only syllable counts (exclude val splits!)
    clean_train_texts = train_df[train_df["is_uncertain"] == 0]["transcription"].fillna("").tolist()
    resume_cfg_dict: Dict[str, Any] = {}
    if args.resume and Path(args.resume).is_file():
        ck_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_cfg_dict = ck_meta.get("aut_config", {}) if isinstance(ck_meta.get("aut_config"), dict) else {}
        if dict(ck_meta.get("args") or {}).get("tonal_voiced_median", False) and not args.tonal_voiced_median:
            args.tonal_voiced_median = True
        if "vocab" in ck_meta:
            atomic_v = build_atomic_vocab(rel_all + bib_all, min_count=1)
            tokenizer = ToneFusedSyllableTokenizer(vocab=ck_meta["vocab"], atomic_vocab=atomic_v, mode=args.mode)
        else:
            tokenizer = build_tokenizer(args.mode, clean_train_texts, rel_all + bib_all, args.top_k_syls, args.min_syl_count)
        del ck_meta
    else:
        tokenizer = build_tokenizer(args.mode, clean_train_texts, rel_all + bib_all, args.top_k_syls, args.min_syl_count)

    vocab = tokenizer.vocab
    if is_main:
        (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
        (out_dir / "tokenizer_meta.json").write_text(
            json.dumps({"mode": args.mode, "vocab_size": len(vocab), "top_k_syls": args.top_k_syls}, indent=2),
            encoding="utf-8",
        )
        n_unc = int(train_df["is_uncertain"].sum()) if "is_uncertain" in train_df.columns else 0
        n_kd_only = int(train_df["soft_kd_only"].sum()) if "soft_kd_only" in train_df.columns else 0
        print(
            f"[Data] Train={len(train_df):,} ({train_df.duration.sum()/3600:.2f}h | clean={len(train_df)-n_unc:,} "
            f"unc={n_unc:,} soft_kd_only={n_kd_only:,}) | Val={len(val_df):,} ({val_df.duration.sum()/3600:.2f}h) | "
            f"Tokenizer={args.mode} (V={len(vocab)})",
            flush=True,
        )

    # --- Build Standalone Qwen3-ASR-0.6B AuT Encoder Model (Zero LLM Decoder RAM!) ---
    # B3-M1 fix: Explicitly restore enc_dropout & attn_dropout even when resuming a checkpoint!
    aut_cfg = Qwen3AuTConfig.from_hf_dict(resume_cfg_dict) if resume_cfg_dict else Qwen3AuTConfig()
    aut_cfg.dropout = float(args.enc_dropout)
    aut_cfg.attention_dropout = float(args.attn_dropout)
    model = Qwen3AuTFongbeCTC(
        vocab=vocab,
        mode=args.mode,
        config=aut_cfg,
        model_id=args.model_id,
        num_layers=args.num_layers,
        use_llm_proj=args.use_llm_proj,
        use_tonal_physics=args.use_tonal_physics,
        use_wls=args.use_wls,
        use_sc_ctc=args.use_sc_ctc,
        use_sc_norm=True,
        layerdrop=args.layerdrop,
        freeze_conv_stem=args.freeze_conv_stem,
        freeze_bottom_layers=args.freeze_bottom_layers,
        load_pretrained=(args.resume is None),
    )
    model.encoder.config.dropout = float(args.enc_dropout)
    model.encoder.config.attention_dropout = float(args.attn_dropout)
    for lyr in model.encoder.layers:
        lyr.dropout = float(args.enc_dropout)
        lyr.self_attn.attention_dropout = float(args.attn_dropout)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in ckpt["model"].items() if k in cur_sd and cur_sd[k].shape == v.shape}
        skipped = [k for k, v in ckpt["model"].items() if k in cur_sd and cur_sd[k].shape != v.shape]
        missing, _ = model.load_state_dict(compat_sd, strict=False)
        del ckpt, compat_sd, cur_sd
        if is_main:
            print(f"[Resume] Loaded tensors from {args.resume} (missing={len(missing)}, skipped_shape={skipped}, enc_drop={args.enc_dropout}, attn_drop={args.attn_dropout})", flush=True)
    model = model.to(device)

    model.gradient_checkpointing = (not args.no_grad_ckpt) and (args.ckpt_first_k > 0)
    model.ckpt_first_k = int(args.ckpt_first_k)

    # --- Parameter Groups (LLRD across 18 AuT Layers + Higher LR for Head/FiLM/Upsampler) ---
    HEAD_KEYS = ("lm_head", "tonal_l0", "tonal_mid", "tonal_25hz", "upsampler", "wls_logits", "sc_norm", "sc_head", "sc_proj")
    n_enc_l = len(model.encoder.layers)
    param_groups: List[Dict[str, Any]] = []
    if args.llrd < 1.0:
        buckets: Dict[float, List[nn.Parameter]] = {}
        head_p: List[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_p.append(p)
                continue
            m_l = re.search(r"layers\.(\d+)\.", name)
            if m_l is not None:
                li = int(m_l.group(1))
                scale = args.llrd ** max(0, n_enc_l - 1 - li)
            elif any(k in name for k in ("conv2d1", "conv2d2", "conv2d3", "conv_out")):
                scale = args.llrd ** n_enc_l
            else:
                scale = 1.0
            lr_g = round(args.lr_enc * scale, 10)
            buckets.setdefault(lr_g, []).append(p)
        for lr_g in sorted(buckets.keys(), reverse=True):
            param_groups.append({"params": buckets[lr_g], "lr": lr_g})
        if head_p:
            param_groups.append({"params": head_p, "lr": args.lr_head})
    else:
        enc_p, head_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in HEAD_KEYS):
                head_p.append(p)
            else:
                enc_p.append(p)
        if enc_p:
            param_groups.append({"params": enc_p, "lr": args.lr_enc})
        if head_p:
            param_groups.append({"params": head_p, "lr": args.lr_head})

    if args.use_8bit_adamw:
        for cand in (SRC_DIR / "turbo20", SRC_DIR.parent / "rtx5060_turbo20" / "modules"):
            if cand.exists() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        from t06_8bit_adamw_pure_torch import PureTorchAdamW8bit  # noqa: E402

        optimizer: torch.optim.Optimizer = PureTorchAdamW8bit(
            param_groups, lr=args.lr_enc, weight_decay=args.weight_decay, betas=(0.9, 0.98)
        )
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    # --- Optional 50Hz->26Hz 1B Teacher Frame-KL KD (atomic25 mode) ---
    kd_store: Optional[CSRTeacherKDStore] = None
    if args.kd_teacher_npz and args.kd_alpha > 0.0 and Path(args.kd_teacher_npz).is_file():
        if args.mode == "atomic25" and len(vocab) == 68:
            kd_store = CSRTeacherKDStore(Path(args.kd_teacher_npz))
            if is_main:
                print(
                    f"[1B KD] Loaded {len(kd_store.uids):,} 50Hz clips from {Path(args.kd_teacher_npz).name} "
                    f"-> timestamp-locked 26Hz alignment (alpha={args.kd_alpha}, T={args.kd_temp})",
                    flush=True,
                )
        elif is_main:
            print(
                f"[1B KD] Skipping 68-tok Frame-KL in mode={args.mode} (V={len(vocab)} != 68); "
                "use teacher-repaired --uncertain-csv for Sequence-KD in syl12 mode.",
                flush=True,
            )
    kd_active = kd_store is not None

    train_ds = Qwen3AuTFongbeDataset(
        train_df,
        tokenizer=tokenizer,
        use_tonal_physics=args.use_tonal_physics,
        augment=args.aug,
        with_labels=True,
        kd_mode=kd_active,
        speed_perturb_high=bool(args.speed_perturb_high),
        tonal_voiced_median=bool(args.tonal_voiced_median),
    )

    # Wave-2 P0: Fixed epoch normalization constant Z_const for exact score.py 1/sqrt(n_syl) alignment!
    _ctc_mask_df = (train_df["soft_kd_only"].values == 0) if "soft_kd_only" in train_df.columns else np.ones(len(train_df), dtype=bool)
    _w_df = train_df["sample_weight"].values[_ctc_mask_df]
    _ns_df = np.maximum(1.0, train_df["n_syl"].values[_ctc_mask_df])
    z_const_sqrt = float(np.sum(_w_df * np.sqrt(_ns_df)) / max(1e-6, np.sum(_w_df))) if len(_w_df) else 5.10
    loss_norm_div = 1.0 if args.mode == "syl12" else 2.6

    est_batches = len(dynamic_duration_batches(train_ds.durations, args.max_batch_sec, args.max_bsz, shuffle=False))
    steps_per_ep = max(1, est_batches // max(1, args.grad_accum * world_size))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs
    warmup_steps = min(500, max(80, int(0.06 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    ema = EMA(model, decay=args.ema_decay, stride=args.ema_stride, is_resume=bool(args.resume)) if is_main else None
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16_scaler)
    train_model: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if is_ddp
        else model
    )

    if is_main:
        n_tot = sum(p.numel() for p in model.parameters()) / 1e6
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(
            f"[Model] Qwen3AuTFongbeCTC | total={n_tot:.2f}M trainable={n_tr:.2f}M | layers={n_enc_l} | "
            f"d={model.d_model} | tonal={args.use_tonal_physics} | wls={args.use_wls} | sc={args.use_sc_ctc} | "
            f"steps~{total_steps} | Z_const={z_const_sqrt:.3f}",
            flush=True,
        )
        cfg_dump = vars(args).copy()
        cfg_dump["vocab_size"] = len(vocab)
        cfg_dump["aut_config"] = model.encoder.config.__dict__
        (out_dir / "config.json").write_text(json.dumps(cfg_dump, indent=2), encoding="utf-8")

    enc_param_set = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in HEAD_KEYS)]
    metrics_jsonl = out_dir / "metrics_live.jsonl"

    probe_df = None
    if args.probe_every > 0 and len(val_df) > 0:
        probe_df = build_stratified_probe_df(val_df, n_gen=200, n_rel=100, seed=42)

    def _log_jsonl(obj: Dict[str, Any]) -> None:
        with open(metrics_jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _compute_ctc_loss(
        logits_bv: torch.Tensor,
        targets: torch.Tensor,
        out_lens: torch.Tensor,
        target_lens: torch.Tensor,
        ctc_w: torch.Tensor,
        n_syl: torch.Tensor,
        w_denom: Optional[float] = None,
    ) -> torch.Tensor:
        lp = F.log_softmax(logits_bv.float(), dim=-1).transpose(0, 1)  # (T, B, V)
        ol = out_lens.clamp(max=lp.shape[0])
        if float(ctc_w.sum().item()) <= 1e-6:
            return logits_bv.new_zeros((), dtype=torch.float32)
        # B3-M1 fix: cuDNN CTC guard prevents S>256 silent crash/NaN!
        with torch.backends.cudnn.flags(enabled=False):
            per_utt = ctc_loss_fn(lp, targets, ol, target_lens)
        # Wave-2 P0 + B1-4 + B2-1 fix: exact 1/sqrt(n_syl) / Z_const / loss_norm_div normalized by epoch w_denom!
        denom = float(w_denom) if (w_denom is not None and w_denom > 0.0) else ctc_w.sum().clamp(min=1e-6)
        scale = (per_utt / n_syl.float().clamp(min=1.0).sqrt()) / max(1.0, z_const_sqrt)
        loss_v = (scale * ctc_w).sum() / denom / float(loss_norm_div)
        if args.blank_ent_weight > 0.0:
            p_b = lp[:, :, 0].exp()
            valid_t = torch.arange(lp.shape[0], device=lp.device).unsqueeze(1) < ol.unsqueeze(0)
            act_m = valid_t & (p_b < 0.98)
            if bool(act_m.any().item()):
                ent = -(lp.exp() * lp).sum(dim=-1)
                loss_v = loss_v + float(args.blank_ent_weight) * F.relu(0.22 - ent)[act_m].mean()
        return loss_v

    best_score = 999.0
    global_step = 0
    t_start = time.time()
    t_last_log = t_start
    time_hit = False

    def _check_time_budget() -> bool:
        if args.time_budget_min <= 0.0:
            return False
        elapsed_m = (time.time() - t_start) / 60.0
        flag = torch.tensor([1 if elapsed_m >= args.time_budget_min else 0], device=device, dtype=torch.int32)
        if is_ddp:
            dist.broadcast(flag, src=0)
        return bool(flag.item())

    for epoch in range(1, args.epochs + 1):
        train_model.train()
        random.seed(args.seed + epoch * 997)
        batches_all = dynamic_duration_batches(train_ds.durations, args.max_batch_sec, args.max_bsz, shuffle=True, jitter_sec=0.5)
        _n_batches_ep = max(1, len(batches_all))
        _tot_ctc_w_ep = sum(
            train_ds.weights[i] * (0.0 if train_ds.soft_kd_only[i] else 1.0)
            for b in batches_all
            for i in b
        )
        const_ctc_w = max(1e-6, float(_tot_ctc_w_ep) / float(_n_batches_ep))
        if kd_store is not None:
            _kd_avail_w_ep = sum(train_ds.weights[i] for b in batches_all for i in b if train_ds.ids[i] in kd_store)
            const_kd_w = max(1e-6, float(_kd_avail_w_ep * (0.75 if args.aug else 1.0)) / float(_n_batches_ep))
        else:
            const_kd_w = const_ctc_w
        batches = batches_all
        if is_ddp:
            n_keep = (len(batches_all) // (world_size * args.grad_accum)) * (world_size * args.grad_accum)
            batches = batches_all[rank:n_keep:world_size]

        loader = DataLoader(
            train_ds,
            batch_sampler=batches,
            collate_fn=CollateQwen3AuT(args.use_tonal_physics),
            num_workers=args.num_workers,
            pin_memory=is_cuda,
            prefetch_factor=2 if args.num_workers > 0 else None,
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
            soft_kd_only = batch["soft_kd_only"].to(device, non_blocking=True)
            n_syl = batch["n_syl"].to(device, non_blocking=True)
            frame_kd_ok = batch["frame_kd_ok"].to(device, non_blocking=True)
            out_lens = model.compute_output_lengths(batch["mel_lengths"]).to(device)
            ctc_w = weights * (~soft_kd_only).float()
            burnin_active = args.head_burnin_steps > 0 and global_step < args.head_burnin_steps

            sync_now = (micro + 1) % args.grad_accum == 0
            ddp_ctx = train_model.no_sync() if (is_ddp and not sync_now) else contextlib.nullcontext()
            with ddp_ctx:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
                    logits, aux = train_model(mel, mel_lengths=mlens, tonal_feats=tonal)
                    loss = _compute_ctc_loss(logits, targets, out_lens, target_lens, ctc_w, n_syl, w_denom=const_ctc_w)

                    # Bug #4 + B3-H2 fix: Auxiliary SC-CTC loss enabled cleanly for BOTH syl12 AND atomic25!
                    if "sc_logits" in aux and args.sc_ctc_weight > 0.0:
                        sc_out_lens = model.compute_sc_output_lengths(batch["mel_lengths"]).to(device)
                        sc_loss = compute_sc_ctc_aux_loss(
                            aux["sc_logits"],
                            targets,
                            sc_out_lens,
                            target_lens,
                            ctc_w,
                            n_syl,
                            ctc_loss_fn=ctc_loss_fn,
                            z_const_sqrt=z_const_sqrt,
                            loss_norm_div=loss_norm_div,
                            blank_ent_weight=float(args.blank_ent_weight),
                            w_denom=const_ctc_w,
                        )
                        if sc_loss is not None:
                            ramp = min(1.0, float(global_step + 1) / 300.0)
                            loss = loss + (float(args.sc_ctc_weight) * ramp) * sc_loss

                    # B3-3 fix: Exact Chain-Rule Sparse-KD 50Hz -> 26Hz (NO extra outer T^2; zero overconfidence bias!)
                    if kd_store is not None and args.kd_alpha > 0.0 and not burnin_active:
                        t_kd = float(args.kd_temp)
                        kd_tot = logits.new_zeros((), dtype=torch.float32)
                        kd_w = 0.0
                        for i, uid in enumerate(batch["ids"]):
                            if not bool(frame_kd_ok[i].item()) or uid not in kd_store:
                                continue
                            l_stu = min(int(out_lens[i].item()), int(logits.shape[1]))
                            if l_stu <= 0:
                                continue
                            t_lp_50, t_sup_50 = kd_store.get_dense_with_support(uid, blank_id=0)
                            t_lp_np, t_sup_np = align_teacher_50hz_to_student_26hz_with_support(t_lp_50, t_sup_50, l_stu)
                            if t_lp_np.shape[0] <= 0:
                                continue
                            t_lp = torch.from_numpy(t_lp_np).to(device=device, dtype=torch.float32)
                            t_sup = torch.from_numpy(t_sup_np).to(device=device, dtype=torch.bool)
                            kl_f = chain_rule_sparse_kd_kl(t_lp, logits[i, :l_stu], active_mask=t_sup, temp=t_kd, blank_id=0)
                            blank_p = t_lp[:, 0].exp()
                            fw = torch.where(blank_p > 0.90, torch.full_like(blank_p, 0.35), torch.ones_like(blank_p))
                            kl_u = (kl_f * fw).sum() / fw.sum().clamp(min=1.0)
                            wi = float(weights[i].item())
                            kd_tot = kd_tot + wi * kl_u
                            kd_w += wi
                        if kd_w > 0.0:
                            loss = loss + float(args.kd_alpha) * (kd_tot / const_kd_w)

                    if not loss.requires_grad:
                        zero_anchor = logits.sum() * 0.0
                        for _av in aux.values():
                            if isinstance(_av, torch.Tensor) and _av.requires_grad:
                                zero_anchor = zero_anchor + _av.sum() * 0.0
                        loss = loss + zero_anchor

                    loss_scaled = loss / args.grad_accum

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

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            if is_main and ema is not None:
                if args.head_burnin_steps > 0 and global_step == args.head_burnin_steps:
                    ema.reset(model)
                    print(f"[Burn-In Complete @ Step {global_step}] Unfroze 18L Qwen3-AuT & reset EMA!", flush=True)
                elif not burnin_active:
                    ema.update(model)

                if global_step % 100 == 0:
                    now = time.time()
                    dt = now - t_last_log
                    t_last_log = now
                    vram = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else 0.0
                    mean_l = float(np.mean(run_loss)) if run_loss else 0.0
                    print(
                        f"[Ep {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                        f"loss={mean_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} gn={gnorm:.2f} "
                        f"vram={vram:.2f}GB dt100={dt:.0f}s elapsed={(now-t_start)/60:.1f}m",
                        flush=True,
                    )
                    _log_jsonl({
                        "kind": "step", "epoch": epoch, "step": global_step,
                        "loss": round(mean_l, 5), "lr": scheduler.get_last_lr()[0],
                        "gnorm": round(gnorm, 4), "vram_gb": round(vram, 3),
                        "elapsed_m": round((now - t_start) / 60.0, 2),
                    })
                    run_loss = []
            elif global_step % 100 == 0:
                run_loss = []

            if probe_df is not None and args.probe_every > 0 and (global_step % args.probe_every == 0):
                if is_main and ema is not None:
                    raw_p = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in ema.shadow}
                    ema.apply_to(model)
                    rep_p, preds_p = evaluate_model(
                        model, probe_df, tokenizer, device, data_dir, amp_dtype,
                        num_workers=min(2, args.num_workers),
                        tonal_voiced_median=bool(args.tonal_voiced_median),
                    )
                    rel_nh_p = compute_rel_no_hdr_score(preds_p, probe_df)
                    rel_nh_s = f"{rel_nh_p:.5f}" if rel_nh_p is not None else "n/a"
                    sd_m = model.state_dict()
                    for k, v in raw_p.items():
                        sd_m[k].copy_(v.to(device))
                    del raw_p
                    train_model.train()
                    print(
                        f"  [LIVE EMA PROBE Step {global_step}] COMP={rep_p['composite_test_weighted']:.5f} | "
                        f"GEN={rep_p['general']['score']:.5f} | REL={rep_p['religious']['score']:.5f} (REL_no_hdr={rel_nh_s})",
                        flush=True,
                    )
                    _log_jsonl({
                        "kind": "probe", "epoch": epoch, "step": global_step,
                        "comp": round(float(rep_p["composite_test_weighted"]), 6),
                        "gen": round(float(rep_p["general"]["score"]), 6),
                        "rel": round(float(rep_p["religious"]["score"]), 6),
                        "rel_no_hdr": round(float(rel_nh_p), 6) if rel_nh_p is not None else None,
                        "elapsed_m": round((time.time() - t_start) / 60.0, 2),
                    })
                if is_ddp:
                    dist.barrier()
                if _check_time_budget():
                    time_hit = True
                    break

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        # --- Full Official Dual-Slice EMA Validation (Rank 0) ---
        if is_main and ema is not None:
            ema.update(model, force=True)
            raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
            if args.save_oof_every_best:
                rep, preds, val_logits = evaluate_model(
                    model, val_df, tokenizer, device, data_dir, amp_dtype,
                    num_workers=min(2, args.num_workers), return_logits=True,
                    tonal_voiced_median=bool(args.tonal_voiced_median),
                )
            else:
                rep, preds = evaluate_model(
                    model, val_df, tokenizer, device, data_dir, amp_dtype,
                    num_workers=min(2, args.num_workers),
                    tonal_voiced_median=bool(args.tonal_voiced_median),
                )
                val_logits = None
            sc = rep["composite_test_weighted"]
            if sc is None:
                sc = (rep["general"] or rep["religious"])["score"]
            print(f"\n[EPOCH {epoch} EMA CV]\n{format_report(rep)}", flush=True)
            _log_jsonl({
                "kind": "epoch_ema", "epoch": epoch, "step": global_step,
                "comp": round(float(sc), 6),
                "gen": round(float(rep["general"]["score"]), 6) if rep.get("general") else None,
                "rel": round(float(rep["religious"]["score"]), 6) if rep.get("religious") else None,
                "elapsed_m": round((time.time() - t_start) / 60.0, 2),
            })

            if sc < best_score:
                best_score = sc
                torch.save(
                    {
                        "model": model.state_dict(),
                        "vocab": vocab,
                        "args": vars(args),
                        "aut_config": model.encoder.config.__dict__,
                        "cv": rep,
                        "epoch": epoch,
                        "step": global_step,
                    },
                    out_dir / "best_ema.pt",
                )
                (out_dir / "best_cv.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
                pd.DataFrame({"id": list(preds.keys()), "transcription": list(preds.values())}).to_csv(
                    out_dir / "best_val_preds.csv", index=False
                )
                if val_logits is not None:
                    np.savez_compressed(out_dir / "best_val_logits_fp16.npz", **val_logits)
                print(f"*** NEW BEST EMA CV = {best_score:.6f} saved -> {out_dir / 'best_ema.pt'} ***\n", flush=True)

            del val_logits
            model.load_state_dict({k: v.to(device) for k, v in raw_sd.items()})

        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        if time_hit or _check_time_budget():
            if is_main:
                print(f"[TimeBudget] Reached {args.time_budget_min:.1f}m gracefully -> finalizing!", flush=True)
            break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # --- Final OOF Logits Dump & QInt8(per_channel=True, reduce_range=True) ONNX Export ---
    if is_main and (out_dir / "best_ema.pt").is_file():
        best_ckpt = torch.load(out_dir / "best_ema.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])
        if not (args.save_oof_every_best and (out_dir / "best_val_logits_fp16.npz").exists()):
            evaluate_model(
                model, val_df, tokenizer, device, data_dir, amp_dtype,
                num_workers=min(2, args.num_workers),
                save_logits_path=out_dir / "best_val_logits_fp16.npz",
                tonal_voiced_median=bool(args.tonal_voiced_median),
            )
        print(f"TRAINING COMPLETE | BEST COMPOSITE CV = {best_score:.6f}", flush=True)

        if args.export_onnx:
            out_onnx = out_dir / f"qwen3_aut_{len(model.encoder.layers)}L_{args.mode}_qint8.onnx"
            export_qwen3_aut_onnx(model, out_onnx, quantize=True, verify_ort=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
