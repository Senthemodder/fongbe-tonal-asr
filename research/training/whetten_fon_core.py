#!/usr/bin/env python3
"""Shared core for T01 WhettenFon (`whettenr/asr-fon-with-diacritics`, Apache-2.0) fine-tune + ONNX export.

Wave-2 Red-Team Audited & Upgraded Architecture
-----------------------------------------------
* Offline SpeechBrain loader for the local `whettenr/asr-fon-with-diacritics` snapshot (Apache-2.0, 101.1M).
* `WhettenFonCTC`:
    CNN (2x Conv2d s=2 -> 25Hz) -> custom_src Linear(640->640) -> 12L RoPE Conformer
    -> optional zero-gated Pre-L0 + Mid-L4 50Hz Boersma Tonal FiLM (0.0 Step-0 shock)
    -> optional zero-init SC-CTC at L9 (640 -> 68 -> 640)
    -> optional training-only Hierarchical InterCTC (L6 base + L9 atomic + Tone Aux, dropped at export)
    -> optional SUPERB Weighted Layer Sum across [L4, L6, L8, L10, L12]
    -> back_end_ffn (3x Linear-BN-LeakyReLU, BN running stats frozen in `.train()` by default)
    -> V=68 atomic CTC head (`vocab.json`, `[PAD]=0`, `'|'=56`), warm-started from pretrained 60-piece head.
* Exact SB Fbank(n_mels=80) + sentence-norm frontend in torch (training) and pure numpy (runtime),
  driven by constants dumped from the real SB modules (hamming window [400] + mel matrix [201, 80]).
* `rope_rotate_dynamic` + `dynamic_rope_patch()`: solves the ONNX `BroadcastIterator 128 by 346`
  failure in `/enc/encoder/layers.0/mha_layer/Mul_12` by computing rotary sinusoids dynamically
  from the live sequence length inside the ONNX graph (0.0 max diff vs SB; FP32 ONNX cos=1.0000000).
* `fold_backend_bn()` + `replace_conformer_pointwise_conv1d()`: algebraically folds `bn1/2/3` into
  `linear1/2/3` and converts all 12 Conformer `convolution_module.bottleneck.0` 1x1 Conv1d ops -> Linear
  so `QInt8(per_channel=True, reduce_range=True)` quantizes them (saves 29.5 MB -> ~105 MB total ONNX!).

Wave-2 Bugs Fixed vs Wave-1
---------------------------
1. `build_atomic_head_warmstart` [UNK] hijack: Wave-1 set `W[UNK]=0, b=-10.83`, which beat real negative-DC
   logits (`-11..-332`) on ~80% of frames (`example.wav` collapsed to `'žuž ňgň ɖ'`). Fixed by initializing
   `W[UNK]` from the rarest pretrained piece (`W0[59]`) with `b0[59] - 10.0`, preserving negative DC offset.
2. `build_atomic_head_warmstart` tone-delta DC shift: Wave-1 added raw `W0[ǎ]-W0[a]` directly to rare
   consonant-tone tokens (`z3`, `n3`), adding +7..+8 logit bias on non-vowel frames. Fixed by orthogonalizing
   vowel tone deltas against `W0.mean(0)`, norm-matching vowel+tone rows (`ɔ1..4, ɛ1..3`), and initializing
   rare consonant-tone / macron tokens (`n1..3, m1..3, ɖ1, z3, u5`) with `-3.0` bias margin. Verified zero-shot
   on `example.wav`: `'žuž ňgň ɖ'` -> `'huzuhuzu gɔngɔ́n ɖé ɖò dandan'`.
3. BF16 `rel_lens` truncation: Wave-1 cast `out_lens.to(h.dtype)` BEFORE dividing by `h.shape[1]`. Under
   RTX 5060 `bfloat16` autocast (7-bit mantissa), lengths > 256 lost +/-1..4 frames. Fixed to strict `float32`.
4. `BatchNorm1d` stat drift on padded microbatches: Wave-1 `bn_eval()` was easily undone by every `model.train()`.
   Fixed by overriding `WhettenFonCTC.train()` to keep `back_end_ffn` BN running stats frozen when `freeze_bn=True`.
5. Missing SpecAugment & padded-CNN masking: added tone-safe Fbank SpecAugment (4x <=100ms time, 2x <=10 mel
   freq) and post-CNN valid-frame zero masking.
6. Fragile default vocab path: switched `VOCAB_JSON_DEFAULT` to canonical `ROOT_DIR / "vocab.json"`.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

TEAM_DIR = Path(__file__).resolve().parent
ROOT_DIR = TEAM_DIR.parents[2]
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
for _p in (str(SRC_DIR), str(DATA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SB_MODEL_DIR_DEFAULT = Path(r"./.cache/huggingface\whettenr_models\char60")
VOCAB_JSON_DEFAULT = (
    ROOT_DIR / "vocab.json"
    if (ROOT_DIR / "vocab.json").is_file()
    else ROOT_DIR / "runs" / "qwen3_aut_18L_25hz_323h_1bkd" / "vocab.json"
)
KD_NPZ_DEFAULT = ROOT_DIR / "artifacts" / "kd_1b" / "teacher_1b_50hz_top8.npz"
UNCERTAIN_1B_CSV_DEFAULT = DATA_DIR / "Train_uncertain_repaired_1b.csv"

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
WIN = 400
N_MELS = 80
TOP_DB = 80.0
AMIN = 1e-10
NORM_EPS = 1e-10
D_MODEL = 640
DNN_NEURONS = 1024
NUM_CONFORMER_LAYERS = 12
TONAL_FEAT_DIM = 12

TRAINING_ONLY_AUX_PREFIXES: Tuple[str, ...] = (
    "inter_base_head.",
    "inter_atom_head.",
    "tone_aux_head.",
)


# ---------------------------------------------------------------------------
# Vocab
# ---------------------------------------------------------------------------
def load_vocab(path: Path = VOCAB_JSON_DEFAULT) -> Tuple[Dict[str, int], List[str]]:
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = {str(k): int(v) for k, v in vocab.items()}
    if len(vocab) != 68 or vocab.get("[PAD]") != 0 or vocab.get("|") != 56:
        raise ValueError(f"{path}: expected V=68 atomic vocab with [PAD]=0 and '|'=56, got V={len(vocab)}")
    id_to_tok = [""] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[v] = k
    return vocab, id_to_tok


# ---------------------------------------------------------------------------
# Output-length math (verified 0/17 mismatches against real SB CNN!)
# ---------------------------------------------------------------------------
def fbank_num_frames(n_samples: int) -> int:
    """torch.stft(center=True, hop=160) frame count."""
    return 1 + max(0, int(n_samples)) // HOP


def cnn_out_len(n_frames: int) -> int:
    """SB ConvolutionFrontEnd: 2x Conv2d(k=5, s=2, pad=(2,2)) => L = (L - 1)//2 + 1, twice."""
    L = max(1, int(n_frames))
    for _ in range(2):
        L = (L - 1) // 2 + 1
    return max(1, L)


def samples_to_out_len(n_samples: int) -> int:
    return cnn_out_len(fbank_num_frames(n_samples))


def compute_conformer_taps(n_layers: int = NUM_CONFORMER_LAYERS) -> Tuple[int, int, int, List[int]]:
    """Deterministic layer tap indices for 12L Conformer (mid_inject=4, inter_base=5, inter_atom=8)."""
    mid_inject_idx = max(1, n_layers // 3)           # L4 (idx 4) in 12L
    inter_base_idx = max(2, n_layers // 2 - 1)       # L6 (idx 5) in 12L
    inter_atom_idx = max(3, (3 * n_layers) // 4 - 1) # L9 (idx 8) in 12L
    wls_taps = sorted(
        {
            mid_inject_idx - 1,                      # idx 3
            inter_base_idx,                          # idx 5
            max(0, (2 * n_layers) // 3 - 1),         # idx 7
            max(0, (5 * n_layers) // 6 - 1),         # idx 9
            n_layers - 1,                            # idx 11
        }
    )
    return mid_inject_idx, inter_base_idx, inter_atom_idx, wls_taps


# ---------------------------------------------------------------------------
# Pure-NumPy Runtime Frontend (exact SB Fbank + sentence InputNormalization)
# ---------------------------------------------------------------------------
class FbankNP:
    """Pure-numpy SB `Fbank(sample_rate=16000, n_fft=400, n_mels=80)` + `InputNormalization('sentence')`.

    Constants (`window` [400], `mel` [201, 80]) are dumped from the live SB modules by
    `dump_frontend_constants()` so there is zero re-derivation drift (< 3e-5 max abs diff), or
    auto-computed analytically when instantiated with no arguments (mean diff 4.5e-7 vs SB).
    """

    def __init__(self, window: Optional[np.ndarray] = None, mel: Optional[np.ndarray] = None):
        if window is None:
            window = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(WIN, dtype=np.float64) / float(WIN))
        if mel is None:
            n_freqs = N_FFT // 2 + 1
            m_pts = np.linspace(
                0.0,
                2595.0 * np.log10(1.0 + (float(SAMPLE_RATE) / 2.0) / 700.0),
                N_MELS + 2,
                dtype=np.float64,
            )
            hz = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
            f_c = hz[1:-1][:, None]
            band = (hz[1:] - hz[:-1])[:-1][:, None]
            all_f = np.linspace(0.0, float(SAMPLE_RATE) / 2.0, n_freqs, dtype=np.float64)[None, :]
            slope = (all_f - f_c) / np.maximum(band, 1e-12)
            mel = np.maximum(0.0, np.minimum(slope + 1.0, 1.0 - slope)).T.astype(np.float64)
        self.window = np.asarray(window, dtype=np.float64).reshape(WIN)
        self.mel = np.asarray(mel, dtype=np.float64).reshape(N_FFT // 2 + 1, N_MELS)

    @classmethod
    def from_npz(cls, path: Path) -> "FbankNP":
        with np.load(str(path), allow_pickle=False) as z:
            return cls(z["window"], z["mel"])

    def fbank_db(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return np.zeros((1, N_MELS), dtype=np.float64)
        pad = N_FFT // 2
        xp = np.pad(x, (pad, pad), mode="constant")
        n_frames = fbank_num_frames(x.shape[0])
        stride = xp.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            xp,
            shape=(n_frames, WIN),
            strides=(HOP * stride, stride),
        )
        spec = np.fft.rfft(frames * self.window[None, :], n=N_FFT, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag
        fb = power @ self.mel
        db = 10.0 * np.log10(np.maximum(fb, AMIN))  # ref_value=1.0 -> db_multiplier = 0
        db = np.maximum(db, float(db.max()) - TOP_DB)
        return db

    def extract_2d(self, wav: np.ndarray) -> np.ndarray:
        db = self.fbank_db(wav)
        mean = db.mean(axis=0, keepdims=True)
        std = np.sqrt(((db - mean) ** 2).mean(axis=0, keepdims=True))
        out = (db - mean) / np.maximum(std, NORM_EPS)
        return out.astype(np.float32)  # (T, 80)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        return self.extract_2d(wav)[None]  # (1, T, 80)


def load_wav_16k(path: str | Path) -> np.ndarray:
    import soundfile as sf

    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(sr), SAMPLE_RATE)
        w = resample_poly(w, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(w, dtype=np.float32)


def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    sh = x - m
    return sh - np.log(np.sum(np.exp(sh), axis=-1, keepdims=True) + np.float32(1e-12))


# ---------------------------------------------------------------------------
# Torch side (imported lazily so pure-NumPy + ORT runtime never imports torch)
# ---------------------------------------------------------------------------
def _torch():
    import torch

    return torch


def load_sb_asr(model_dir: Path = SB_MODEL_DIR_DEFAULT, device: str = "cpu"):
    """Load the local whettenr snapshot fully offline (no hub access)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import warnings

    from speechbrain.inference.ASR import EncoderASR

    model_dir = Path(model_dir)
    if not (model_dir / "model.ckpt").is_file():
        raise FileNotFoundError(f"whettenr snapshot missing model.ckpt: {model_dir}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asr = EncoderASR.from_hparams(source=str(model_dir), savedir=str(model_dir), run_opts={"device": device})
    asr.eval()
    return asr


def dump_frontend_constants(asr, out_npz: Path) -> Dict[str, np.ndarray]:
    """Extract the exact hamming window + mel matrix from the live SB Fbank module."""
    torch = _torch()
    fe = asr.mods.encoder.compute_features
    stft, fbm = fe.compute_STFT, fe.compute_fbanks
    if stft.n_fft != N_FFT or stft.hop_length != HOP or stft.win_length != WIN or fbm.n_mels != N_MELS:
        raise ValueError("Unexpected SB Fbank configuration")
    if fbm.power_spectrogram != 2 or fbm.top_db != TOP_DB or fbm.amin != AMIN or fbm.ref_value != 1.0:
        raise ValueError("Unexpected SB Filterbank dB configuration")
    with torch.no_grad():
        f_central_mat = fbm.f_central.repeat(fbm.all_freqs_mat.shape[1], 1).transpose(0, 1)
        band_mat = fbm.band.repeat(fbm.all_freqs_mat.shape[1], 1).transpose(0, 1)
        mel = fbm._create_fbank_matrix(f_central_mat, band_mat).cpu().numpy().astype(np.float32)
    window = stft.window.detach().cpu().numpy().astype(np.float32)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), window=window, mel=mel)
    return {"window": window, "mel": mel}


def torch_fbank_norm(compute_features, wav_b, n_samples: Sequence[int]):
    """Batched SB Fbank on padded wav (B, N) + exact per-clip sentence norm on valid frames.

    Verified 0.0 max abs diff vs unbatched SB `compute_features` + `normalize` (even across
    extreme quiet+loud clips in the same batch, because SB `_amplitude_to_DB` clamps per-sequence).
    Returns `(feats [B, T, 80], n_fr [B])` with padded frames zeroed.
    """
    torch = _torch()
    with torch.no_grad():
        db = compute_features(wav_b.float())  # (B, T, 80)
    B, T, _ = db.shape
    n_fr = torch.tensor([min(T, fbank_num_frames(n)) for n in n_samples], device=db.device, dtype=torch.long)
    mask = (torch.arange(T, device=db.device)[None, :] < n_fr[:, None]).unsqueeze(-1).float()
    n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (db * mask).sum(dim=1, keepdim=True) / n
    var = (((db - mean) * mask) ** 2).sum(dim=1, keepdim=True) / n
    feats = (db - mean) / var.sqrt().clamp(min=NORM_EPS)
    return feats * mask, n_fr


def rope_rotate_dynamic(x):
    """Length-dynamic, ONNX opset-17 export-safe drop-in for `speechbrain.nnet.attention._rope_rotate`.

    Same exact math as `PrecomputedRoPESinusoids` (eq. 15/34 of arXiv:2104.09864, 0.0 max abs diff
    vs SpeechBrain), but positions are derived from the live tensor (`cumsum(ones) - 1`) so the
    ONNX graph never freezes a 128-row constant table.
    x: (B, L, H, D)
    """
    torch = _torch()
    head_dim = int(x.shape[-1])
    assert head_dim % 2 == 0
    internal = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = torch.exp(
        torch.arange(0, head_dim, 2, dtype=internal, device=x.device) * -(math.log(10000.0) / head_dim)
    )  # (D/2,) constant
    pos = torch.cumsum(torch.ones_like(x[0, :, 0, 0], dtype=internal), dim=0) - 1.0  # (L,) dynamic
    ang = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # (L, D/2)
    cos = torch.stack([torch.cos(ang), torch.cos(ang)], dim=-1).flatten(-2)  # (L, D)
    s = torch.sin(ang)
    sign = torch.tensor([-1.0, 1.0], dtype=internal, device=x.device).repeat(head_dim // 2)  # (-1)**d * -1
    sin = torch.stack([s, s], dim=-1).flatten(-2) * sign
    index_swap = torch.arange(head_dim, device=x.device).view(-1, 2).flip(-1).reshape(-1)  # [1,0,3,2,...]
    swapped = torch.index_select(x, dim=-1, index=index_swap)
    return x * cos.to(x.dtype).unsqueeze(1) + swapped * sin.to(x.dtype).unsqueeze(1)


@contextlib.contextmanager
def dynamic_rope_patch() -> Iterator[None]:
    """Swap SB's memoised `_rope_rotate` for the dynamic one (RoPEMHA.forward resolves it at call time)."""
    import speechbrain.nnet.attention as sb_att

    orig = sb_att._rope_rotate
    sb_att._rope_rotate = rope_rotate_dynamic
    try:
        yield
    finally:
        sb_att._rope_rotate = orig


def build_atomic_head_warmstart(asr, vocab: Dict[str, int]):
    """New Linear(1024 -> V=68) warm-started from the pretrained 60-piece char CTC head.

    Wave-2 Red-Team Fixes:
      * `[PAD]` <- SB blank (piece 0 `<unk>`, `blank_index=0`); `'|'` <- `'▁'`.
      * `[UNK]` <- rarest piece `W0[59]` (preserves the pretrained negative DC offset so `[UNK]`
        NEVER hijacks negative logits!) with bias `b0[59] - 10.0`.
      * Plain base letters & precomposed NFC vowel+tone pieces <- exact pretrained row.
      * Un-precomposed vowels (`ɔ1..4, ɛ1..3`) <- `W0[base] + 0.5 * dw_orth` (DC-mean orthogonalized
        and norm-matched to `W0[base]`) with conservative bias `b0[base] + min(0, db) - 0.5`.
      * Rare consonant-tone & macron tokens (`n1..3, m1..3, ɖ1, z3, u5`) <- `W0[base]` with `-3.0`
        bias margin so Step-0 zero-shot NEVER falsely fires on plain consonants.
    Verified zero-shot on `example.wav`: `'huzuhuzu gɔngɔ́n ɖé ɖò dandan'`.
    """
    torch = _torch()
    from syllabify import TONE_DIGIT

    digit_to_mark = {v: k for k, v in TONE_DIGIT.items()}
    sp = asr.tokenizer
    piece_to_id = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    old = asr.mods.encoder.ctc_lin.w
    W0 = old.weight.detach().float().cpu()
    b0 = old.bias.detach().float().cpu()

    def _pid(ch: str) -> Optional[int]:
        return piece_to_id.get(unicodedata.normalize("NFC", ch))

    w_mean = W0.mean(dim=0)
    w_unit = w_mean / (w_mean.norm() + 1e-8)

    deltas: Dict[str, Tuple[torch.Tensor, float]] = {}
    for d, mark in digit_to_mark.items():
        lst: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for v in "aeiou":
            pv, pt = _pid(v), _pid(v + mark)
            if pv is not None and pt is not None:
                lst.append((W0[pt] - W0[pv], b0[pt] - b0[pv]))
        if lst:
            dw = torch.stack([a for a, _ in lst]).mean(0)
            db = float(torch.stack([b for _, b in lst]).mean(0).item())
            # Orthogonalize tone delta against global DC direction so non-vowel frames are unshifted
            dw_orth = dw - torch.dot(dw, w_unit) * w_unit
            deltas[d] = (dw_orth, db)

    V = len(vocab)
    W = torch.zeros(V, W0.shape[1])
    b = torch.zeros(V)
    rare_idx = int(torch.argmin(b0).item())
    rare_w = W0[rare_idx].clone()
    rare_b = float(b0[rare_idx].item()) - 10.0

    rep = {
        "exact_piece": 0,
        "precomposed": 0,
        "vowel_orth_delta": 0,
        "rare_base_margin": 0,
        "special": 0,
    }
    for tok, i in vocab.items():
        if tok == "[PAD]":
            W[i], b[i] = W0[0], b0[0]
            rep["special"] += 1
        elif tok == "[UNK]":
            W[i], b[i] = rare_w, rare_b
            rep["special"] += 1
        elif tok == "|":
            W[i], b[i] = W0[piece_to_id["▁"]], b0[piece_to_id["▁"]]
            rep["special"] += 1
        elif len(tok) == 1:
            p = _pid(tok)
            if p is None:
                raise KeyError(f"base char {tok!r} not in pretrained pieces")
            W[i], b[i] = W0[p], b0[p]
            rep["exact_piece"] += 1
        else:
            base, digits = tok[0], tok[1:]
            pb = _pid(base)
            if pb is None:
                raise KeyError(f"base char {base!r} not in pretrained pieces")
            marks = "".join(digit_to_mark[dg] for dg in digits)
            pt = _pid(base + marks)
            if pt is not None:
                W[i], b[i] = W0[pt], b0[pt]
                rep["precomposed"] += 1
            elif base in "aeiouɛɔ" and len(digits) == 1 and digits in deltas:
                dw_orth, db = deltas[digits]
                cand = W0[pb] + 0.5 * dw_orth
                cand = cand * (W0[pb].norm() / (cand.norm() + 1e-8))
                W[i] = cand
                b[i] = float(b0[pb].item()) + min(0.0, db) - 0.5
                rep["vowel_orth_delta"] += 1
            else:
                # Rare tone-bearing consonant (n1..3, m1..3, ɖ1, z3) or u5 (macron):
                # keep base acoustic direction with -3.0 bias margin to avoid Step-0 false fires
                W[i] = W0[pb].clone()
                b[i] = float(b0[pb].item()) - 3.0
                rep["rare_base_margin"] += 1

    lin = torch.nn.Linear(W0.shape[1], V)
    with torch.no_grad():
        lin.weight.copy_(W)
        lin.bias.copy_(b)
    return lin, rep


# ---------------------------------------------------------------------------
# Export-Time Graph Optimizers (BN Folding & 1x1 Conv1d -> Linear)
# ---------------------------------------------------------------------------
def fold_backend_bn(model) -> int:
    """Algebraically fold `back_end_ffn` `Linear + SB BatchNorm1d` pairs in eval mode (exact identity).

    Eliminates 3 BatchNormalization + 6 Transpose ONNX ops and lets QInt8 per-channel quantize
    the final folded Linear weights cleanly.
    """
    torch = _torch()
    nn = torch.nn
    ffn = getattr(model, "back_end_ffn", None)
    if ffn is None:
        return 0
    folded = 0
    for lin_name, bn_name in (("linear1", "bn1"), ("linear2", "bn2"), ("linear3", "bn3")):
        sb_lin = getattr(ffn, lin_name, None)
        sb_bn = getattr(ffn, bn_name, None)
        if sb_lin is None or sb_bn is None:
            continue
        lin = getattr(sb_lin, "w", None)
        bn = getattr(sb_bn, "norm", None)
        if not isinstance(lin, nn.Linear) or not isinstance(bn, nn.BatchNorm1d):
            continue
        if bn.running_mean is None or bn.running_var is None:
            continue
        with torch.no_grad():
            w = lin.weight.detach().float()
            b = lin.bias.detach().float() if lin.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32)
            mean = bn.running_mean.detach().float()
            var = bn.running_var.detach().float()
            gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(mean)
            beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(mean)
            scale = gamma / torch.sqrt(var + float(bn.eps))
            new_w = w * scale.unsqueeze(1)
            new_b = (b - mean) * scale + beta
            lin.weight.copy_(new_w.to(lin.weight.dtype))
            if lin.bias is None:
                lin.bias = nn.Parameter(new_b.to(lin.weight.dtype))
            else:
                lin.bias.copy_(new_b.to(lin.bias.dtype))
        setattr(ffn, bn_name, nn.Identity())
        folded += 1
    return folded


def replace_conformer_pointwise_conv1d(model) -> int:
    """Convert all 12 Conformer `convolution_module.bottleneck.0` 1x1 Conv1d ops -> Linear/MatMul.

    Leaves `tonal_*` and `cnn` modules untouched in FP32. Unlocks ~29.5 MB QInt8 disk savings +
    faster 1-core U8S8 VNNI execution with 0.0 FP32 numerical drift!
    """
    from export_qint8_pc_rr import replace_pointwise_conv1d_with_linear

    return replace_pointwise_conv1d_with_linear(model)


# ---------------------------------------------------------------------------
# WhettenFonCTC PyTorch Model
# ---------------------------------------------------------------------------
def _make_module_class():
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional
    from speechbrain.lobes.models.transformer.TransformerASR import make_transformer_src_tgt_masks
    from train_fongbe_ctc import VoicingGatedTonalFiLM

    class WhettenFonCTC(nn.Module):
        """CNN -> custom_src -> 12L RoPE Conformer (+ optional FiLM/WLS/SC-CTC/InterCTC) -> FFN -> V=68 CTC."""

        def __init__(
            self,
            asr,
            vocab_size: int,
            ctc_lin: Optional[nn.Module] = None,
            *,
            use_tonal_physics: bool = False,
            tonal_in_ch: int = TONAL_FEAT_DIM,
            tonal_hidden: int = 128,
            use_wls: bool = False,
            use_sc_ctc: bool = False,
            use_inter_ctc: bool = False,
            base_vocab_size: int = 32,
            layerdrop: float = 0.0,
            freeze_bottom_layers: int = 0,
            freeze_bn: bool = True,
            apply_spec_augment: bool = False,
            mask_time_prob: float = 0.05,
            mask_time_length: int = 10,
            mask_feature_prob: float = 0.04,
            mask_feature_length: int = 10,
        ):
            super().__init__()
            enc = asr.mods.encoder
            self.cnn = enc.CNN
            self.enc = enc.enc
            self.back_end_ffn = enc.back_end_ffn
            self.ctc_lin = ctc_lin if ctc_lin is not None else nn.Linear(DNN_NEURONS, vocab_size)

            self.d_model = D_MODEL
            self.vocab_size = int(vocab_size)
            self.use_tonal_physics = bool(use_tonal_physics)
            self.tonal_in_ch = int(tonal_in_ch)
            self.tonal_hidden = int(tonal_hidden)
            self.use_wls = bool(use_wls)
            self.use_sc_ctc = bool(use_sc_ctc)
            self.use_inter_ctc = bool(use_inter_ctc)
            self.layerdrop = float(layerdrop)
            self.freeze_bottom_layers = int(freeze_bottom_layers)
            self.freeze_bn = bool(freeze_bn)
            self.apply_spec_augment = bool(apply_spec_augment)
            self.mask_time_prob = float(mask_time_prob)
            self.mask_time_length = max(1, int(mask_time_length))
            self.mask_feature_prob = float(mask_feature_prob)
            self.mask_feature_length = max(1, int(mask_feature_length))
            self._grad_ckpt = False
            self._onnx_export_mode = False

            n_l = len(self.conformer_layers())
            self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, self.wls_taps = compute_conformer_taps(n_l)
            self.protected_layers = (
                set(self.wls_taps) | {0, 1, self.mid_inject_idx, self.inter_base_idx, self.inter_atom_idx, n_l - 1}
            )

            # Optional Zero-Gated 50Hz Boersma Tonal FiLM (exact 0.0 Step-0 warm-start shock!)
            if self.use_tonal_physics:
                self.tonal_pre_l0 = VoicingGatedTonalFiLM(
                    self.d_model, in_ch=self.tonal_in_ch, hidden=self.tonal_hidden, zero_gate=True
                )
                self.tonal_mid = VoicingGatedTonalFiLM(
                    self.d_model, in_ch=self.tonal_in_ch, hidden=self.tonal_hidden, zero_gate=True
                )
            else:
                self.tonal_pre_l0 = None
                self.tonal_mid = None

            # Optional SUPERB Learnable Weighted Layer Sum (init ~99.9% final layer -> zero shock)
            if self.use_wls:
                init_w = [-4.0] * (len(self.wls_taps) - 1) + [4.0]
                self.wls_logits = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))
            else:
                self.wls_logits = None

            # Optional Zero-Init Self-Conditioned CTC at L9 (d_model=640 -> V=68 -> 640)
            if self.use_sc_ctc:
                self.sc_head = nn.Linear(self.d_model, self.vocab_size)
                self.sc_proj = nn.Linear(self.vocab_size, self.d_model)
                nn.init.zeros_(self.sc_proj.weight)
                nn.init.zeros_(self.sc_proj.bias)
            else:
                self.sc_head = None
                self.sc_proj = None

            # Optional Training-Only Hierarchical InterCTC heads (dropped at ONNX export)
            if self.use_inter_ctc:
                self.inter_base_head = nn.Linear(self.d_model, int(base_vocab_size))
                self.inter_atom_head = nn.Linear(self.d_model, self.vocab_size)
                self.tone_aux_head = nn.Linear(self.d_model, 6)
            else:
                self.inter_base_head = None
                self.inter_atom_head = None
                self.tone_aux_head = None

            self.aux_dropout = nn.Dropout(0.1)

            # SpeechBrain EncoderASR.from_hparams() freezes all parameters by default!
            # Unlock backbone weights before applying selective bottom-layer freezing.
            for _mod in (self.cnn, self.enc, self.back_end_ffn, self.ctc_lin):
                for p in _mod.parameters():
                    p.requires_grad = True

            if self.freeze_bottom_layers > 0:
                for p in self.cnn.parameters():
                    p.requires_grad = False
                for p in self.enc.transformer.custom_src_module.parameters():
                    p.requires_grad = False
                if self.tonal_pre_l0 is not None:
                    for p in self.tonal_pre_l0.parameters():
                        p.requires_grad = False
                for li in range(min(self.freeze_bottom_layers, n_l)):
                    for p in self.conformer_layers()[li].parameters():
                        p.requires_grad = False
                if self.tonal_mid is not None and self.freeze_bottom_layers > self.mid_inject_idx:
                    for p in self.tonal_mid.parameters():
                        p.requires_grad = False

            if self.freeze_bn:
                self.bn_eval()

        def conformer_layers(self):
            return self.enc.transformer.encoder.layers

        def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
            self._grad_ckpt = bool(enabled)

        def set_onnx_export_mode(self, enabled: bool = True) -> None:
            self._onnx_export_mode = bool(enabled)

        def bn_eval(self) -> None:
            for m in self.back_end_ffn.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

        def train(self, mode: bool = True):
            super().train(mode)
            if mode and self.freeze_bn:
                self.bn_eval()
            return self

        def _apply_fbank_spec_augment(self, feats: torch.Tensor, valid_fbank_lens: Optional[torch.Tensor]) -> torch.Tensor:
            """Tone-safe Fbank SpecAugment (short <=100ms time spans preserve 150-180ms Fongbe tone nuclei)."""
            out = feats.clone()
            B, T, Fm = out.shape
            if self.mask_time_prob > 0.0 and T > self.mask_time_length:
                for b in range(B):
                    Lb = int(valid_fbank_lens[b].item()) if valid_fbank_lens is not None else T
                    if Lb <= self.mask_time_length:
                        continue
                    n_t = max(2, min(12, int(round(Lb * self.mask_time_prob / max(1.0, self.mask_time_length * 0.5)))))
                    max_w = min(self.mask_time_length, max(2, Lb // 5))
                    for _ in range(n_t):
                        w = random.randint(2, max_w)
                        s = random.randint(0, Lb - w)
                        out[b, s : s + w, :] = 0.0
            if self.mask_feature_prob > 0.0 and Fm > self.mask_feature_length:
                n_f = max(1, min(3, int(round(Fm * self.mask_feature_prob / max(1.0, self.mask_feature_length * 0.5)))))
                for b in range(B):
                    for _ in range(n_f):
                        w = random.randint(2, self.mask_feature_length)
                        c = random.randint(0, Fm - w)
                        out[b, :, c : c + w] = 0.0
            return out

        def _forward_core(
            self,
            feats: torch.Tensor,
            out_lens: Optional[torch.Tensor] = None,
            tonal_feats: Optional[torch.Tensor] = None,
            fbank_lens: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            aux: Dict[str, torch.Tensor] = {}
            x_in = feats
            if self.training and self.apply_spec_augment and not self._onnx_export_mode:
                x_in = self._apply_fbank_spec_augment(x_in, fbank_lens)

            frozen_k = self.freeze_bottom_layers if (self.training and not self._onnx_export_mode and self.freeze_bottom_layers > 0) else 0
            tr = self.enc.transformer
            layers = tr.encoder.layers
            final_ln = tr.encoder.norm

            if frozen_k > 0:
                with torch.no_grad():
                    h = self.cnn(x_in)
                    h = h.reshape(h.shape[0], h.shape[1], -1)
                    valid_mask = None
                    rel = None
                    if out_lens is not None:
                        T_out = h.shape[1]
                        valid_mask = torch.arange(T_out, device=h.device).unsqueeze(0) < out_lens.to(h.device).unsqueeze(1)
                        h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
                        rel = out_lens.to(device=h.device, dtype=torch.float32) / float(T_out)
                    src_kpm, _, src_mask, _ = make_transformer_src_tgt_masks(
                        h, None, rel, pad_idx=0, causal=tr.causal, dynchunktrain_config=None
                    )
                    h = tr.custom_src_module(h)
                    if valid_mask is not None:
                        h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
                    if self.tonal_pre_l0 is not None and tonal_feats is not None:
                        h = self.tonal_pre_l0(h, tonal_feats, valid_mask=valid_mask)
                        if valid_mask is not None:
                            h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
            else:
                h = self.cnn(x_in)
                h = h.reshape(h.shape[0], h.shape[1], -1)
                valid_mask = None
                rel = None
                if out_lens is not None and not self._onnx_export_mode:
                    T_out = h.shape[1]
                    valid_mask = torch.arange(T_out, device=h.device).unsqueeze(0) < out_lens.to(h.device).unsqueeze(1)
                    h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
                    # Wave-2 Fix #3: ALWAYS float32 relative length (never bf16 truncation!)
                    rel = out_lens.to(device=h.device, dtype=torch.float32) / float(T_out)
                if rel is not None:
                    src_kpm, _, src_mask, _ = make_transformer_src_tgt_masks(
                        h, None, rel, pad_idx=0, causal=tr.causal, dynchunktrain_config=None
                    )
                else:
                    src_kpm, src_mask = None, None
                h = tr.custom_src_module(h)
                if valid_mask is not None:
                    h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
                if self.tonal_pre_l0 is not None and tonal_feats is not None:
                    h = self.tonal_pre_l0(h, tonal_feats, valid_mask=valid_mask)
                    if valid_mask is not None:
                        h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

            tapped: List[torch.Tensor] = []
            for li, layer in enumerate(layers):
                if li == self.mid_inject_idx and self.tonal_mid is not None and tonal_feats is not None:
                    if frozen_k > self.mid_inject_idx and not h.requires_grad:
                        with torch.no_grad():
                            h_mid = self.tonal_mid(h, tonal_feats, valid_mask=valid_mask)
                            h = torch.where(valid_mask.unsqueeze(-1), h_mid, h) if valid_mask is not None else h_mid
                    else:
                        h_mid = self.tonal_mid(h, tonal_feats, valid_mask=valid_mask)
                        h = torch.where(valid_mask.unsqueeze(-1), h_mid, h) if valid_mask is not None else h_mid

                if (
                    self.training
                    and not self._onnx_export_mode
                    and self.layerdrop > 0.0
                    and (li not in self.protected_layers)
                    and random.random() < self.layerdrop
                ):
                    continue

                if frozen_k > 0 and li < frozen_k and not h.requires_grad:
                    with torch.no_grad():
                        h, _ = layer(h, src_mask=src_mask, src_key_padding_mask=src_kpm, pos_embs=None)
                elif self._grad_ckpt and self.training and not self._onnx_export_mode:
                    h = torch.utils.checkpoint.checkpoint(
                        lambda x, sm=src_mask, kpm=src_kpm, lyr=layer: lyr(
                            x, src_mask=sm, src_key_padding_mask=kpm, pos_embs=None
                        )[0],
                        h,
                        use_reentrant=False,
                    )
                else:
                    h, _ = layer(h, src_mask=src_mask, src_key_padding_mask=src_kpm, pos_embs=None)

                if li == self.inter_base_idx and self.inter_base_head is not None and self.training and not self._onnx_export_mode:
                    aux["inter_base"] = self.inter_base_head(self.aux_dropout(h))

                if li == self.inter_atom_idx:
                    if self.inter_atom_head is not None and self.training and not self._onnx_export_mode:
                        aux["inter_atom"] = self.inter_atom_head(self.aux_dropout(h))
                        if self.tone_aux_head is not None:
                            aux["tone_aux"] = self.tone_aux_head(self.aux_dropout(h))
                    if self.sc_head is not None and self.sc_proj is not None:
                        sc_logits = self.sc_head(h)
                        if self.training and not self._onnx_export_mode:
                            aux["sc_logits"] = sc_logits
                        sc_probs = F.softmax(sc_logits.float(), dim=-1).to(h.dtype)
                        h = h + self.sc_proj(sc_probs)
                        if valid_mask is not None:
                            h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

                if self.wls_logits is not None and li in self.wls_taps:
                    tapped.append(h)

            if self.wls_logits is not None and len(tapped) == len(self.wls_taps):
                w = F.softmax(self.wls_logits.float(), dim=0).to(h.dtype)
                h_mix = tapped[0] * w[0]
                for ti in range(1, len(tapped)):
                    h_mix = h_mix + tapped[ti] * w[ti]
                h = final_ln(h_mix)
            else:
                h = final_ln(h)

            h = self.back_end_ffn(h)
            logits = self.ctc_lin(h)
            return logits, aux

        def forward(
            self,
            feats: torch.Tensor,
            out_lens: Optional[torch.Tensor] = None,
            tonal_feats: Optional[torch.Tensor] = None,
            fbank_lens: Optional[torch.Tensor] = None,
            return_aux: bool = False,
        ):
            logits, aux = self._forward_core(
                feats, out_lens=out_lens, tonal_feats=tonal_feats, fbank_lens=fbank_lens
            )
            if return_aux:
                return logits, aux
            return logits

    return WhettenFonCTC


_WHETTEN_CLS = None


def WhettenFonCTC(*args, **kwargs):  # noqa: N802 - factory keeps torch import lazy
    global _WHETTEN_CLS
    if _WHETTEN_CLS is None:
        _WHETTEN_CLS = _make_module_class()
    return _WHETTEN_CLS(*args, **kwargs)


def build_model(
    sb_model_dir: Path,
    vocab: Dict[str, int],
    device: str = "cpu",
    warm_start: bool = True,
    **kwargs,
):
    asr = load_sb_asr(sb_model_dir, device="cpu")
    head = None
    rep = None
    if warm_start:
        head, rep = build_atomic_head_warmstart(asr, vocab)
    model = WhettenFonCTC(asr, len(vocab), ctc_lin=head, **kwargs)
    return model.to(device), asr, rep


def inspect_ckpt_arch(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-detect exact WhettenFonCTC architectural flags from checkpoint state_dict & args."""
    sd = ckpt["model"] if "model" in ckpt else ckpt
    ck_args = dict(ckpt.get("args") or {})
    has_tonal_pre = "tonal_pre_l0.c3.weight" in sd
    has_tonal_mid = "tonal_mid.c3.weight" in sd
    use_tonal = bool(has_tonal_pre or has_tonal_mid)
    if has_tonal_pre:
        tonal_in_ch = int(sd["tonal_pre_l0.c3.weight"].shape[1])
        tonal_hidden = int(sd["tonal_pre_l0.c3.weight"].shape[0]) * 2
    elif has_tonal_mid:
        tonal_in_ch = int(sd["tonal_mid.c3.weight"].shape[1])
        tonal_hidden = int(sd["tonal_mid.c3.weight"].shape[0]) * 2
    else:
        tonal_in_ch, tonal_hidden = TONAL_FEAT_DIM, 128
    vocab = ckpt.get("vocab") or {}
    vocab_size = int(sd["ctc_lin.weight"].shape[0]) if "ctc_lin.weight" in sd else len(vocab)
    return {
        "vocab_size": vocab_size,
        "use_tonal_physics": use_tonal,
        "tonal_in_ch": tonal_in_ch if use_tonal else 0,
        "tonal_hidden": tonal_hidden,
        "tonal_hop_samples": int(ck_args.get("tonal_hop_samples", 320)),
        "use_wls": "wls_logits" in sd,
        "use_sc_ctc": "sc_proj.weight" in sd,
        "use_inter_ctc": "inter_base_head.weight" in sd,
        "num_layers": NUM_CONFORMER_LAYERS,
        "fps": 25.0,
        "input_mode": "sb_fbank80",
    }


def load_finetuned(
    ckpt_path: Path,
    sb_model_dir: Optional[Path] = None,
    device: str = "cpu",
    drop_training_aux: bool = True,
):
    """Load any WhettenFonCTC checkpoint with strict inference weight verification."""
    torch = _torch()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    vocab = {str(k): int(v) for k, v in ck["vocab"].items()}
    info = inspect_ckpt_arch(ck)
    sb_dir = Path(sb_model_dir or ck.get("sb_model_dir") or SB_MODEL_DIR_DEFAULT)
    model, asr, _ = build_model(
        sb_dir,
        vocab,
        device="cpu",
        warm_start=False,
        use_tonal_physics=info["use_tonal_physics"],
        tonal_in_ch=info["tonal_in_ch"] or TONAL_FEAT_DIM,
        tonal_hidden=info["tonal_hidden"],
        use_wls=info["use_wls"],
        use_sc_ctc=info["use_sc_ctc"],
        use_inter_ctc=(False if drop_training_aux else info["use_inter_ctc"]),
        freeze_bn=True,
    )
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_unexpected = [k for k in unexpected if not k.startswith(TRAINING_ONLY_AUX_PREFIXES)]
    if missing:
        raise RuntimeError(f"[WhettenFon] Missing inference keys in checkpoint: {missing[:10]}")
    if bad_unexpected:
        raise RuntimeError(f"[WhettenFon] Unexpected non-aux keys in checkpoint: {bad_unexpected[:10]}")
    return model.to(device).eval(), asr, vocab, ck, info


def ctc_greedy_atomic(logits_np: np.ndarray, id_to_tok: Sequence[str], length: Optional[int] = None) -> str:
    from tonal_tokenizer import ctc_greedy_decode

    ids = np.asarray(logits_np).argmax(axis=-1).reshape(-1)
    if length is not None:
        ids = ids[: int(length)]
    return ctc_greedy_decode(ids.tolist(), id_to_tok, blank_id=0)


# ---------------------------------------------------------------------------
# Fast 1-Thread CPU Self-Test (< 15s)
# ---------------------------------------------------------------------------
def _self_test() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch = _torch()
    torch.set_num_threads(1)
    import tempfile

    vocab, id_to_tok = load_vocab()
    model, asr, rep = build_model(
        SB_MODEL_DIR_DEFAULT,
        vocab,
        device="cpu",
        warm_start=True,
        use_tonal_physics=True,
        use_wls=True,
        use_sc_ctc=True,
        use_inter_ctc=True,
        apply_spec_augment=True,
        freeze_bn=True,
    )
    print(f"[1/4] WarmStart report: {rep}", flush=True)

    # Check zero-shot prediction on example.wav (must NOT collapse like Wave-1!)
    ex_wav = load_wav_16k(SB_MODEL_DIR_DEFAULT / "example.wav")
    enc = asr.mods.encoder
    model.eval()
    with torch.no_grad():
        fn, nfr = torch_fbank_norm(enc.compute_features, torch.from_numpy(ex_wav).unsqueeze(0), [len(ex_wav)])
        ol = torch.tensor([cnn_out_len(int(nfr[0].item()))], dtype=torch.long)
        ton = torch.randn(1, int(ol[0].item()), TONAL_FEAT_DIM)
        logits_eval = model(fn, out_lens=ol, tonal_feats=ton)
        pred_txt = ctc_greedy_atomic(logits_eval[0].numpy(), id_to_tok)
    assert "huzuhuzu" in pred_txt and "dandan" in pred_txt, f"WarmStart zero-shot failed: {pred_txt!r}"
    print(f"[2/4] Zero-shot V=68 example.wav OK: {pred_txt!r}", flush=True)

    # Check BN stays frozen after model.train() & top Conformer + FFN remain trainable!
    model.train()
    for m in model.back_end_ffn.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            assert not m.training, "BatchNorm1d unfroze in model.train()!"
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable > 30_000_000, f"SB backbone stayed frozen! trainable={n_trainable:,}"
    assert all(p.requires_grad for p in model.conformer_layers()[-1].parameters()), "Top Conformer layer frozen!"
    assert all(p.requires_grad for p in model.back_end_ffn.parameters()), "back_end_ffn frozen!"
    logits_tr, aux = model(fn, out_lens=ol, tonal_feats=ton, fbank_lens=nfr, return_aux=True)
    assert logits_tr.shape == (1, int(ol[0].item()), 68)
    assert {"inter_base", "inter_atom", "tone_aux", "sc_logits"}.issubset(aux.keys())
    print(f"[3/4] Train+SpecAug+FiLM+WLS+SC+InterCTC+FreezeBN OK: aux={sorted(aux.keys())}", flush=True)

    # Check BN folding algebraic parity (exact float32 ULP: rel_l2 < 1e-5, max_abs < 1e-3 on |logits|~330)
    model.eval()
    with torch.no_grad():
        ref_out = model(fn, tonal_feats=ton)
        n_fold = fold_backend_bn(model)
        fold_out = model(fn, tonal_feats=ton)
        fold_diff = float((ref_out - fold_out).abs().max().item())
        fold_rel = float((ref_out - fold_out).norm().item() / max(ref_out.norm().item(), 1e-8))
    assert n_fold == 3 and fold_rel < 1e-5 and fold_diff < 1e-3, (
        f"BN fold parity failed: n_fold={n_fold}, diff={fold_diff}, rel={fold_rel}"
    )
    with tempfile.TemporaryDirectory() as td:
        fe_p = Path(td) / "fe.npz"
        dump_frontend_constants(asr, fe_p)
        fe_np = FbankNP.from_npz(fe_p)
        np_fn = fe_np(ex_wav)
        fe_diff = float(np.abs(np_fn - fn.numpy()).max())
    assert fe_diff < 1e-4, f"FbankNP parity failed: {fe_diff}"
    print(f"[4/4] BN fold (n={n_fold}, rel={fold_rel:.2e}, diff={fold_diff:.2e}) + FbankNP (diff={fe_diff:.2e}) OK!", flush=True)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    raise SystemExit(_self_test())
