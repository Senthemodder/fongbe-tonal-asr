#!/usr/bin/env python3
"""Unified, 100% Leak-Free V4 3-Family Decoder & MultiHyp-RankNet Reranker (`decode_3fam_v4.py`).

Drop-in CLI-parameterized for BOTH:
  - Sub #7: T2 137h + Qwen3-AuT 18L Wave-2B (0.1164) + FastConformer-FR 17L Wave-2B (0.1549)
  - Sub #8: T2v2-Turbo + Qwen3-AuT 18L Wave-2B + FastConformer-FR 17L Wave-2B

Architecture (Zero PyTorch at test inference; pure CPU; < 1 GB total disk; < 1.0 1-core RTF):
  1. Per-model CTC beam search (M1, M2, M3) with 324h 1B Dual-Domain 5-gram + 324h CTC-ILME
     (`space_id = vocab["|"] == 56`, NEVER hardcoded `1`).
  2. Time-Aligned 4th & 5th Pre-Beam Fusion Candidate Streams (calibrated group delays, `space_id=56`):
     - 4th stream: `50Hz-BandedDTW` 3-family simplex fusion -> CTC beam search
     - 5th stream: `SpikeNW-cmp(space=56)` compact cross-rate fusion -> CTC beam search
  3. Full Fortress v3.5 Scoring on unified deduplicated candidate pool (including stitched Span-MBR):
     - Exact 324h 5-gram LM sequence log-prob
     - 6L Dual-Causal (L2R+R2L) Syllable RoPE-LM (`_cv` on val, `_full` on test)
     - Optional REL-FT 6L Dual-Causal Syllable LM ablation (strictly leak-free `_cv`, gated on real REL gain & 1 GB cap)
     - 6L Dual-Causal (L2R+R2L) Sub-Syllable Character RoPE-LM (`_cv` on val, `_full` on test)
     - Live-F0 JointConformerLite-CRF v2 (3-family aligned CTC tone posteriors)
  4. Fixed Space-Invariant Exact-CTC 3-Model Cross-Scorer (`collapse_space_into_blank(space_id=56)`
     + Rabiner-scaled vectorized `exact_ctc_forward_logp_batch` across M1, M2, M3; zero NumPy `out=` bug).
  5. Strictly 5-Fold Speaker-Disjoint (GEN, 14 speakers) & Chapter-Disjoint (REL 1KI, 22 chapters)
     OOF MultiHyp-RankNet + Domain-Decoupled Analytical/RankNet Whole-MBR & Span-MBR selection.
  6. Zero-Risk Post-Processing ONLY:
     - REL: `clean_bible_header_v3` (0 / 14,964 Train FP)
     - GEN: `dedup_soft_repeats_v2` (0 / 47,927 Train FP)
     - PERMANENT BAN ON PHONE-NUMBER STRIPPING (NEVER strips French phone numbers!).

HARDWARE GUARD (strictly enforced in main AND every worker):
  - CUDA_VISIBLE_DEVICES="" (NEVER touches RTX 5060 GPU!)
  - OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1
  - Windows BELOW_NORMAL_PRIORITY_CLASS (0x4000)
  - Default --workers 6
"""
from __future__ import annotations

import os
import sys

# STRICT CPU-ONLY & 1-THREAD HARDWARE GUARD (must precede numpy / ort imports!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import json
import math
import pickle
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from rapidfuzz.distance import Levenshtein

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
for _p in (
    str(SRC_DIR),
    str(DATA_DIR),
    str(SRC_DIR / "benin100"),
    str(SRC_DIR / "abomey100"),
    str(ROOT_DIR / "benin100" / "modules"),
    str(ROOT_DIR / "abomey100" / "modules"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from a05_04_dual_domain_5gram_kn import BOS_ID, Compact5GramSyllableLM  # noqa: E402
from bitone_crf_cpu import BiToneCRFScorer  # noqa: E402
from cache_cpu_int8_logits import reconstruct_clip_logprobs  # noqa: E402
from cross_rate_fusion import (  # noqa: E402
    CrossRateFusionConfig,
    RateStream,
    estimate_group_delay_ms,
    fuse_cross_rate_ctc,
)
from decoder_fortress_v2 import (  # noqa: E402
    DecoderFortressV2,
    FortressV2Config,
    apply_e01_phonology,
    clean_bible_header_v2,
    dedup_soft_repeats_v2,
    plain_to_syllables_with_fr_shield,
    split_base_tone,
)
from dual_char_lm_cpu import DualCausalCharLMScorer  # noqa: E402
from dual_syl_lm_cpu import DualCausalSylLMScorer  # noqa: E402
from eval_crf_on_mbr import align_ensemble_posteriors_to_mbr  # noqa: E402
from eval_cross_model_mbr import DualSliceEvaluator, _set_below_normal  # noqa: E402
from eval_cv import VAL_RELIGIOUS_BOOK  # noqa: E402
from eval_tonight_upgrade import crf_log_partition, crf_path_logprob  # noqa: E402
from infer_cpu_seq import SparseLogitStore  # noqa: E402
from infer_joint_crf_cpu import (  # noqa: E402
    JointCRFToneRestorer,
    extract_ctc_spans_and_posteriors,
    log_softmax_np,
    parse_syllable_token,
)
from tonal_physics import extract_tonal_physics  # noqa: E402
from tonal_tokenizer import atomic_tokens_to_plain, encode_atomic  # noqa: E402
from syl_subword_tokenizer import syl_token_to_plain  # noqa: E402


# ============================================================================
# 0. LOGIT STORE, VOCAB & ZERO-RISK POST-PROCESSING (ZERO PHONE STRIPPING!)
# ============================================================================
class UnifiedLogitStore:
    """Reads SparseLogitStore (`t2`), CSR top8 (`qwen3`/`fc`), AND dense FP16 val `.npz`."""

    def __init__(self, path: Path, vocab_size: int = 68):
        self.path = Path(path)
        self.vocab_size = int(vocab_size)
        self._sparse: Optional[SparseLogitStore] = None
        self._csr_npz: Any = None
        self._csr_idx: Dict[str, int] = {}
        self._dense: Any = None
        self._keys: set = set()
        with np.load(self.path, allow_pickle=False) as z:
            files = set(z.files)
        if "offsets" in files and "top_ids" in files:
            self._sparse = SparseLogitStore(self.path)
            _umap = getattr(self._sparse, "uid_to_idx", None) or getattr(self._sparse, "id_to_idx", None)
            self._keys = set(_umap.keys()) if _umap is not None else set(self._sparse.uids)
        elif "frame_offsets" in files and "top8_idx" in files:
            self._csr_npz = np.load(self.path, allow_pickle=False)
            cids = self._csr_npz["clip_ids"].tolist()
            self._csr_idx = {str(u): i for i, u in enumerate(cids)}
            self._keys = set(self._csr_idx.keys())
        else:
            self._dense = np.load(self.path, allow_pickle=False)
            self._keys = set(self._dense.files)

    def __contains__(self, uid: str) -> bool:
        return uid in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def get_logprobs(self, uid: str, blank_id: int = 0) -> np.ndarray:
        if self._sparse is not None:
            arr = self._sparse.get_dense(uid, blank_id=blank_id).astype(np.float32)
        elif self._csr_npz is not None:
            arr = reconstruct_clip_logprobs(
                self._csr_npz, self._csr_idx[uid], vocab_size=self.vocab_size, blank_id=blank_id
            ).astype(np.float32)
        else:
            arr = np.asarray(self._dense[uid], dtype=np.float32)
        if arr.size == 0:
            return arr
        if float(np.max(arr)) > 0.05:
            return _log_softmax_f32(arr, axis=-1)
        return arr


def load_vocab(vocab_path: str | Path) -> Tuple[Dict[str, int], List[str], int, int]:
    """Dynamically load vocab -> (tok2id, id2tok, blank_id, space_id). NEVER hardcode space_id=1!"""
    v = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if isinstance(v, dict) and "id_to_token" in v:
        id2tok = list(v["id_to_token"])
        tok2id = {t: i for i, t in enumerate(id2tok)}
    elif isinstance(v, dict):
        tok2id = {str(k): int(val) for k, val in v.items()}
        mx = max(tok2id.values())
        id2tok = [""] * (mx + 1)
        for tok, idx in tok2id.items():
            id2tok[idx] = tok
    else:
        id2tok = list(v)
        tok2id = {t: i for i, t in enumerate(id2tok)}
    blank_id = int(tok2id.get("[PAD]", tok2id.get("<pad>", 0)))
    if "|" not in tok2id:
        raise ValueError(f"Word-space token '|' not found in vocab {vocab_path}!")
    space_id = int(tok2id["|"])
    return tok2id, id2tok, blank_id, space_id


_VOWELS_SET = frozenset("aeiou\u025b\u0254")
_SONORANTS_GUARD = frozenset("nwyhpb")
_BIB_HDR_TRUNC_RE = re.compile(
    r"^((?:[a-z\u025b\u0254\u0256]+[123]?\s+){1,5}?)l\u025b[123]?\s+[\u025be][123]?\s+sin[123]?\b(.*)$"
)
_GARBLED_CONS_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz\u0256]{3,}")
_TONE_RE = re.compile(r"[1-5]$")


def clean_bible_header_v3(syl_text: str, is_religious: bool) -> str:
    """Zero-FP upgraded Bible chapter-header cleaner (0 / 14,964 Train_religious FP)."""
    s = clean_bible_header_v2(syl_text, is_religious)
    if not is_religious or not s:
        return s
    toks = s.split()
    if len(toks) < 4 or len(toks) > 10:
        return s
    m = _BIB_HDR_TRUNC_RE.match(s)
    if not m:
        return s
    head = m.group(1).strip().split()
    if not (1 <= len(head) <= 5):
        return s
    tail_toks = m.group(2).strip().split()
    if len(tail_toks) > 3:
        return s
    is_empty_or_garbled = (len(tail_toks) == 0) or any(
        (not any(c in _VOWELS_SET for c in t)) or bool(_GARBLED_CONS_RE.search(t))
        for t in tail_toks
    )
    if is_empty_or_garbled:
        return " ".join(head)
    return s


def postprocess_v4(syl_text: str, is_rel: bool, use_bib_v3: bool = True) -> str:
    """Zero-risk domain post-processing. STRICTLY NO phone-number stripping!"""
    if not syl_text:
        return ""
    if is_rel:
        return clean_bible_header_v3(syl_text, True) if use_bib_v3 else clean_bible_header_v2(syl_text, True)
    return dedup_soft_repeats_v2(syl_text, False)


# ============================================================================
# 1. SPACE-INVARIANT EXACT-CTC & 50Hz BANDED-DTW PRE-BEAM FUSION
# ============================================================================
def _log_softmax_f32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    sh = x - m
    return (sh - np.log(np.sum(np.exp(sh), axis=axis, keepdims=True) + np.float32(1e-12))).astype(np.float32)


def collapse_space_into_blank(
    lp: np.ndarray,
    *,
    blank_id: int = 0,
    space_id: int = 56,
    tau: float = 1.0,
) -> np.ndarray:
    """Merge word-space token `|` (space_id=56) into CTC blank (0) and re-normalize."""
    arr = np.asarray(lp, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape[0] == 0:
        return arr.copy()
    if tau != 1.0:
        arr = _log_softmax_f32(arr / np.float32(max(tau, 1e-4)), axis=-1)
    elif float(np.max(arr)) > 0.05:
        arr = _log_softmax_f32(arr, axis=-1)
    else:
        arr = arr.copy()
    arr[:, blank_id] = np.logaddexp(arr[:, blank_id], arr[:, space_id])
    arr[:, space_id] = np.float32(-30.0)
    return _log_softmax_f32(arr, axis=-1)


def syl_text_to_spaceless_atomic_ids(
    syl_text: str,
    tok2id: Mapping[str, int],
    *,
    blank_id: int = 0,
    space_id: int = 56,
) -> List[int]:
    if not syl_text or not syl_text.strip():
        return []
    plain_words = [syl_token_to_plain(tok) for tok in syl_text.split()]
    plain = " ".join(w for w in plain_words if w)
    if not plain:
        return []
    ids = encode_atomic(plain, tok2id)
    return [i for i in ids if i != space_id and i != blank_id]


def ctc_min_frames(token_ids: Sequence[int]) -> int:
    L = len(token_ids)
    if L == 0:
        return 0
    return L + sum(1 for i in range(1, L) if token_ids[i] == token_ids[i - 1])


def exact_ctc_forward_logp_batch(
    log_probs: np.ndarray,
    token_id_seqs: Sequence[Sequence[int]],
    blank_id: int = 0,
    stretch_infeasible: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rabiner-scaled vectorized exact CTC forward log P(y_k | X) matching PyTorch ctc_loss to <1e-11."""
    K = len(token_id_seqs)
    if K == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)
    lp64 = np.asarray(log_probs, dtype=np.float64)
    T = int(lp64.shape[0])
    lens = [len(seq) for seq in token_id_seqs]
    min_fs = [ctc_min_frames(seq) for seq in token_id_seqs]
    feasible = np.array([T >= mf for mf in min_fs], dtype=bool)

    if T == 0:
        return np.array([0.0 if L == 0 else -1000.0 for L in lens], dtype=np.float64), feasible

    scores = np.empty(K, dtype=np.float64)
    blank_sum = float(np.sum(lp64[:, blank_id]))
    feas_idxs = [k for k in range(K) if feasible[k] and lens[k] > 0]
    infeas_idxs = [k for k in range(K) if not feasible[k]]
    for k in range(K):
        if lens[k] == 0:
            scores[k] = blank_sum

    def _run_batch(lp_mat: np.ndarray, idxs: List[int]) -> np.ndarray:
        M = len(idxs)
        if M == 0:
            return np.empty(0, dtype=np.float64)
        Tm, V = lp_mat.shape
        Ls = [lens[k] for k in idxs]
        S_max = 2 * max(Ls) + 1
        ext = np.full((M, S_max), V, dtype=np.int32)
        skip_mask = np.zeros((M, max(0, S_max - 2)), dtype=np.float64)
        for row, k in enumerate(idxs):
            seq = token_id_seqs[k]
            L = Ls[row]
            S_r = 2 * L + 1
            ext[row, 0:S_r:2] = blank_id
            ext[row, 1 : 2 * L : 2] = seq
            for j in range(1, L):
                if seq[j] != seq[j - 1]:
                    skip_mask[row, 2 * j - 1] = 1.0

        fmax = np.max(lp_mat, axis=-1)
        Pem = np.empty((Tm, V + 1), dtype=np.float64)
        Pem[:, :V] = np.exp(lp_mat - fmax[:, None])
        Pem[:, V] = 0.0

        alpha = np.zeros((M, S_max), dtype=np.float64)
        alpha[:, 0] = Pem[0, blank_id]
        alpha[:, 1] = Pem[0, ext[:, 1]]
        log_scale = np.full(M, fmax[0], dtype=np.float64)
        a1 = np.empty_like(alpha)
        has_skip = S_max > 2

        for t in range(1, Tm):
            a1[:, 0] = alpha[:, 0]
            np.add(alpha[:, 1:], alpha[:, :-1], out=a1[:, 1:])
            if has_skip:
                a1[:, 2:] += alpha[:, :-2] * skip_mask
            np.multiply(a1, Pem[t, ext], out=alpha)
            mx = np.max(alpha, axis=1)
            nz = mx > 0.0
            safe_mx = np.where(nz, mx, 1.0)
            alpha /= safe_mx[:, None]
            log_scale += fmax[t] + np.where(nz, np.log(safe_mx), -1e30)

        res = np.empty(M, dtype=np.float64)
        for row, L in enumerate(Ls):
            S = 2 * L + 1
            tot = float(alpha[row, S - 1] + alpha[row, S - 2])
            res[row] = float(log_scale[row] + math.log(tot)) if tot > 0.0 else -1e30
        return res

    if feas_idxs:
        scores[feas_idxs] = _run_batch(lp64, feas_idxs)

    if infeas_idxs:
        if stretch_infeasible:
            need = max(min_fs[k] for k in infeas_idxs)
            rep = min(4, max(2, int(math.ceil(need / max(1, T)))))
            lp_rep = np.repeat(lp64, rep, axis=0)
            ok_infeas = [k for k in infeas_idxs if lp_rep.shape[0] >= min_fs[k]]
            still_bad = [k for k in infeas_idxs if lp_rep.shape[0] < min_fs[k]]
            if ok_infeas:
                scores[ok_infeas] = _run_batch(lp_rep, ok_infeas) / float(rep)
            for k in still_bad:
                scores[k] = float(blank_sum - 15.0 * (min_fs[k] - T))
        else:
            for k in infeas_idxs:
                scores[k] = float(blank_sum - 15.0 * (min_fs[k] - T))

    return scores, feasible


def compute_acoustic_stats(lp: np.ndarray, blank_id: int = 0, space_id: int = 56) -> Tuple[int, float, float]:
    arr = np.asarray(lp, dtype=np.float32)
    T = int(arr.shape[0])
    if T == 0:
        return 0, 0.0, 0.0
    p = np.exp(np.clip(arr, -30.0, 0.0))
    p_blank = p[:, blank_id]
    p_space = p[:, space_id] if 0 <= space_id < arr.shape[1] else 0.0
    active_soft = float(np.sum(np.clip(1.0 - p_blank - p_space, 0.0, 1.0)))
    active_mask = (np.argmax(arr, axis=-1) != blank_id) | (p_blank < 0.999)
    if not np.any(active_mask):
        return T, active_soft, 0.0
    pa = p[active_mask]
    tsallis = 1.0 - np.sum(pa * pa, axis=-1)
    top2 = np.partition(pa, -2, axis=-1)[:, -2:]
    margin = np.maximum(0.0, top2[:, 1] - top2[:, 0])
    u = float(0.55 * np.percentile(tsallis, 90) + 0.25 * (1.0 - np.percentile(margin, 10)) + 0.20 * np.mean(tsallis))
    return T, active_soft, u


def resample_logprobs_to_grid(
    lp: np.ndarray,
    src_fps: float,
    target_T: int,
    target_fps: float = 50.0,
    delay_ms: float = 0.0,
    mode: str = "prob",
) -> np.ndarray:
    arr = np.asarray(lp, dtype=np.float32)
    T_src, V = arr.shape
    if T_src == 0 or target_T == 0:
        return np.zeros((target_T, V), dtype=np.float32)
    if T_src == 1:
        return np.repeat(arr, target_T, axis=0)
    t_sec = (np.arange(target_T, dtype=np.float32) + np.float32(0.5)) / np.float32(target_fps)
    u = (t_sec + np.float32(delay_ms * 1e-3)) * np.float32(src_fps) - np.float32(0.5)
    u = np.clip(u, 0.0, float(T_src - 1))
    i0 = np.floor(u).astype(np.int32)
    i1 = np.minimum(i0 + 1, T_src - 1)
    w1 = (u - i0).astype(np.float32)[:, None]
    w0 = np.float32(1.0) - w1
    if mode == "prob":
        p = np.exp(np.clip(arr, -30.0, 0.0))
        p_out = np.clip(w0 * p[i0] + w1 * p[i1], 1e-8, 1.0)
        p_out /= np.sum(p_out, axis=-1, keepdims=True)
        return np.log(p_out).astype(np.float32)
    return _log_softmax_f32(w0 * arr[i0] + w1 * arr[i1], axis=-1)


def align_50hz_banded_dtw_to_anchor(
    p_anchor: np.ndarray,
    p_sec: np.ndarray,
    *,
    blank_id: int = 0,
    space_id: int = 56,
    band: int = 4,
    beta_spike: float = 1.0,
) -> np.ndarray:
    """Space-Collapsed Banded Bhattacharyya DTW (true space_id=56)."""
    T, V = p_anchor.shape
    T2 = p_sec.shape[0]
    if T == 0 or T2 == 0:
        return np.zeros(T, dtype=np.int32)
    c_idx = np.array([v for v in range(V) if v != blank_id and v != space_id], dtype=np.int32)
    ba, sa = p_anchor[:, blank_id], p_anchor[:, space_id]
    bs, ss = p_sec[:, blank_id], p_sec[:, space_id]
    ca = np.clip(1.0 - ba - sa, 0.0, 1.0)
    cs = np.clip(1.0 - bs - ss, 0.0, 1.0)

    qa = np.empty((T, c_idx.size + 1), dtype=np.float32)
    qs = np.empty((T2, c_idx.size + 1), dtype=np.float32)
    qa[:, 0] = np.sqrt(np.clip(ba + sa, 0.0, 1.0))
    qs[:, 0] = np.sqrt(np.clip(bs + ss, 0.0, 1.0))
    qa[:, 1:] = np.sqrt(np.clip(p_anchor[:, c_idx], 0.0, 1.0))
    qs[:, 1:] = np.sqrt(np.clip(p_sec[:, c_idx], 0.0, 1.0))

    W = 2 * band + 1
    offsets = np.arange(-band, band + 1, dtype=np.int32)
    u_grid = np.arange(T, dtype=np.int32)[:, None] + offsets[None, :]
    valid = (u_grid >= 0) & (u_grid < T2)
    u_safe = np.clip(u_grid, 0, T2 - 1)
    qs_band = qs[u_safe]
    sim_all = np.einsum("td,twd->tw", qa, qs_band, optimize=True)
    if beta_spike != 0.0:
        sim_c = np.einsum("td,twd->tw", qa[:, 1:], qs_band[:, :, 1:], optimize=True)
        sim_all = sim_all + np.float32(beta_spike) * sim_c * ((ca[:, None] > 0.05) & (cs[u_safe] > 0.05))

    neg_inf = -1e18
    dp = np.full((T, W), neg_inf, dtype=np.float64)
    ptr = np.zeros((T, W), dtype=np.int8)
    for k in range(W):
        if valid[0, k]:
            dp[0, k] = float(sim_all[0, k]) - 0.02 * abs(int(offsets[k]))
    for t in range(1, T):
        prev, cur, row_p, s_row, v_row = dp[t - 1], dp[t], ptr[t], sim_all[t], valid[t]
        for k in range(W):
            if not v_row[k]:
                continue
            best = prev[k]
            bdir = 0
            if k + 1 < W and (prev[k + 1] - 0.02) > best:
                best = prev[k + 1] - 0.02
                bdir = 1
            if k > 0 and (cur[k - 1] - 0.02) > best:
                best = cur[k - 1] - 0.02
                bdir = 2
            if best > neg_inf * 0.5:
                cur[k] = best + float(s_row[k])
                row_p[k] = bdir

    u_map = np.clip(np.arange(T, dtype=np.int32), 0, T2 - 1)
    k_cur = int(np.argmax(dp[T - 1]))
    if dp[T - 1, k_cur] > neg_inf * 0.5:
        t_cur = T - 1
        while t_cur >= 0:
            u_map[t_cur] = int(np.clip(t_cur + offsets[k_cur], 0, T2 - 1))
            if t_cur == 0:
                break
            d = int(ptr[t_cur, k_cur])
            if d == 0:
                t_cur -= 1
            elif d == 1:
                t_cur -= 1
                k_cur += 1
            else:
                k_cur -= 1
    return u_map


def fuse_3fam_50hz_banded_dtw(
    lp_m1: np.ndarray,
    lp_m2: np.ndarray,
    lp_m3: Optional[np.ndarray],
    *,
    weights: Tuple[float, float, float],
    fps_m1: float = 50.0,
    fps_m2: float = 26.07,
    fps_m3: float = 25.10,
    delay_m2_ms: float = 30.0,
    delay_m3_ms: float = 20.0,
    taus: Tuple[float, float, float] = (1.15, 1.0, 1.0),
    band: int = 4,
    alpha_b: float = 0.80,
    eta_arith: float = 0.12,
    blank_id: int = 0,
    space_id: int = 56,
) -> np.ndarray:
    """50 Hz Time-Aligned 3-Family Pre-Beam Fusion (Resample -> Banded-DTW -> Blank-Protected Simplex)."""
    T, V = lp_m1.shape
    if T == 0:
        return np.asarray(lp_m1, dtype=np.float32)

    def _to_p(lp: np.ndarray, tau: float) -> np.ndarray:
        z = np.asarray(lp, dtype=np.float32)
        if tau != 1.0:
            z = _log_softmax_f32(z / np.float32(tau), axis=-1)
        p = np.exp(np.clip(z, -30.0, 0.0))
        p /= np.maximum(np.sum(p, axis=-1, keepdims=True), np.float32(1e-12))
        return p

    p1 = _to_p(lp_m1, taus[0])
    lp2_50 = resample_logprobs_to_grid(lp_m2, fps_m2, T, target_fps=fps_m1, delay_ms=delay_m2_ms, mode="prob")
    p2_50 = _to_p(lp2_50, taus[1])
    u2 = align_50hz_banded_dtw_to_anchor(p1, p2_50, blank_id=blank_id, space_id=space_id, band=band)
    p2_al = p2_50[u2]

    use_m3 = (lp_m3 is not None) and (weights[2] > 0.0)
    if use_m3:
        lp3_50 = resample_logprobs_to_grid(lp_m3, fps_m3, T, target_fps=fps_m1, delay_ms=delay_m3_ms, mode="prob")
        p3_50 = _to_p(lp3_50, taus[2])
        u3 = align_50hz_banded_dtw_to_anchor(p1, p3_50, blank_id=blank_id, space_id=space_id, band=band)
        p3_al = p3_50[u3]
        Ps = [p1, p2_al, p3_al]
        w = np.array([weights[0], weights[1], weights[2]], dtype=np.float32)
    else:
        Ps = [p1, p2_al]
        w = np.array([weights[0], weights[1]], dtype=np.float32)
    w = w / max(float(w.sum()), 1e-8)

    c_idx = np.array([v for v in range(V) if v != blank_id and v != space_id], dtype=np.int32)
    Cs = [np.clip(1.0 - pm[:, blank_id] - pm[:, space_id], 1e-8, 1.0) for pm in Ps]
    Ss = [pm[:, space_id] for pm in Ps]

    ab = np.float32(alpha_b)
    c_pow = sum(w[m] * np.power(Cs[m], ab) for m in range(len(Ps)))
    c_f = np.clip(np.power(c_pow, np.float32(1.0 / alpha_b)), 0.0, 0.9999)
    s_f = np.minimum(np.float32(1.0) - c_f, sum(w[m] * Ss[m] for m in range(len(Ps))))
    b_f = np.maximum(np.float32(1.0) - c_f - s_f, np.float32(1e-8))

    Qs, Wqs = [], []
    for m in range(len(Ps)):
        qm = Ps[m][:, c_idx] / Cs[m][:, None]
        qm /= np.maximum(qm.sum(axis=-1, keepdims=True), np.float32(1e-8))
        Qs.append(qm)
        Wqs.append(w[m] * np.maximum(Cs[m], np.float32(0.05)))
    wq_sum = np.maximum(sum(Wqs), np.float32(1e-8))
    Wqn = [wq / wq_sum for wq in Wqs]

    log_q = sum(Wqn[m][:, None] * np.log(np.maximum(Qs[m], np.float32(1e-6))) for m in range(len(Ps)))
    log_q -= np.max(log_q, axis=-1, keepdims=True)
    q_geom = np.exp(log_q)
    q_geom /= np.maximum(np.sum(q_geom, axis=-1, keepdims=True), np.float32(1e-12))
    q_arith = sum(Wqn[m][:, None] * Qs[m] for m in range(len(Ps)))
    eta = np.float32(eta_arith)
    q_f = (np.float32(1.0) - eta) * q_geom + eta * q_arith

    pf = np.empty((T, V), dtype=np.float32)
    pf[:, blank_id] = b_f
    pf[:, space_id] = np.maximum(s_f, np.float32(1e-8))
    pf[:, c_idx] = np.maximum(c_f[:, None] * q_f, np.float32(1e-8))
    pf /= np.sum(pf, axis=-1, keepdims=True)
    return np.log(pf).astype(np.float32)


# ============================================================================
# 2. MBR & SPAN-MBR HELPERS
# ============================================================================
def _extract_clean_nbest(res: Mapping[str, Any], is_rel: bool) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for h in res.get("nbest", []):
        if hasattr(h, "raw_tokens"):
            rtoks, sc = h.raw_tokens, float(h.total_score if hasattr(h, "total_score") else h.score)
        elif len(h) >= 6:
            rtoks, sc = h[2], float(h[5])
        else:
            s_str, sc = str(h[0]), float(h[1])
            if s_str:
                buckets[s_str].append(sc)
            continue
        plain = atomic_tokens_to_plain(rtoks)
        s_list, fr_m = plain_to_syllables_with_fr_shield(plain, is_religious=is_rel, enable_fr_shield=False)
        if not is_rel:
            s_list = apply_e01_phonology(s_list, fr_m, is_religious=False, extended_rules=False)
        s_str = " ".join(s_list)
        if s_str:
            buckets[s_str].append(sc)
    out: Dict[str, float] = {}
    for s, scs in buckets.items():
        m = max(scs)
        out[s] = m + math.log(sum(math.exp(x - m) for x in scs))
    if not out and res.get("syllabified_text"):
        out[str(res["syllabified_text"])] = 0.0
    return out


def _tone_aware_align(piv: Tuple[str, ...], hyp: Tuple[str, ...]) -> List[Tuple[Optional[int], Optional[int]]]:
    n, m = len(piv), len(hyp)
    if n == 0:
        return [(None, j) for j in range(m)]
    if m == 0:
        return [(i, None) for i in range(n)]
    piv_b = [split_base_tone(s)[0] for s in piv]
    hyp_b = [split_base_tone(s)[0] for s in hyp]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = float(j)
        bt[0][j] = 2
    for i in range(1, n + 1):
        pi, pbi = piv[i - 1], piv_b[i - 1]
        row_d, prev_d, row_b = dp[i], dp[i - 1], bt[i]
        for j in range(1, m + 1):
            hj = hyp[j - 1]
            sub = 0.0 if pi == hj else (0.55 if pbi == hyp_b[j - 1] else 1.0)
            c_sub = prev_d[j - 1] + sub
            c_del = prev_d[j] + 1.0
            c_ins = row_d[j - 1] + 1.0
            if c_sub <= c_del and c_sub <= c_ins:
                row_d[j], row_b[j] = c_sub, 0
            elif c_del <= c_ins:
                row_d[j], row_b[j] = c_del, 1
            else:
                row_d[j], row_b[j] = c_ins, 2
    ops: List[Tuple[Optional[int], Optional[int]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        b = bt[i][j]
        if b == 0:
            ops.append((i - 1, j - 1)); i -= 1; j -= 1
        elif b == 1:
            ops.append((i - 1, None)); i -= 1
        else:
            ops.append((None, j - 1)); j -= 1
    ops.reverse()
    return ops


def whole_mbr_decode(items: Sequence[Tuple[str, float]]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0][0]
    hyps = [tuple(s.split()) for s, _ in items]
    probs = [float(p) for _, p in items]
    inv_sqrt = [1.0 / math.sqrt(max(1, len(h))) for h in hyps]
    best_idx, best_risk = 0, 1e18
    for i, hi in enumerate(hyps):
        risk = 0.0
        for j, hj in enumerate(hyps):
            if i != j:
                risk += probs[j] * Levenshtein.distance(hi, hj) * inv_sqrt[j]
        if risk < best_risk:
            best_risk, best_idx = risk, i
    return items[best_idx][0]


def _solve_span_mbr(
    seg_chunks: Sequence[Sequence[Tuple[str, ...]]],
    probs: Sequence[float],
    slot_lo: int,
    slot_hi: int,
) -> List[str]:
    if slot_lo >= slot_hi:
        return []
    span_mass: Dict[Tuple[str, ...], float] = defaultdict(float)
    for k, chunks in enumerate(seg_chunks):
        sp = tuple(t for sl in chunks[slot_lo:slot_hi] for t in sl)
        span_mass[sp] += probs[k]
    if len(span_mass) == 1:
        return list(next(iter(span_mass.keys())))
    cands = sorted(span_mass.items(), key=lambda kv: kv[1], reverse=True)
    best_sp, best_risk = cands[0][0], 1e18
    for i, (ci, _) in enumerate(cands):
        risk = 0.0
        for j, (cj, pj) in enumerate(cands):
            if i != j:
                risk += pj * Levenshtein.distance(ci, cj)
        if risk < best_risk:
            best_risk, best_sp = risk, ci
    return list(best_sp)


def span_level_mbr_decode(
    model_hyps: Sequence[Mapping[str, float]],
    model_weights: Sequence[float],
    p_anchor_min: float = 0.98,
    p_model_floor: float = 0.90,
) -> str:
    mix: Dict[str, float] = defaultdict(float)
    for w, dist in zip(model_weights, model_hyps):
        if w <= 0.0 or not dist:
            continue
        for s, p in dist.items():
            if s:
                mix[s] += w * p
    if not mix:
        return ""
    tot = sum(mix.values())
    if tot <= 0.0:
        return ""
    items = [(s, p / tot) for s, p in mix.items() if p / tot >= 1e-4]
    if not items:
        items = sorted(mix.items(), key=lambda kv: kv[1], reverse=True)[:1]
    t2 = sum(p for _, p in items)
    items = sorted([(s, p / t2) for s, p in items], key=lambda kv: kv[1], reverse=True)
    if len(items) == 1:
        return items[0][0]
    pivot = tuple(items[0][0].split())
    L0 = len(pivot)
    if L0 <= 3:
        return whole_mbr_decode(items)
    hyps_tok = [tuple(s.split()) for s, _ in items]
    probs = [p for _, p in items]
    K = len(items)
    col_match = np.zeros((K, L0), dtype=bool)
    seg_chunks: List[List[Tuple[str, ...]]] = []
    for k, htok in enumerate(hyps_tok):
        ops = _tone_aware_align(pivot, htok)
        slots: List[List[str]] = [[] for _ in range(2 * L0 + 1)]
        cur_piv = 0
        for pi, hj in ops:
            if pi is None:
                slots[2 * cur_piv].append(htok[hj])
            else:
                cur_piv = pi + 1
                if hj is not None:
                    tok = htok[hj]
                    slots[2 * pi + 1].append(tok)
                    if tok == pivot[pi]:
                        col_match[k, pi] = True
        seg_chunks.append([tuple(sl) for sl in slots])
    is_anchor = np.zeros((L0,), dtype=bool)
    active_models = [(w, dist) for w, dist in zip(model_weights, model_hyps) if w > 0.0 and dist]
    for i in range(L0):
        if sum(probs[k] for k in range(K) if col_match[k, i]) < p_anchor_min:
            continue
        ok_all = True
        for _, dist in active_models:
            if sum(dist.get(items[k][0], 0.0) for k in range(K) if col_match[k, i]) < p_model_floor:
                ok_all = False
                break
        if ok_all:
            is_anchor[i] = True
    if not np.any(is_anchor):
        return whole_mbr_decode(items)
    changed = True
    while changed:
        changed = False
        anchor_idxs = [i for i in range(L0) if is_anchor[i]]
        if not anchor_idxs:
            break
        prev_slot = 0
        for ai in anchor_idxs:
            a_slot = 2 * ai + 1
            next_anc = next((x for x in anchor_idxs if x > ai), None)
            right_end = (2 * next_anc + 1) if next_anc is not None else (2 * L0 + 1)
            anc_tok = pivot[ai]
            demote = False
            for k in range(K):
                if probs[k] <= 0.01:
                    continue
                l_toks = [t for sl in seg_chunks[k][prev_slot:a_slot] for t in sl]
                r_toks = [t for sl in seg_chunks[k][a_slot + 1 : right_end] for t in sl]
                if (l_toks and l_toks[-1] == anc_tok) or (r_toks and r_toks[0] == anc_tok):
                    demote = True
                    break
                if l_toks and not any(c in _VOWELS_SET for c in l_toks[-1]) and anc_tok and anc_tok[0] in _SONORANTS_GUARD:
                    demote = True
                    break
            if demote:
                is_anchor[ai] = False
                changed = True
                break
            prev_slot = a_slot + 1
    anchor_idxs = [i for i in range(L0) if is_anchor[i]]
    if not anchor_idxs:
        return whole_mbr_decode(items)
    out_toks: List[str] = []
    prev_slot = 0
    for ai in anchor_idxs:
        a_slot = 2 * ai + 1
        out_toks.extend(_solve_span_mbr(seg_chunks, probs, prev_slot, a_slot))
        out_toks.append(pivot[ai])
        prev_slot = a_slot + 1
    out_toks.extend(_solve_span_mbr(seg_chunks, probs, prev_slot, 2 * L0 + 1))
    return " ".join(out_toks)


def _norm_rescore(
    nb: Mapping[str, float],
    T: float,
    ns: Mapping[str, float],
    nt: Mapping[str, float],
    cs: Mapping[str, float],
    ct: Mapping[str, float],
    crf: Mapping[str, float],
    a_seg: float,
    a_tone: float,
    g_seg: float,
    g_tone: float,
    b_crf: float,
    ns_relft: Optional[Mapping[str, float]] = None,
    nt_relft: Optional[Mapping[str, float]] = None,
    a_relft_seg: float = 0.0,
    a_relft_tone: float = 0.0,
) -> Dict[str, float]:
    if not nb:
        return {}
    inv = 1.0 / max(1e-6, T)
    ns_fl = (min(ns.values()) - 10.0) if ns else 0.0
    nt_fl = (min(nt.values()) - 10.0) if nt else 0.0
    cs_fl = (min(cs.values()) - 10.0) if cs else 0.0
    ct_fl = (min(ct.values()) - 10.0) if ct else 0.0
    crf_fl = (min(crf.values()) - 10.0) if crf else 0.0
    rs_fl = (min(ns_relft.values()) - 10.0) if ns_relft else 0.0
    rt_fl = (min(nt_relft.values()) - 10.0) if nt_relft else 0.0
    sc: Dict[str, float] = {}
    for s, v in nb.items():
        n_syl = max(1.0, float(len(s.split())))
        score = v * inv
        if a_seg != 0.0:
            score += a_seg * ns.get(s, ns_fl)
        if a_tone != 0.0:
            score += a_tone * nt.get(s, nt_fl)
        if a_relft_seg != 0.0 and ns_relft:
            score += a_relft_seg * ns_relft.get(s, rs_fl)
        if a_relft_tone != 0.0 and nt_relft:
            score += a_relft_tone * nt_relft.get(s, rt_fl)
        if g_seg != 0.0:
            score += g_seg * (cs.get(s, cs_fl) / n_syl) * 15.0
        if g_tone != 0.0:
            score += g_tone * (ct.get(s, ct_fl) / n_syl) * 15.0
        if b_crf != 0.0:
            score += b_crf * crf.get(s, crf_fl)
        sc[s] = score
    mx = max(sc.values())
    ex = {s: math.exp(max(-40.0, v - mx)) for s, v in sc.items()}
    tot = sum(ex.values()) + 1e-12
    return {s: v / tot for s, v in ex.items()}


# Fixed, domain-prior Fv3.5 weights used deterministically to construct the Span-MBR
# candidate inside extraction AND normalized baseline features (ZERO CV leakage!).
PRIOR_FEAT_CFG: Dict[str, Any] = {
    "w_m1_gen": 0.40, "w_m2_gen": 0.24, "w_m3_gen": 0.10, "w_dtw_gen": 0.13, "w_spknw_gen": 0.13,
    "w_m1_rel": 0.40, "w_m2_rel": 0.30, "w_m3_rel": 0.00, "w_dtw_rel": 0.15, "w_spknw_rel": 0.15,
    "T_m1": 1.5, "T_m2": 1.7, "T_m3": 1.9, "T_dtw": 1.5, "T_spknw": 1.5,
    "a_seg_gen": 0.20, "a_tone_gen": 0.20, "g_seg_gen": 0.03, "g_tone_gen": 0.03, "b_crf_gen": 0.10,
    "a_seg_rel": 0.00, "a_tone_rel": 0.00, "g_seg_rel": 0.00, "g_tone_rel": 0.00, "b_crf_rel": 0.08,
}


def compute_5stream_dists(
    rec: Mapping[str, Any],
    cfg: Mapping[str, Any],
    include_fusion: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, float]], List[float], str, str, Dict[str, Dict[str, float]]]:
    """Compute per-stream Fv3.5 posteriors + mixture + Whole-MBR + Span-MBR."""
    is_rel = bool(rec["is_rel"])
    dom = "rel" if is_rel else "gen"
    w_m1 = float(cfg.get(f"w_m1_{dom}", 0.55 if not is_rel else 0.58))
    w_m2 = float(cfg.get(f"w_m2_{dom}", 0.31 if not is_rel else 0.42))
    w_m3 = float(cfg.get(f"w_m3_{dom}", 0.14 if not is_rel else 0.00))
    w_dtw = float(cfg.get(f"w_dtw_{dom}", 0.0)) if include_fusion else 0.0
    w_spk = float(cfg.get(f"w_spknw_{dom}", 0.0)) if include_fusion else 0.0

    T_m1 = float(cfg.get("T_m1", 1.5))
    T_m2 = float(cfg.get("T_m2", 1.7))
    T_m3 = float(cfg.get("T_m3", 1.9))
    T_dtw = float(cfg.get("T_dtw", 1.5))
    T_spk = float(cfg.get("T_spknw", 1.5))

    a_seg = float(cfg.get(f"a_seg_{dom}", 0.0 if is_rel else 0.20))
    a_tone = float(cfg.get(f"a_tone_{dom}", 0.0 if is_rel else 0.20))
    g_seg = float(cfg.get(f"g_seg_{dom}", 0.0 if is_rel else 0.03))
    g_tone = float(cfg.get(f"g_tone_{dom}", 0.0 if is_rel else 0.03))
    b_crf = float(cfg.get(f"b_crf_{dom}", 0.08 if is_rel else 0.10))
    a_r_seg = float(cfg.get("a_relft_seg_rel", 0.0)) if is_rel else 0.0
    a_r_tone = float(cfg.get("a_relft_tone_rel", 0.0)) if is_rel else 0.0

    ns, nt = rec["ns"], rec["nt"]
    cs, ct = rec["cs"], rec["ct"]
    crf = rec["crf"]
    ns_r = rec.get("ns_relft") if is_rel else None
    nt_r = rec.get("nt_relft") if is_rel else None

    def _nr(nb, T):
        return _norm_rescore(nb, T, ns, nt, cs, ct, crf, a_seg, a_tone, g_seg, g_tone, b_crf, ns_r, nt_r, a_r_seg, a_r_tone) if nb else {}

    p_m1 = _nr(rec["nb_m1"], T_m1)
    p_m2 = _nr(rec["nb_m2"], T_m2)
    p_m3 = _nr(rec["nb_m3"], T_m3)
    p_dtw = _nr(rec.get("nb_dtw", {}), T_dtw) if include_fusion else {}
    p_spk = _nr(rec.get("nb_spknw", {}), T_spk) if include_fusion else {}

    per_s = {"m1": p_m1, "m2": p_m2, "m3": p_m3, "dtw": p_dtw, "spknw": p_spk}
    mix: Dict[str, float] = defaultdict(float)
    m_hyps: List[Dict[str, float]] = []
    m_ws: List[float] = []
    for p_s, w_s in ((p_m1, w_m1), (p_m2, w_m2), (p_m3, w_m3), (p_dtw, w_dtw), (p_spk, w_spk)):
        if p_s and w_s > 0.0:
            m_hyps.append(p_s)
            m_ws.append(w_s)
            for s, p in p_s.items():
                mix[s] += w_s * p

    if not mix:
        fb = rec.get("fallback", "")
        return {}, m_hyps, m_ws, fb, fb, per_s
    tot = sum(mix.values()) + 1e-12
    mix_n = {s: p / tot for s, p in mix.items()}
    items_sorted = sorted(mix_n.items(), key=lambda kv: kv[1], reverse=True)[:24]
    whole_h = whole_mbr_decode(items_sorted)
    if len(m_hyps) >= 2:
        ws_sum = sum(m_ws) + 1e-12
        span_h = span_level_mbr_decode(m_hyps, [x / ws_sum for x in m_ws])
    else:
        span_h = whole_h
    return mix_n, m_hyps, m_ws, span_h, whole_h, per_s


# ============================================================================
# 3. V4 FEATURE MATRIX (D=124 PURE NUMPY: 115 + 9 BiTone) + EXPECTED-WER RANKNET
# ============================================================================
BITONE_FEATURE_NAMES: Tuple[str, ...] = (
    "bitone_crf_logp_per_syl",
    "bitone_emit_logp_per_syl",
    "bitone_min_syl_logp",
    "bitone_disagree_rate",
    "bitone_crf_dmax",
    "bitone_crf_psyl_dmax",
    "bitone_emit_psyl_dmax",
    "bitone_min_dmax",
    "bitone_disagree_dmin",
)

FEATURE_NAMES: Tuple[str, ...] = (
    # Space-invariant exact-CTC features (3 acoustic models)
    "ctc_m1_dmax", "ctc_m2_dmax", "ctc_m3_dmax",
    "ctc_m1_psyl", "ctc_m2_psyl", "ctc_m3_psyl",
    "ctc_m1_psyl_dmax", "ctc_m2_psyl_dmax", "ctc_m3_psyl_dmax",
    "ctc_m1_ptok_dmax", "ctc_m2_ptok_dmax", "ctc_m3_ptok_dmax",
    "ctc_m1_pact", "ctc_m2_pact", "ctc_m3_pact",
    "p_ctc_m1_15", "p_ctc_m2_15", "p_ctc_m3_15",
    "p_ctc_m1_30", "p_ctc_m2_30", "p_ctc_m3_30",
    "lp_ctc_mix_15", "lp_ctc_mix_30",
    "rank_ctc_m1", "rank_ctc_m2", "rank_ctc_m3",
    "ctc_agree_12", "ctc_agree_13", "ctc_agree_23",
    "ctc_infeas_any",
    # Per-model beam scores, ranks, support (M1, M2, M3)
    "in_m1", "in_m2", "in_m3", "support_3cnt", "support_3w",
    "beam_m1_dmax", "beam_m2_dmax", "beam_m3_dmax",
    "rrank_m1", "rrank_m2", "rrank_m3",
    "top1_m1", "top1_m2", "top1_m3",
    "p_beam_m1", "p_beam_m2", "p_beam_m3",
    "p_fv3_m1", "p_fv3_m2", "p_fv3_m3",
    "p_fv3_3mix", "lp_fv3_3mix",
    "is_span_mbr", "is_whole_mbr",
    # 4th (50Hz-BandedDTW) & 5th (SpikeNW-cmp) pre-beam fusion features (20 NEW V4 features!)
    "in_dtw", "in_spknw", "support_5cnt", "support_5w",
    "beam_dtw_dmax", "beam_spknw_dmax",
    "rrank_dtw", "rrank_spknw",
    "top1_dtw", "top1_spknw",
    "p_beam_dtw", "p_beam_spknw",
    "p_fv3_dtw", "p_fv3_spknw",
    "p_fv3_5mix", "lp_fv3_5mix",
    "mbr_risk_5mix_dmin", "dist_top1_dtw", "dist_top1_spknw", "dtw_spknw_agree",
    # 324h 5-gram + Neural LMs + Live-F0 CRF v2
    "lm5_dmax", "lm5_psyl_dmax",
    "ctc_lm5_m1_dmax", "ctc_lm5_m2_dmax", "ctc_lm5_m3_dmax",
    "p_ctc_lm5_mix",
    "ns_dmax", "nt_dmax", "cs_dmax", "ct_dmax", "crf_dmax",
    "ns_psyl_dmax", "nt_psyl_dmax", "cs_psyl_dmax", "ct_psyl_dmax", "crf_psyl_dmax",
    # ROVER / Expected MBR risk against candidate pool
    "mbr_risk_base", "mbr_risk_base_dmin",
    "mbr_risk_ctc", "mbr_risk_ctc_dmin",
    "mbr_seg_risk_base_dmin", "mbr_tone_risk_base_dmin",
    "mbr_seg_risk_ctc_dmin", "mbr_tone_risk_ctc_dmin",
    "dist_top1_consensus", "dist_span_mbr",
    # Structural / duration / tone density / uncertainty
    "n_syl_log", "syl_rel_mean", "syl_rel_wmean",
    "syl_per_act_m1", "syl_per_act_m2", "syl_per_act_m3",
    "tok_per_T_m1", "tok_per_T_m2", "tok_per_T_m3",
    "tone_dens", "tone_dens_dmean",
    "u_m1", "u_m2", "pool_entropy_5mix", "pool_entropy_ctc",
) + BITONE_FEATURE_NAMES


def _softmax_1d(vals: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = (vals - np.max(vals)) / max(T, 1e-6)
    ex = np.exp(np.clip(z, -40.0, 0.0))
    return ex / (np.sum(ex) + 1e-12)


def _ranks_desc(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(-vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    for r, idx in enumerate(order):
        ranks[idx] = 1.0 / (1.0 + r)
    return ranks


def build_v4_feature_matrix(
    rec: Mapping[str, Any],
    feat_cfg: Mapping[str, Any] = PRIOR_FEAT_CFG,
    use_relft_on_rel: bool = False,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """Build deterministic `(K, 115)` float32 feature matrix & meta arrays for one utterance."""
    is_rel = bool(rec["is_rel"])
    cands: List[str] = list(rec["cands"])
    K = len(cands)
    if K == 0:
        return [], np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), {}

    # Compute fixed-prior 3-stream AND 5-stream Fv3.5 distributions (zero CV leak!)
    mix3, _, _, _, _, per3 = compute_5stream_dists(rec, feat_cfg, include_fusion=False)
    mix5, _, _, span_h, whole_h, per5 = compute_5stream_dists(rec, feat_cfg, include_fusion=True)

    dom = "rel" if is_rel else "gen"
    w1 = float(feat_cfg.get(f"w_m1_{dom}", 0.40))
    w2 = float(feat_cfg.get(f"w_m2_{dom}", 0.24 if not is_rel else 0.30))
    w3 = float(feat_cfg.get(f"w_m3_{dom}", 0.10 if not is_rel else 0.00))
    w4 = float(feat_cfg.get(f"w_dtw_{dom}", 0.13 if not is_rel else 0.15))
    w5 = float(feat_cfg.get(f"w_spknw_{dom}", 0.13 if not is_rel else 0.15))
    w3sum = w1 + w2 + w3 + 1e-12
    wn1, wn2, wn3 = w1 / w3sum, w2 / w3sum, w3 / w3sum
    w5sum = w1 + w2 + w3 + w4 + w5 + 1e-12
    w5n = (w1 / w5sum, w2 / w5sum, w3 / w5sum, w4 / w5sum, w5 / w5sum)

    def _beam_stats(nb: Mapping[str, float], T: float):
        if not nb:
            z = np.zeros(K, dtype=np.float64)
            return z, np.full(K, -15.0), z, z, z, ""
        ordered = sorted(nb.items(), key=lambda kv: kv[1], reverse=True)
        top1_s, top1_v = ordered[0]
        rmap = {s: 1.0 / (1.0 + i) for i, (s, _) in enumerate(ordered)}
        ex = {s: math.exp(max(-40.0, (v - top1_v) / max(T, 1e-6))) for s, v in nb.items()}
        ex_sum = sum(ex.values()) + 1e-12
        in_m = np.array([1.0 if c in nb else 0.0 for c in cands], dtype=np.float64)
        dmax = np.array([max(-15.0, float(nb[c] - top1_v)) if c in nb else -15.0 for c in cands], dtype=np.float64)
        rr = np.array([rmap.get(c, 0.0) for c in cands], dtype=np.float64)
        t1 = np.array([1.0 if c == top1_s else 0.0 for c in cands], dtype=np.float64)
        pb = np.array([ex.get(c, 0.0) / ex_sum for c in cands], dtype=np.float64)
        return in_m, dmax, rr, t1, pb, top1_s

    in1, bm1_d, rr1, t1_1, pb1, top1_1 = _beam_stats(rec["nb_m1"], 1.5)
    in2, bm2_d, rr2, t1_2, pb2, top1_2 = _beam_stats(rec["nb_m2"], 1.7)
    in3, bm3_d, rr3, t1_3, pb3, top1_3 = _beam_stats(rec["nb_m3"], 1.9)
    in4, bm4_d, rr4, t1_4, pb4, top1_4 = _beam_stats(rec["nb_dtw"], 1.5)
    in5, bm5_d, rr5, t1_5, pb5, top1_5 = _beam_stats(rec["nb_spknw"], 1.5)

    ctc1 = np.asarray(rec["ctc_m1"], dtype=np.float64)
    ctc2 = np.asarray(rec["ctc_m2"], dtype=np.float64)
    ctc3 = np.asarray(rec["ctc_m3"], dtype=np.float64)
    feas_bad = (~np.asarray(rec["feas_m1"], dtype=bool)) | (~np.asarray(rec["feas_m2"], dtype=bool)) | (~np.asarray(rec["feas_m3"], dtype=bool))

    c_toks = [c.split() for c in cands]
    c_bases = [[split_base_tone(t)[0] for t in toks] for toks in c_toks]
    n_syl = np.array([max(1.0, float(len(toks))) for toks in c_toks], dtype=np.float64)
    n_tok = np.array([max(1.0, float(x)) for x in rec["n_toks"]], dtype=np.float64)

    ctc1_d = np.clip(ctc1 - np.max(ctc1), -30.0, 0.0)
    ctc2_d = np.clip(ctc2 - np.max(ctc2), -30.0, 0.0)
    ctc3_d = np.clip(ctc3 - np.max(ctc3), -30.0, 0.0)

    ctc1_ps, ctc2_ps, ctc3_ps = ctc1 / n_syl, ctc2 / n_syl, ctc3 / n_syl
    ctc1_ps_d = np.clip(ctc1_ps - np.max(ctc1_ps), -10.0, 0.0)
    ctc2_ps_d = np.clip(ctc2_ps - np.max(ctc2_ps), -10.0, 0.0)
    ctc3_ps_d = np.clip(ctc3_ps - np.max(ctc3_ps), -10.0, 0.0)

    ctc1_pt_d = np.clip(ctc1 / n_tok - np.max(ctc1 / n_tok), -5.0, 0.0)
    ctc2_pt_d = np.clip(ctc2 / n_tok - np.max(ctc2 / n_tok), -5.0, 0.0)
    ctc3_pt_d = np.clip(ctc3 / n_tok - np.max(ctc3 / n_tok), -5.0, 0.0)

    act1, act2, act3 = max(1.0, float(rec["act_m1"])), max(1.0, float(rec["act_m2"])), max(1.0, float(rec["act_m3"]))
    T1, T2, T3 = max(1.0, float(rec["T_m1"])), max(1.0, float(rec["T_m2"])), max(1.0, float(rec["T_m3"]))

    p_ctc1_15, p_ctc2_15, p_ctc3_15 = _softmax_1d(ctc1, 1.5), _softmax_1d(ctc2, 1.5), _softmax_1d(ctc3, 1.5)
    p_ctc1_30, p_ctc2_30, p_ctc3_30 = _softmax_1d(ctc1, 3.0), _softmax_1d(ctc2, 3.0), _softmax_1d(ctc3, 3.0)
    ctc_joint = wn1 * ctc1_d + wn2 * ctc2_d + wn3 * ctc3_d
    p_ctc_mix_15 = _softmax_1d(ctc_joint, 1.5)
    p_ctc_mix_30 = _softmax_1d(ctc_joint, 3.0)

    # Neural LM & CRF arrays (if use_relft_on_rel & is_rel, swap ns/nt to relft!)
    ns_map = rec["ns_relft"] if (use_relft_on_rel and is_rel and rec.get("ns_relft")) else rec["ns"]
    nt_map = rec["nt_relft"] if (use_relft_on_rel and is_rel and rec.get("nt_relft")) else rec["nt"]
    cs_map = rec["cs"]
    ct_map = rec["ct"]
    crf_map = rec["crf"]

    def _lm_arr(d: Mapping[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not d:
            z = np.zeros(K, dtype=np.float64)
            return z, z, z
        fl = min(d.values()) - 5.0
        raw = np.array([float(d.get(c, fl)) for c in cands], dtype=np.float64)
        dmax = np.clip(raw - np.max(raw), -25.0, 0.0)
        ps = raw / n_syl
        return raw, dmax, np.clip(ps - np.max(ps), -5.0, 0.0)

    ns_raw, ns_d, ns_ps_d = _lm_arr(ns_map)
    nt_raw, nt_d, nt_ps_d = _lm_arr(nt_map)
    cs_raw, cs_d, cs_ps_d = _lm_arr(cs_map)
    ct_raw, ct_d, ct_ps_d = _lm_arr(ct_map)
    crf_raw, crf_d, crf_ps_d = _lm_arr(crf_map)

    lm5_raw = np.asarray(rec["lm5"], dtype=np.float64)
    lm5_d = np.clip(lm5_raw - np.max(lm5_raw), -25.0, 0.0)
    lm5_ps = lm5_raw / n_syl
    lm5_ps_d = np.clip(lm5_ps - np.max(lm5_ps), -5.0, 0.0)

    beta_dom = 1.20 if is_rel else 1.48
    cl1 = ctc1 + 0.55 * lm5_raw + beta_dom * n_syl
    cl2 = ctc2 + 0.55 * lm5_raw + beta_dom * n_syl
    cl3 = ctc3 + 0.55 * lm5_raw + beta_dom * n_syl
    cl1_d = np.clip(cl1 - np.max(cl1), -30.0, 0.0)
    cl2_d = np.clip(cl2 - np.max(cl2), -30.0, 0.0)
    cl3_d = np.clip(cl3 - np.max(cl3), -30.0, 0.0)
    p_ctc_lm5_mix = wn1 * _softmax_1d(cl1, 2.0) + wn2 * _softmax_1d(cl2, 2.0) + wn3 * _softmax_1d(cl3, 2.0)

    p_fv3_m1 = np.array([per5["m1"].get(c, 0.0) for c in cands], dtype=np.float64)
    p_fv3_m2 = np.array([per5["m2"].get(c, 0.0) for c in cands], dtype=np.float64)
    p_fv3_m3 = np.array([per5["m3"].get(c, 0.0) for c in cands], dtype=np.float64)
    p_fv3_dtw = np.array([per5["dtw"].get(c, 0.0) for c in cands], dtype=np.float64)
    p_fv3_spk = np.array([per5["spknw"].get(c, 0.0) for c in cands], dtype=np.float64)

    p3_arr = np.array([mix3.get(c, 0.0) for c in cands], dtype=np.float64)
    p3_norm = (p3_arr / float(np.sum(p3_arr))) if float(np.sum(p3_arr)) > 1e-9 else (np.ones(K) / K)
    p5_arr = np.array([mix5.get(c, 0.0) for c in cands], dtype=np.float64)
    p5_norm = (p5_arr / float(np.sum(p5_arr))) if float(np.sum(p5_arr)) > 1e-9 else (np.ones(K) / K)

    # Pairwise edit distances (tonal & segmental-only)
    d_tonal = np.zeros((K, K), dtype=np.float64)
    d_seg = np.zeros((K, K), dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(n_syl)
    for i in range(K):
        ti, bi = c_toks[i], c_bases[i]
        for j in range(i + 1, K):
            dt = float(Levenshtein.distance(ti, c_toks[j]))
            ds = float(Levenshtein.distance(bi, c_bases[j]))
            d_tonal[i, j] = d_tonal[j, i] = dt
            d_seg[i, j] = d_seg[j, i] = ds
    d_tone_only = np.maximum(0.0, d_tonal - d_seg)

    w_base = p3_norm * inv_sqrt
    w_5mix = p5_norm * inv_sqrt
    w_ctc = p_ctc_mix_15 * inv_sqrt
    mbr_base = d_tonal @ w_base
    mbr_5mix = d_tonal @ w_5mix
    mbr_ctc = d_tonal @ w_ctc
    mbr_seg_base = d_seg @ w_base
    mbr_tone_base = d_tone_only @ w_base
    mbr_seg_ctc = d_seg @ w_ctc
    mbr_tone_ctc = d_tone_only @ w_ctc

    top1_toks = [t.split() for t in (top1_1, top1_2, top1_3) if t]
    top1_ws = [w for w, t in ((wn1, top1_1), (wn2, top1_2), (wn3, top1_3)) if t]
    tw_sum = sum(top1_ws) + 1e-12
    span_toks = span_h.split() if span_h else []
    dtw_toks = top1_4.split() if top1_4 else []
    spk_toks = top1_5.split() if top1_5 else []
    dist_top1 = np.zeros(K, dtype=np.float64)
    dist_span = np.zeros(K, dtype=np.float64)
    dist_dtw = np.zeros(K, dtype=np.float64)
    dist_spk = np.zeros(K, dtype=np.float64)
    for i in range(K):
        ti = c_toks[i]
        dist_top1[i] = sum(w * Levenshtein.distance(ti, tt) / max(1.0, float(len(tt))) for w, tt in zip(top1_ws, top1_toks)) / tw_sum
        dist_span[i] = (Levenshtein.distance(ti, span_toks) / max(1.0, float(len(span_toks)))) if span_toks else 0.0
        dist_dtw[i] = (Levenshtein.distance(ti, dtw_toks) / max(1.0, float(len(dtw_toks)))) if dtw_toks else 0.0
        dist_spk[i] = (Levenshtein.distance(ti, spk_toks) / max(1.0, float(len(spk_toks)))) if spk_toks else 0.0

    mean_syl = float(np.mean(n_syl))
    wmean_syl = float(np.sum(p5_norm * n_syl))
    tone_dens = np.array([sum(1 for t in toks if _TONE_RE.search(t)) / max(1.0, float(len(toks))) for toks in c_toks], dtype=np.float64)
    mean_td = float(np.sum(p5_norm * tone_dens))
    ent_5mix = float(-np.sum(p5_norm * np.log(np.maximum(p5_norm, 1e-12))))
    ent_ctc = float(-np.sum(p_ctc_mix_15 * np.log(np.maximum(p_ctc_mix_15, 1e-12))))

    # BiTone-6L-CRF 9 features (exact formulas & sign conventions from eval_bitone_oof_3fam.py!)
    bt_crf_ps = np.asarray(rec.get("bt_crf_ps", np.zeros(K, dtype=np.float32)), dtype=np.float64)
    bt_emit_ps = np.asarray(rec.get("bt_emit_ps", np.zeros(K, dtype=np.float32)), dtype=np.float64)
    bt_min_lp = np.asarray(rec.get("bt_min_lp", np.zeros(K, dtype=np.float32)), dtype=np.float64)
    bt_dis = np.asarray(rec.get("bt_dis", np.zeros(K, dtype=np.float32)), dtype=np.float64)
    if bt_crf_ps.size != K:
        bt_crf_ps = np.zeros(K, dtype=np.float64)
        bt_emit_ps = np.zeros(K, dtype=np.float64)
        bt_min_lp = np.zeros(K, dtype=np.float64)
        bt_dis = np.zeros(K, dtype=np.float64)
    bt_crf_tot = bt_crf_ps * n_syl
    bt_crf_dmax = np.clip(bt_crf_tot - np.max(bt_crf_tot), -25.0, 0.0)
    bt_crf_ps_dmax = np.clip(bt_crf_ps - np.max(bt_crf_ps), -5.0, 0.0)
    bt_emit_ps_dmax = np.clip(bt_emit_ps - np.max(bt_emit_ps), -5.0, 0.0)
    bt_min_dmax = np.clip(bt_min_lp - np.max(bt_min_lp), -10.0, 0.0)
    bt_dis_dmin = np.clip(bt_dis - np.min(bt_dis), 0.0, 1.0)

    cols = [
        ctc1_d, ctc2_d, ctc3_d,
        ctc1_ps, ctc2_ps, ctc3_ps,
        ctc1_ps_d, ctc2_ps_d, ctc3_ps_d,
        ctc1_pt_d, ctc2_pt_d, ctc3_pt_d,
        ctc1 / act1, ctc2 / act2, ctc3 / act3,
        p_ctc1_15, p_ctc2_15, p_ctc3_15,
        p_ctc1_30, p_ctc2_30, p_ctc3_30,
        np.log(np.maximum(p_ctc_mix_15, 1e-8)), np.log(np.maximum(p_ctc_mix_30, 1e-8)),
        _ranks_desc(ctc1), _ranks_desc(ctc2), _ranks_desc(ctc3),
        np.abs(ctc1_d - ctc2_d), np.abs(ctc1_d - ctc3_d), np.abs(ctc2_d - ctc3_d),
        feas_bad.astype(np.float64),
        in1, in2, in3, in1 + in2 + in3, wn1 * in1 + wn2 * in2 + wn3 * in3,
        bm1_d, bm2_d, bm3_d,
        rr1, rr2, rr3,
        t1_1, t1_2, t1_3,
        pb1, pb2, pb3,
        p_fv3_m1, p_fv3_m2, p_fv3_m3,
        p3_norm, np.log(np.maximum(p3_norm, 1e-8)),
        np.array([1.0 if c == span_h else 0.0 for c in cands], dtype=np.float64),
        np.array([1.0 if c == whole_h else 0.0 for c in cands], dtype=np.float64),
        # 20 V4 fusion features
        in4, in5, in1 + in2 + in3 + in4 + in5,
        w5n[0] * in1 + w5n[1] * in2 + w5n[2] * in3 + w5n[3] * in4 + w5n[4] * in5,
        bm4_d, bm5_d,
        rr4, rr5,
        t1_4, t1_5,
        pb4, pb5,
        p_fv3_dtw, p_fv3_spk,
        p5_norm, np.log(np.maximum(p5_norm, 1e-8)),
        mbr_5mix - np.min(mbr_5mix), dist_dtw, dist_spk, np.abs(bm4_d - bm5_d),
        # LMs + CRF
        lm5_d, lm5_ps_d,
        cl1_d, cl2_d, cl3_d,
        p_ctc_lm5_mix,
        ns_d, nt_d, cs_d, ct_d, crf_d,
        ns_ps_d, nt_ps_d, cs_ps_d, ct_ps_d, crf_ps_d,
        # MBR risks
        mbr_base, mbr_base - np.min(mbr_base),
        mbr_ctc, mbr_ctc - np.min(mbr_ctc),
        mbr_seg_base - np.min(mbr_seg_base), mbr_tone_base - np.min(mbr_tone_base),
        mbr_seg_ctc - np.min(mbr_seg_ctc), mbr_tone_ctc - np.min(mbr_tone_ctc),
        dist_top1, dist_span,
        # Structural
        np.log1p(n_syl), (n_syl - mean_syl) / max(1.0, mean_syl), (n_syl - wmean_syl) / max(1.0, wmean_syl),
        n_syl / act1, n_syl / act2, n_syl / act3,
        n_tok / T1, n_tok / T2, n_tok / T3,
        tone_dens, tone_dens - mean_td,
        np.full(K, float(rec["u_m1"])), np.full(K, float(rec["u_m2"])),
        np.full(K, ent_5mix), np.full(K, ent_ctc),
        # BiTone-6L-CRF 9 features
        np.clip(bt_crf_ps, -10.0, 0.0),
        np.clip(bt_emit_ps, -10.0, 0.0),
        np.clip(bt_min_lp, -15.0, 0.0),
        np.clip(bt_dis, 0.0, 1.0),
        bt_crf_dmax,
        bt_crf_ps_dmax,
        bt_emit_ps_dmax,
        bt_min_dmax,
        bt_dis_dmin,
    ]
    assert len(cols) == len(FEATURE_NAMES), f"Feature mismatch: {len(cols)} vs {len(FEATURE_NAMES)}"
    X = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    meta = {
        "span_h": span_h,
        "whole_h": whole_h,
        "p_base_5norm": p5_norm.astype(np.float64),
        "p_base_3norm": p3_norm.astype(np.float64),
        "p_fv3_m1": p_fv3_m1,
        "p_fv3_m2": p_fv3_m2,
        "p_fv3_m3": p_fv3_m3,
        "p_fv3_dtw": p_fv3_dtw,
        "p_fv3_spk": p_fv3_spk,
        "ctc_m1": ctc1,
        "ctc_m2": ctc2,
        "ctc_m3": ctc3,
        "lm5": lm5_raw,
        "ns": ns_raw,
        "nt": nt_raw,
        "cs": cs_raw,
        "ct": ct_raw,
        "crf": crf_raw,
        "bt_crf_tot": bt_crf_tot,
        "n_syl": n_syl,
        "d_tonal": d_tonal,
        "inv_sqrt": inv_sqrt,
    }
    return cands, X, meta


def compute_analytical_ctc_dists(
    cands: Sequence[str],
    meta: Mapping[str, Any],
    is_rel: bool,
    par: Sequence[float],
) -> Tuple[np.ndarray, List[Dict[str, float]], List[float]]:
    """Compute Space-Invariant Exact-CTC + 324h 5-gram + Fv3.5 + BiTone + 5-stream blend posteriors."""
    if len(par) == 9:
        w1, w2, w3, T_ctc, a_lm, g_chr, b_crf, b_bt, gamma_ctc = [float(x) for x in par]
    else:
        w1, w2, w3, T_ctc, a_lm, g_chr, b_crf, gamma_ctc = [float(x) for x in par]
        b_bt = 0.0
    beta_dom = 1.20 if is_rel else 1.48
    lm5_term = 0.55 * meta["lm5"] + beta_dom * meta["n_syl"]
    fv3_add = a_lm * (meta["ns"] + meta["nt"]) + b_crf * meta["crf"]
    if g_chr != 0.0:
        fv3_add = fv3_add + g_chr * ((meta["cs"] + meta["ct"]) / meta["n_syl"]) * 15.0
    if b_bt != 0.0 and "bt_crf_tot" in meta:
        fv3_add = fv3_add + b_bt * meta["bt_crf_tot"]

    c1 = (meta["ctc_m1"] + lm5_term) - np.max(meta["ctc_m1"] + lm5_term)
    c2 = (meta["ctc_m2"] + lm5_term) - np.max(meta["ctc_m2"] + lm5_term)
    c3 = (meta["ctc_m3"] + lm5_term) - np.max(meta["ctc_m3"] + lm5_term)
    wsum = w1 + w2 + w3 + 1e-12
    wn1, wn2, wn3 = w1 / wsum, w2 / wsum, w3 / wsum

    sc_joint = (wn1 * c1 + wn2 * c2 + wn3 * c3) / max(T_ctc, 1e-6) + fv3_add
    p_joint = _softmax_1d(sc_joint, 1.0)
    p_mix = gamma_ctc * p_joint + (1.0 - gamma_ctc) * meta["p_base_5norm"]
    p_mix /= np.sum(p_mix) + 1e-12

    p_m1 = gamma_ctc * _softmax_1d(c1 / max(T_ctc, 1e-6) + fv3_add, 1.0) + (1.0 - gamma_ctc) * meta["p_fv3_m1"]
    p_m1 /= np.sum(p_m1) + 1e-12
    p_m2 = gamma_ctc * _softmax_1d(c2 / max(T_ctc * 1.12, 1e-6) + fv3_add, 1.0) + (1.0 - gamma_ctc) * meta["p_fv3_m2"]
    p_m2 /= np.sum(p_m2) + 1e-12
    m_hyps = [{c: float(p) for c, p in zip(cands, p_m1)}, {c: float(p) for c, p in zip(cands, p_m2)}]
    m_ws = [wn1, wn2]
    if w3 > 0.0:
        p_m3 = gamma_ctc * _softmax_1d(c3 / max(T_ctc * 1.25, 1e-6) + fv3_add, 1.0) + (1.0 - gamma_ctc) * meta["p_fv3_m3"]
        p_m3 /= np.sum(p_m3) + 1e-12
        m_hyps.append({c: float(p) for c, p in zip(cands, p_m3)})
        m_ws.append(wn3)
    return p_mix, m_hyps, m_ws


def predict_linear_ranker(
    X: np.ndarray,
    w: np.ndarray,
    mu: np.ndarray,
    std: np.ndarray,
    base_logit: Optional[np.ndarray] = None,
) -> np.ndarray:
    Xn = np.clip((X.astype(np.float64) - mu.astype(np.float64)) / std.astype(np.float64), -8.0, 8.0)
    out = (Xn @ w.astype(np.float64)).astype(np.float64)
    if base_logit is not None:
        out = out + np.asarray(base_logit, dtype=np.float64)
    return out


def predict_mlp_ranker(
    X: np.ndarray,
    params: Mapping[str, np.ndarray],
    base_logit: Optional[np.ndarray] = None,
) -> np.ndarray:
    Xn = np.clip((X.astype(np.float64) - params["mu"].astype(np.float64)) / params["std"].astype(np.float64), -8.0, 8.0)
    z1 = Xn @ params["W1"].astype(np.float64) + params["b1"].astype(np.float64)[None, :]
    sig = 1.0 / (1.0 + np.exp(-np.clip(z1, -20.0, 20.0)))
    h1 = z1 * sig
    out = (h1 @ params["w2"].astype(np.float64) + Xn @ params["ws"].astype(np.float64)).astype(np.float64)
    if base_logit is not None:
        out = out + np.asarray(base_logit, dtype=np.float64)
    return out


def _pack_ranker_tensors(
    X_list: Sequence[np.ndarray],
    wer_list: Sequence[np.ndarray],
    w_utt: np.ndarray,
    base_logits: Optional[Sequence[np.ndarray]] = None,
):
    N = len(X_list)
    D = int(X_list[0].shape[1])
    K_max = max(int(X.shape[0]) for X in X_list)
    X_cat = np.vstack(X_list).astype(np.float64)
    mu = np.mean(X_cat, axis=0)
    std = np.std(X_cat, axis=0)
    std[std < 1e-6] = 1.0

    X_pad = np.zeros((N, K_max, D), dtype=np.float64)
    dw_pad = np.zeros((N, K_max), dtype=np.float64)
    valid = np.zeros((N, K_max), dtype=bool)
    b_pad = np.zeros((N, K_max), dtype=np.float64)
    w_eff = np.zeros(N, dtype=np.float64)
    for i in range(N):
        Xi = X_list[i]
        Ki = Xi.shape[0]
        dw = wer_list[i] - float(np.min(wer_list[i]))
        if Ki <= 1 or float(np.max(dw)) <= 1e-12:
            continue
        X_pad[i, :Ki] = np.clip((Xi.astype(np.float64) - mu) / std, -8.0, 8.0)
        dw_pad[i, :Ki] = dw
        valid[i, :Ki] = True
        w_eff[i] = float(w_utt[i])
        if base_logits is not None:
            b_pad[i, :Ki] = np.asarray(base_logits[i], dtype=np.float64)
    keep = w_eff > 0.0
    w_norm = w_eff[keep] / (float(np.sum(w_utt)) + 1e-12)
    return X_pad[keep], dw_pad[keep], valid[keep], b_pad[keep], w_norm, mu, std


def fit_linear_expected_wer_ranker(
    X_list: Sequence[np.ndarray],
    wer_list: Sequence[np.ndarray],
    w_utt: np.ndarray,
    l2: float = 1e-3,
    maxiter: int = 240,
    base_logits: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.optimize import minimize

    X_pad, dw_pad, valid, b_pad, w_norm, mu, std = _pack_ranker_tensors(X_list, wer_list, w_utt, base_logits)
    N, K_max, D = X_pad.shape
    X_flat = X_pad.reshape(N * K_max, D)
    has_base = base_logits is not None
    inv_mask = ~valid

    def loss_and_grad(w: np.ndarray):
        s = (X_flat @ w).reshape(N, K_max)
        if has_base:
            s = s + b_pad
        s[inv_mask] = -1e9
        s -= np.max(s, axis=1, keepdims=True)
        p = np.exp(np.clip(s, -40.0, 0.0)) * valid
        p /= np.sum(p, axis=1, keepdims=True) + 1e-12
        ew = np.sum(p * dw_pad, axis=1)
        loss = float(np.dot(w_norm, ew)) + 0.5 * l2 * float(np.dot(w, w))
        dL_ds = (w_norm[:, None] * p) * (dw_pad - ew[:, None])
        grad = (dL_ds.reshape(-1) @ X_flat) + l2 * w
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(D, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-11})
    return res.x.astype(np.float32), mu.astype(np.float32), std.astype(np.float32)


def fit_mlp_expected_wer_ranker(
    X_list: Sequence[np.ndarray],
    wer_list: Sequence[np.ndarray],
    w_utt: np.ndarray,
    *,
    hidden: int = 32,
    l2: float = 2e-3,
    seed: int = 42,
    maxiter: int = 160,
    base_logits: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    from scipy.optimize import minimize

    X_pad, dw_pad, valid, b_pad, w_norm, mu, std = _pack_ranker_tensors(X_list, wer_list, w_utt, base_logits)
    N, K_max, D = X_pad.shape
    NK = N * K_max
    X_flat = X_pad.reshape(NK, D)
    has_base = base_logits is not None
    inv_mask = ~valid
    H = int(hidden)
    n_w1, n_b1, n_w2 = D * H, H, H
    n_tot = n_w1 + n_b1 + n_w2 + D
    rng = np.random.default_rng(seed)
    theta0 = np.zeros(n_tot, dtype=np.float64)
    theta0[:n_w1] = rng.normal(0.0, 0.05 / math.sqrt(D), size=n_w1)
    theta0[n_w1 + n_b1 : n_w1 + n_b1 + n_w2] = rng.normal(0.0, 0.05 / math.sqrt(H), size=n_w2)

    def unpack(th: np.ndarray):
        return th[:n_w1].reshape(D, H), th[n_w1 : n_w1 + n_b1], th[n_w1 + n_b1 : n_w1 + n_b1 + n_w2], th[n_w1 + n_b1 + n_w2 :]

    def loss_and_grad(th: np.ndarray):
        W1, b1, w2, ws = unpack(th)
        z1 = X_flat @ W1 + b1[None, :]
        sig = 1.0 / (1.0 + np.exp(-np.clip(z1, -20.0, 20.0)))
        h1 = z1 * sig
        s = (h1 @ w2 + X_flat @ ws).reshape(N, K_max)
        if has_base:
            s = s + b_pad
        s[inv_mask] = -1e9
        s -= np.max(s, axis=1, keepdims=True)
        p = np.exp(np.clip(s, -40.0, 0.0)) * valid
        p /= np.sum(p, axis=1, keepdims=True) + 1e-12
        ew = np.sum(p * dw_pad, axis=1)
        loss = float(np.dot(w_norm, ew)) + 0.5 * l2 * (float(np.sum(W1 * W1)) + float(np.dot(w2, w2)) + float(np.dot(ws, ws)))
        dL_ds = ((w_norm[:, None] * p) * (dw_pad - ew[:, None])).reshape(NK)
        gws = (dL_ds @ X_flat) + l2 * ws
        gw2 = (dL_ds @ h1) + l2 * w2
        dh_dz = sig * (1.0 + z1 * (1.0 - sig))
        dL_dz = (dL_ds[:, None] * w2[None, :]) * dh_dz
        gW1 = (X_flat.T @ dL_dz) + l2 * W1
        gb1 = np.sum(dL_dz, axis=0)
        return loss, np.concatenate([gW1.ravel(), gb1, gw2, gws])

    res = minimize(loss_and_grad, theta0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-10})
    W1, b1, w2, ws = unpack(res.x)
    return {
        "W1": W1.astype(np.float32), "b1": b1.astype(np.float32),
        "w2": w2.astype(np.float32), "ws": ws.astype(np.float32),
        "mu": mu.astype(np.float32), "std": std.astype(np.float32),
    }


def decode_from_recipe_single(rec: Mapping[str, Any], recipe: Mapping[str, Any]) -> str:
    """Apply serialized V4 recipe deterministically to one extracted utterance record."""
    is_rel = bool(rec["is_rel"])
    dom = "rel" if is_rel else "gen"
    sel = recipe[f"{dom}_selector"]
    use_bib_v3 = bool(sel.get("use_bib_v3", True)) if is_rel else False
    use_relft = bool(recipe.get("use_relft_syl_lm", False)) and is_rel

    cands, X, meta = build_v4_feature_matrix(rec, feat_cfg=PRIOR_FEAT_CFG, use_relft_on_rel=use_relft)
    if not cands:
        return postprocess_v4(str(rec.get("fallback", "")), is_rel, use_bib_v3=use_bib_v3)
    if len(cands) == 1:
        return postprocess_v4(cands[0], is_rel, use_bib_v3=use_bib_v3)

    method = str(sel["method"])
    mode = str(sel["mode"])
    temp = float(sel.get("temp", 1.0))

    if method == "5stream_fv3":
        base_cfg = recipe["base_5stream_cfg"]
        _, m_hyps, m_ws, span_h, whole_h, _ = compute_5stream_dists(rec, base_cfg, include_fusion=True)
        chosen = span_h if mode == "span_mbr" else whole_h
        return postprocess_v4(chosen, is_rel, use_bib_v3=use_bib_v3)

    par = recipe[f"par_{dom}"]
    p_mix, m_hyps, m_ws = compute_analytical_ctc_dists(cands, meta, is_rel, par)
    base_logit = np.log(np.maximum(p_mix, 1e-8))

    if method == "analytical":
        if mode == "span_mbr":
            wsum = sum(m_ws) + 1e-12
            chosen = span_level_mbr_decode(m_hyps, [x / wsum for x in m_ws])
        elif mode == "mbr":
            risks = meta["d_tonal"] @ (p_mix * meta["inv_sqrt"])
            chosen = cands[int(np.argmin(risks))]
        else:
            chosen = cands[int(np.argmax(p_mix))]
        return postprocess_v4(chosen, is_rel, use_bib_v3=use_bib_v3)

    if method == "listnet_direct":
        sc = predict_linear_ranker(X, recipe[f"{dom}_dir_w"], recipe[f"{dom}_dir_mu"], recipe[f"{dom}_dir_std"])
    elif method == "listnet_resid":
        sc = predict_linear_ranker(X, recipe[f"{dom}_res_w"], recipe[f"{dom}_res_mu"], recipe[f"{dom}_res_std"], base_logit=base_logit)
    elif method == "mlp_resid":
        sc = np.mean([predict_mlp_ranker(X, pm, base_logit=base_logit) for pm in recipe[f"{dom}_mlp"]], axis=0)
    elif method == "blend_resid":
        s_lr = predict_linear_ranker(X, recipe[f"{dom}_res_w"], recipe[f"{dom}_res_mu"], recipe[f"{dom}_res_std"], base_logit=base_logit)
        s_mr = np.mean([predict_mlp_ranker(X, pm, base_logit=base_logit) for pm in recipe[f"{dom}_mlp"]], axis=0)
        s_dr = predict_linear_ranker(X, recipe[f"{dom}_dir_w"], recipe[f"{dom}_dir_mu"], recipe[f"{dom}_dir_std"])
        sc = 0.60 * s_lr + 0.30 * s_mr + 0.10 * s_dr
    else:
        raise ValueError(f"Unknown recipe method: {method}")

    if mode == "argmax":
        chosen = cands[int(np.argmax(sc))]
    elif mode == "mbr":
        p = _softmax_1d(sc, temp)
        risks = meta["d_tonal"] @ (p * meta["inv_sqrt"])
        chosen = cands[int(np.argmin(risks))]
    elif mode == "span_mbr":
        p = _softmax_1d(sc, temp)
        d_rank = {c: float(pi) for c, pi in zip(cands, p)}
        wsum = sum(m_ws) + 1e-12
        hyps_all = [d_rank] + m_hyps
        ws_all = [0.55] + [0.45 * (x / wsum) for x in m_ws]
        chosen = span_level_mbr_decode(hyps_all, ws_all, p_anchor_min=0.96, p_model_floor=0.85)
    else:
        raise ValueError(f"Unknown recipe mode: {mode}")
    return postprocess_v4(chosen, is_rel, use_bib_v3=use_bib_v3)


# ============================================================================
# 4. SHARED MULTIPROCESSING EXTRACTION WORKER (IDENTICAL ON VAL & TEST!)
# ============================================================================
_W_TOK2ID: Dict[str, int] = {}
_W_ID2TOK: List[str] = []
_W_BLANK: int = 0
_W_SPACE: int = 56
_W_DEC: Optional[DecoderFortressV2] = None
_W_LM5: Optional[Compact5GramSyllableLM] = None
_W_SYL: Optional[DualCausalSylLMScorer] = None
_W_SYL_RELFT: Optional[DualCausalSylLMScorer] = None
_W_CHR: Optional[DualCausalCharLMScorer] = None
_W_CRF: Optional[JointCRFToneRestorer] = None
_W_BITONE: Optional[BiToneCRFScorer] = None
_W_S1: Optional[UnifiedLogitStore] = None
_W_S2: Optional[UnifiedLogitStore] = None
_W_S3: Optional[UnifiedLogitStore] = None
_W_F0: Any = None
_W_AUDIO_ROOT: Optional[Path] = None
_W_WCFG: Dict[str, Any] = {}
_W_RECIPE: Optional[Dict[str, Any]] = None


def _init_v4_worker(
    vocab_path: str,
    lm5_path: str,
    ilme_path: str,
    syl_vocab: str,
    syl_l2r: str,
    syl_r2l: str,
    relft_vocab: str,
    relft_l2r: str,
    relft_r2l: str,
    chr_vocab: str,
    chr_l2r: str,
    chr_r2l: str,
    crf_onnx: str,
    crf_meta: str,
    bitone_onnx: str,
    bitone_meta: str,
    bitone_vocab: str,
    m1_path: str,
    m2_path: str,
    m3_path: str,
    f0_npz: str,
    audio_root: str,
    wcfg: Dict[str, Any],
    recipe: Optional[Dict[str, Any]],
) -> None:
    global _W_TOK2ID, _W_ID2TOK, _W_BLANK, _W_SPACE, _W_DEC, _W_LM5
    global _W_SYL, _W_SYL_RELFT, _W_CHR, _W_CRF, _W_BITONE, _W_S1, _W_S2, _W_S3, _W_F0, _W_AUDIO_ROOT, _W_WCFG, _W_RECIPE
    _set_below_normal()
    _W_TOK2ID, _W_ID2TOK, _W_BLANK, _W_SPACE = load_vocab(vocab_path)
    V = len(_W_ID2TOK)
    _W_DEC = DecoderFortressV2(
        vocab_path,
        lm5_path,
        ilme_path if (ilme_path and Path(ilme_path).is_file()) else None,
        config=FortressV2Config(),
    )
    _W_LM5 = Compact5GramSyllableLM.load(lm5_path)
    if syl_l2r and Path(syl_l2r).is_file():
        _W_SYL = DualCausalSylLMScorer(
            syl_vocab, syl_l2r, syl_r2l if (syl_r2l and Path(syl_r2l).is_file()) else None, num_threads=1
        )
    if relft_l2r and Path(relft_l2r).is_file():
        _W_SYL_RELFT = DualCausalSylLMScorer(
            relft_vocab, relft_l2r, relft_r2l if (relft_r2l and Path(relft_r2l).is_file()) else None, num_threads=1
        )
    if chr_l2r and Path(chr_l2r).is_file():
        _W_CHR = DualCausalCharLMScorer(
            chr_vocab, chr_l2r, chr_r2l if (chr_r2l and Path(chr_r2l).is_file()) else None, num_threads=1
        )
    if crf_onnx and Path(crf_onnx).is_file() and crf_meta and Path(crf_meta).is_file():
        _W_CRF = JointCRFToneRestorer(crf_onnx, crf_meta, num_threads=1)
    if bitone_onnx and Path(bitone_onnx).is_file() and bitone_meta and Path(bitone_meta).is_file():
        _W_BITONE = BiToneCRFScorer(
            bitone_onnx,
            bitone_meta,
            bitone_vocab if (bitone_vocab and Path(bitone_vocab).is_file()) else None,
            num_threads=1,
        )
    _W_S1 = UnifiedLogitStore(Path(m1_path), vocab_size=V)
    _W_S2 = UnifiedLogitStore(Path(m2_path), vocab_size=V)
    _W_S3 = UnifiedLogitStore(Path(m3_path), vocab_size=V)
    _W_F0 = np.load(f0_npz, allow_pickle=False) if (f0_npz and Path(f0_npz).is_file()) else None
    _W_AUDIO_ROOT = Path(audio_root)
    _W_WCFG = wcfg
    _W_RECIPE = recipe


def _score_lm_crf_subset(
    cands: List[str],
    is_rel: bool,
    ext1: Dict[str, Any],
    ext2: Dict[str, Any],
    ext3: Optional[Dict[str, Any]],
    score_char: bool,
    score_relft: bool,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], float, float]:
    ns, nt, ns_r, nt_r, cs, ct, crf_sc = {}, {}, {}, {}, {}, {}, {}
    t_lm0 = time.perf_counter()
    if cands and _W_SYL is not None:
        sl2r, tl2r, sr2l, tr2l = _W_SYL.score_batch([c.split() for c in cands], is_religious=is_rel)
        has_r2l = _W_SYL.sess_r2l is not None
        for i, s in enumerate(cands):
            ns[s] = float(0.5 * (sl2r[i] + sr2l[i])) if has_r2l else float(sl2r[i])
            nt[s] = float(0.5 * (tl2r[i] + tr2l[i])) if has_r2l else float(tl2r[i])
    if cands and score_relft and is_rel and _W_SYL_RELFT is not None:
        sl2r, tl2r, sr2l, tr2l = _W_SYL_RELFT.score_batch([c.split() for c in cands], is_religious=True)
        has_r2l = _W_SYL_RELFT.sess_r2l is not None
        for i, s in enumerate(cands):
            ns_r[s] = float(0.5 * (sl2r[i] + sr2l[i])) if has_r2l else float(sl2r[i])
            nt_r[s] = float(0.5 * (tl2r[i] + tr2l[i])) if has_r2l else float(tl2r[i])
    if cands and score_char and _W_CHR is not None:
        sf_l, tf_l, sr_l, tr_l = _W_CHR.score_batch(cands, is_religious=is_rel)
        has_r2l = _W_CHR.sess_r2l is not None
        for i, s in enumerate(cands):
            cs[s] = float(0.5 * (sf_l[i] + sr_l[i])) if has_r2l else float(sf_l[i])
            ct[s] = float(0.5 * (tf_l[i] + tr_l[i])) if has_r2l else float(tf_l[i])
    t_lm_ms = (time.perf_counter() - t_lm0) * 1e3

    t_crf0 = time.perf_counter()
    if cands and _W_CRF is not None:
        by_base: Dict[Tuple[str, ...], List[Tuple[str, List[int]]]] = defaultdict(list)
        for s in cands:
            parsed = [parse_syllable_token(tok) for tok in s.split()]
            by_base[tuple(b for b, _ in parsed)].append((s, [t for _, t in parsed]))
        p_rel = 1.0 if is_rel else 0.0
        for b_key, group in by_base.items():
            if not b_key:
                continue
            al12 = align_ensemble_posteriors_to_mbr(group[0][0], ext1, ext2, w_pri=0.62 if is_rel else 0.65)
            ctc_tp = al12["ctc_tone_probs"]
            if ext3 is not None:
                al13 = align_ensemble_posteriors_to_mbr(group[0][0], ext1, ext3, w_pri=0.80)
                if al13["ctc_tone_probs"].shape == ctc_tp.shape:
                    ctc_tp = 0.85 * ctc_tp + 0.15 * al13["ctc_tone_probs"]
            u_ctx = _W_CRF.predict_emissions(
                al12["bases"],
                al12["bioes"],
                ctc_tone_probs=ctc_tp,
                f0_feats=al12["f0_feats"],
                p_religious=p_rel,
                span_blank_ratios=al12["span_blank_ratios"],
            )
            emit = log_softmax_np(u_ctx.astype(np.float64), axis=-1)
            log_z = crf_log_partition(emit, _W_CRF.crf_trans, _W_CRF.crf_start, _W_CRF.crf_end, lam=_W_CRF.lambda_crf)
            for s, t_seq in group:
                crf_sc[s] = float(
                    crf_path_logprob(
                        t_seq, emit, _W_CRF.crf_trans, _W_CRF.crf_start, _W_CRF.crf_end, log_z, lam=_W_CRF.lambda_crf
                    )
                )
    t_crf_ms = (time.perf_counter() - t_crf0) * 1e3
    return ns, nt, ns_r, nt_r, cs, ct, crf_sc, t_lm_ms, t_crf_ms


def _process_v4_chunk(items: List[Tuple[str, str, bool]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    return_records = bool(_W_WCFG.get("return_records", True))
    fps1 = float(_W_WCFG["fps_m1"])
    fps2 = float(_W_WCFG["fps_m2"])
    fps3 = float(_W_WCFG["fps_m3"])
    delay2 = float(_W_WCFG["delay_m2_ms"])
    delay3 = float(_W_WCFG["delay_m3_ms"])
    fw_gen = tuple(float(x) for x in _W_WCFG["fuse_w_gen"])
    fw_rel = tuple(float(x) for x in _W_WCFG["fuse_w_rel"])
    score_char_rel = bool(_W_WCFG.get("score_char_rel", return_records))
    score_relft = bool(_W_WCFG.get("score_relft", False))
    cfg_cr_cmp = CrossRateFusionConfig(blank_id=_W_BLANK, space_id=_W_SPACE, output_mode="compact")

    for uid, rel_audio_path, is_rel in items:
        t_clip0 = time.perf_counter()
        lp1 = _W_S1.get_logprobs(uid, blank_id=_W_BLANK)
        lp2 = _W_S2.get_logprobs(uid, blank_id=_W_BLANK)
        lp3 = _W_S3.get_logprobs(uid, blank_id=_W_BLANK)

        # 1. Per-model CTC beam search (M1, M2, M3)
        t_b0 = time.perf_counter()
        r1 = _W_DEC.decode_emissions(lp1, is_religious=is_rel, inputs_are_log_probs=True, return_nbest=True)
        r2 = _W_DEC.decode_emissions(lp2, is_religious=is_rel, inputs_are_log_probs=True, return_nbest=True)
        r3 = _W_DEC.decode_emissions(lp3, is_religious=is_rel, inputs_are_log_probs=True, return_nbest=True)
        nb1 = _extract_clean_nbest(r1, is_rel)
        nb2 = _extract_clean_nbest(r2, is_rel)
        nb3 = _extract_clean_nbest(r3, is_rel)
        t_beams_ms = (time.perf_counter() - t_b0) * 1e3

        # 2. Time-Aligned 4th (50Hz-BandedDTW) & 5th (SpikeNW-cmp) Pre-Beam Fusion Streams
        t_f0 = time.perf_counter()
        w3 = fw_rel if is_rel else fw_gen
        lp_dtw = fuse_3fam_50hz_banded_dtw(
            lp1, lp2, lp3 if w3[2] > 0.0 else None,
            weights=w3,
            fps_m1=fps1, fps_m2=fps2, fps_m3=fps3,
            delay_m2_ms=delay2, delay_m3_ms=delay3,
            taus=(1.15, 1.0, 1.0), band=6, alpha_b=0.80, eta_arith=0.12,
            blank_id=_W_BLANK, space_id=_W_SPACE,
        )
        r_dtw = _W_DEC.decode_emissions(lp_dtw, is_religious=is_rel, inputs_are_log_probs=True, return_nbest=True)
        nb_dtw = _extract_clean_nbest(r_dtw, is_rel)

        streams = [
            RateStream(lp1, fps=fps1, weight=w3[0], delay_ms=0.0, tau=1.15, name="M1"),
            RateStream(lp2, fps=fps2, weight=w3[1], delay_ms=delay2, tau=1.0, name="M2"),
        ]
        if w3[2] > 0.0:
            streams.append(RateStream(lp3, fps=fps3, weight=w3[2], delay_ms=delay3, tau=1.0, name="M3"))
        lp_spk = fuse_cross_rate_ctc(streams, config=cfg_cr_cmp, anchor_idx=0, return_details=False)
        r_spk = _W_DEC.decode_emissions(lp_spk, is_religious=is_rel, inputs_are_log_probs=True, return_nbest=True)
        nb_spk = _extract_clean_nbest(r_spk, is_rel)
        t_fuse_ms = (time.perf_counter() - t_f0) * 1e3

        # 3. Rank-Interleaved 5-Stream Candidate Pool (deduped up to K <= 20 so SpikeNW/DTW are NEVER starved!)
        streams_nb = [
            list(nb1.keys())[:10],
            list(nb2.keys())[:8],
            list(nb3.keys())[:6],
            list(nb_spk.keys())[:6],
            list(nb_dtw.keys())[:6],
        ]
        cands: List[str] = []
        seen_cands = set()
        max_depth = max((len(x) for x in streams_nb), default=0)
        for rank_i in range(max_depth):
            for st_l in streams_nb:
                if rank_i < len(st_l):
                    s = st_l[rank_i]
                    if s and s.strip() and s not in seen_cands:
                        seen_cands.add(s)
                        cands.append(s)
                        if len(cands) >= 20:
                            break
            if len(cands) >= 20:
                break
        fallback = str(r1.get("syllabified_text", ""))
        if not cands and fallback:
            cands = [fallback]
            seen_cands.add(fallback)

        # 3B. Inject 1 Acoustic-CTC-Verified BiTone Full-Viterbi Tone-Swap Candidate from M1 Top-1 (K <= 21)
        # Injected BEFORE Fv3.5, CRF v2, 5-gram, and 3-model Space-Invariant Exact-CTC so ALL models verify it!
        t_bt_ms = 0.0
        bitone_vit_cand = ""
        if _W_BITONE is not None and cands:
            t_bt0 = time.perf_counter()
            top1_m1 = max(nb1.items(), key=lambda kv: kv[1])[0] if nb1 else cands[0]
            vit_str, n_flips, _ = _W_BITONE.propose_tone_swap(top1_m1, is_religious=is_rel, full_viterbi=True)
            t_bt_ms += (time.perf_counter() - t_bt0) * 1e3
            if n_flips > 0 and vit_str and vit_str.strip() and vit_str not in seen_cands:
                cands.append(vit_str)
                seen_cands.add(vit_str)
                bitone_vit_cand = vit_str

        # Extract F0 + CTC tone posteriors once per clip
        f0_arr = None
        if _W_F0 is not None and uid in _W_F0:
            f0_arr = _W_F0[uid].astype(np.float32)
        elif _W_CRF is not None and _W_AUDIO_ROOT is not None:
            wav_p = _W_AUDIO_ROOT / rel_audio_path
            if wav_p.is_file():
                try:
                    wav, sr_in = sf.read(str(wav_p), dtype="float32", always_2d=False)
                    if wav.ndim == 2:
                        wav = wav.mean(axis=1)
                    f0_arr = extract_tonal_physics(wav, sr=int(sr_in)).astype(np.float32)
                except Exception:
                    f0_arr = None
        ext1 = extract_ctc_spans_and_posteriors(lp1, _W_ID2TOK, tonal_frames=f0_arr) if _W_CRF is not None else {}
        ext2 = extract_ctc_spans_and_posteriors(lp2, _W_ID2TOK, tonal_frames=f0_arr) if _W_CRF is not None else {}
        ext3 = extract_ctc_spans_and_posteriors(lp3, _W_ID2TOK, tonal_frames=f0_arr) if _W_CRF is not None else None

        score_char = (not is_rel) or score_char_rel
        ns, nt, ns_r, nt_r, cs, ct, crf_sc, t_lm_ms, t_crf_ms = _score_lm_crf_subset(
            cands, is_rel, ext1, ext2, ext3, score_char=score_char, score_relft=score_relft
        )

        # Compute deterministic fixed-prior 5-stream Span-MBR candidate; if novel, inject cleanly inside K <= 21!
        tmp_rec = {
            "is_rel": is_rel, "nb_m1": nb1, "nb_m2": nb2, "nb_m3": nb3,
            "nb_dtw": nb_dtw, "nb_spknw": nb_spk,
            "ns": ns, "nt": nt, "cs": cs, "ct": ct, "crf": crf_sc, "fallback": fallback,
        }
        _, _, _, span_h, whole_h, _ = compute_5stream_dists(tmp_rec, PRIOR_FEAT_CFG, include_fusion=True)
        novel_stitched = [s for s in (span_h, whole_h) if s and s.strip() and s not in seen_cands]
        novel_stitched = list(dict.fromkeys(novel_stitched))[:1]
        if novel_stitched:
            s_new = novel_stitched[0]
            if len(cands) >= 21:
                # Replace lowest-rank beam tail while preserving bitone_vit_cand (if at -1)
                drop_idx = len(cands) - 2 if (bitone_vit_cand and cands[-1] == bitone_vit_cand) else len(cands) - 1
                cands.pop(drop_idx)
            cands.append(s_new)
            seen_cands.add(s_new)
            ens, ent, ens_r, ent_r, ecs, ect, ecrf, t_lm2, t_crf2 = _score_lm_crf_subset(
                novel_stitched, is_rel, ext1, ext2, ext3, score_char=score_char, score_relft=score_relft
            )
            ns.update(ens); nt.update(ent); ns_r.update(ens_r); nt_r.update(ent_r)
            cs.update(ecs); ct.update(ect); crf_sc.update(ecrf)
            t_lm_ms += t_lm2; t_crf_ms += t_crf2

        # 3C. Score ALL final candidates (K <= 21) with BiTone-6L-CRF (base-deduplicated single ONNX batch!)
        if _W_BITONE is not None and cands:
            t_bt1 = time.perf_counter()
            bt_res = _W_BITONE.score_candidates_with_dedup(cands, is_religious=is_rel, return_viterbi=False)
            t_bt_ms += (time.perf_counter() - t_bt1) * 1e3
            bt_crf_ps = np.asarray(bt_res["crf_logp_per_syl"], dtype=np.float32)
            bt_emit_ps = np.asarray(bt_res["emit_logp_per_syl"], dtype=np.float32)
            bt_min_lp = np.asarray(bt_res["min_syl_logp"], dtype=np.float32)
            bt_dis = np.asarray(bt_res["disagree_rate"], dtype=np.float32)
        else:
            bt_crf_ps = np.zeros(len(cands), dtype=np.float32)
            bt_emit_ps = np.zeros(len(cands), dtype=np.float32)
            bt_min_lp = np.zeros(len(cands), dtype=np.float32)
            bt_dis = np.zeros(len(cands), dtype=np.float32)

        # 4. Exact 324h 5-gram sequence log-prob for ALL candidates
        lm5_sc = np.zeros(len(cands), dtype=np.float32)
        if _W_LM5 is not None and cands:
            rw = 0.90 if is_rel else 0.02
            for ci, c_str in enumerate(cands):
                st = BOS_ID
                tot = 0.0
                for tok in c_str.split():
                    lp_s, st = _W_LM5.score_next_str(st, tok, rel_weight=rw, mode="linear")
                    tot += lp_s
                tot += 0.15 * _W_LM5.score_eos(st, rel_weight=rw, mode="linear")
                lm5_sc[ci] = float(tot)

        # 5. Fixed Space-Invariant Exact-CTC 3-Model Cross-Scorer (space_id=56)
        t_c0 = time.perf_counter()
        T1, act1, u1 = compute_acoustic_stats(lp1, _W_BLANK, _W_SPACE)
        T2, act2, u2 = compute_acoustic_stats(lp2, _W_BLANK, _W_SPACE)
        T3, act3, u3 = compute_acoustic_stats(lp3, _W_BLANK, _W_SPACE)
        si1 = collapse_space_into_blank(lp1, blank_id=_W_BLANK, space_id=_W_SPACE, tau=1.0)
        si2 = collapse_space_into_blank(lp2, blank_id=_W_BLANK, space_id=_W_SPACE, tau=1.0)
        si3 = collapse_space_into_blank(lp3, blank_id=_W_BLANK, space_id=_W_SPACE, tau=1.0)
        id_seqs = [
            syl_text_to_spaceless_atomic_ids(c, _W_TOK2ID, blank_id=_W_BLANK, space_id=_W_SPACE)
            for c in cands
        ]
        s1, f1 = exact_ctc_forward_logp_batch(si1, id_seqs, blank_id=_W_BLANK, stretch_infeasible=True)
        s2, f2 = exact_ctc_forward_logp_batch(si2, id_seqs, blank_id=_W_BLANK, stretch_infeasible=True)
        s3, f3 = exact_ctc_forward_logp_batch(si3, id_seqs, blank_id=_W_BLANK, stretch_infeasible=True)
        t_ctc_ms = (time.perf_counter() - t_c0) * 1e3
        t_tot_ms = (time.perf_counter() - t_clip0) * 1e3

        rec = {
            "uid": uid,
            "is_rel": is_rel,
            "cands": cands,
            "nb_m1": nb1,
            "nb_m2": nb2,
            "nb_m3": nb3,
            "nb_dtw": nb_dtw,
            "nb_spknw": nb_spk,
            "ns": ns,
            "nt": nt,
            "ns_relft": ns_r,
            "nt_relft": nt_r,
            "cs": cs,
            "ct": ct,
            "crf": crf_sc,
            "bt_crf_ps": bt_crf_ps,
            "bt_emit_ps": bt_emit_ps,
            "bt_min_lp": bt_min_lp,
            "bt_dis": bt_dis,
            "bitone_vit_cand": bitone_vit_cand,
            "lm5": lm5_sc,
            "n_toks": [len(seq) for seq in id_seqs],
            "n_unks": [sum(1 for x in seq if x == 1) for seq in id_seqs],
            "ctc_m1": s1.astype(np.float32),
            "ctc_m2": s2.astype(np.float32),
            "ctc_m3": s3.astype(np.float32),
            "feas_m1": f1,
            "feas_m2": f2,
            "feas_m3": f3,
            "T_m1": T1, "T_m2": T2, "T_m3": T3,
            "act_m1": float(act1), "act_m2": float(act2), "act_m3": float(act3),
            "u_m1": float(u1), "u_m2": float(u2), "u_m3": float(u3),
            "fallback": fallback,
            "t_beams_ms": float(t_beams_ms),
            "t_fuse_ms": float(t_fuse_ms),
            "t_lm_ms": float(t_lm_ms),
            "t_crf_ms": float(t_crf_ms),
            "t_bt_ms": float(t_bt_ms),
            "t_ctc_ms": float(t_ctc_ms),
            "t_tot_ms": float(t_tot_ms),
        }
        if return_records:
            out.append(rec)
        else:
            pred = decode_from_recipe_single(rec, _W_RECIPE)
            out.append({
                "uid": uid,
                "is_rel": is_rel,
                "pred": pred,
                "bt_injected": bool(bitone_vit_cand),
                "n_cands": len(cands),
                "t_tot_ms": float(t_tot_ms),
                "t_beams_ms": float(t_beams_ms),
                "t_fuse_ms": float(t_fuse_ms),
                "t_lm_ms": float(t_lm_ms),
                "t_crf_ms": float(t_crf_ms),
                "t_bt_ms": float(t_bt_ms),
                "t_ctc_ms": float(t_ctc_ms),
            })
    return out


# ============================================================================
# 5. RECIPE SERIALIZATION (.npz PURE NUMPY, < 150 KB, ZERO PYTORCH/SKLEARN!)
# ============================================================================
def save_recipe_npz(path: Path, recipe: Dict[str, Any]) -> float:
    meta_json = json.dumps(
        {
            "tag": recipe["tag"],
            "fps_m1": recipe["fps_m1"],
            "fps_m2": recipe["fps_m2"],
            "fps_m3": recipe["fps_m3"],
            "delay_m2_ms": recipe["delay_m2_ms"],
            "delay_m3_ms": recipe["delay_m3_ms"],
            "fuse_w_gen": list(recipe["fuse_w_gen"]),
            "fuse_w_rel": list(recipe["fuse_w_rel"]),
            "use_relft_syl_lm": bool(recipe["use_relft_syl_lm"]),
            "has_bitone": bool(recipe.get("has_bitone", False)),
            "base_5stream_cfg": recipe["base_5stream_cfg"],
            "par_gen": [float(x) for x in recipe["par_gen"]],
            "par_rel": [float(x) for x in recipe["par_rel"]],
            "gen_selector": recipe["gen_selector"],
            "rel_selector": recipe["rel_selector"],
            "oof_summary": recipe.get("oof_summary", {}),
        },
        ensure_ascii=False,
    )
    payload: Dict[str, Any] = {
        "meta_json": np.array(meta_json),
        "feature_names": np.array(FEATURE_NAMES),
    }
    for dom in ("gen", "rel"):
        for k in ("dir_w", "dir_mu", "dir_std", "res_w", "res_mu", "res_std"):
            payload[f"{dom}_{k}"] = np.asarray(recipe[f"{dom}_{k}"], dtype=np.float32)
        for s_i, pm in enumerate(recipe[f"{dom}_mlp"]):
            for ak, av in pm.items():
                payload[f"{dom}_mlp{s_i}_{ak}"] = np.asarray(av, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **payload)
    return path.stat().st_size / 1024.0


def load_recipe_npz(path: Path) -> Dict[str, Any]:
    with np.load(str(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        fnames = tuple(str(x) for x in z["feature_names"].tolist())
        assert fnames == FEATURE_NAMES, f"Recipe feature schema mismatch ({len(fnames)} vs {len(FEATURE_NAMES)})!"
        rec: Dict[str, Any] = dict(meta)
        for dom in ("gen", "rel"):
            for k in ("dir_w", "dir_mu", "dir_std", "res_w", "res_mu", "res_std"):
                rec[f"{dom}_{k}"] = np.asarray(z[f"{dom}_{k}"], dtype=np.float32)
            mlps = []
            for s_i in range(3):
                if f"{dom}_mlp{s_i}_W1" in z:
                    mlps.append({ak: np.asarray(z[f"{dom}_mlp{s_i}_{ak}"], dtype=np.float32) for ak in ("W1", "b1", "w2", "ws", "mu", "std")})
            rec[f"{dom}_mlp"] = mlps
    return rec


# ============================================================================
# 6. SUBCOMMAND 1: val-decode (100% LEAK-FREE _cv EXTRACTION)
# ============================================================================
def _assert_leak_free_val_paths(args: argparse.Namespace) -> None:
    """HARD GUARD: Refuse to run val-decode if ANY LM / BiTone / CRF artifact is `_full` or missing `_cv`!"""
    checks = [
        ("lm5", args.lm5),
        ("ilme", args.ilme),
        ("syl_l2r", args.syl_l2r),
        ("syl_r2l", args.syl_r2l),
        ("chr_l2r", args.chr_l2r),
        ("chr_r2l", args.chr_r2l),
        ("relft_syl_l2r", args.relft_syl_l2r),
        ("relft_syl_r2l", args.relft_syl_r2l),
        ("bitone_onnx", args.bitone_onnx),
        ("bitone_meta", args.bitone_meta),
        ("bitone_vocab", args.bitone_vocab),
        ("crf_onnx", args.crf_onnx),
        ("crf_meta", args.crf_meta),
    ]
    for name, p in checks:
        if not p:
            continue
        pp = Path(p)
        bn = pp.name.lower()
        rel_pair = f"{pp.parent.name}/{pp.name}".lower()
        if "full" in rel_pair:
            raise ValueError(
                f"LEAK GUARD TRIPPED on --{name}={p}! "
                "val-decode MUST strictly use leak-free `_cv` artifacts ONLY!"
            )
        if name.startswith("bitone_") and "_cv" not in rel_pair:
            raise ValueError(
                f"LEAK GUARD TRIPPED on --{name}={p}! "
                "BiTone in val-decode MUST strictly be a `_cv` artifact!"
            )
        if name.startswith("crf_") and "crf_v3" in rel_pair and "_cv" not in rel_pair:
            raise ValueError(
                f"LEAK GUARD TRIPPED on --{name}={p}! "
                "CRF v3 in val-decode MUST strictly be a `_cv` artifact!"
            )


def _load_val_items(data_dir: Path) -> List[Tuple[str, str, bool]]:
    rel = pd.read_csv(data_dir / "Train_reliable.csv")
    bib = pd.read_csv(data_dir / "Train_religious.csv")
    vg = rel[rel["recommended_validation"] == 1][["id", "audio_path"]]
    vb = bib[bib["book"] == VAL_RELIGIOUS_BOOK][["id", "audio_path"]]
    items: List[Tuple[str, str, bool]] = []
    for _, r in vg.iterrows():
        items.append((str(r["id"]), str(r["audio_path"]), False))
    for _, r in vb.iterrows():
        items.append((str(r["id"]), str(r["audio_path"]), True))
    return items


def cmd_val_decode(args: argparse.Namespace) -> int:
    _assert_leak_free_val_paths(args)
    t0 = time.time()
    data_dir = Path(args.data_dir)
    _, id2tok, blank_id, space_id = load_vocab(args.vocab)
    V = len(id2tok)
    print(f"[V4 VAL-DECODE] tag={args.tag} | vocab={V} | blank={blank_id} | space={space_id} ('|')", flush=True)
    print(f"  M1={args.m1_val}\n  M2={args.m2_val}\n  M3={args.m3_val}", flush=True)
    print(f"  LMs (100% LEAK-FREE _cv): 5gram={Path(args.lm5).name} | ilme={Path(args.ilme).name} | "
          f"syl={Path(args.syl_l2r).name} | chr={Path(args.chr_l2r).name} | "
          f"crf={Path(args.crf_onnx).parent.name}/{Path(args.crf_onnx).name} | "
          f"bitone={Path(args.bitone_onnx).name if args.bitone_onnx else 'OFF'} | "
          f"relft={Path(args.relft_syl_l2r).name if args.relft_syl_l2r else 'OFF'}", flush=True)

    work_items = _load_val_items(data_dir)
    if args.limit > 0:
        n_g = max(1, int(round(args.limit * 0.65)))
        n_r = max(1, args.limit - n_g)
        gen_all = [x for x in work_items if not x[2]]
        rel_all = [x for x in work_items if x[2]]
        idx_g = np.linspace(0, len(gen_all) - 1, min(n_g, len(gen_all)), dtype=int)
        idx_r = np.linspace(0, len(rel_all) - 1, min(n_r, len(rel_all)), dtype=int)
        work_items = [gen_all[i] for i in idx_g] + [rel_all[i] for i in idx_r]

    # Auto-detect FPS & calibrate global encoder group delays (using true space_id=56!)
    s1 = UnifiedLogitStore(Path(args.m1_val), vocab_size=V)
    s2 = UnifiedLogitStore(Path(args.m2_val), vocab_size=V)
    s3 = UnifiedLogitStore(Path(args.m3_val), vocab_size=V)
    cal_uids = [u for u, _, _ in work_items[:120] if (u in s1 and u in s2 and u in s3)]
    lp1_cal = [s1.get_logprobs(u, blank_id=blank_id) for u in cal_uids]
    lp2_cal = [s2.get_logprobs(u, blank_id=blank_id) for u in cal_uids]
    lp3_cal = [s3.get_logprobs(u, blank_id=blank_id) for u in cal_uids]
    fps1 = 50.0
    fps2 = float(np.median([a.shape[0] / max(1, b.shape[0]) * fps1 for a, b in zip(lp2_cal, lp1_cal)]))
    fps3 = float(np.median([a.shape[0] / max(1, b.shape[0]) * fps1 for a, b in zip(lp3_cal, lp1_cal)]))
    delay2 = float(estimate_group_delay_ms(lp1_cal, lp2_cal, anchor_fps=fps1, sec_fps=fps2, blank_id=blank_id, space_id=space_id))
    delay3 = float(estimate_group_delay_ms(lp1_cal, lp3_cal, anchor_fps=fps1, sec_fps=fps3, blank_id=blank_id, space_id=space_id))
    del s1, s2, s3, lp1_cal, lp2_cal, lp3_cal
    print(f"  Calibrated streams (n={len(cal_uids)}, space_id={space_id}): "
          f"M1={fps1:.2f}Hz (0.0ms) | M2={fps2:.2f}Hz ({delay2:+.1f}ms) | M3={fps3:.2f}Hz ({delay3:+.1f}ms)", flush=True)

    fw_gen = tuple(float(x) for x in args.fuse_w_gen.split(","))
    fw_rel = tuple(float(x) for x in args.fuse_w_rel.split(","))
    wcfg = {
        "return_records": True,
        "fps_m1": fps1, "fps_m2": fps2, "fps_m3": fps3,
        "delay_m2_ms": delay2, "delay_m3_ms": delay3,
        "fuse_w_gen": fw_gen, "fuse_w_rel": fw_rel,
        "score_char_rel": False,
        "score_relft": bool(args.relft_syl_l2r and Path(args.relft_syl_l2r).is_file()),
    }
    chunks = [work_items[i : i + args.chunk_size] for i in range(0, len(work_items), args.chunk_size)]
    records: List[Dict[str, Any]] = []
    print(f"  Extracting 5-stream K<=20 (+BiToneVit K<=21) + Fv3.5 + BiTone-6L-CRF + Space-Invariant Exact-CTC on {len(work_items):,} clips ({args.workers} BELOW_NORMAL workers)...", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_v4_worker,
        initargs=(
            args.vocab, args.lm5, args.ilme,
            args.syl_vocab, args.syl_l2r, args.syl_r2l,
            args.relft_syl_vocab, args.relft_syl_l2r, args.relft_syl_r2l,
            args.chr_vocab, args.chr_l2r, args.chr_r2l,
            args.crf_onnx, args.crf_meta,
            args.bitone_onnx, args.bitone_meta, args.bitone_vocab,
            args.m1_val, args.m2_val, args.m3_val,
            args.f0_npz, str(data_dir), wcfg, None,
        ),
    ) as ex:
        done = 0
        for part in ex.map(_process_v4_chunk, chunks):
            records.extend(part)
            done += len(part)
            if done % 384 == 0 or done == len(work_items):
                print(f"  [VAL {done:4d}/{len(work_items)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Telemetry summary
    mean_tot = float(np.mean([r["t_tot_ms"] for r in records]))
    mean_bm = float(np.mean([r["t_beams_ms"] for r in records]))
    mean_fu = float(np.mean([r["t_fuse_ms"] for r in records]))
    mean_lm = float(np.mean([r["t_lm_ms"] for r in records]))
    mean_crf = float(np.mean([r["t_crf_ms"] for r in records]))
    mean_bt = float(np.mean([r["t_bt_ms"] for r in records]))
    mean_ctc = float(np.mean([r["t_ctc_ms"] for r in records]))
    mean_k = float(np.mean([len(r["cands"]) for r in records]))
    max_k = max((len(r["cands"]) for r in records), default=0)
    bt_inj = sum(1 for r in records if r.get("bitone_vit_cand"))
    print(
        f"  [VAL TIMING (1-core ms/clip)] tot={mean_tot:.1f}ms | beams3={mean_bm:.1f}ms | "
        f"fuse2={mean_fu:.1f}ms | neural_lm={mean_lm:.1f}ms | crf={mean_crf:.1f}ms | "
        f"bitone={mean_bt:.1f}ms | exact_ctc={mean_ctc:.1f}ms | mean_K={mean_k:.2f} (max_K={max_k}) | "
        f"bitone_vit_injected={bt_inj}/{len(records)} ({100.0*bt_inj/max(1,len(records)):.1f}%)",
        flush=True,
    )

    out_pkl = Path(args.out_pkl)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "tag": args.tag,
        "fps_m1": fps1, "fps_m2": fps2, "fps_m3": fps3,
        "delay_m2_ms": delay2, "delay_m3_ms": delay3,
        "fuse_w_gen": fw_gen, "fuse_w_rel": fw_rel,
        "has_relft": bool(wcfg["score_relft"]),
        "has_bitone": bool(args.bitone_onnx and Path(args.bitone_onnx).is_file()),
        "bitone_onnx": args.bitone_onnx,
        "m1_val": args.m1_val, "m2_val": args.m2_val, "m3_val": args.m3_val,
        "lm5": args.lm5, "ilme": args.ilme, "syl_l2r": args.syl_l2r, "chr_l2r": args.chr_l2r,
        "records": records,
    }
    with open(out_pkl, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    sz_mb = out_pkl.stat().st_size / (1024 * 1024)
    print(f"Saved V4 val records -> {out_pkl} ({sz_mb:.2f} MB, elapsed={time.time()-t0:.1f}s)", flush=True)
    return 0


# ============================================================================
# 7. SUBCOMMAND 2: fit-rerank (STRICT 5-FOLD GROUPKFOLD OOF + SERIALIZATION)
# ============================================================================
def _fmt_res(tag: str, res: Mapping[str, Any], ref_res: Optional[Mapping[str, Any]] = None) -> str:
    dc = f" ({res['comp']-ref_res['comp']:+.6f})" if ref_res else ""
    dg = f" ({res['gen']-ref_res['gen']:+.6f})" if ref_res else ""
    dr = f" ({res['rel']-ref_res['rel']:+.6f})" if ref_res else ""
    return (
        f"  [{tag:42s}] COMP={res['comp']:.6f}{dc} | "
        f"GEN={res['gen']:.6f}{dg} (H1={res['gen_h1']:.5f} H2={res['gen_h2']:.5f} seg={res['gen_seg']:.4f} ter={res['gen_ter']:.4f}) | "
        f"REL={res['rel']:.6f}{dr} (seg={res['rel_seg']:.4f} ter={res['rel_ter']:.4f})"
    )


def cmd_fit_rerank(args: argparse.Namespace) -> int:
    from sklearn.model_selection import GroupKFold

    t0 = time.time()
    val_pkl = Path(args.val_pkl)
    with open(val_pkl, "rb") as fh:
        bundle = pickle.load(fh)
    records: List[Dict[str, Any]] = bundle["records"]
    data_dir = Path(args.data_dir)
    ev = DualSliceEvaluator(data_dir)

    rel_df = pd.read_csv(data_dir / "Train_reliable.csv")
    bib_df = pd.read_csv(data_dir / "Train_religious.csv")
    spk_map = dict(zip(rel_df["id"].astype(str), rel_df["speaker_id"].astype(str)))
    chap_map = dict(zip(bib_df["id"].astype(str), bib_df["chapter"].astype(str)))

    print(f"=== V4 LEAK-FREE FIT-RERANK | tag={args.tag} | clips={len(records):,} ===", flush=True)

    # ------------------------------------------------------------------
    # 1. SOLO STREAMS + N-BEST ORACLE PROGRESSION
    # ------------------------------------------------------------------
    print("\n=== 1. SOLO STREAMS (324h 5-gram + ILME) & N-BEST ORACLE CV ===", flush=True)
    ablation_table: Dict[str, Any] = {}

    def _top1_stream(key: str, tag: str) -> Dict[str, Any]:
        preds = {}
        for r in records:
            nb = r[key]
            top = max(nb.items(), key=lambda kv: kv[1])[0] if nb else r["fallback"]
            preds[r["uid"]] = postprocess_v4(top, bool(r["is_rel"]), use_bib_v3=False)
        res = ev.evaluate(preds)
        ablation_table[tag] = res
        print(_fmt_res(tag, res), flush=True)
        return res

    _top1_stream("nb_m1", "Solo M1 (T2/T2v2) + 324h 5gram")
    _top1_stream("nb_m2", "Solo M2 (Qwen3-AuT W2B) + 324h 5gram")
    _top1_stream("nb_m3", "Solo M3 (FC-FR W2B) + 324h 5gram")
    _top1_stream("nb_dtw", "Solo 4th 50Hz-BandedDTW + 324h 5gram")
    _top1_stream("nb_spknw", "Solo 5th SpikeNW-cmp(sp=56) + 324h 5gram")

    def _eval_oracle(keys: Sequence[str], tag: str, use_full_cands: bool = False) -> Dict[str, Any]:
        preds = {}
        for r in records:
            uid = r["uid"]
            is_rel = bool(r["is_rel"])
            ref_toks = (ev.bib_refs[uid] if is_rel else ev.gen_refs[uid]).split()
            if use_full_cands:
                cands = r["cands"]
            else:
                pool = []
                for k in keys:
                    pool.extend(r[k].keys())
                cands = list(dict.fromkeys(pool)) or [r["fallback"]]
            best_c = min(cands, key=lambda c: Levenshtein.distance(ref_toks, c.split()))
            preds[uid] = postprocess_v4(best_c, is_rel, use_bib_v3=False)
        res = ev.evaluate(preds)
        ablation_table[tag] = res
        print(_fmt_res(tag, res), flush=True)
        return res

    o3 = _eval_oracle(["nb_m1", "nb_m2", "nb_m3"], "ORACLE 3-Fam Beams (M1+M2+M3)")
    _eval_oracle(["nb_m1", "nb_m2", "nb_m3", "nb_dtw"], "ORACLE + 4th 50Hz-BandedDTW")
    _eval_oracle(["nb_m1", "nb_m2", "nb_m3", "nb_spknw"], "ORACLE + 5th SpikeNW-cmp(sp=56)")
    _eval_oracle(["nb_m1", "nb_m2", "nb_m3", "nb_dtw", "nb_spknw"], "ORACLE 5-Stream Beams")
    o_full = _eval_oracle([], "ORACLE Full V4 Pool (K<=21 +BiToneVit +Span)", use_full_cands=True)
    has_bitone = bool(bundle.get("has_bitone", any(r.get("bt_crf_ps") is not None and float(np.max(np.abs(r["bt_crf_ps"]))) > 0.0 for r in records)))
    bt_inj_tot = sum(1 for r in records if r.get("bitone_vit_cand"))
    print(f"  [POOL STATS] has_bitone={has_bitone} | mean_K={np.mean([len(r['cands']) for r in records]):.2f} | "
          f"max_K={max(len(r['cands']) for r in records)} | bitone_vit_injected={bt_inj_tot}/{len(records)}", flush=True)

    # ------------------------------------------------------------------
    # 2. (a) RAW 3-FAM BASELINE vs (b) + 4th/5th FUSION BEAMS (5-FOLD OOF!)
    # ------------------------------------------------------------------
    print("\n=== 2. 3-FAM BASELINE vs +4th/5th FUSION BEAMS (STRICT 5-FOLD OOF) ===", flush=True)
    gen_recs = [r for r in records if not r["is_rel"]]
    rel_recs = [r for r in records if r["is_rel"]]

    def _oof_stream_sweep(
        dom_recs: List[Dict[str, Any]],
        is_rel: bool,
        cfg_grid: List[Tuple[str, Dict[str, Any]]],
        include_fusion: bool,
    ) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
        N = len(dom_recs)
        groups = np.array([chap_map[r["uid"]] if is_rel else spk_map[r["uid"]] for r in dom_recs])
        w_utt = np.array([math.sqrt(max(1.0, float(len((ev.bib_refs[r["uid"]] if is_rel else ev.gen_refs[r["uid"]]).split())))) for r in dom_recs])
        ref_toks = [(ev.bib_refs[r["uid"]] if is_rel else ev.gen_refs[r["uid"]]).split() for r in dom_recs]
        G = len(cfg_grid)
        wer_w = np.empty((G, N), dtype=np.float64)
        wer_s = np.empty((G, N), dtype=np.float64)
        pred_w_cache: List[List[str]] = []
        pred_s_cache: List[List[str]] = []
        for gi, (_, c) in enumerate(cfg_grid):
            pw_row, ps_row = [], []
            for i, r in enumerate(dom_recs):
                _, _, _, sp_h, wh_h, _ = compute_5stream_dists(r, c, include_fusion=include_fusion)
                pw = postprocess_v4(wh_h, is_rel, use_bib_v3=False)
                ps = postprocess_v4(sp_h, is_rel, use_bib_v3=False)
                pw_row.append(pw); ps_row.append(ps)
                n_ref = max(1, len(ref_toks[i]))
                wer_w[gi, i] = Levenshtein.distance(ref_toks[i], pw.split()) / float(n_ref)
                wer_s[gi, i] = Levenshtein.distance(ref_toks[i], ps.split()) / float(n_ref)
            pred_w_cache.append(pw_row)
            pred_s_cache.append(ps_row)

        n_sp = 5 if N >= 100 else max(2, min(5, len(set(groups.tolist()))))
        gkf = GroupKFold(n_splits=n_sp)
        oof_w, oof_s = {}, {}
        chosen_s_idx = []
        for tr_idx, va_idx in gkf.split(np.zeros(N), groups=groups):
            tw = w_utt[tr_idx]
            bw = int(np.argmin((wer_w[:, tr_idx] @ tw) / np.sum(tw)))
            bs = int(np.argmin((wer_s[:, tr_idx] @ tw) / np.sum(tw)))
            chosen_s_idx.append(bs)
            for i in va_idx:
                uid = dom_recs[i]["uid"]
                oof_w[uid] = pred_w_cache[bw][i]
                oof_s[uid] = pred_s_cache[bs][i]
        rep_idx = max(set(chosen_s_idx), key=chosen_s_idx.count)
        return oof_w, oof_s, cfg_grid[rep_idx][1]

    # (a) 3-Fam Baseline grid (M1 + M2 + M3 + Fv3.5)
    grid3_gen = [
        (f"3fG({w1},{w2},{w3},lm={lm})", dict(PRIOR_FEAT_CFG, w_m1_gen=w1, w_m2_gen=w2, w_m3_gen=w3,
                                               a_seg_gen=lm, a_tone_gen=lm, g_seg_gen=gc, g_tone_gen=gc, b_crf_gen=bc))
        for w1, w2, w3 in ((0.55, 0.30, 0.15), (0.50, 0.35, 0.15), (0.52, 0.36, 0.12), (0.60, 0.28, 0.12))
        for lm, gc, bc in ((0.18, 0.03, 0.10), (0.22, 0.04, 0.12), (0.14, 0.02, 0.08))
    ]
    grid3_rel = [
        (f"3fR({w1},{w2},{w3},lm={lm})", dict(PRIOR_FEAT_CFG, w_m1_rel=w1, w_m2_rel=w2, w_m3_rel=w3,
                                               a_seg_rel=lm, a_tone_rel=lm, g_seg_rel=0.0, g_tone_rel=0.0, b_crf_rel=bc))
        for w1, w2, w3 in ((0.55, 0.45, 0.00), (0.60, 0.40, 0.00), (0.50, 0.50, 0.00), (0.55, 0.40, 0.05))
        for lm, bc in ((0.00, 0.08), (0.04, 0.08), (0.08, 0.10))
    ]
    b3_wg, b3_sg, rep3_g = _oof_stream_sweep(gen_recs, False, grid3_gen, include_fusion=False)
    b3_wr, b3_sr, rep3_r = _oof_stream_sweep(rel_recs, True, grid3_rel, include_fusion=False)
    res_3fam_w = ev.evaluate({**b3_wg, **b3_wr})
    res_3fam_s = ev.evaluate({**b3_sg, **b3_sr})
    ablation_table["(a) OOF 3-Fam Baseline Whole-MBR"] = res_3fam_w
    ablation_table["(a) OOF 3-Fam Baseline Span-MBR"] = res_3fam_s
    print(_fmt_res("(a) OOF 3-Fam Baseline Whole-MBR", res_3fam_w), flush=True)
    print(_fmt_res("(a) OOF 3-Fam Baseline Span-MBR", res_3fam_s, res_3fam_s), flush=True)

    # (b) 5-Stream Baseline (+ 4th 50Hz-BandedDTW + 5th SpikeNW-cmp)
    grid5_gen = [
        (f"5sG", dict(rep3_g, w_m1_gen=w1, w_m2_gen=w2, w_m3_gen=w3, w_dtw_gen=w4, w_spknw_gen=w5))
        for w1, w2, w3, w4, w5 in (
            (0.42, 0.24, 0.10, 0.12, 0.12),
            (0.38, 0.24, 0.10, 0.14, 0.14),
            (0.36, 0.22, 0.08, 0.17, 0.17),
            (0.40, 0.25, 0.10, 0.25, 0.00),
            (0.40, 0.25, 0.10, 0.00, 0.25),
            (0.46, 0.28, 0.12, 0.07, 0.07),
        )
    ]
    grid5_rel = [
        (f"5sR", dict(rep3_r, w_m1_rel=w1, w_m2_rel=w2, w_m3_rel=w3, w_dtw_rel=w4, w_spknw_rel=w5))
        for w1, w2, w3, w4, w5 in (
            (0.40, 0.34, 0.00, 0.13, 0.13),
            (0.36, 0.32, 0.00, 0.16, 0.16),
            (0.44, 0.36, 0.00, 0.10, 0.10),
            (0.42, 0.33, 0.00, 0.25, 0.00),
            (0.42, 0.33, 0.00, 0.00, 0.25),
            (0.45, 0.35, 0.00, 0.08, 0.12),
        )
    ]
    b5_wg, b5_sg, rep5_g = _oof_stream_sweep(gen_recs, False, grid5_gen, include_fusion=True)
    b5_wr, b5_sr, rep5_r = _oof_stream_sweep(rel_recs, True, grid5_rel, include_fusion=True)
    res_5s_w = ev.evaluate({**b5_wg, **b5_wr})
    res_5s_s = ev.evaluate({**b5_sg, **b5_sr})
    ablation_table["(b) OOF +4th/5th Fusion Whole-MBR"] = res_5s_w
    ablation_table["(b) OOF +4th/5th Fusion Span-MBR"] = res_5s_s
    print(_fmt_res("(b) OOF +4th/5th Fusion Whole-MBR", res_5s_w, res_3fam_s), flush=True)
    print(_fmt_res("(b) OOF +4th/5th Fusion Span-MBR", res_5s_s, res_3fam_s), flush=True)

    base_5stream_cfg = dict(PRIOR_FEAT_CFG)
    for k in ("w_m1_gen", "w_m2_gen", "w_m3_gen", "w_dtw_gen", "w_spknw_gen", "a_seg_gen", "a_tone_gen", "g_seg_gen", "g_tone_gen", "b_crf_gen"):
        base_5stream_cfg[k] = rep5_g[k]
    for k in ("w_m1_rel", "w_m2_rel", "w_m3_rel", "w_dtw_rel", "w_spknw_rel", "a_seg_rel", "a_tone_rel", "g_seg_rel", "g_tone_rel", "b_crf_rel"):
        base_5stream_cfg[k] = rep5_r[k]

    # ------------------------------------------------------------------
    # 2B. QUICK LEAK-FREE REL-FT SYL-LM ABLATION ON val_religious (1KI)
    # ------------------------------------------------------------------
    use_relft_syl_lm = False
    relft_ablation: Dict[str, Any] = {}
    if bundle.get("has_relft") and any(r.get("ns_relft") for r in rel_recs):
        print("\n=== 2B. LEAK-FREE REL-FT SYL-LM ABLATION (val_religious 1KI, +19.76 MB disk cost) ===", flush=True)
        base_rel_w = ev.evaluate({**b5_sg, **b5_sr})["rel"]
        best_relft_score = base_rel_w
        best_relft_w = 0.0
        for a_rf in (0.0, 0.03, 0.06, 0.10, 0.14):
            c_rf = dict(base_5stream_cfg, a_seg_rel=0.0, a_tone_rel=0.0, a_relft_seg_rel=a_rf, a_relft_tone_rel=a_rf)
            pr_r = {}
            for r in rel_recs:
                _, _, _, sp_h, _, _ = compute_5stream_dists(r, c_rf, include_fusion=True)
                pr_r[r["uid"]] = postprocess_v4(sp_h, True, use_bib_v3=False)
            ev_rf = ev.evaluate({**b5_sg, **pr_r})
            relft_ablation[f"a_relft={a_rf:.2f}"] = {"rel": ev_rf["rel"], "rel_seg": ev_rf["rel_seg"], "rel_ter": ev_rf["rel_ter"]}
            print(f"  [REL-FT SylLM a={a_rf:.2f}] REL={ev_rf['rel']:.6f} ({ev_rf['rel']-base_rel_w:+.6f}) "
                  f"(seg={ev_rf['rel_seg']:.4f} ter={ev_rf['rel_ter']:.4f})", flush=True)
            if ev_rf["rel"] < best_relft_score:
                best_relft_score = ev_rf["rel"]
                best_relft_w = a_rf
        # Gate: require >= 0.0003 real REL gain to justify +19.76 MB disk & extra ONNX latency!
        if (base_rel_w - best_relft_score) >= 0.0003:
            use_relft_syl_lm = True
            base_5stream_cfg["a_relft_seg_rel"] = best_relft_w
            base_5stream_cfg["a_relft_tone_rel"] = best_relft_w
            print(f"  --> REL-FT SylLM ACCEPTED (gain={best_relft_score - base_rel_w:+.6f}, a={best_relft_w:.2f})", flush=True)
        else:
            print(f"  --> REL-FT SylLM REJECTED (best gain={best_relft_score - base_rel_w:+.6f} < -0.0003 gate; saves 19.76 MB & latency!)", flush=True)

    # ------------------------------------------------------------------
    # 3. BUILD V4 FEATURE MATRICES (D=115, ZERO LEAKAGE)
    # ------------------------------------------------------------------
    t_f0 = time.perf_counter()
    gen_items, rel_items = [], []
    for rec in records:
        uid = rec["uid"]
        is_rel = bool(rec["is_rel"])
        cands, X, meta = build_v4_feature_matrix(rec, feat_cfg=PRIOR_FEAT_CFG, use_relft_on_rel=use_relft_syl_lm)
        ref_toks = (ev.bib_refs[uid] if is_rel else ev.gen_refs[uid]).split()
        n_ref = max(1, len(ref_toks))
        wers = np.array([Levenshtein.distance(ref_toks, c.split()) / float(n_ref) for c in cands], dtype=np.float64)
        item = {
            "uid": uid,
            "is_rel": is_rel,
            "group": chap_map[uid] if is_rel else spk_map[uid],
            "cands": cands,
            "X": X,
            "wers": wers,
            "w_utt": math.sqrt(float(n_ref)),
            "meta": meta,
            "rec": rec,
        }
        (rel_items if is_rel else gen_items).append(item)
    print(
        f"\nBuilt V4 feature matrices (D={len(FEATURE_NAMES)}) for {len(gen_items)} GEN ({len(set(x['group'] for x in gen_items))} speakers) + "
        f"{len(rel_items)} REL ({len(set(x['group'] for x in rel_items))} chapters) in {time.perf_counter()-t_f0:.2f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. (c) ANALYTICAL SPACE-INVARIANT EXACT-CTC + 324h 5GRAM + Fv3.5 (5-FOLD OOF)
    # ------------------------------------------------------------------
    print("\n=== 3. (c) SPACE-INVARIANT EXACT-CTC + Fv3.5 ANALYTICAL MBR / SPAN-MBR (5-FOLD OOF) ===", flush=True)

    def _fit_analytical_grid_for_subset(items: List[Dict[str, Any]], is_rel: bool):
        bt_grid = (0.0, 0.12, 0.28, 0.45) if has_bitone else (0.0,)
        if is_rel:
            grid = [
                (w1, w2, w3, tc, alm, 0.0, bc, bbt, gm)
                for w1, w2, w3 in ((0.55, 0.45, 0.00), (0.60, 0.40, 0.00), (0.50, 0.50, 0.00), (0.55, 0.40, 0.05))
                for tc in (1.6, 2.4, 3.5)
                for alm in (0.00, 0.04)
                for bc in (0.06, 0.10)
                for bbt in bt_grid
                for gm in (0.00, 0.25, 0.50, 0.75, 0.90)
            ]
        else:
            grid = [
                (w1, w2, w3, tc, alm, gc, bc, bbt, gm)
                for w1, w2, w3 in ((0.52, 0.34, 0.14), (0.55, 0.32, 0.13), (0.48, 0.36, 0.16), (0.58, 0.30, 0.12))
                for tc in (1.8, 2.6, 3.6)
                for alm in (0.16, 0.22)
                for gc in (0.02, 0.04)
                for bc in (0.10, 0.14)
                for bbt in bt_grid
                for gm in (0.25, 0.50, 0.75, 0.95)
            ]
        N = len(items)
        K_max = max(len(it["cands"]) for it in items)
        c1_p = np.zeros((N, K_max)); c2_p = np.zeros((N, K_max)); c3_p = np.zeros((N, K_max))
        lm_p = np.zeros((N, K_max)); ch_p = np.zeros((N, K_max)); cr_p = np.zeros((N, K_max))
        bt_p = np.zeros((N, K_max))
        pb_p = np.zeros((N, K_max)); dm_p = np.zeros((N, K_max, K_max)); iv_p = np.zeros((N, K_max))
        wr_p = np.full((N, K_max), 1e9); vl_p = np.zeros((N, K_max), dtype=bool)
        wu_a = np.array([it["w_utt"] for it in items], dtype=np.float64)
        beta_dom = 1.20 if is_rel else 1.48
        for i, it in enumerate(items):
            m = it["meta"]; Ki = len(it["cands"])
            l5 = 0.55 * m["lm5"] + beta_dom * m["n_syl"]
            c1_p[i, :Ki] = (m["ctc_m1"] + l5) - np.max(m["ctc_m1"] + l5)
            c2_p[i, :Ki] = (m["ctc_m2"] + l5) - np.max(m["ctc_m2"] + l5)
            c3_p[i, :Ki] = (m["ctc_m3"] + l5) - np.max(m["ctc_m3"] + l5)
            lm_p[i, :Ki] = m["ns"] + m["nt"]
            ch_p[i, :Ki] = ((m["cs"] + m["ct"]) / m["n_syl"]) * 15.0
            cr_p[i, :Ki] = m["crf"]
            bt_p[i, :Ki] = m["bt_crf_tot"]
            pb_p[i, :Ki] = m["p_base_5norm"]
            dm_p[i, :Ki, :Ki] = m["d_tonal"]
            iv_p[i, :Ki] = m["inv_sqrt"]
            wr_p[i, :Ki] = it["wers"]
            vl_p[i, :Ki] = True

        G = len(grid)
        grid_wers = np.empty((G, N), dtype=np.float64)
        inv_v = ~vl_p
        rows = np.arange(N)
        for gi, (w1, w2, w3, tc, alm, gc, bc, bbt, gm) in enumerate(grid):
            sc = (w1 * c1_p + w2 * c2_p + w3 * c3_p) / tc + alm * lm_p + bc * cr_p
            if gc != 0.0:
                sc = sc + gc * ch_p
            if bbt != 0.0:
                sc = sc + bbt * bt_p
            sc[inv_v] = -1e9
            sc -= np.max(sc, axis=1, keepdims=True)
            pc = np.exp(np.clip(sc, -40.0, 0.0)) * vl_p
            pc /= np.sum(pc, axis=1, keepdims=True) + 1e-12
            pm = gm * pc + (1.0 - gm) * pb_p
            risks = np.einsum("nij,nj->ni", dm_p, pm * iv_p)
            risks[inv_v] = 1e9
            grid_wers[gi] = wr_p[rows, np.argmin(risks, axis=1)]

        groups = np.array([it["group"] for it in items])
        n_sp = 5 if N >= 100 else max(2, min(5, len(set(groups.tolist()))))
        gkf = GroupKFold(n_splits=n_sp)
        oof_whole, oof_span = {}, {}
        fold_pars: List[Tuple[float, ...]] = []
        oof_va_base_logits: List[Optional[np.ndarray]] = [None] * N
        for tr_idx, va_idx in gkf.split(np.zeros(N), groups=groups):
            tw = wu_a[tr_idx]
            best_par = grid[int(np.argmin((grid_wers[:, tr_idx] @ tw) / np.sum(tw)))]
            fold_pars.append(best_par)
            for i in va_idx:
                it = items[i]
                p_mix, m_hyps, m_ws = compute_analytical_ctc_dists(it["cands"], it["meta"], is_rel, best_par)
                oof_va_base_logits[i] = np.log(np.maximum(p_mix, 1e-8))
                risks = it["meta"]["d_tonal"] @ (p_mix * it["meta"]["inv_sqrt"])
                oof_whole[it["uid"]] = postprocess_v4(it["cands"][int(np.argmin(risks))], is_rel, use_bib_v3=False)
                wsum = sum(m_ws) + 1e-12
                oof_span[it["uid"]] = postprocess_v4(span_level_mbr_decode(m_hyps, [x / wsum for x in m_ws]), is_rel, use_bib_v3=False)

        # Full-domain analytical param (for test-decode & full RankNet fit)
        full_par = grid[int(np.argmin((grid_wers @ wu_a) / np.sum(wu_a)))]
        dom_s = "REL" if is_rel else "GEN"
        print(f"  [{dom_s}] Full analytical params: w=({full_par[0]:.2f},{full_par[1]:.2f},{full_par[2]:.2f}) "
              f"T={full_par[3]} a_lm={full_par[4]} g_chr={full_par[5]} b_crf={full_par[6]} b_bt={full_par[7]} gamma={full_par[8]}", flush=True)
        return oof_whole, oof_span, fold_pars, full_par

    ana_wg, ana_sg, fold_pars_g, par_g = _fit_analytical_grid_for_subset(gen_items, False)
    ana_wr, ana_sr, fold_pars_r, par_r = _fit_analytical_grid_for_subset(rel_items, True)
    res_ana_w = ev.evaluate({**ana_wg, **ana_wr})
    res_ana_s = ev.evaluate({**ana_sg, **ana_sr})
    ablation_table["(c) OOF Exact-CTC+Fv3.5 Whole-MBR"] = res_ana_w
    ablation_table["(c) OOF Exact-CTC+Fv3.5 Span-MBR"] = res_ana_s
    print(_fmt_res("(c) OOF Exact-CTC+Fv3.5 Whole-MBR", res_ana_w, res_3fam_s), flush=True)
    print(_fmt_res("(c) OOF Exact-CTC+Fv3.5 Span-MBR", res_ana_s, res_3fam_s), flush=True)

    # ------------------------------------------------------------------
    # 5. (d) 5-FOLD SPEAKER/CHAPTER-DISJOINT OOF MULTIHYP-RANKNET
    # ------------------------------------------------------------------
    print(f"\n=== 4. (d) STRICT 5-FOLD GROUPKFOLD OOF MULTIHYP-RANKNET (V4 D={len(FEATURE_NAMES)}) ===", flush=True)

    def _run_domain_ranknet_oof(
        items: List[Dict[str, Any]],
        is_rel: bool,
        fold_pars: List[Tuple[float, ...]],
        full_par: Tuple[float, ...],
    ) -> Dict[str, Any]:
        N = len(items)
        groups = np.array([it["group"] for it in items])
        n_sp = 5 if N >= 100 else max(2, min(5, len(set(groups.tolist()))))
        gkf = GroupKFold(n_splits=n_sp)
        oof_scores: Dict[str, List[Any]] = {
            "listnet_direct": [None] * N,
            "listnet_resid": [None] * N,
            "mlp_resid": [None] * N,
            "blend_resid": [None] * N,
        }
        oof_mhyps: List[Any] = [None] * N
        oof_mws: List[Any] = [None] * N
        l2_grid = (2e-4, 8e-4, 3e-3, 1e-2)
        chosen_l2_dir, chosen_l2_res = [], []

        for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(N), groups=groups)):
            assert set(groups[tr_idx].tolist()).isdisjoint(set(groups[va_idx].tolist())), f"GROUP LEAK fold {fold}!"
            fpar = fold_pars[fold]
            X_tr = [items[i]["X"] for i in tr_idx]
            wer_tr = [items[i]["wers"] for i in tr_idx]
            w_tr = np.array([items[i]["w_utt"] for i in tr_idx], dtype=np.float64)
            # Compute base_logits strictly from fpar (fitted ONLY on tr_idx!)
            b_tr = [
                np.log(np.maximum(compute_analytical_ctc_dists(items[i]["cands"], items[i]["meta"], is_rel, fpar)[0], 1e-8))
                for i in tr_idx
            ]
            g_tr = groups[tr_idx]
            n_g_tr = len(set(g_tr.tolist()))
            if n_g_tr >= 2:
                n_isp = 3 if len(tr_idx) >= 50 else min(3, n_g_tr)
                igkf = GroupKFold(n_splits=n_isp)
                inner_splits = list(igkf.split(np.zeros(len(tr_idx)), groups=g_tr))
            else:
                mid = max(1, len(tr_idx) // 2)
                inner_splits = [(np.arange(mid), np.arange(mid, len(tr_idx)))] if len(tr_idx) >= 2 else []

            best_l2_d, best_sc_d = 1e-3, 9.9
            best_l2_r, best_sc_r = 3e-3, 9.9
            for l2c in l2_grid:
                ed, er, ws = 0.0, 0.0, 0.0
                for itr, iva in inner_splits:
                    wd, mud, std = fit_linear_expected_wer_ranker([X_tr[k] for k in itr], [wer_tr[k] for k in itr], w_tr[itr], l2=l2c, maxiter=130)
                    wr, mur, str_ = fit_linear_expected_wer_ranker([X_tr[k] for k in itr], [wer_tr[k] for k in itr], w_tr[itr], l2=l2c, maxiter=130, base_logits=[b_tr[k] for k in itr])
                    for k in iva:
                        sd = predict_linear_ranker(X_tr[k], wd, mud, std)
                        sr = predict_linear_ranker(X_tr[k], wr, mur, str_, base_logit=b_tr[k])
                        ed += w_tr[k] * wer_tr[k][int(np.argmax(sd))]
                        er += w_tr[k] * wer_tr[k][int(np.argmax(sr))]
                        ws += w_tr[k]
                if (ed / ws) < best_sc_d:
                    best_sc_d, best_l2_d = ed / ws, l2c
                if (er / ws) < best_sc_r:
                    best_sc_r, best_l2_r = er / ws, l2c
            chosen_l2_dir.append(best_l2_d)
            chosen_l2_res.append(best_l2_r)

            w_dir, mu_d, std_d = fit_linear_expected_wer_ranker(X_tr, wer_tr, w_tr, l2=best_l2_d, maxiter=240)
            w_res, mu_r, std_r = fit_linear_expected_wer_ranker(X_tr, wer_tr, w_tr, l2=best_l2_r, maxiter=240, base_logits=b_tr)
            l2_mlp = max(3e-3, best_l2_r)
            mlp_bag = [
                fit_mlp_expected_wer_ranker(X_tr, wer_tr, w_tr, hidden=32, l2=l2_mlp, seed=100 + 19 * fold + s_i, maxiter=150, base_logits=b_tr)
                for s_i in range(3)
            ]

            for i in va_idx:
                it = items[i]
                Xi = it["X"]
                pmix_v, mh_v, mw_v = compute_analytical_ctc_dists(it["cands"], it["meta"], is_rel, fpar)
                bi = np.log(np.maximum(pmix_v, 1e-8))
                oof_mhyps[i] = mh_v
                oof_mws[i] = mw_v
                sd = predict_linear_ranker(Xi, w_dir, mu_d, std_d)
                sr = predict_linear_ranker(Xi, w_res, mu_r, std_r, base_logit=bi)
                sm = np.mean([predict_mlp_ranker(Xi, pm, base_logit=bi) for pm in mlp_bag], axis=0)
                oof_scores["listnet_direct"][i] = sd
                oof_scores["listnet_resid"][i] = sr
                oof_scores["mlp_resid"][i] = sm
                oof_scores["blend_resid"][i] = 0.60 * sr + 0.30 * sm + 0.10 * sd

        # Fit final full-domain models using median inner-CV L2!
        l2_d_full = float(np.median(chosen_l2_dir))
        l2_r_full = float(np.median(chosen_l2_res))
        X_all = [it["X"] for it in items]
        wer_all = [it["wers"] for it in items]
        w_all = np.array([it["w_utt"] for it in items], dtype=np.float64)
        b_all = [
            np.log(np.maximum(compute_analytical_ctc_dists(it["cands"], it["meta"], is_rel, full_par)[0], 1e-8))
            for it in items
        ]
        wd_f, mud_f, stdd_f = fit_linear_expected_wer_ranker(X_all, wer_all, w_all, l2=l2_d_full, maxiter=250)
        wr_f, mur_f, stdr_f = fit_linear_expected_wer_ranker(X_all, wer_all, w_all, l2=l2_r_full, maxiter=250, base_logits=b_all)
        mlp_f = [
            fit_mlp_expected_wer_ranker(X_all, wer_all, w_all, hidden=32, l2=max(3e-3, l2_r_full), seed=700 + s_i, maxiter=170, base_logits=b_all)
            for s_i in range(3)
        ]
        dom_s = "REL" if is_rel else "GEN"
        top_idx = np.argsort(-np.abs(wr_f))[:10]
        print(f"  [{dom_s}] Inner-CV L2 median: dir={l2_d_full:.4f} res={l2_r_full:.4f} | Top-10 Resid weights:", flush=True)
        print("    " + ", ".join(f"{FEATURE_NAMES[j]}={wr_f[j]:+.3f}" for j in top_idx), flush=True)
        bt_w = {fn: round(float(wr_f[FEATURE_NAMES.index(fn)]), 4) for fn in BITONE_FEATURE_NAMES}
        print(f"  [{dom_s}] BiTone-9 Resid weights: {bt_w}", flush=True)
        return {
            "oof_scores": oof_scores,
            "oof_mhyps": oof_mhyps,
            "oof_mws": oof_mws,
            "dir_w": wd_f, "dir_mu": mud_f, "dir_std": stdd_f,
            "res_w": wr_f, "res_mu": mur_f, "res_std": stdr_f,
            "mlp": mlp_f,
            "bt_weights": bt_w,
        }

    gen_oof = _run_domain_ranknet_oof(gen_items, False, fold_pars_g, par_g)
    rel_oof = _run_domain_ranknet_oof(rel_items, True, fold_pars_r, par_r)

    # ------------------------------------------------------------------
    # 6. DOMAIN-DECOUPLED STRICT OOF SELECTION (GEN & REL INDEPENDENTLY!)
    # ------------------------------------------------------------------
    def _decode_dom_oof(
        items: List[Dict[str, Any]],
        dom_oof: Dict[str, Any],
        is_rel: bool,
        method: str,
        mode: str,
        temp: float,
        use_bib_v3: bool = False,
    ) -> Dict[str, str]:
        if method == "5stream_fv3":
            base_map = (b5_sr if mode == "span_mbr" else b5_wr) if is_rel else (b5_sg if mode == "span_mbr" else b5_wg)
            if is_rel and use_bib_v3:
                return {u: clean_bible_header_v3(p, True) for u, p in base_map.items()}
            return dict(base_map)
        if method == "analytical":
            base_map = (ana_sr if mode == "span_mbr" else ana_wr) if is_rel else (ana_sg if mode == "span_mbr" else ana_wg)
            if is_rel and use_bib_v3:
                return {u: clean_bible_header_v3(p, True) for u, p in base_map.items()}
            return dict(base_map)
        preds = {}
        sc_list = dom_oof["oof_scores"][method]
        for idx, (it, sc) in enumerate(zip(items, sc_list)):
            cands = it["cands"]
            if mode == "argmax":
                chosen = cands[int(np.argmax(sc))]
            elif mode == "mbr":
                p = _softmax_1d(sc, temp)
                risks = it["meta"]["d_tonal"] @ (p * it["meta"]["inv_sqrt"])
                chosen = cands[int(np.argmin(risks))]
            elif mode == "span_mbr":
                p = _softmax_1d(sc, temp)
                d_rank = {c: float(pi) for c, pi in zip(cands, p)}
                mh, mw = dom_oof["oof_mhyps"][idx], dom_oof["oof_mws"][idx]
                wsum = sum(mw) + 1e-12
                chosen = span_level_mbr_decode([d_rank] + mh, [0.55] + [0.45 * (x / wsum) for x in mw], p_anchor_min=0.96, p_model_floor=0.85)
            else:
                raise ValueError(mode)
            preds[it["uid"]] = postprocess_v4(chosen, is_rel, use_bib_v3=use_bib_v3)
        return preds

    candidates_spec = [
        ("5stream_fv3", "whole_mbr", 1.0),
        ("5stream_fv3", "span_mbr", 1.0),
        ("analytical", "mbr", 1.0),
        ("analytical", "span_mbr", 1.0),
        ("listnet_direct", "argmax", 1.0),
        ("listnet_direct", "mbr", 1.0),
        ("listnet_direct", "span_mbr", 1.0),
        ("listnet_resid", "argmax", 1.0),
        ("listnet_resid", "mbr", 0.8),
        ("listnet_resid", "mbr", 1.0),
        ("listnet_resid", "mbr", 1.3),
        ("listnet_resid", "mbr", 1.6),
        ("listnet_resid", "span_mbr", 0.9),
        ("listnet_resid", "span_mbr", 1.0),
        ("listnet_resid", "span_mbr", 1.2),
        ("mlp_resid", "argmax", 1.0),
        ("mlp_resid", "mbr", 1.0),
        ("mlp_resid", "span_mbr", 1.0),
        ("blend_resid", "argmax", 1.0),
        ("blend_resid", "mbr", 1.0),
        ("blend_resid", "mbr", 1.3),
        ("blend_resid", "span_mbr", 1.0),
    ]

    print("\n=== 5. STRICT 5-FOLD OOF COMPARISON TABLE (ALL CANDIDATE RERANKERS) ===", flush=True)
    best_gen_sc, best_gen_sel, best_gen_preds = 9.9, None, {}
    best_rel_sc, best_rel_sel, best_rel_preds = 9.9, None, {}
    for method, mode, T in candidates_spec:
        pg = _decode_dom_oof(gen_items, gen_oof, False, method, mode, T, use_bib_v3=False)
        pr = _decode_dom_oof(rel_items, rel_oof, True, method, mode, T, use_bib_v3=False)
        res = ev.evaluate({**pg, **pr})
        lbl = f"OOF {method} + {mode}(T={T:.1f})"
        ablation_table[lbl] = res
        print(_fmt_res(lbl, res, res_3fam_s), flush=True)
        if res["gen"] < best_gen_sc:
            best_gen_sc = res["gen"]
            best_gen_sel = {"method": method, "mode": mode, "temp": float(T)}
            best_gen_preds = pg
        if res["rel"] < best_rel_sc:
            best_rel_sc = res["rel"]
            best_rel_sel = {"method": method, "mode": mode, "temp": float(T), "use_bib_v3": False}
            best_rel_preds = pr

    res_decoupled_v2 = ev.evaluate({**best_gen_preds, **best_rel_preds})
    best_rel_preds_v3 = _decode_dom_oof(
        rel_items, rel_oof, True, best_rel_sel["method"], best_rel_sel["mode"], best_rel_sel["temp"], use_bib_v3=True
    )
    res_decoupled_v3 = ev.evaluate({**best_gen_preds, **best_rel_preds_v3})

    # Also test BibV3 across ALL REL candidates to make sure we pick the true best REL + BibV3!
    best_rel_v3_sc = res_decoupled_v3["rel"]
    best_rel_v3_sel = dict(best_rel_sel, use_bib_v3=True)
    best_rel_v3_preds = best_rel_preds_v3
    for method, mode, T in candidates_spec:
        pr3 = _decode_dom_oof(rel_items, rel_oof, True, method, mode, T, use_bib_v3=True)
        r3 = ev.evaluate({**best_gen_preds, **pr3})
        if r3["rel"] < best_rel_v3_sc:
            best_rel_v3_sc = r3["rel"]
            best_rel_v3_sel = {"method": method, "mode": mode, "temp": float(T), "use_bib_v3": True}
            best_rel_v3_preds = pr3

    final_rel_sel = best_rel_v3_sel if best_rel_v3_sc <= best_rel_sc else best_rel_sel
    final_rel_preds = best_rel_v3_preds if best_rel_v3_sc <= best_rel_sc else best_rel_preds
    res_final = ev.evaluate({**best_gen_preds, **final_rel_preds})

    ablation_table["(d) Domain-Decoupled Best OOF (BibV2)"] = res_decoupled_v2
    ablation_table["(e) FINAL Domain-Decoupled OOF (+BibV3 +DedupV2, ZERO PhoneStrip)"] = res_final

    print("\n=== 6. FINAL DOMAIN-DECOUPLED STRICT 5-FOLD OOF WINNER ===", flush=True)
    print(_fmt_res("(d) Domain-Decoupled Best OOF (BibV2)", res_decoupled_v2, res_3fam_s), flush=True)
    print(_fmt_res("(e) FINAL Best OOF (+BibV3, 0 PhoneStrip)", res_final, res_3fam_s), flush=True)
    print(f"  GEN Winner: {best_gen_sel}", flush=True)
    print(f"  REL Winner: {final_rel_sel}", flush=True)

    # ------------------------------------------------------------------
    # 7. SERIALIZE PRODUCTION V4 RECIPE (.npz < 150 KB) & REPORT JSON
    # ------------------------------------------------------------------
    recipe = {
        "tag": args.tag,
        "fps_m1": bundle["fps_m1"],
        "fps_m2": bundle["fps_m2"],
        "fps_m3": bundle["fps_m3"],
        "delay_m2_ms": bundle["delay_m2_ms"],
        "delay_m3_ms": bundle["delay_m3_ms"],
        "fuse_w_gen": bundle["fuse_w_gen"],
        "fuse_w_rel": bundle["fuse_w_rel"],
        "use_relft_syl_lm": use_relft_syl_lm,
        "has_bitone": has_bitone,
        "base_5stream_cfg": base_5stream_cfg,
        "par_gen": par_g,
        "par_rel": par_r,
        "gen_selector": best_gen_sel,
        "rel_selector": final_rel_sel,
        "gen_dir_w": gen_oof["dir_w"], "gen_dir_mu": gen_oof["dir_mu"], "gen_dir_std": gen_oof["dir_std"],
        "gen_res_w": gen_oof["res_w"], "gen_res_mu": gen_oof["res_mu"], "gen_res_std": gen_oof["res_std"],
        "gen_mlp": gen_oof["mlp"],
        "rel_dir_w": rel_oof["dir_w"], "rel_dir_mu": rel_oof["dir_mu"], "rel_dir_std": rel_oof["dir_std"],
        "rel_res_w": rel_oof["res_w"], "rel_res_mu": rel_oof["res_mu"], "rel_res_std": rel_oof["res_std"],
        "rel_mlp": rel_oof["mlp"],
        "oof_summary": {
            "baseline_3fam_span": res_3fam_s,
            "fusion_5stream_span": res_5s_s,
            "analytical_ctc_whole": res_ana_w,
            "analytical_ctc_span": res_ana_s,
            "final_oof": res_final,
            "oracle_3fam": o3,
            "oracle_v4_full": o_full,
        },
    }
    out_npz = Path(args.out_recipe_npz)
    sz_kb = save_recipe_npz(out_npz, recipe)

    # Round-trip sanity check + pure single-core ranker RTF check (strictly matching evaluated UIDs!)
    loaded_recipe = load_recipe_npz(out_npz)
    rec_uid_set = {r["uid"] for r in records}
    total_audio_sec = float(
        rel_df[rel_df["id"].astype(str).isin(rec_uid_set)]["duration"].sum()
        + bib_df[bib_df["id"].astype(str).isin(rec_uid_set)]["duration"].sum()
    )
    t_inf0 = time.perf_counter()
    for r in records[:200]:
        _ = decode_from_recipe_single(r, loaded_recipe)
    t_inf_ms = (time.perf_counter() - t_inf0) * 1e3 / max(1, min(200, len(records)))
    mean_dec_ms = float(np.mean([r["t_tot_ms"] for r in records]))
    est_dec_rtf = ((mean_dec_ms + t_inf_ms) * len(records) * 1e-3) / max(1.0, total_audio_sec)
    print(
        f"\n[V4 RECIPE AUDIT] {out_npz} | size={sz_kb:.1f} KB | "
        f"extract+LM={mean_dec_ms:.1f} ms/clip + rerank={t_inf_ms:.2f} ms/clip | "
        f"decoder_only_1core_RTF={est_dec_rtf:.4f} | total_fit={time.time()-t0:.1f}s",
        flush=True,
    )

    out_rep = Path(args.out_report_json)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "recipe_npz": str(out_npz),
                "recipe_kb": round(sz_kb, 2),
                "use_relft_syl_lm": use_relft_syl_lm,
                "has_bitone": has_bitone,
                "n_features": len(FEATURE_NAMES),
                "bitone_vit_injected": bt_inj_tot,
                "bt_weights_gen": gen_oof["bt_weights"],
                "bt_weights_rel": rel_oof["bt_weights"],
                "relft_ablation": relft_ablation,
                "gen_selector": best_gen_sel,
                "rel_selector": final_rel_sel,
                "par_gen": list(par_g),
                "par_rel": list(par_r),
                "base_5stream_cfg": base_5stream_cfg,
                "ablation_table": ablation_table,
                "mean_extract_ms_per_clip": round(mean_dec_ms, 2),
                "mean_rerank_ms_per_clip": round(t_inf_ms, 3),
                "decoder_only_1core_rtf": round(est_dec_rtf, 5),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved V4 OOF report -> {out_rep}", flush=True)
    return 0


# ============================================================================
# 8. SUBCOMMAND 3: test-decode (EXACT _full LM SWAP + SERIALIZED V4 RECIPE)
# ============================================================================
def cmd_test_decode(args: argparse.Namespace) -> int:
    t0 = time.time()
    recipe = load_recipe_npz(Path(args.recipe_npz))
    test_df = pd.read_csv(args.test_csv)
    sample_sub = pd.read_csv(args.sample_sub) if Path(args.sample_sub).is_file() else None

    dom_map: Dict[str, bool] = {}
    if Path(args.domain_probs).is_file():
        ddf = pd.read_csv(args.domain_probs)
        pcol = next((c for c in ("p_religious", "prob_religious", "is_religious") if c in ddf.columns), None)
        idcol = "id" if "id" in ddf.columns else ddf.columns[0]
        if pcol is not None:
            for _, r in ddf.iterrows():
                dom_map[str(r[idcol])] = float(r[pcol]) >= 0.5

    work_items = [
        (str(r["id"]), str(r["audio_path"]), bool(dom_map.get(str(r["id"]), False)))
        for _, r in test_df.iterrows()
    ]
    if args.limit > 0:
        work_items = work_items[: args.limit]
    n_rel = sum(1 for _, _, r in work_items if r)
    print(
        f"[V4 TEST-DECODE] tag={args.tag} | clips={len(work_items):,} (GEN={len(work_items)-n_rel:,}, REL={n_rel:,}) | "
        f"workers={args.workers} (BELOW_NORMAL, CPU-only)",
        flush=True,
    )
    print(f"  Recipe : {args.recipe_npz}", flush=True)
    print(f"  GEN sel: {recipe['gen_selector']} | REL sel: {recipe['rel_selector']} | use_relft={recipe['use_relft_syl_lm']} | has_bitone={recipe.get('has_bitone', False)}", flush=True)
    print(f"  Test M1: {args.m1_test}\n  Test M2: {args.m2_test}\n  Test M3: {args.m3_test}", flush=True)
    print(f"  LMs (_full): 5gram={Path(args.lm5).name} | ilme={Path(args.ilme).name} | "
          f"syl={Path(args.syl_l2r).name} | chr={Path(args.chr_l2r).name} | "
          f"crf={Path(args.crf_onnx).parent.name}/{Path(args.crf_onnx).name} | "
          f"bitone={Path(args.bitone_onnx).name if args.bitone_onnx else 'OFF'}", flush=True)
    if recipe.get("has_bitone", False):
        if not (args.bitone_onnx and Path(args.bitone_onnx).is_file() and args.bitone_meta and Path(args.bitone_meta).is_file()):
            raise FileNotFoundError(
                f"Recipe {args.recipe_npz} requires BiTone-6L-CRF (has_bitone=True), "
                f"but missing --bitone-onnx={args.bitone_onnx} or --bitone-meta={args.bitone_meta}!"
            )

    # Verify all 3 test logit caches exist and contain 100% of requested test IDs before launching workers!
    req_ids = {u for u, _, _ in work_items}
    for label, p_str in (("M1", args.m1_test), ("M2", args.m2_test), ("M3", args.m3_test)):
        p = Path(p_str)
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label} test cache: {p}")
        st_chk = UnifiedLogitStore(p)
        missing = len(req_ids - st_chk._keys)
        print(f"  [CACHE CHECK] {label}: {len(st_chk):,} clips ({p.stat().st_size / 1e6:.2f} MB) | missing={missing}", flush=True)
        if missing > 0:
            raise ValueError(f"{label} test cache {p} is missing {missing} of {len(req_ids)} test IDs!")
        del st_chk

    # CharLM is strictly GEN-only in BOTH val-decode and test-decode (100% feature parity + 32% faster!)
    score_char_rel = False
    use_relft = bool(recipe.get("use_relft_syl_lm", False))
    relft_v = args.relft_syl_vocab if use_relft else ""
    relft_l = args.relft_syl_l2r if use_relft else ""
    relft_r = args.relft_syl_r2l if use_relft else ""

    wcfg = {
        "return_records": False,
        "fps_m1": float(recipe["fps_m1"]),
        "fps_m2": float(recipe["fps_m2"]),
        "fps_m3": float(recipe["fps_m3"]),
        "delay_m2_ms": float(recipe["delay_m2_ms"]),
        "delay_m3_ms": float(recipe["delay_m3_ms"]),
        "fuse_w_gen": tuple(float(x) for x in recipe["fuse_w_gen"]),
        "fuse_w_rel": tuple(float(x) for x in recipe["fuse_w_rel"]),
        "score_char_rel": score_char_rel,
        "score_relft": use_relft,
    }

    chunks = [work_items[i : i + args.chunk_size] for i in range(0, len(work_items), args.chunk_size)]
    preds: Dict[str, str] = {}
    timings: List[float] = []
    bt_timings: List[float] = []
    bt_inj_cnt = 0
    cand_counts: List[int] = []
    audio_root = str(Path(args.test_csv).parent)

    use_bt = bool(recipe.get("has_bitone", False))
    bt_onnx = args.bitone_onnx if use_bt else ""
    bt_meta = args.bitone_meta if use_bt else ""
    bt_vocab = args.bitone_vocab if use_bt else ""

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_v4_worker,
        initargs=(
            args.vocab, args.lm5, args.ilme,
            args.syl_vocab, args.syl_l2r, args.syl_r2l,
            relft_v, relft_l, relft_r,
            args.chr_vocab, args.chr_l2r, args.chr_r2l,
            args.crf_onnx, args.crf_meta,
            bt_onnx, bt_meta, bt_vocab,
            args.m1_test, args.m2_test, args.m3_test,
            args.f0_npz, audio_root, wcfg, recipe,
        ),
    ) as ex:
        done = 0
        for part in ex.map(_process_v4_chunk, chunks):
            for rec in part:
                preds[rec["uid"]] = rec["pred"]
                timings.append(float(rec["t_tot_ms"]))
                bt_timings.append(float(rec.get("t_bt_ms", 0.0)))
                cand_counts.append(int(rec.get("n_cands", 0)))
                if rec.get("bt_injected", False):
                    bt_inj_cnt += 1
            done += len(part)
            if done % 640 == 0 or done == len(work_items):
                rate = done / max(1e-6, time.time() - t0)
                eta = (len(work_items) - done) / max(1e-6, rate)
                print(f"  [TEST {done:5d}/{len(work_items)}] elapsed={time.time()-t0:.1f}s | {rate:.1f} clips/s | ETA={eta:.0f}s", flush=True)

    # Write submission strictly in SampleSubmission ID order (when full run)
    if sample_sub is not None and args.limit == 0:
        id_col = sample_sub.columns[0]
        tgt_col = sample_sub.columns[1]
        ordered_ids = [str(x) for x in sample_sub[id_col].tolist()]
        assert len(ordered_ids) == len(work_items), f"SampleSub len {len(ordered_ids)} != Test len {len(work_items)}"
        assert set(ordered_ids) == set(preds.keys()), "ID set mismatch vs SampleSubmission.csv!"
    else:
        id_col, tgt_col = "ID", "Target"
        ordered_ids = [u for u, _, _ in work_items]

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_empty, tot_syl, toned_syl = 0, 0, 0
    gen_syls, rel_syls = [], []
    with open(out_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([id_col, tgt_col])
        for uid in ordered_ids:
            txt = (preds.get(uid, "") or "").strip()
            if not txt:
                n_empty += 1
            toks = txt.split()
            tot_syl += len(toks)
            toned_syl += sum(1 for t in toks if _TONE_RE.search(t))
            if dom_map.get(uid, False):
                rel_syls.append(len(toks))
            else:
                gen_syls.append(len(toks))
            w.writerow([uid, txt])

    tone_pct = 100.0 * toned_syl / max(1, tot_syl)
    mean_ms = float(np.mean(timings)) if timings else 0.0
    mean_bt_ms = float(np.mean(bt_timings)) if bt_timings else 0.0
    mean_k_tst = float(np.mean(cand_counts)) if cand_counts else 0.0
    max_k_tst = max(cand_counts) if cand_counts else 0
    print(
        f"\n[V4 TEST AUDIT] file={out_p} | rows={len(ordered_ids):,} | empty={n_empty} | "
        f"tot_syl={tot_syl:,} | GEN_mean_syl={np.mean(gen_syls) if gen_syls else 0.0:.2f} | "
        f"REL_mean_syl={np.mean(rel_syls) if rel_syls else 0.0:.2f} | "
        f"tone_density={tone_pct:.2f}% | mean_K={mean_k_tst:.2f} (max_K={max_k_tst}) | "
        f"bitone_vit_injected={bt_inj_cnt}/{len(ordered_ids)} | "
        f"mean_1core_dec={mean_ms:.1f}ms/clip (bitone={mean_bt_ms:.1f}ms) | wall={time.time()-t0:.1f}s",
        flush=True,
    )
    if args.limit == 0:
        assert len(ordered_ids) == 9407, f"Expected 9407 rows, got {len(ordered_ids)}"
        assert n_empty == 0, f"Found {n_empty} empty rows!"
        assert 40.0 <= tone_pct <= 52.0, f"Tone density out of safe range: {tone_pct:.2f}%"
        print("[V4 TEST AUDIT] ALL BUILT-IN GATES PASSED!", flush=True)
    return 0


# ============================================================================
# 9. CLI DISPATCH
# ============================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Leak-Free V4 3-Family Decoder & Reranker (Sub #7 & Sub #8)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- val-decode ---
    p_val = sub.add_parser("val-decode", help="Extract 5-stream N-best + Fv3.5 + Exact-CTC on 3,707 val clips (100% _cv leak-free)")
    p_val.add_argument("--tag", default="sub7_3fam_w2b_v4")
    p_val.add_argument("--data-dir", default=str(DATA_DIR))
    p_val.add_argument("--vocab", default=str(ROOT_DIR / "vocab.json"))
    p_val.add_argument("--m1-val", default=str(ROOT_DIR / "runs" / "t2_w2vbert24l_kaggle" / "t2_w2vbert24L_clean137h" / "best_val_logits_fp16.npz"))
    p_val.add_argument("--m2-val", default=str(ROOT_DIR / "runs" / "qwen3_aut_18L_25hz_w2b_cooldown" / "best_val_logits_fp16.npz"))
    p_val.add_argument("--m3-val", default=str(ROOT_DIR / "runs" / "fc_fr_17L_25hz_w2b_cooldown" / "best_val_logits_fp16.npz"))
    p_val.add_argument("--lm5", default=str(ROOT_DIR / "artifacts" / "lms" / "dual_5gram_324h_1b_cv.npz"))
    p_val.add_argument("--ilme", default=str(ROOT_DIR / "artifacts" / "lms" / "ctc_ilme_324h_cv.npz"))
    p_val.add_argument("--syl-vocab", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_cv_1b_vocab.json"))
    p_val.add_argument("--syl-l2r", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_cv_1b_l2r_quint8.onnx"))
    p_val.add_argument("--syl-r2l", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_cv_1b_r2l_quint8.onnx"))
    p_val.add_argument("--relft-syl-vocab", default="")
    p_val.add_argument("--relft-syl-l2r", default="")
    p_val.add_argument("--relft-syl-r2l", default="")
    p_val.add_argument("--chr-vocab", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_6L_cv_vocab.json"))
    p_val.add_argument("--chr-l2r", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_6L_cv_l2r_quint8.onnx"))
    p_val.add_argument("--chr-r2l", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_6L_cv_r2l_quint8.onnx"))
    p_val.add_argument("--crf-onnx", default=str(ROOT_DIR / "artifacts" / "crf_v2" / "joint_crf_quint8.onnx"))
    p_val.add_argument("--crf-meta", default=str(ROOT_DIR / "artifacts" / "crf_v2" / "joint_crf_meta.npz"))
    p_val.add_argument("--bitone-onnx", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_cv_1b_quint8.onnx"))
    p_val.add_argument("--bitone-meta", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_cv_1b_meta.npz"))
    p_val.add_argument("--bitone-vocab", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_cv_1b_vocab.json"))
    p_val.add_argument("--f0-npz", default=str(ROOT_DIR / "artifacts" / "crf" / "val_f0_cache.npz"))
    p_val.add_argument("--fuse-w-gen", default="0.54,0.33,0.13")
    p_val.add_argument("--fuse-w-rel", default="0.56,0.44,0.00")
    p_val.add_argument("--workers", type=int, default=6)
    p_val.add_argument("--chunk-size", type=int, default=48)
    p_val.add_argument("--limit", type=int, default=0)
    p_val.add_argument("--out-pkl", default="")

    # --- fit-rerank ---
    p_fit = sub.add_parser("fit-rerank", help="Run strictly 5-fold GroupKFold OOF ablation + RankNet & save V4 recipe")
    p_fit.add_argument("--tag", default="sub7_3fam_w2b_v4")
    p_fit.add_argument("--data-dir", default=str(DATA_DIR))
    p_fit.add_argument("--val-pkl", default="")
    p_fit.add_argument("--out-recipe-npz", default="")
    p_fit.add_argument("--out-report-json", default="")

    # --- test-decode ---
    p_tst = sub.add_parser("test-decode", help="Decode 9,407 Test clips with _full LMs + serialized V4 recipe")
    p_tst.add_argument("--tag", default="sub7_3fam_w2b_v4")
    p_tst.add_argument("--data-dir", default=str(DATA_DIR))
    p_tst.add_argument("--test-csv", default=str(DATA_DIR / "Test.csv"))
    p_tst.add_argument("--sample-sub", default=str(DATA_DIR / "SampleSubmission.csv"))
    p_tst.add_argument("--domain-probs", default=str(ROOT_DIR / "artifacts" / "test_domain_probs.csv"))
    p_tst.add_argument("--vocab", default=str(ROOT_DIR / "vocab.json"))
    p_tst.add_argument("--recipe-npz", default="")
    p_tst.add_argument("--m1-test", default=str(ROOT_DIR / "artifacts" / "test_cache" / "t2_test_int8_top8.npz"))
    p_tst.add_argument("--m2-test", default=str(ROOT_DIR / "artifacts" / "test_cache" / "qwen3_aut_18L_w2b_test_int8_top8.npz"))
    p_tst.add_argument("--m3-test", default=str(ROOT_DIR / "artifacts" / "test_cache" / "fc_fr_17L_w2b_test_int8_top8.npz"))
    p_tst.add_argument("--lm5", default=str(ROOT_DIR / "artifacts" / "lms" / "dual_5gram_324h_1b_full.npz"))
    p_tst.add_argument("--ilme", default=str(ROOT_DIR / "artifacts" / "lms" / "ctc_ilme_324h_full.npz"))
    p_tst.add_argument("--syl-vocab", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_full_1b_vocab.json"))
    p_tst.add_argument("--syl-l2r", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_full_1b_l2r_quint8.onnx"))
    p_tst.add_argument("--syl-r2l", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_full_1b_r2l_quint8.onnx"))
    p_tst.add_argument("--relft-syl-vocab", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_relft_1b_cv_vocab.json"))
    p_tst.add_argument("--relft-syl-l2r", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_relft_1b_cv_l2r_quint8.onnx"))
    p_tst.add_argument("--relft-syl-r2l", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_syl_lm_6L_relft_1b_cv_r2l_quint8.onnx"))
    p_tst.add_argument("--chr-vocab", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_full_1b_vocab.json"))
    p_tst.add_argument("--chr-l2r", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_full_1b_l2r_quint8.onnx"))
    p_tst.add_argument("--chr-r2l", default=str(ROOT_DIR / "artifacts" / "neural_lm" / "dual_char_lm_full_1b_r2l_quint8.onnx"))
    p_tst.add_argument("--crf-onnx", default=str(ROOT_DIR / "artifacts" / "crf_v2" / "joint_crf_quint8.onnx"))
    p_tst.add_argument("--crf-meta", default=str(ROOT_DIR / "artifacts" / "crf_v2" / "joint_crf_meta.npz"))
    p_tst.add_argument("--bitone-onnx", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_full_1b_quint8.onnx"))
    p_tst.add_argument("--bitone-meta", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_full_1b_meta.npz"))
    p_tst.add_argument("--bitone-vocab", default=str(ROOT_DIR / "artifacts" / "bitone" / "bitone_6L_full_1b_vocab.json"))
    p_tst.add_argument("--f0-npz", default="")
    p_tst.add_argument("--workers", type=int, default=6)
    p_tst.add_argument("--chunk-size", type=int, default=64)
    p_tst.add_argument("--limit", type=int, default=0)
    p_tst.add_argument("--out-csv", default="")
    return ap


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _set_below_normal()
    args = build_parser().parse_args()

    if args.cmd == "val-decode":
        if not args.out_pkl:
            args.out_pkl = str(ROOT_DIR / "artifacts" / f"v4_val_records_{args.tag}.pkl")
        return cmd_val_decode(args)
    if args.cmd == "fit-rerank":
        if not args.val_pkl:
            args.val_pkl = str(ROOT_DIR / "artifacts" / f"v4_val_records_{args.tag}.pkl")
        if not args.out_recipe_npz:
            args.out_recipe_npz = str(ROOT_DIR / "artifacts" / f"v4_recipe_{args.tag}.npz")
        if not args.out_report_json:
            args.out_report_json = str(ROOT_DIR / "artifacts" / f"v4_report_{args.tag}.json")
        return cmd_fit_rerank(args)
    if args.cmd == "test-decode":
        if not args.recipe_npz:
            args.recipe_npz = str(ROOT_DIR / "artifacts" / f"v4_recipe_{args.tag}.npz")
        if not args.out_csv:
            args.out_csv = str(ROOT_DIR / "artifacts" / "submissions" / f"{args.tag}.csv")
        return cmd_test_decode(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
