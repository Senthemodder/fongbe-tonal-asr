#!/usr/bin/env python3
"""Zero-PyTorch Pure ONNXRuntime + NumPy Scorer & Exact CRF Decoder for BiTone-6L-CRF.

Imports ONLY stdlib + numpy + onnxruntime (100% compliant inside `infer_cpu_seq.py` subprocesses).

Given a list of syllabified candidate strings (e.g. 24 ASR hypotheses for one utterance):
  1. Deduplicates identical tone-stripped base-syllable sequences (typically ~57% of candidates!)
     so ONNX runs ONLY on unique base sequences with ZERO approximation.
  2. Runs ONE vectorized QUInt8 ONNX forward pass -> exact FP32 emissions (U, L, 6).
  3. Runs exact pure-NumPy Forward-Backward + Viterbi linear-chain CRF (`C=6`) in microseconds:
     - `crf_logp_per_syl`: exact full-sentence joint conditional log P(t_{1:L} | s_{1:L}) / L
     - `emit_logp_per_syl`: mean exact CRF marginal log-probability per syllable
     - `min_syl_logp`: minimum per-syllable CRF marginal log-probability (worst-tone anomaly!)
     - `disagree_rate`: fraction of syllables where CRF Viterbi tone disagrees with candidate tone
  4. Also supports exact Viterbi / high-confidence selective Tone-Swap candidate generation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

# Ensure data/syllabify.py is importable when decomposing raw text with word boundaries
_SRC_DIR = Path(__file__).resolve().parent
_DATA_DIR = _SRC_DIR.parent / "data"
if str(_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(_DATA_DIR))

from syllabify import TONE_DIGIT, syllables as _official_syllables, tonal_target  # noqa: E402

# ---------------------------------------------------------------------------
# Shared Phonological / Morphological Constants (identical at train & CPU infer)
# ---------------------------------------------------------------------------
NUM_TONES = 6  # 0=unmarked, 1=high, 2=low, 3=rising, 4=falling, 5=mid
_TONE_DIGITS = frozenset("12345")
_VOWEL_TO_ID = {
    "<PAD>": 0,
    "<UNK>": 1,
    "a": 2,
    "e": 3,
    "i": 4,
    "o": 5,
    "u": 6,
    "\u025b": 7,  # ɛ
    "\u0254": 8,  # ɔ
    "\u0259": 9,  # ə
    "<CONS>": 10,
}
NUM_VOWEL_IDS = 12

# Fongbe laryngeal onset classes (depressor obstruents govern H->LH rising sandhi!)
_DEPRESSOR_CHARS = frozenset("bd\u0256gjvz")  # b, d, ɖ, g, gb, j, v, z
_SONORANT_CHARS = frozenset("mnlrwy")
NUM_DEPRESSOR_IDS = 4  # 0=empty/vowel, 1=voiced_obstruent, 2=sonorant, 3=voiceless_obstruent

# Word boundary BIOES IDs (within space-separated orthographic word)
WB_S = 0
WB_B = 1
WB_I = 2
WB_E = 3
WB_UNK = 4  # Used when input is already syllabified (no orthographic word spaces)
NUM_WB_IDS = 5

# Utterance boundary position IDs (ALWAYS known even on syllabified text!)
UTT_MID = 0
UTT_FIRST = 1
UTT_LAST = 2
UTT_ONLY = 3
NUM_UTT_POS_IDS = 4

PAD_ID = 0
UNK_ID = 1


def split_syl_base_tone(syl: str) -> Tuple[str, int]:
    """Deterministically extract (tone_stripped_base, tone_id[0..5]) matching syllabify.py."""
    if not syl:
        return "", 0
    ch = syl[-1]
    if ch in _TONE_DIGITS:
        i = len(syl) - 1
        while i > 0 and syl[i - 1] in _TONE_DIGITS:
            i -= 1
        base = syl[:i]
        tone = int(syl[i])
        if tone < 0 or tone >= NUM_TONES:
            tone = 0
        return base, tone
    return syl, 0


def decompose_base_morphology(base: str) -> Tuple[str, str, int, int, int]:
    """Decompose a tone-stripped base syllable into (onset, rime, vowel_id, nasal_flag, depressor_id)."""
    if not base:
        return "<EMPTY>", "<EMPTY>", 1, 0, 0

    v_idx = -1
    v_ch = ""
    for i, c in enumerate(base):
        if c in _VOWEL_TO_ID and c not in ("<PAD>", "<UNK>", "<CONS>"):
            v_idx = i
            v_ch = c
            break

    if v_idx == -1:
        # Syllabic nasal / consonant-only token (e.g. 'n', 'm')
        nasal = 1 if ("n" in base or "m" in base) else 0
        dep = 2 if (base[0] in _SONORANT_CHARS) else (1 if base[0] in _DEPRESSOR_CHARS else 3)
        return "<CONS>", base, _VOWEL_TO_ID["<CONS>"], nasal, dep

    onset = base[:v_idx] if v_idx > 0 else "<EMPTY>"
    rime = base[v_idx:]
    vowel_id = _VOWEL_TO_ID.get(v_ch, 1)
    nasal = 1 if base.endswith("n") else 0

    if onset == "<EMPTY>":
        dep = 0
    elif onset[0] in _DEPRESSOR_CHARS:
        dep = 1
    elif onset[0] in _SONORANT_CHARS:
        dep = 2
    else:
        dep = 3
    return onset, rime, vowel_id, nasal, dep


def parse_raw_text_with_wb(text: str) -> Tuple[List[str], List[int], List[int]]:
    """Convert raw Fongbe orthographic text -> (bases, tones, wb_ids) using official syllabify.py.

    Matches `syllabify(text).split()` 1-to-1 while preserving true orthographic word BIOES tags!
    """
    tt = tonal_target(text or "")
    if not tt:
        return [], [], []
    bases: List[str] = []
    tones: List[int] = []
    wbs: List[int] = []
    for word in tt.split():
        word_syls = _official_syllables(word)
        nw = len(word_syls)
        if nw == 0:
            continue
        for k, (base, tone_marks) in enumerate(word_syls):
            if tone_marks:
                td = "".join(TONE_DIGIT[t] for t in tone_marks if t in TONE_DIGIT)
                tid = int(td[0]) if td else 0
                if tid < 0 or tid >= NUM_TONES:
                    tid = 0
            else:
                tid = 0
            bases.append(base)
            tones.append(tid)
            if nw == 1:
                wbs.append(WB_S)
            elif k == 0:
                wbs.append(WB_B)
            elif k == nw - 1:
                wbs.append(WB_E)
            else:
                wbs.append(WB_I)
    return bases, tones, wbs


def parse_syllabified_tokens(syl_tokens: Sequence[str]) -> Tuple[List[str], List[int], List[int]]:
    """Convert already-syllabified tokens (e.g. 'un nɔ1 ɖu nu3'.split()) -> (bases, tones, WB_UNK)."""
    bases: List[str] = []
    tones: List[int] = []
    for tok in syl_tokens:
        b, t = split_syl_base_tone(tok)
        if b:
            bases.append(b)
            tones.append(t)
    wbs = [WB_UNK] * len(bases)
    return bases, tones, wbs


def format_syl_with_tone(base: str, tone_id: int) -> str:
    return f"{base}{tone_id}" if (1 <= tone_id < NUM_TONES) else base


# ---------------------------------------------------------------------------
# Exact Pure-NumPy Linear-Chain CRF (Forward, Backward, Marginals, Viterbi)
# ---------------------------------------------------------------------------
def _logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _logsumexp_axis0(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=0)
    return m + np.log(np.sum(np.exp(x - m[None, :]), axis=0))


def _logsumexp_axis1(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1)
    return m + np.log(np.sum(np.exp(x - m[:, None]), axis=1))


def crf_forward_backward_viterbi(
    emissions: np.ndarray,   # (L, C) float64/float32
    trans: np.ndarray,       # (C, C) T[prev, curr]
    start: np.ndarray,       # (C,)
    end: np.ndarray,         # (C,)
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Compute exact CRF partition log_Z, per-position log-marginals (L, C), Viterbi path (L,), and Viterbi score."""
    em = np.asarray(emissions, dtype=np.float64)
    T_mat = np.asarray(trans, dtype=np.float64)
    s_vec = np.asarray(start, dtype=np.float64)
    e_vec = np.asarray(end, dtype=np.float64)
    L, C = em.shape
    if L == 0:
        return 0.0, np.zeros((0, C), dtype=np.float64), np.zeros((0,), dtype=np.int64), 0.0

    # Forward pass
    alpha = np.empty((L, C), dtype=np.float64)
    alpha[0] = s_vec + em[0]
    for t in range(1, L):
        alpha[t] = _logsumexp_axis0(alpha[t - 1][:, None] + T_mat) + em[t]
    log_Z = _logsumexp_1d(alpha[L - 1] + e_vec)

    # Backward pass
    beta = np.empty((L, C), dtype=np.float64)
    beta[L - 1] = e_vec
    for t in range(L - 2, -1, -1):
        beta[t] = _logsumexp_axis1(T_mat + (em[t + 1] + beta[t + 1])[None, :])

    # Exact per-position log-marginals: log P(y_t = c | x)
    log_marg = alpha + beta - log_Z
    # Numerical clamp to <= 0.0
    log_marg = np.minimum(log_marg, 0.0)

    # Exact Viterbi decoding
    v_dp = np.empty((L, C), dtype=np.float64)
    bp = np.zeros((L, C), dtype=np.int64)
    v_dp[0] = s_vec + em[0]
    for t in range(1, L):
        cand = v_dp[t - 1][:, None] + T_mat  # (C_prev, C_curr)
        bp[t] = np.argmax(cand, axis=0)
        v_dp[t] = cand[bp[t], np.arange(C)] + em[t]
    last_scores = v_dp[L - 1] + e_vec
    best_last = int(np.argmax(last_scores))
    vit_score = float(last_scores[best_last])
    vit_path = np.empty((L,), dtype=np.int64)
    vit_path[L - 1] = best_last
    for t in range(L - 2, -1, -1):
        vit_path[t] = bp[t + 1, vit_path[t + 1]]

    return float(log_Z), log_marg, vit_path, vit_score


def crf_forward_backward_viterbi_batch(
    emissions: np.ndarray,   # (B, L_max, C) float32/float64
    lens: Sequence[int],     # (B,) exact sequence lengths >= 0
    trans: np.ndarray,       # (C, C) T[prev, curr]
    start: np.ndarray,       # (C,)
    end: np.ndarray,         # (C,)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy batch CRF Forward-Backward + Viterbi (~30x faster than per-item loop!).

    Returns:
      - `log_Z`: (B,) float64
      - `log_marg`: (B, L_max, C) float64 (valid on [:, :L_i, :])
      - `vit_paths`: (B, L_max) int64 (valid on [:, :L_i])
      - `vit_scores`: (B,) float64
    """
    em = np.asarray(emissions, dtype=np.float64)
    B, L_max, C = em.shape
    lens_arr = np.asarray(lens, dtype=np.int64)
    if B == 0 or L_max == 0:
        return (
            np.zeros((B,), dtype=np.float64),
            np.zeros((B, L_max, C), dtype=np.float64),
            np.zeros((B, L_max), dtype=np.int64),
            np.zeros((B,), dtype=np.float64),
        )

    T_mat = np.asarray(trans, dtype=np.float64)  # (C, C)
    s_vec = np.asarray(start, dtype=np.float64)  # (C,)
    e_vec = np.asarray(end, dtype=np.float64)    # (C,)
    b_idx = np.arange(B)
    c_idx = np.arange(C)

    # 1. Vectorized Forward Pass across all B sequences simultaneously
    alpha = np.zeros((B, L_max, C), dtype=np.float64)
    alpha[:, 0, :] = s_vec[None, :] + em[:, 0, :]
    T_b = T_mat[None, :, :]  # (1, C_prev, C_curr)
    for t in range(1, L_max):
        # scores: (B, C_prev, C_curr)
        sc = alpha[:, t - 1, :, None] + T_b
        m = np.max(sc, axis=1)
        nxt = m + np.log(np.sum(np.exp(sc - m[:, None, :]), axis=1)) + em[:, t, :]
        valid_t = t < lens_arr
        alpha[:, t, :] = np.where(valid_t[:, None], nxt, alpha[:, t - 1, :])

    last_idx = np.maximum(0, lens_arr - 1)
    last_alpha = alpha[b_idx, last_idx, :] + e_vec[None, :]
    m_z = np.max(last_alpha, axis=1)
    log_Z = m_z + np.log(np.sum(np.exp(last_alpha - m_z[:, None]), axis=1))
    log_Z = np.where(lens_arr > 0, log_Z, 0.0)

    # 2. Vectorized Backward Pass
    beta = np.zeros((B, L_max, C), dtype=np.float64)
    beta[b_idx, last_idx, :] = e_vec[None, :]
    for t in range(L_max - 2, -1, -1):
        # For sequences where t < lens_arr - 1, compute exact backward step
        # sc: (B, C_curr, C_next)
        sc = T_b + (em[:, t + 1, :] + beta[:, t + 1, :])[:, None, :]
        m = np.max(sc, axis=2)
        prev_b = m + np.log(np.sum(np.exp(sc - m[:, :, None]), axis=2))
        upd = t < (lens_arr - 1)
        beta[:, t, :] = np.where(upd[:, None], prev_b, beta[:, t, :])

    log_marg = np.minimum(alpha + beta - log_Z[:, None, None], 0.0)

    # 3. Vectorized Viterbi Pass
    v_dp = np.zeros((B, L_max, C), dtype=np.float64)
    bp = np.zeros((B, L_max, C), dtype=np.int64)
    v_dp[:, 0, :] = s_vec[None, :] + em[:, 0, :]
    for t in range(1, L_max):
        cand = v_dp[:, t - 1, :, None] + T_b  # (B, C_prev, C_curr)
        best_prev = np.argmax(cand, axis=1)   # (B, C_curr)
        best_val = cand[b_idx[:, None], best_prev, c_idx[None, :]] + em[:, t, :]
        valid_t = t < lens_arr
        bp[:, t, :] = best_prev
        v_dp[:, t, :] = np.where(valid_t[:, None], best_val, v_dp[:, t - 1, :])

    last_v = v_dp[b_idx, last_idx, :] + e_vec[None, :]
    best_last = np.argmax(last_v, axis=1)
    vit_scores = np.where(lens_arr > 0, last_v[b_idx, best_last], 0.0)
    vit_paths = np.zeros((B, L_max), dtype=np.int64)
    for i in range(B):
        Li = int(lens_arr[i])
        if Li <= 0:
            continue
        cur = int(best_last[i])
        vit_paths[i, Li - 1] = cur
        for t in range(Li - 2, -1, -1):
            cur = int(bp[i, t + 1, cur])
            vit_paths[i, t] = cur

    return log_Z, log_marg, vit_paths, vit_scores


def crf_path_score(
    emissions: np.ndarray,
    tones: Sequence[int],
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    L = len(tones)
    if L == 0:
        return 0.0
    t0 = int(tones[0])
    sc = float(start[t0] + emissions[0, t0])
    prev = t0
    for i in range(1, L):
        cur = int(tones[i])
        sc += float(trans[prev, cur] + emissions[i, cur])
        prev = cur
    sc += float(end[prev])
    return sc


# ---------------------------------------------------------------------------
# Pure ONNXRuntime + NumPy BiTone-6L-CRF Scorer
# ---------------------------------------------------------------------------
class BiToneCRFScorer:
    """Zero-PyTorch single-pass Bidirectional 6L Transformer + Exact Linear-Chain CRF Scorer."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        meta_npz: Union[str, Path],
        vocab_json: Optional[Union[str, Path]] = None,
        num_threads: int = 1,
        max_len: int = 192,
    ):
        import onnxruntime as ort

        meta = np.load(str(meta_npz), allow_pickle=False)
        self.crf_trans = np.asarray(meta["crf_trans"], dtype=np.float64)
        self.crf_start = np.asarray(meta["crf_start"], dtype=np.float64)
        self.crf_end = np.asarray(meta["crf_end"], dtype=np.float64)

        if vocab_json is not None and Path(vocab_json).is_file():
            vd = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        elif "vocab_json_bytes" in meta:
            vd = json.loads(bytes(meta["vocab_json_bytes"].tolist()).decode("utf-8"))
        else:
            raise ValueError("Neither vocab_json nor vocab_json_bytes in meta_npz provided.")

        self.base_to_id: Dict[str, int] = vd["base_to_id"]
        self.onset_to_id: Dict[str, int] = vd["onset_to_id"]
        self.rime_to_id: Dict[str, int] = vd["rime_to_id"]
        self.max_len = int(vd.get("max_len", max_len))

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

        # Small cache for base-syllable morphological decomposition
        self._morph_cache: Dict[str, Tuple[int, int, int, int, int, int]] = {}

    def _encode_base_token(self, base: str) -> Tuple[int, int, int, int, int, int]:
        hit = self._morph_cache.get(base)
        if hit is not None:
            return hit
        onset, rime, v_id, nasal, dep = decompose_base_morphology(base)
        res = (
            self.base_to_id.get(base, UNK_ID),
            self.onset_to_id.get(onset, UNK_ID),
            self.rime_to_id.get(rime, UNK_ID),
            v_id,
            nasal,
            dep,
        )
        self._morph_cache[base] = res
        return res

    def predict_emissions_batch(
        self,
        base_seqs: Sequence[Sequence[str]],
        is_religious: bool,
        wb_seqs: Optional[Sequence[Sequence[int]]] = None,
    ) -> List[np.ndarray]:
        """Run ONE vectorized ONNX forward pass on a batch of base-syllable sequences.

        Returns list of `(L_i, 6)` float32 emission arrays (truncated to `max_len` if longer).
        """
        B = len(base_seqs)
        if B == 0:
            return []
        lens = [min(len(s), self.max_len) for s in base_seqs]
        max_l = max(1, max(lens))

        b_arr = np.zeros((B, max_l), dtype=np.int64)
        o_arr = np.zeros((B, max_l), dtype=np.int64)
        r_arr = np.zeros((B, max_l), dtype=np.int64)
        # morph_ids: [vowel_id, nasal_flag, depressor_id, wb_id, utt_pos_id]
        m_arr = np.zeros((B, max_l, 5), dtype=np.int64)
        m_arr[:, :, 3] = WB_UNK
        mask_arr = np.zeros((B, max_l), dtype=np.float32)

        for i, seq in enumerate(base_seqs):
            L = lens[i]
            if L == 0:
                mask_arr[i, 0] = 1.0  # keep dummy valid position to avoid NaN softmax in degenerate empty input
                continue
            wbs = wb_seqs[i] if wb_seqs is not None else None
            for t in range(L):
                bid, oid, rid, vid, nas, dep = self._encode_base_token(seq[t])
                b_arr[i, t] = bid
                o_arr[i, t] = oid
                r_arr[i, t] = rid
                m_arr[i, t, 0] = vid
                m_arr[i, t, 1] = nas
                m_arr[i, t, 2] = dep
                m_arr[i, t, 3] = int(wbs[t]) if (wbs is not None and t < len(wbs)) else WB_UNK
                if L == 1:
                    m_arr[i, t, 4] = UTT_ONLY
                elif t == 0:
                    m_arr[i, t, 4] = UTT_FIRST
                elif t == L - 1:
                    m_arr[i, t, 4] = UTT_LAST
                else:
                    m_arr[i, t, 4] = UTT_MID
                mask_arr[i, t] = 1.0

        dom_arr = np.full((B,), 1 if is_religious else 0, dtype=np.int64)
        emits = self.sess.run(
            None,
            {
                "base_ids": b_arr,
                "onset_ids": o_arr,
                "rime_ids": r_arr,
                "morph_ids": m_arr,
                "dom_id": dom_arr,
                "valid_mask": mask_arr,
            },
        )[0]  # (B, max_l, 6)
        emits = np.asarray(emits, dtype=np.float32)
        return [emits[i, : lens[i], :] for i in range(B)]

    def score_candidates_with_dedup(
        self,
        cand_syl_strings: Sequence[str],
        is_religious: bool,
        return_viterbi: bool = False,
    ) -> Dict[str, object]:
        """Score a batch of syllabified candidate strings using base-sequence deduplication!

        Returns dict with float64 arrays of shape `(K,)`:
          - `crf_logp_per_syl`: exact joint CRF conditional log P(t_{1:L} | s_{1:L}) / L
          - `emit_logp_per_syl`: mean per-syllable exact CRF marginal log-prob
          - `min_syl_logp`: minimum per-syllable exact CRF marginal log-prob (worst tone)
          - `disagree_rate`: fraction of syllables where Viterbi tone != candidate tone
        If `return_viterbi=True`, also includes per-candidate Viterbi strings and confidences.
        """
        K = len(cand_syl_strings)
        crf_lp = np.zeros((K,), dtype=np.float64)
        emit_lp = np.zeros((K,), dtype=np.float64)
        min_lp = np.zeros((K,), dtype=np.float64)
        disagree = np.zeros((K,), dtype=np.float64)
        if K == 0:
            out: Dict[str, object] = {
                "crf_logp_per_syl": crf_lp,
                "emit_logp_per_syl": emit_lp,
                "min_syl_logp": min_lp,
                "disagree_rate": disagree,
                "n_unique_bases": 0,
            }
            if return_viterbi:
                out["viterbi_details"] = []
            return out

        parsed: List[Tuple[List[str], List[int]]] = []
        uniq_map: Dict[Tuple[str, ...], int] = {}
        uniq_bases: List[List[str]] = []
        cand_to_u: List[int] = []

        for s in cand_syl_strings:
            toks = s.split() if s else []
            bases, tones, _ = parse_syllabified_tokens(toks)
            if len(bases) > self.max_len:
                bases = bases[: self.max_len]
                tones = tones[: self.max_len]
            parsed.append((bases, tones))
            key = tuple(bases)
            uidx = uniq_map.get(key)
            if uidx is None:
                uidx = len(uniq_bases)
                uniq_map[key] = uidx
                uniq_bases.append(bases)
            cand_to_u.append(uidx)

        emits_u = self.predict_emissions_batch(uniq_bases, is_religious=is_religious, wb_seqs=None)

        # Solve CRF forward-backward + Viterbi in ONE vectorized batch over unique base sequences!
        U = len(uniq_bases)
        u_lens = [len(b) for b in uniq_bases]
        max_ul = max(1, max(u_lens))
        em_pad = np.zeros((U, max_ul, NUM_TONES), dtype=np.float32)
        for u_i, em in enumerate(emits_u):
            Lu = u_lens[u_i]
            if Lu > 0:
                em_pad[u_i, :Lu, :] = em
        log_Z_u, log_marg_u, vit_u, vit_sc_u = crf_forward_backward_viterbi_batch(
            em_pad, u_lens, self.crf_trans, self.crf_start, self.crf_end
        )

        vit_details = [] if return_viterbi else None
        for k in range(K):
            bases, tones = parsed[k]
            L = len(bases)
            if L == 0:
                if return_viterbi:
                    vit_details.append({"bases": [], "orig_tones": [], "vit_tones": [], "log_marg": None, "crf_gap": 0.0})
                continue
            u_i = cand_to_u[k]
            em = emits_u[u_i]
            log_Z = float(log_Z_u[u_i])
            log_marg = log_marg_u[u_i, :L, :]
            vit_path = vit_u[u_i, :L]
            vit_score = float(vit_sc_u[u_i])

            path_sc = crf_path_score(em, tones, self.crf_trans, self.crf_start, self.crf_end)
            crf_lp[k] = (path_sc - log_Z) / float(L)

            t_arr = np.asarray(tones, dtype=np.int64)
            pos_marg = log_marg[np.arange(L), t_arr]
            emit_lp[k] = float(np.mean(pos_marg))
            min_lp[k] = float(np.min(pos_marg))
            disagree[k] = float(np.mean(vit_path != t_arr))

            if return_viterbi:
                vit_details.append({
                    "bases": bases,
                    "orig_tones": tones,
                    "vit_tones": vit_path.tolist(),
                    "log_marg": log_marg,
                    "crf_gap": float(vit_score - path_sc),
                })

        out = {
            "crf_logp_per_syl": crf_lp,
            "emit_logp_per_syl": emit_lp,
            "min_syl_logp": min_lp,
            "disagree_rate": disagree,
            "n_unique_bases": len(uniq_bases),
        }
        if return_viterbi:
            out["viterbi_details"] = vit_details
        return out

    def propose_tone_swap(
        self,
        cand_syl_str: str,
        is_religious: bool,
        conf_thresh: float = 0.85,
        orig_max_prob: float = 0.20,
        full_viterbi: bool = False,
    ) -> Tuple[str, int, float]:
        """Propose a BiTone-6L-CRF tone-repaired variant of a syllabified hypothesis.

        Returns `(new_syl_str, n_flips, crf_gain)`.
        """
        toks = cand_syl_str.split() if cand_syl_str else []
        if not toks or len(toks) > self.max_len:
            return cand_syl_str, 0, 0.0
        bases, tones, _ = parse_syllabified_tokens(toks)
        L = len(bases)
        if L == 0:
            return cand_syl_str, 0, 0.0
        em = self.predict_emissions_batch([bases], is_religious=is_religious, wb_seqs=None)[0]
        _, log_marg, vit_path, _ = crf_forward_backward_viterbi(
            em, self.crf_trans, self.crf_start, self.crf_end
        )
        probs = np.exp(log_marg)
        new_tones = list(tones)
        n_flips = 0
        if full_viterbi:
            for i in range(L):
                vt = int(vit_path[i])
                if vt != tones[i]:
                    new_tones[i] = vt
                    n_flips += 1
        else:
            for i in range(L):
                vt = int(vit_path[i])
                ot = int(tones[i])
                if vt != ot and probs[i, vt] >= conf_thresh and probs[i, ot] <= orig_max_prob:
                    new_tones[i] = vt
                    n_flips += 1

        if n_flips == 0:
            return cand_syl_str, 0, 0.0
        old_sc = crf_path_score(em, tones, self.crf_trans, self.crf_start, self.crf_end)
        new_sc = crf_path_score(em, new_tones, self.crf_trans, self.crf_start, self.crf_end)
        new_str = " ".join(format_syl_with_tone(b, t) for b, t in zip(bases, new_tones))
        return new_str, n_flips, float(new_sc - old_sc)
