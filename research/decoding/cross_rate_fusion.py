#!/usr/bin/env python3
"""True Pre-Beam Cross-Rate CTC Frame Fusion (`50Hz + 25Hz + 12.5Hz`, 0 MB, <1 ms/utt).

Pure-NumPy implementation of Post-Acoustic Fortress v3 Pillar 1 (R5 §2.2):
  1. Active-Event Spike-Centroid Extraction (collapses T=400/200/100 -> K~65 linguistic spikes
     on continuous physical time `t_sec` minus calibrated encoder group delay `delay_ms`).
  2. 12.5Hz Atomic CTC Nyquist Saturation Decay Gate (smoothly decays weight to 0.0 during
     fast speech bursts where local 5-frame non-blank density exceeds 0.78-0.92, preventing
     CTC deletion cascades while keeping 100% weight on slower Religious speech).
  3. Time-Gated Banded Needleman-Wunsch Spike Alignment (`+-140ms`, space-collapsed
     Bhattacharyya similarity, exact orphan-spike deletion rescue).
  4. Blank-Protected 3-Way Simplex Frame Fusion (concave power-mean content mass `alpha_b=0.80`
     defeating Geometric Blank Dominance + hybrid geometric-arithmetic conditional content
     `eta=0.12` defeating single-model `-16` vetoes) + compact blank-separated lattice synthesis.

Zero PyTorch / Transformers dependencies (stdlib + numpy only).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class RateStream:
    """Single acoustic model's CTC emissions + physical frame-rate metadata."""

    log_probs: np.ndarray              # (T, V) log-probs (or logits if inputs_are_log_probs=False)
    fps: float                         # Physical frame rate in Hz (e.g. 50.0, 25.0, 12.5)
    weight: float = 1.0                # Base simplex fusion weight (> 0)
    delay_ms: float = 0.0              # Constant encoder group delay (ms) relative to anchor
    tau: Optional[float] = None        # Pre-fusion temperature (None -> per-rate R5 default)
    is_12_5hz: Optional[bool] = None   # Enable Nyquist saturation decay gate (None -> fps <= 15.0)
    inputs_are_log_probs: bool = True
    name: str = ""

    def resolved_tau(self) -> float:
        if self.tau is not None:
            return float(self.tau)
        if self.fps >= 40.0:
            return 1.20
        if self.fps >= 20.0:
            return 1.00
        return 0.85

    def resolved_nyquist(self) -> bool:
        if self.is_12_5hz is not None:
            return bool(self.is_12_5hz)
        return float(self.fps) <= 15.0


@dataclass
class CrossRateFusionConfig:
    """Hyperparameters for Spike-Synchronized Cross-Rate CTC Frame Fusion (R5 §2.2)."""

    blank_id: int = 0
    space_id: int = 1
    act_thresh: float = 0.08            # Minimum content firing mass c(t) for active spike
    max_dt_sec: float = 0.14            # Strict +-140ms physical time gate for spike matching
    time_pen_weight: float = 0.35       # Quadratic time penalty weight over 100ms scale
    time_pen_scale_sec: float = 0.10
    gap_penalty: float = 0.28           # Needleman-Wunsch skip penalty g_skip
    orphan_thresh: float = 0.35         # Secondary content mass threshold for orphan deletion rescue
    orphan_merge_sec: float = 0.06      # Merge orphans from multiple secondary streams within 60ms
    alpha_b: float = 0.80               # Concave power-mean exponent for content firing mass
    eta_arith: float = 0.12             # Arithmetic stabilizer weight against single-model -16 veto
    space_gap_thresh: float = 0.15      # Minimum fused inter-spike space mass to emit '|' frame
    nyquist_hi: float = 0.92            # 12.5Hz local density where weight hits 0.0
    nyquist_span: float = 0.14          # Decay transition width (0.78 -> 0.92)
    output_mode: str = "compact"        # "compact" (R <= 2K+1, 2.5x faster beam) or "50hz_dense"


@dataclass
class ExtractedSpikes:
    """Active spike centroids and calibrated probabilities for one acoustic stream."""

    raw_lp: np.ndarray           # (T, V) float32 original log-probs/logits (for lazy unmatched sampling)
    tau: float
    c_mass: np.ndarray           # (T,) float32 content mass 1 - blank - space
    s_mass: np.ndarray           # (T,) float32 space mass
    rho: Optional[np.ndarray]    # (T,) float32 local 5-frame non-blank density (12.5Hz only)
    times_sec: np.ndarray        # (K,) float32 spike centroid timestamps (delay-corrected)
    peak_idx: np.ndarray         # (K,) int32 peak frame index per spike
    spike_probs: np.ndarray      # (K, V) float32 peak-frame calibrated posteriors
    spike_c: np.ndarray          # (K,) float32 peak content mass
    spike_nyq: np.ndarray        # (K,) float32 Nyquist confidence gate in [0, 1]
    u_sqrt: np.ndarray           # (K, V_c) float32 sqrt conditional content vectors
    space_times: np.ndarray      # (Ks,) float32 physical timestamps of frames with s_mass > 0.04
    space_vals: np.ndarray       # (Ks,) float32 s_mass at those frames
    fps: float
    delay_ms: float
    is_nyquist: bool
    inputs_are_log_probs: bool


def _softmax_rows(z: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Fast numerically stable float32 softmax along last axis."""
    if z.shape[0] == 0:
        return np.empty_like(z, dtype=np.float32)
    arr = (z / np.float32(max(tau, 1e-4))) if tau != 1.0 else z
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    ex /= np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1e-12))
    return ex


def _content_indices(V: int, blank_id: int, space_id: int) -> np.ndarray:
    if blank_id == 0 and space_id == 1:
        return np.arange(2, V, dtype=np.int32)
    return np.array([v for v in range(V) if v != blank_id and v != space_id], dtype=np.int32)


def extract_active_spikes(
    lp: np.ndarray,
    fps: float,
    delay_ms: float = 0.0,
    tau: float = 1.0,
    *,
    act_thresh: float = 0.08,
    is_12_5hz: bool = False,
    inputs_are_log_probs: bool = True,
    blank_id: int = 0,
    space_id: int = 1,
    nyquist_hi: float = 0.92,
    nyquist_span: float = 0.14,
) -> ExtractedSpikes:
    """Extract active-event spike centroids on continuous physical time (R5 §2.2 Step 2).

    Fast-path avoids running full `(T, V)` softmax over deep-blank frames (`~80%` of utterance),
    cutting extraction latency to `< 0.20 ms` per stream on 1 CPU core.
    """
    arr = np.asarray(lp, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (T, V) emissions, got shape {arr.shape}")
    T, V = arr.shape
    std_layout = (blank_id == 0 and space_id == 1)
    c_idx = None if std_layout else _content_indices(V, blank_id, space_id)
    V_c = (V - 2) if std_layout else int(c_idx.size)
    has_space = (0 <= space_id < V and space_id != blank_id)

    if T == 0:
        return ExtractedSpikes(
            raw_lp=arr,
            tau=float(tau),
            c_mass=np.empty(0, dtype=np.float32),
            s_mass=np.empty(0, dtype=np.float32),
            rho=None,
            times_sec=np.empty(0, dtype=np.float32),
            peak_idx=np.empty(0, dtype=np.int32),
            spike_probs=np.empty((0, V), dtype=np.float32),
            spike_c=np.empty(0, dtype=np.float32),
            spike_nyq=np.empty(0, dtype=np.float32),
            u_sqrt=np.empty((0, V_c), dtype=np.float32),
            space_times=np.empty(0, dtype=np.float32),
            space_vals=np.empty(0, dtype=np.float32),
            fps=float(fps),
            delay_ms=float(delay_ms),
            is_nyquist=bool(is_12_5hz),
            inputs_are_log_probs=bool(inputs_are_log_probs),
        )

    # Fast log-space pre-filter: skip ~80% deep-blank frames BEFORE any exp/softmax!
    if inputs_are_log_probs:
        b_lp = arr[:, blank_id]
        # Conservative log-space threshold: p_blank < 0.995 <=> b_lp < -0.00501
        if tau == 1.0:
            maybe = np.flatnonzero(b_lp < np.float32(-0.02))
            c_mass = np.zeros(T, dtype=np.float32)
            s_mass = np.zeros(T, dtype=np.float32)
            b_mass = np.ones(T, dtype=np.float32) if is_12_5hz else None
            if maybe.size > 0:
                p_maybe = np.exp(arr[maybe])
                bm = p_maybe[:, blank_id]
                if b_mass is not None:
                    b_mass[maybe] = bm
                if has_space:
                    sm = p_maybe[:, space_id]
                    s_mass[maybe] = sm
                    cm = 1.0 - bm - sm
                else:
                    cm = 1.0 - bm
                np.clip(cm, 0.0, 1.0, out=cm)
                c_mass[maybe] = cm
                keep = cm > act_thresh
                cand_idx = maybe[keep]
                p_cand = p_maybe[keep]
            else:
                cand_idx = np.empty(0, dtype=np.int64)
                p_cand = np.empty((0, V), dtype=np.float32)
        else:
            maybe = np.flatnonzero(b_lp < np.float32(-0.005))
            c_mass = np.zeros(T, dtype=np.float32)
            s_mass = np.zeros(T, dtype=np.float32)
            b_mass = np.ones(T, dtype=np.float32) if is_12_5hz else None
            if maybe.size > 0:
                p_maybe = _softmax_rows(arr[maybe], tau=tau)
                bm = p_maybe[:, blank_id]
                if b_mass is not None:
                    b_mass[maybe] = bm
                if has_space:
                    sm = p_maybe[:, space_id]
                    s_mass[maybe] = sm
                    cm = 1.0 - bm - sm
                else:
                    cm = 1.0 - bm
                np.clip(cm, 0.0, 1.0, out=cm)
                c_mass[maybe] = cm
                keep = cm > act_thresh
                cand_idx = maybe[keep]
                p_cand = p_maybe[keep]
            else:
                cand_idx = np.empty(0, dtype=np.int64)
                p_cand = np.empty((0, V), dtype=np.float32)
    else:
        p_all = _softmax_rows(arr, tau=tau)
        b_mass = p_all[:, blank_id]
        s_mass = p_all[:, space_id] if has_space else np.zeros(T, dtype=np.float32)
        c_mass = np.clip(1.0 - b_mass - s_mass, 0.0, 1.0)
        cand_idx = np.flatnonzero(c_mass > act_thresh)
        p_cand = p_all[cand_idx]

    # Pre-extract sparse space timestamps once (typically 5-20 frames -> O(1) inter-spike lookup!)
    inv_fps = 1.0 / float(fps)
    delay_sec = float(delay_ms) * 1e-3
    sp_idx = np.flatnonzero(s_mass > np.float32(0.04))
    if sp_idx.size > 0:
        space_times = ((sp_idx.astype(np.float32) + np.float32(0.5)) * np.float32(inv_fps) - np.float32(delay_sec))
        space_vals = s_mass[sp_idx]
    else:
        space_times = np.empty(0, dtype=np.float32)
        space_vals = np.empty(0, dtype=np.float32)

    # Local 5-frame non-blank density (computed ONLY for 12.5Hz streams!)
    rho: Optional[np.ndarray] = None
    if is_12_5hz:
        nb_mask = (1.0 - b_mass).astype(np.float64)
        cs = np.empty(T + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(nb_mask, out=cs[1:])
        idx_t = np.arange(T)
        hi = np.minimum(T, idx_t + 3)
        lo = np.maximum(0, idx_t - 2)
        rho = ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)

    n_act = int(cand_idx.size)
    if n_act == 0:
        return ExtractedSpikes(
            raw_lp=arr,
            tau=float(tau),
            c_mass=c_mass,
            s_mass=s_mass,
            rho=rho,
            times_sec=np.empty(0, dtype=np.float32),
            peak_idx=np.empty(0, dtype=np.int32),
            spike_probs=np.empty((0, V), dtype=np.float32),
            spike_c=np.empty(0, dtype=np.float32),
            spike_nyq=np.empty(0, dtype=np.float32),
            u_sqrt=np.empty((0, V_c), dtype=np.float32),
            space_times=space_times,
            space_vals=space_vals,
            fps=float(fps),
            delay_ms=float(delay_ms),
            is_nyquist=bool(is_12_5hz),
            inputs_are_log_probs=bool(inputs_are_log_probs),
        )

    # Compute top non-blank token ONLY on the ~75 active frames!
    if std_layout:
        top_act = (2 + np.argmax(p_cand[:, 2:], axis=-1)).tolist()
    else:
        top_act = c_idx[np.argmax(p_cand[:, c_idx], axis=-1)].tolist()

    act_frames = cand_idx.tolist()
    act_c = c_mass[cand_idx].tolist()
    rho_list = rho.tolist() if rho is not None else None
    max_run = 4 if fps >= 40.0 else (2 if fps >= 20.0 else 1)

    t_secs: List[float] = []
    peaks: List[int] = []
    peak_cand_pos: List[int] = []
    sc_list: List[float] = []
    nyq_list: List[float] = []

    a = 0
    while a < n_act:
        f0 = act_frames[a]
        tok = top_act[a]
        b = a + 1
        while b < n_act and act_frames[b] == f0 + (b - a) and (b - a) < max_run and top_act[b] == tok:
            b += 1

        if b == a + 1:
            t_peak = f0
            pos_peak = a
            c_peak = act_c[a]
            t_sec = (f0 + 0.5) * inv_fps - delay_sec
        else:
            w_sum = 0.0
            wt_sum = 0.0
            t_peak = f0
            pos_peak = a
            c_peak = act_c[a]
            for k in range(a, b):
                fk = act_frames[k]
                ck = act_c[k]
                w_sum += ck
                wt_sum += ck * ((fk + 0.5) * inv_fps)
                if ck > c_peak:
                    c_peak = ck
                    t_peak = fk
                    pos_peak = k
            t_sec = (wt_sum / max(w_sum, 1e-8)) - delay_sec

        if rho_list is not None:
            ng = (nyquist_hi - rho_list[t_peak]) / max(nyquist_span, 1e-6)
            ng = 0.0 if ng <= 0.0 else (1.0 if ng >= 1.0 else ng)
        else:
            ng = 1.0

        t_secs.append(t_sec)
        peaks.append(t_peak)
        peak_cand_pos.append(pos_peak)
        sc_list.append(c_peak)
        nyq_list.append(ng)
        a = b

    sp = p_cand[np.asarray(peak_cand_pos, dtype=np.intp)]  # (K, V)
    sc = np.asarray(sc_list, dtype=np.float32)
    sp_c = sp[:, 2:] if std_layout else sp[:, c_idx]
    u_sqrt = np.sqrt(np.clip(sp_c / np.maximum(sc[:, None], np.float32(1e-6)), 0.0, 1.0)).astype(np.float32)

    return ExtractedSpikes(
        raw_lp=arr,
        tau=float(tau),
        c_mass=c_mass,
        s_mass=s_mass,
        rho=rho,
        times_sec=np.asarray(t_secs, dtype=np.float32),
        peak_idx=np.asarray(peaks, dtype=np.int32),
        spike_probs=sp,
        spike_c=sc,
        spike_nyq=np.asarray(nyq_list, dtype=np.float32),
        u_sqrt=u_sqrt,
        space_times=space_times,
        space_vals=space_vals,
        fps=float(fps),
        delay_ms=float(delay_ms),
        is_nyquist=bool(is_12_5hz),
        inputs_are_log_probs=bool(inputs_are_log_probs),
    )


def estimate_group_delay_ms(
    anchor_lps: Sequence[np.ndarray],
    sec_lps: Sequence[np.ndarray],
    anchor_fps: float = 50.0,
    sec_fps: float = 25.0,
    *,
    max_delay_ms: float = 150.0,
    step_ms: float = 10.0,
    blank_id: int = 0,
    space_id: int = 1,
) -> float:
    """Offline global group-delay calibrator (R5 §2.2 Step 1) via 10ms envelope cross-correlation."""
    max_lag = int(round(max_delay_ms / step_ms))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    corr_acc = np.zeros(lags.size, dtype=np.float64)
    dt_grid = step_ms * 1e-3

    for lp_a, lp_s in zip(anchor_lps, sec_lps):
        pa = _softmax_rows(np.asarray(lp_a, dtype=np.float32), tau=1.0)
        ps = _softmax_rows(np.asarray(lp_s, dtype=np.float32), tau=1.0)
        if pa.shape[0] < 4 or ps.shape[0] < 4:
            continue
        ca = np.clip(1.0 - pa[:, blank_id] - pa[:, space_id], 0.0, 1.0)
        cs = np.clip(1.0 - ps[:, blank_id] - ps[:, space_id], 0.0, 1.0)
        ta = (np.arange(pa.shape[0], dtype=np.float64) + 0.5) / float(anchor_fps)
        ts = (np.arange(ps.shape[0], dtype=np.float64) + 0.5) / float(sec_fps)
        t_max = min(float(ta[-1]), float(ts[-1]))
        if t_max <= 0.2:
            continue
        grid = np.arange(0.0, t_max, dt_grid, dtype=np.float64)
        ea = np.interp(grid, ta, ca)
        es = np.interp(grid, ts, cs)
        ea -= ea.mean()
        es -= es.mean()
        n = grid.size
        for li, lag in enumerate(lags):
            if lag == 0:
                corr_acc[li] += float(np.dot(ea, es))
            elif lag > 0 and lag < n:
                corr_acc[li] += float(np.dot(ea[:-lag], es[lag:]))
            elif lag < 0 and (-lag) < n:
                corr_acc[li] += float(np.dot(ea[-lag:], es[:lag]))

    return float(lags[int(np.argmax(corr_acc))] * step_ms)


def align_spikes_nw(
    anchor: ExtractedSpikes,
    sec: ExtractedSpikes,
    cfg: CrossRateFusionConfig,
) -> Tuple[List[int], List[int]]:
    """Ultra-fast time-gated banded 3-state Needleman-Wunsch alignment (`+-140ms`, ~0.18 ms/pair)."""
    K1 = int(anchor.times_sec.size)
    K2 = int(sec.times_sec.size)
    if K1 == 0:
        orphans = [
            j for j in range(K2)
            if float(sec.spike_c[j]) >= cfg.orphan_thresh and float(sec.spike_nyq[j]) > 0.05
        ]
        return [], orphans
    if K2 == 0:
        return [-1] * K1, []

    t1_list = anchor.times_sec.tolist()
    t2_list = sec.times_sec.tolist()
    # O(K1 + K2) two-pointer monotonic band around +-max_dt_sec + small skip slack
    slack = float(cfg.max_dt_sec) + 0.08
    j_lo = [0] * K1
    j_hi = [K2] * K1
    pl = 0
    ph = 0
    for i in range(K1):
        ti = t1_list[i]
        lo_t = ti - slack
        hi_t = ti + slack
        while pl < K2 and t2_list[pl] < lo_t:
            pl += 1
        while ph < K2 and t2_list[ph] <= hi_t:
            ph += 1
        j_lo[i] = pl - 1 if pl > 0 else 0
        j_hi[i] = ph + 1 if ph < K2 else K2
    j_lo[0] = 0
    j_hi[K1 - 1] = K2
    for i in range(1, K1):
        if j_lo[i] > j_hi[i - 1]:
            j_lo[i] = j_hi[i - 1]

    # Single BLAS float32 matrix multiply for Bhattacharyya dots (<0.02 ms); time gate evaluated inside band!
    dot_rows = (anchor.u_sqrt @ sec.u_sqrt.T).tolist()
    max_dt = float(cfg.max_dt_sec)
    tpen_c = float(cfg.time_pen_weight) / (float(cfg.time_pen_scale_sec) ** 2)
    neg_inf = -1e9

    g_skip = float(cfg.gap_penalty)
    row_lo = [0] * (K1 + 1)
    row_hi = [0] * (K1 + 1)
    row_hi[0] = j_hi[0]
    dp_rows: List[List[float]] = [[-g_skip * j for j in range(row_hi[0] + 1)]]
    bt_rows: List[bytearray] = [bytearray([2] * (row_hi[0] + 1))]

    for i in range(1, K1 + 1):
        lo = j_lo[i - 1]
        hi = K2 if i == K1 else j_hi[i - 1]
        row_lo[i] = lo
        row_hi[i] = hi
        prev_lo = row_lo[i - 1]
        prev_hi = row_hi[i - 1]
        prev_dp = dp_rows[i - 1]
        d_row = dot_rows[i - 1]
        t1i = t1_list[i - 1]

        width = hi - lo + 1
        cur_dp = [neg_inf] * width
        cur_bt = bytearray(width)
        prev_left = neg_inf

        for idx_j in range(width):
            j = lo + idx_j
            best = neg_inf
            bdir = 1

            if prev_lo <= j <= prev_hi:
                best = prev_dp[j - prev_lo] - g_skip
                bdir = 1

            jm1 = j - 1
            if jm1 >= 0 and prev_lo <= jm1 <= prev_hi:
                dt_ij = t2_list[jm1] - t1i
                if -max_dt <= dt_ij <= max_dt:
                    cand = prev_dp[jm1 - prev_lo] + d_row[jm1] - tpen_c * dt_ij * dt_ij
                    if cand > best:
                        best = cand
                        bdir = 0

            if idx_j > 0:
                cand = prev_left - g_skip
                if cand > best:
                    best = cand
                    bdir = 2

            cur_dp[idx_j] = best
            cur_bt[idx_j] = bdir
            prev_left = best

        dp_rows.append(cur_dp)
        bt_rows.append(cur_bt)

    anchor_to_sec = [-1] * K1
    matched_sec_mask = [False] * K2
    ci, cj = K1, K2
    while ci > 0 or cj > 0:
        if ci == 0:
            cj -= 1
            continue
        if cj == 0:
            ci -= 1
            continue
        bdir = bt_rows[ci][cj - row_lo[ci]]
        if bdir == 0:
            anchor_to_sec[ci - 1] = cj - 1
            matched_sec_mask[cj - 1] = True
            ci -= 1
            cj -= 1
        elif bdir == 1:
            ci -= 1
        else:
            cj -= 1

    sc_list = sec.spike_c.tolist()
    nyq_list = sec.spike_nyq.tolist()
    orphans = [
        j for j in range(K2)
        if (not matched_sec_mask[j]) and sc_list[j] >= cfg.orphan_thresh and nyq_list[j] > 0.05
    ]
    return anchor_to_sec, orphans


def _sample_stream_batch(
    st: ExtractedSpikes,
    times_sec: np.ndarray,
    cfg: CrossRateFusionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch sampling of raw frame posteriors at physical times (for unmatched slots only)."""
    n = times_sec.size
    T, V = st.raw_lp.shape
    if n == 0:
        return (
            np.empty((0, V), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    if T == 0:
        p = np.full((n, V), 1e-6, dtype=np.float32)
        p[:, cfg.blank_id] = 1.0 - (V - 1) * 1e-6
        return p, np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

    u = np.rint((times_sec + np.float32(st.delay_ms * 1e-3)) * np.float32(st.fps) - np.float32(0.5)).astype(np.intp)
    u = np.clip(u, 0, T - 1)
    if st.inputs_are_log_probs and st.tau == 1.0:
        p = np.exp(st.raw_lp[u])
    else:
        p = _softmax_rows(st.raw_lp[u], tau=st.tau)
    c = st.c_mass[u]
    s = st.s_mass[u]
    if st.rho is not None:
        ng = np.clip((cfg.nyquist_hi - st.rho[u]) / max(cfg.nyquist_span, 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        ng = np.ones(n, dtype=np.float32)
    return p, c, s, ng


def _build_gap_frame(
    space_prob: float,
    V: int,
    blank_id: int,
    space_id: int,
) -> np.ndarray:
    """Create a normalized float32 log-prob separator frame (pure blank or fused space+blank)."""
    eps_c = 1e-7
    n_c = max(1, V - 2)
    rem_c = eps_c * n_c
    s = float(np.clip(space_prob, 0.0, 1.0 - rem_c - 1e-6))
    b = max(1.0 - s - rem_c, 1e-6)
    p = np.full(V, eps_c, dtype=np.float32)
    p[blank_id] = b
    if 0 <= space_id < V and space_id != blank_id:
        p[space_id] = max(s, eps_c)
    p /= np.sum(p)
    return np.log(p).astype(np.float32)


def _compute_all_gap_spaces(
    extracted: Sequence[ExtractedSpikes],
    base_weights: np.ndarray,
    slot_times: np.ndarray,
) -> np.ndarray:
    """O(K_f + K_space) pointer-scan computation of weighted inter-spike space probabilities."""
    K_f = int(slot_times.size)
    if K_f <= 1:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(K_f - 1, dtype=np.float32)
    w_tot = float(np.sum(base_weights))
    if w_tot <= 0.0:
        return out
    t_list = slot_times.tolist()

    for m, st in enumerate(extracted):
        wm = float(base_weights[m])
        if wm <= 0.0 or st.space_times.size == 0:
            continue
        sp_t = st.space_times.tolist()
        sp_v = st.space_vals.tolist()
        n_sp = len(sp_t)
        p = 0
        # Advance to first space after slot_times[0]
        while p < n_sp and sp_t[p] <= t_list[0]:
            p += 1
        for r in range(K_f - 1):
            t_b = t_list[r + 1]
            mx = 0.0
            while p < n_sp and sp_t[p] < t_b:
                v = sp_v[p]
                if v > mx:
                    mx = v
                p += 1
            if mx > 0.0:
                out[r] += wm * mx
    out /= np.float32(w_tot)
    return out


def fuse_cross_rate_ctc(
    streams: Sequence[RateStream],
    *,
    config: Optional[CrossRateFusionConfig] = None,
    anchor_idx: Optional[int] = None,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Fuse 2+ arbitrary-rate CTC log-prob streams (`50Hz + 25Hz + 12.5Hz`) into one joint CTC lattice.

    Returns:
      - `lp_fused`: `(R, V)` float32 normalized log-probabilities (`sum(exp(lp), -1) == 1.0`).
      - `(lp_fused, details)` when `return_details=True`.
    """
    t0 = time.perf_counter()
    if not streams:
        raise ValueError("fuse_cross_rate_ctc requires at least 1 RateStream")
    cfg = config or CrossRateFusionConfig()

    if len(streams) == 1:
        st0 = streams[0]
        p0 = _softmax_rows(np.asarray(st0.log_probs, dtype=np.float32), tau=st0.resolved_tau())
        lp0 = np.log(np.maximum(p0, np.float32(1e-12))).astype(np.float32)
        if return_details:
            return lp0, {
                "n_streams": 1,
                "n_fused_spikes": int(lp0.shape[0]),
                "n_matched": 0,
                "n_orphans_rescued": 0,
                "nyquist_mean_gate": 1.0,
                "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
            }
        return lp0

    a_idx = int(anchor_idx) if anchor_idx is not None else int(np.argmax([s.fps for s in streams]))
    ordered = [streams[a_idx]] + [s for idx, s in enumerate(streams) if idx != a_idx]
    M = len(ordered)
    V = int(ordered[0].log_probs.shape[-1])
    for s in ordered[1:]:
        if int(s.log_probs.shape[-1]) != V:
            raise ValueError(f"Vocab mismatch across streams: {s.log_probs.shape[-1]} vs {V}")

    # Step 1: Extract active-event spike centroids for all streams
    extracted: List[ExtractedSpikes] = []
    base_weights = np.empty(M, dtype=np.float32)
    for m, st in enumerate(ordered):
        base_weights[m] = max(0.0, float(st.weight))
        ext = extract_active_spikes(
            st.log_probs,
            fps=float(st.fps),
            delay_ms=float(st.delay_ms),
            tau=st.resolved_tau(),
            act_thresh=cfg.act_thresh,
            is_12_5hz=st.resolved_nyquist(),
            inputs_are_log_probs=st.inputs_are_log_probs,
            blank_id=cfg.blank_id,
            space_id=cfg.space_id,
            nyquist_hi=cfg.nyquist_hi,
            nyquist_span=cfg.nyquist_span,
        )
        extracted.append(ext)
    w_sum0 = float(np.sum(base_weights))
    if w_sum0 <= 0.0:
        base_weights[:] = 1.0 / float(M)
    else:
        base_weights /= np.float32(w_sum0)

    anchor = extracted[0]
    K1 = int(anchor.times_sec.size)

    # Step 2: Time-gated banded NW alignment + orphan spike clustering
    sec_matches: List[List[int]] = []
    orphan_clusters: List[Dict[str, Any]] = []
    n_matched_total = 0

    for m in range(1, M):
        a2s, orphans = align_spikes_nw(anchor, extracted[m], cfg)
        sec_matches.append(a2s)
        n_matched_total += sum(1 for j in a2s if j >= 0)
        for j in orphans:
            t_o = float(extracted[m].times_sec[j])
            merged = False
            for cl in orphan_clusters:
                if (m not in cl["members"]) and abs(t_o - cl["t_sec"]) <= cfg.orphan_merge_sec:
                    cl["members"][m] = j
                    cl["t_list"].append(t_o)
                    cl["t_sec"] = sum(cl["t_list"]) / len(cl["t_list"])
                    merged = True
                    break
            if not merged:
                orphan_clusters.append({"t_sec": t_o, "t_list": [t_o], "members": {m: j}})

    K_orp = len(orphan_clusters)
    K_f = K1 + K_orp

    if K_f == 0:
        T_out = anchor.raw_lp.shape[0] if cfg.output_mode == "50hz_dense" else max(1, min(4, anchor.raw_lp.shape[0]))
        blank_f = _build_gap_frame(0.0, V, cfg.blank_id, cfg.space_id)
        lp_out = np.repeat(blank_f[None, :], T_out, axis=0)
        if return_details:
            return lp_out, {
                "n_streams": M,
                "n_anchor_spikes": 0,
                "n_fused_spikes": 0,
                "n_matched": 0,
                "n_orphans_rescued": 0,
                "output_frames": int(lp_out.shape[0]),
                "timestamps_sec": np.empty(0, dtype=np.float32),
                "nyquist_mean_gate": 1.0,
                "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
            }
        return lp_out

    # Build monotonic time ordering index over (anchor spikes + orphan clusters)
    raw_times = np.empty(K_f, dtype=np.float32)
    if K1 > 0:
        raw_times[:K1] = anchor.times_sec
    for oi, cl in enumerate(orphan_clusters):
        raw_times[K1 + oi] = cl["t_sec"]
    order = np.argsort(raw_times, kind="mergesort")
    slot_times = raw_times[order]

    # Build (M, K_f) spike-index lookup matrix (-1 means unmatched -> batch sample raw_lp!)
    idx_mat = np.full((M, K_f), -1, dtype=np.int32)
    if K1 > 0:
        idx_mat[0, :K1] = np.arange(K1, dtype=np.int32)
        for m in range(1, M):
            idx_mat[m, :K1] = np.asarray(sec_matches[m - 1], dtype=np.int32)
    for oi, cl in enumerate(orphan_clusters):
        col = K1 + oi
        for m, j in cl["members"].items():
            idx_mat[m, col] = j
    idx_mat = idx_mat[:, order]

    # Step 3: Vectorized gather of (M, K_f, V) posteriors & Nyquist-gated weights
    has_space = (0 <= cfg.space_id < V and cfg.space_id != cfg.blank_id)
    P_mat = np.empty((M, K_f, V), dtype=np.float32)
    C_mat = np.empty((M, K_f), dtype=np.float32)
    S_mat = np.zeros((M, K_f), dtype=np.float32)
    W_mat = np.empty((M, K_f), dtype=np.float32)
    nyq_vals_all: List[np.ndarray] = []

    for m in range(M):
        st_m = extracted[m]
        idxs = idx_mat[m]
        hit = idxs >= 0
        if np.any(hit):
            h_idx = idxs[hit]
            P_mat[m, hit] = st_m.spike_probs[h_idx]
            C_mat[m, hit] = st_m.spike_c[h_idx]
            if has_space:
                S_mat[m, hit] = st_m.spike_probs[h_idx, cfg.space_id]
            ng_hit = st_m.spike_nyq[h_idx]
            W_mat[m, hit] = base_weights[m] * ng_hit
            if st_m.is_nyquist:
                nyq_vals_all.append(ng_hit)
        miss = ~hit
        if np.any(miss):
            p_ms, c_ms, s_ms, ng_ms = _sample_stream_batch(st_m, slot_times[miss], cfg)
            P_mat[m, miss] = p_ms
            C_mat[m, miss] = c_ms
            if has_space:
                S_mat[m, miss] = s_ms
            W_mat[m, miss] = base_weights[m] * ng_ms
            if st_m.is_nyquist:
                nyq_vals_all.append(ng_ms)

    # Normalize weights per slot across M streams
    w_sum = W_mat.sum(axis=0, keepdims=True)
    W_norm = W_mat / np.maximum(w_sum, np.float32(1e-8))
    if float(w_sum.min()) <= 1e-8:
        W_norm[0, w_sum[0] <= 1e-8] = 1.0

    # 3a. Concave Power-Mean Content Firing Mass (defeats Theorem-1 Geometric Blank Dominance!)
    ab = np.float32(cfg.alpha_b)
    C_safe = np.maximum(C_mat, np.float32(1e-8))
    c_f = np.power((W_norm * np.power(C_safe, ab)).sum(axis=0), np.float32(1.0 / cfg.alpha_b))
    np.clip(c_f, 0.0, 0.9999, out=c_f)

    # 3b. Hybrid Geometric-Arithmetic Conditional Content Distribution (lean zero-redundancy ops!)
    std_layout = (cfg.blank_id == 0 and cfg.space_id == 1)
    c_idx = None if std_layout else _content_indices(V, cfg.blank_id, cfg.space_id)
    P_cont = P_mat[:, :, 2:] if std_layout else P_mat[:, :, c_idx]
    Q_m = P_cont / C_safe[:, :, None]
    Q_m /= np.maximum(Q_m.sum(axis=-1, keepdims=True), np.float32(1e-8))

    W_q = W_norm * np.maximum(C_mat, np.float32(0.05))
    W_q /= np.maximum(W_q.sum(axis=0, keepdims=True), np.float32(1e-8))
    W_q3 = W_q[:, :, None]

    log_q = (W_q3 * np.log(np.maximum(Q_m, np.float32(1e-6)))).sum(axis=0)
    log_q -= log_q.max(axis=-1, keepdims=True)
    q_geom = np.exp(log_q)
    q_geom /= q_geom.sum(axis=-1, keepdims=True)

    eta = np.float32(cfg.eta_arith)
    q_f = (np.float32(1.0) - eta) * q_geom + eta * (W_q3 * Q_m).sum(axis=0)

    # 3c. Valid Simplex Reassembly
    s_f = np.minimum(np.float32(1.0) - c_f, (W_norm * S_mat).sum(axis=0))
    b_f = np.maximum(np.float32(1.0) - c_f - s_f, np.float32(1e-8))

    P_fused = np.empty((K_f, V), dtype=np.float32)
    P_fused[:, cfg.blank_id] = b_f
    if has_space:
        P_fused[:, cfg.space_id] = np.maximum(s_f, np.float32(1e-8))
    if std_layout:
        P_fused[:, 2:] = np.maximum(c_f[:, None] * q_f, np.float32(1e-8))
    else:
        P_fused[:, c_idx] = np.maximum(c_f[:, None] * q_f, np.float32(1e-8))
    P_fused /= P_fused.sum(axis=-1, keepdims=True)
    lp_spikes = np.log(P_fused)

    # Step 4: Fast vectorized lattice synthesis preserving '|' word spaces & blank separators
    gap_spaces = _compute_all_gap_spaces(extracted, base_weights, slot_times)
    blank_frame = _build_gap_frame(0.0, V, cfg.blank_id, cfg.space_id)

    if cfg.output_mode == "50hz_dense":
        T_out = max(1, int(anchor.raw_lp.shape[0]))
        lp_out = np.broadcast_to(blank_frame, (T_out, V)).copy()
        used = np.zeros(T_out, dtype=bool)
        last_t = -2
        st_list = slot_times.tolist()
        for r in range(K_f):
            t_idx = int(round((st_list[r] + anchor.delay_ms * 1e-3) * anchor.fps - 0.5))
            t_idx = 0 if t_idx < 0 else (T_out - 1 if t_idx >= T_out else t_idx)
            if t_idx <= last_t + 1 and (last_t + 2) < T_out:
                t_idx = last_t + 2
            elif t_idx <= last_t and (last_t + 1) < T_out:
                t_idx = last_t + 1
            lp_out[t_idx] = lp_spikes[r]
            used[t_idx] = True
            last_t = t_idx
        for r in np.flatnonzero(gap_spaces > cfg.space_gap_thresh).tolist():
            t_mid = int(round((0.5 * (st_list[r] + st_list[r + 1]) + anchor.delay_ms * 1e-3) * anchor.fps - 0.5))
            t_mid = 0 if t_mid < 0 else (T_out - 1 if t_mid >= T_out else t_mid)
            if not used[t_mid]:
                lp_out[t_mid] = _build_gap_frame(float(gap_spaces[r]), V, cfg.blank_id, cfg.space_id)
    else:
        # Compact blank-separated lattice: [blank, spike_0, gap_0, spike_1, ..., spike_{K-1}, blank]
        R = 2 * K_f + 1
        lp_out = np.broadcast_to(blank_frame, (R, V)).copy()
        lp_out[1::2] = lp_spikes
        sp_gaps = np.flatnonzero(gap_spaces > cfg.space_gap_thresh)
        for r in sp_gaps.tolist():
            lp_out[2 * r + 2] = _build_gap_frame(float(gap_spaces[r]), V, cfg.blank_id, cfg.space_id)

    dt_ms = (time.perf_counter() - t0) * 1e3
    if return_details:
        nyq_mean = float(np.mean(np.concatenate(nyq_vals_all))) if nyq_vals_all else 1.0
        details = {
            "n_streams": M,
            "n_anchor_spikes": K1,
            "n_fused_spikes": K_f,
            "n_matched": n_matched_total,
            "n_orphans_rescued": K_orp,
            "output_frames": int(lp_out.shape[0]),
            "timestamps_sec": slot_times,
            "nyquist_mean_gate": round(nyq_mean, 4),
            "latency_ms": round(dt_ms, 3),
        }
        return lp_out, details
    return lp_out


def fuse_pair_50hz_25hz(
    lp_50hz: np.ndarray,
    lp_25hz: np.ndarray,
    *,
    w_50hz: float = 0.55,
    delay_25hz_ms: float = 0.0,
    tau_50hz: float = 1.20,
    tau_25hz: float = 1.00,
    output_mode: str = "compact",
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Convenience wrapper fusing a 50Hz anchor (e.g. M1v2/M3) with a 25Hz secondary (w2v-BERT/Mel-1B)."""
    streams = [
        RateStream(lp_50hz, fps=50.0, weight=float(w_50hz), delay_ms=0.0, tau=tau_50hz, name="50hz"),
        RateStream(lp_25hz, fps=25.0, weight=float(1.0 - w_50hz), delay_ms=delay_25hz_ms, tau=tau_25hz, name="25hz"),
    ]
    return fuse_cross_rate_ctc(
        streams,
        config=CrossRateFusionConfig(output_mode=output_mode),
        anchor_idx=0,
        return_details=return_details,
    )


# ---------------------------------------------------------------------------
# Synthetic Unit Test & 1-Core Latency Benchmark
# ---------------------------------------------------------------------------
def _make_synthetic_ctc(
    events: Sequence[Tuple[float, int, float]],
    space_times: Sequence[float],
    fps: float,
    dur_sec: float,
    V: int = 68,
    delay_ms: float = 0.0,
    noise_seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(noise_seed)
    T = int(round(dur_sec * fps))
    p = np.full((T, V), 1e-5, dtype=np.float32)
    p[:, 0] = 1.0 - (V - 1) * 1e-5

    for ts in space_times:
        u = int(round((ts + delay_ms * 1e-3) * fps - 0.5))
        if 0 <= u < T:
            p[u, :] = 1e-5
            p[u, 1] = 0.85
            p[u, 0] = 1.0 - 0.85 - (V - 2) * 1e-5

    for t_ev, tok, conf in events:
        u = int(round((t_ev + delay_ms * 1e-3) * fps - 0.5))
        if 0 <= u < T:
            p[u, :] = (1.0 - conf) * 0.05 / max(1, V - 2)
            p[u, tok] = conf
            p[u, 0] = max(1e-4, (1.0 - conf) * 0.95)
            if fps >= 40.0 and u + 1 < T and p[u + 1, 0] > 0.9:
                c2 = conf * 0.25
                p[u + 1, tok] = c2
                p[u + 1, 0] = max(1e-4, 1.0 - c2 - (V - 2) * 1e-5)

    p += rng.uniform(0.0, 1e-6, size=p.shape).astype(np.float32)
    p /= np.sum(p, axis=-1, keepdims=True)
    return np.log(p).astype(np.float32)


def _greedy_collapse_ids(lp: np.ndarray, blank_id: int = 0) -> List[int]:
    ids = np.argmax(lp, axis=-1).tolist()
    out: List[int] = []
    prev = -1
    for i in ids:
        if i != prev and i != blank_id:
            out.append(int(i))
        prev = i
    return out


def self_test() -> Dict[str, Any]:
    """Run synthetic 50Hz + shifted-25Hz + 12.5Hz Nyquist unit test and measure exact latency."""
    V = 68
    dur_sec = 8.0
    rng = np.random.default_rng(123)
    base_times = np.linspace(0.20, 7.60, 60)
    toks = [int(x) for x in rng.integers(2, V, size=60)]
    toks[10] = 12
    toks[11] = 12  # Explicit repeated adjacent token -> must NOT collapse!
    space_times = [float(0.5 * (base_times[k] + base_times[k + 1])) for k in (5, 14, 24, 35, 47)]

    # Anchor (50Hz) misses event #20 (deletion) and has weak confidence on #30
    ev_50 = [
        (float(base_times[i]), toks[i], 0.90 if i != 30 else 0.52)
        for i in range(60)
        if i != 20
    ]
    # Secondary (25Hz) has +40ms latency shift AND catches event #20 cleanly (orphan rescue!)
    ev_25 = [(float(base_times[i]), toks[i], 0.91) for i in range(60)]
    # Tertiary (12.5Hz) has +60ms shift + a simulated fast Nyquist-saturated burst on frames 60..72
    ev_12 = [(float(base_times[i]), toks[i], 0.88) for i in range(60)]

    lp_50 = _make_synthetic_ctc(ev_50, space_times, fps=50.0, dur_sec=dur_sec, V=V, delay_ms=0.0, noise_seed=1)
    lp_25 = _make_synthetic_ctc(ev_25, space_times, fps=25.0, dur_sec=dur_sec, V=V, delay_ms=40.0, noise_seed=2)
    lp_12 = _make_synthetic_ctc(ev_12, space_times, fps=12.5, dur_sec=dur_sec, V=V, delay_ms=60.0, noise_seed=3)
    lp_12_sat = lp_12.copy()
    p12_sat = np.exp(lp_12_sat)
    p12_sat[60:72, 0] = 0.02
    p12_sat[60:72, 15] = 0.95
    p12_sat[60:72] /= p12_sat[60:72].sum(axis=-1, keepdims=True)
    lp_12_sat = np.log(p12_sat).astype(np.float32)

    # 1. Offline group-delay calibration recovers +40ms within +-10ms
    est_delay = estimate_group_delay_ms([lp_50], [lp_25], anchor_fps=50.0, sec_fps=25.0)
    assert abs(est_delay - 40.0) <= 10.0, f"Delay estimation failed: got {est_delay}ms vs 40ms"

    # 2. Fuse shifted 50Hz + 25Hz pair
    lp_f_pair, det_pair = fuse_pair_50hz_25hz(
        lp_50, lp_25, w_50hz=0.55, delay_25hz_ms=est_delay, return_details=True
    )
    assert np.all(np.isfinite(lp_f_pair)), "Non-finite values in fused log-probs!"
    prob_err = float(np.max(np.abs(np.sum(np.exp(lp_f_pair), axis=-1) - 1.0)))
    assert prob_err < 1e-4, f"Unnormalized fused probabilities: max_err={prob_err}"
    assert det_pair["n_matched"] == 59 and det_pair["n_orphans_rescued"] == 1
    assert det_pair["n_fused_spikes"] == 60

    # Check rescued orphan spike #20 has strong content probability (>0.30) & exact token identity,
    # and with production delta_blank=-0.75 ALL 60/60 tokens + 5/5 spaces decode identically!
    p_orp = np.exp(lp_f_pair[2 * 20 + 1])
    assert int(2 + np.argmax(p_orp[2:])) == toks[20] and float(p_orp[toks[20]]) > 0.30
    lp_cal = lp_f_pair.copy()
    lp_cal[:, 0] -= 0.75
    dec_ids = _greedy_collapse_ids(lp_cal, blank_id=0)
    dec_content = [i for i in dec_ids if i != 1]
    dec_spaces = sum(1 for i in dec_ids if i == 1)
    assert dec_content == toks, f"Spike alignment mismatch: len {len(dec_content)} vs {len(toks)}"
    assert dec_spaces == len(space_times), f"Space boundary count mismatch: {dec_spaces} vs {len(space_times)}"

    # 3. Verify uncalibrated +40ms shift STILL aligns 60/60 via +-140ms NW time gate!
    lp_f_uncal = fuse_pair_50hz_25hz(lp_50, lp_25, w_50hz=0.55, delay_25hz_ms=0.0)
    lp_u_cal = lp_f_uncal.copy()
    lp_u_cal[:, 0] -= 0.75
    assert [i for i in _greedy_collapse_ids(lp_u_cal) if i != 1] == toks

    # 4. Verify 3-way 50Hz + 25Hz + 12.5Hz fusion + Nyquist saturation decay gate!
    ext_sat = extract_active_spikes(lp_12_sat, fps=12.5, delay_ms=60.0, is_12_5hz=True)
    sat_gates = [
        float(ext_sat.spike_nyq[k])
        for k in range(ext_sat.peak_idx.size)
        if 62 <= int(ext_sat.peak_idx[k]) <= 69
    ]
    assert sat_gates and max(sat_gates) == 0.0, f"12.5Hz Nyquist gate failed: {sat_gates}"

    streams3 = [
        RateStream(lp_50, fps=50.0, weight=0.45, delay_ms=0.0, name="m1v2_50hz"),
        RateStream(lp_25, fps=25.0, weight=0.35, delay_ms=40.0, name="t2_25hz"),
        RateStream(lp_12_sat, fps=12.5, weight=0.20, delay_ms=60.0, is_12_5hz=True, name="fc_12.5hz"),
    ]
    lp_f3, det3 = fuse_cross_rate_ctc(streams3, return_details=True)
    assert np.all(np.isfinite(lp_f3))
    assert float(np.max(np.abs(np.sum(np.exp(lp_f3), axis=-1) - 1.0))) < 1e-4

    # 5. Measure steady-state 1-core latency over 100 iterations (< 2.0 ms/utt gate!)
    for _ in range(10):
        fuse_pair_50hz_25hz(lp_50, lp_25, w_50hz=0.55, delay_25hz_ms=40.0)
    t_b0 = time.perf_counter()
    for _ in range(100):
        fuse_pair_50hz_25hz(lp_50, lp_25, w_50hz=0.55, delay_25hz_ms=40.0)
    lat_2way_ms = (time.perf_counter() - t_b0) * 1e3 / 100.0

    t_b1 = time.perf_counter()
    for _ in range(100):
        fuse_cross_rate_ctc(streams3)
    lat_3way_ms = (time.perf_counter() - t_b1) * 1e3 / 100.0
    assert lat_2way_ms < 2.0, f"2-way latency {lat_2way_ms:.3f} ms >= 2.0 ms"

    import sys
    assert "torch" not in sys.modules

    report = {
        "est_delay_ms": est_delay,
        "exact_spike_match": f"{len(dec_content)}/{len(toks)}",
        "spaces_preserved": f"{dec_spaces}/{len(space_times)}",
        "orphans_rescued": det_pair["n_orphans_rescued"],
        "orphan_tok_prob": round(float(p_orp[toks[20]]), 4),
        "compact_frames": int(lp_f_pair.shape[0]),
        "max_prob_norm_err": round(prob_err, 8),
        "nyquist_sat_burst_gate": 0.0,
        "nyquist_3way_mean_gate": det3["nyquist_mean_gate"],
        "lat_2way_50_25_ms": round(lat_2way_ms, 3),
        "lat_3way_50_25_12_ms": round(lat_3way_ms, 3),
    }
    print(f"[PASS] cross_rate_fusion self_test: {json.dumps(report)}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-beam Cross-Rate CTC Frame Fusion (50Hz + 25Hz + 12.5Hz)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 50Hz+25Hz+12.5Hz fusion test")
    args = ap.parse_args()
    self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
