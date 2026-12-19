from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, sosfilt, sosfiltfilt
from scipy.special import expit, logit


EPSILON_CHAR = chr(0x025B)
OPEN_O_CHAR = chr(0x0254)
RETRO_D_CHAR = chr(0x0256)

ACUTE_MARK = chr(0x0301)
GRAVE_MARK = chr(0x0300)
CARON_MARK = chr(0x030C)
CIRCUM_MARK = chr(0x0302)
MACRON_MARK = chr(0x0304)

TONE_MARK_TO_ID: Dict[str, int] = {
    ACUTE_MARK: 1,
    GRAVE_MARK: 2,
    CARON_MARK: 3,
    CIRCUM_MARK: 4,
    MACRON_MARK: 5,
}
TONE_ID_TO_MARK: Dict[int, str] = {
    0: '',
    1: ACUTE_MARK,
    2: GRAVE_MARK,
    3: CARON_MARK,
    4: CIRCUM_MARK,
    5: MACRON_MARK,
}

FONGBE_VOWELS = frozenset(('a', 'e', EPSILON_CHAR, 'i', 'o', OPEN_O_CHAR, 'u'))
PRIMARY_VOWELS = frozenset(('a', 'e', EPSILON_CHAR, 'o', OPEN_O_CHAR))
VOICELESS_ONSET_CHARS = frozenset(('p', 't', 'k', 'c', 'f', 's', 'x'))
VOICED_ONSET_CHARS = frozenset(('m', 'n', 'b', 'd', RETRO_D_CHAR, 'l', 'r', 'w', 'y', 'v', 'z', 'g'))

CORE_FORENSIC_PARTICLES = ('n' + OPEN_O_CHAR, 'bo', 'b' + OPEN_O_CHAR, 'ka')

FEATURE_NAMES: Tuple[str, ...] = (
    'intercept',
    'ctc_margin_01',
    'lm_margin_01',
    'crf_margin_01',
    'aux_ctc_margin_01',
    'eb_prior_lo',
    'f0_nuc_z',
    'f0_whole_z',
    'f0_onset_minus_nuc',
    'f0_slope_norm',
    'f0_delta_prev',
    'f0_delta_next',
    'prev_high_prob',
    'next_high_prob',
    'voiced_frac',
    'rel_dur_log',
    'rel_rms_norm',
    'post_pause_norm',
    'utt_pos_norm',
    'is_voiceless_onset',
    'is_voiced_onset',
    'has_nasal_coda',
    'prev_high_x_onset_drop',
    'voiceless_x_onset_drop',
    'f0_nuc_z_x_voiced',
)

LOGIT_UNSCALED_COLS = 6
N_TOTAL_FEATURES = len(FEATURE_NAMES)
N_ACOUSTIC_FEATURES = 16
F0_NUC_COL = 6


@dataclass(frozen=True)
class ParsedSyllable:
    base: str
    tone: int
    style: str
    vowel_idx: int


def parse_fongbe_syllable(token: str) -> ParsedSyllable:
    raw = token.strip()
    if not raw:
        return ParsedSyllable(base='', tone=0, style='syllabify', vowel_idx=-1)
    # Strip trailing tone digit(s) matching official syllabify.py / score.py conventions.
    if len(raw) >= 2 and raw[-1] in ('0', '1', '2', '3', '4', '5'):
        idx = len(raw) - 1
        while idx > 1 and raw[idx - 1] in ('0', '1', '2', '3', '4', '5'):
            idx -= 1
        tone = int(raw[idx])
        core = raw[:idx]
    else:
        tone = 0
        core = raw
    nfd = unicodedata.normalize('NFD', core).lower()
    base_chars: List[str] = []
    marked_char_idx = -1
    for ch in nfd:
        if ch in TONE_MARK_TO_ID:
            if tone == 0:
                tone = TONE_MARK_TO_ID[ch]
            if marked_char_idx < 0 and base_chars:
                marked_char_idx = len(base_chars) - 1
        else:
            base_chars.append(ch)
    base_str = unicodedata.normalize('NFC', ''.join(base_chars))
    if marked_char_idx >= 0:
        vowel_idx = marked_char_idx
    else:
        v_indices = [i for i, ch in enumerate(base_str) if ch in FONGBE_VOWELS]
        if v_indices:
            prim = [i for i in v_indices if base_str[i] in PRIMARY_VOWELS]
            vowel_idx = prim[-1] if prim else v_indices[-1]
        else:
            nasal = [i for i, ch in enumerate(base_str) if ch in ('n', 'm')]
            vowel_idx = nasal[0] if nasal else (0 if base_str else -1)
    return ParsedSyllable(base=base_str, tone=tone, style='syllabify', vowel_idx=vowel_idx)


def render_fongbe_syllable(parsed: ParsedSyllable, new_tone: int) -> str:
    """Emit official syllabify.py format: 'nɔ1' for high tone, 'nɔ' for unmarked/low (NEVER 'nɔ́' or 'nɔ0')."""
    if not parsed.base:
        return ''
    if new_tone not in TONE_ID_TO_MARK:
        raise ValueError(f'Unsupported tone digit: {new_tone}')
    base_nfc = unicodedata.normalize('NFC', parsed.base)
    if new_tone == 0:
        return base_nfc
    return f'{base_nfc}{new_tone}'


def onset_phonetic_flags(base_syl: str) -> Tuple[float, float, float]:
    b = unicodedata.normalize('NFD', base_syl).lower().strip()
    if not b:
        return (0.0, 0.0, 0.0)
    is_voiceless = 1.0 if (b.startswith(('kp', 'xw', 'hw')) or b[0] in VOICELESS_ONSET_CHARS) else 0.0
    is_voiced = 1.0 if (is_voiceless == 0.0 and (b.startswith(('gb', 'ny')) or b[0] in VOICED_ONSET_CHARS)) else 0.0
    has_nasal_coda = 1.0 if (len(b) >= 2 and b[-1] in ('n', 'm') and b[-2] in FONGBE_VOWELS) else 0.0
    return (is_voiceless, is_voiced, has_nasal_coda)


@dataclass
class F0Track:
    frame_times: np.ndarray
    f0_hz: np.ndarray
    voiced_conf: np.ndarray
    rms_db: np.ndarray
    sr: int


class F0ContourExtractor:
    def __init__(
        self,
        sr: int = 16000,
        hop_ms: float = 10.0,
        win_ms: float = 35.0,
        fmin_hz: float = 65.0,
        fmax_hz: float = 450.0,
        yin_threshold: float = 0.15,
        voiced_conf_min: float = 0.50,
    ) -> None:
        self.sr = int(sr)
        self.hop_ms = float(hop_ms)
        self.win_ms = float(win_ms)
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.yin_threshold = float(yin_threshold)
        self.voiced_conf_min = float(voiced_conf_min)

        self.hop_samples = max(1, int(round(self.sr * self.hop_ms / 1000.0)))
        self.win_samples = max(64, int(round(self.sr * self.win_ms / 1000.0)))
        self.tau_min = max(4, int(math.floor(self.sr / self.fmax_hz)))
        self.tau_max = min(self.win_samples - 2, int(math.ceil(self.sr / self.fmin_hz)))
        nyq = 0.5 * float(self.sr)
        low = max(1e-3, 60.0 / nyq)
        high = min(0.95, min(950.0, 0.45 * float(self.sr)) / nyq)
        self._sos = butter(2, [low, high], btype='bandpass', output='sos') if (self.sr > 200 and low < high) else None

    def extract_utterance_f0(self, waveform: Any) -> F0Track:
        x = np.asarray(waveform, dtype=np.float64).ravel()
        n_samples = int(x.shape[0])
        hop = self.hop_samples
        win = self.win_samples
        if n_samples == 0:
            return F0Track(
                frame_times=np.zeros(1, dtype=np.float64),
                f0_hz=np.zeros(1, dtype=np.float64),
                voiced_conf=np.zeros(1, dtype=np.float64),
                rms_db=np.full(1, -120.0, dtype=np.float64),
                sr=self.sr,
            )

        n_frames = 1 + max(0, (n_samples - 1) // hop)
        frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop)) / float(self.sr)
        if float(np.max(np.abs(x))) < 1e-7 or self.tau_max <= self.tau_min:
            return F0Track(
                frame_times=frame_times,
                f0_hz=np.zeros(n_frames, dtype=np.float64),
                voiced_conf=np.zeros(n_frames, dtype=np.float64),
                rms_db=np.full(n_frames, -120.0, dtype=np.float64),
                sr=self.sr,
            )

        x = x - float(np.mean(x))
        starts = np.arange(n_frames, dtype=np.int64) * hop
        pad_left_rms = win // 2
        pad_right_rms = max(0, (n_frames - 1) * hop + win - pad_left_rms - n_samples)
        xr = np.pad(x, (pad_left_rms, pad_right_rms), mode='constant')
        cs_rms = np.concatenate(([0.0], np.cumsum(xr * xr)))
        frame_rms = np.sqrt(np.maximum(0.0, (cs_rms[starts + win] - cs_rms[starts]) / float(win)))
        frame_rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-7))

        if self._sos is not None:
            xf = sosfiltfilt(self._sos, x) if n_samples > 36 else sosfilt(self._sos, x)
        else:
            xf = x

        tau_min = self.tau_min
        tau_max = self.tau_max
        pad_left = win // 2
        needed_len = (n_frames - 1) * hop + win + tau_max
        pad_right = max(0, needed_len - pad_left - n_samples)
        xp = np.ascontiguousarray(np.pad(xf, (pad_left, pad_right), mode='constant'), dtype=np.float64)

        itemsize = xp.strides[0]
        a_view = np.lib.stride_tricks.as_strided(xp, shape=(n_frames, win), strides=(hop * itemsize, itemsize))
        b_view = np.lib.stride_tricks.as_strided(xp, shape=(n_frames, win + tau_max), strides=(hop * itemsize, itemsize))

        n_fft = 1 << (win + tau_max - 1).bit_length()
        fa = np.fft.rfft(a_view, n=n_fft, axis=1)
        fb = np.fft.rfft(b_view, n=n_fft, axis=1)
        corr = np.fft.irfft(np.conj(fa) * fb, n=n_fft, axis=1)[:, : tau_max + 1]

        cs_xp = np.concatenate(([0.0], np.cumsum(xp * xp)))
        e0 = cs_xp[starts + win] - cs_xp[starts]
        taus = np.arange(tau_max + 1, dtype=np.int64)[None, :]
        e_tau = cs_xp[starts[:, None] + taus + win] - cs_xp[starts[:, None] + taus]
        d = np.maximum(0.0, e0[:, None] + e_tau - 2.0 * corr)

        cmndf = np.ones_like(d)
        cum_d = np.cumsum(d[:, 1:], axis=1)
        lag_idx = np.arange(1, tau_max + 1, dtype=np.float64)[None, :]
        cmndf[:, 1:] = d[:, 1:] / np.maximum(cum_d / lag_idx, 1e-12)

        rms_p95 = float(np.percentile(frame_rms, 95))
        rms_floor = max(1e-5, 0.04 * rms_p95)
        inv_tau_min = 1.0 / float(tau_min)

        candidates: List[List[Tuple[float, float, float, float]]] = []
        for m in range(n_frames):
            if frame_rms[m] < rms_floor or e0[m] < 1e-10:
                candidates.append([])
                continue
            row = cmndf[m]
            c_slice = row[tau_min : tau_max + 1]
            if c_slice.shape[0] >= 3:
                loc = np.where((c_slice[1:-1] <= c_slice[:-2]) & (c_slice[1:-1] < c_slice[2:]))[0] + 1
            else:
                loc = np.empty(0, dtype=np.int64)
            if loc.shape[0] == 0:
                loc = np.array([int(np.argmin(c_slice))], dtype=np.int64)
            ranked = sorted(
                (
                    (float(c_slice[idx]) + 0.03 * math.log2(float(tau_min + int(idx)) * inv_tau_min), tau_min + int(idx))
                    for idx in loc
                ),
                key=lambda item: item[0],
            )[:4]
            frame_cands: List[Tuple[float, float, float, float]] = []
            for _, tau in ranked:
                c_curr = float(row[tau])
                if c_curr > 0.65:
                    continue
                tau_hat = float(tau)
                if 1 <= tau < tau_max:
                    c_prev = float(row[tau - 1])
                    c_next = float(row[tau + 1])
                    denom_p = 2.0 * (c_prev - 2.0 * c_curr + c_next)
                    if denom_p > 1e-12:
                        delta = max(-0.5, min(0.5, (c_prev - c_next) / denom_p))
                        tau_hat += delta
                f0 = min(self.fmax_hz, max(self.fmin_hz, float(self.sr) / max(1.0, tau_hat)))
                conf = min(1.0, max(0.0, 1.0 - c_curr))
                emit_cost = 4.0 * c_curr + 0.12 * math.log2(max(1.0, tau_hat) * inv_tau_min)
                frame_cands.append((f0, math.log2(f0), conf, emit_cost))
            candidates.append(frame_cands)

        f0_hz = np.zeros(n_frames, dtype=np.float64)
        voiced_conf = np.zeros(n_frames, dtype=np.float64)

        seg_frames: List[int] = []
        seg_backptrs: List[List[int]] = []
        prev_dp: Optional[List[float]] = None
        prev_cands: Optional[List[Tuple[float, float, float, float]]] = None
        gap = 0

        def _flush_segment() -> None:
            if not seg_frames or prev_dp is None:
                return
            best_idx = min(range(len(prev_dp)), key=lambda i: prev_dp[i])
            for k in range(len(seg_frames) - 1, -1, -1):
                m_idx = seg_frames[k]
                cand = candidates[m_idx][best_idx]
                f0_hz[m_idx] = cand[0]
                voiced_conf[m_idx] = cand[2]
                if k > 0:
                    best_idx = seg_backptrs[k][best_idx]

        for m in range(n_frames):
            cands = candidates[m]
            if not cands:
                gap += 1
                if gap > 2 and prev_dp is not None:
                    _flush_segment()
                    seg_frames = []
                    seg_backptrs = []
                    prev_dp = None
                    prev_cands = None
                continue
            trans_weight = 0.45 if gap == 0 else 0.30
            gap = 0
            if prev_dp is None or prev_cands is None:
                prev_dp = [c[3] for c in cands]
                prev_cands = cands
                seg_frames = [m]
                seg_backptrs = [[-1] * len(cands)]
            else:
                new_dp: List[float] = []
                bps: List[int] = []
                for _, logf_cur, _, emit_cur in cands:
                    best_cost = 1e18
                    best_j = 0
                    for j, (_, logf_prev, _, _) in enumerate(prev_cands):
                        cost = prev_dp[j] + trans_weight * abs(logf_cur - logf_prev) + emit_cur
                        if cost < best_cost:
                            best_cost = cost
                            best_j = j
                    new_dp.append(best_cost)
                    bps.append(best_j)
                prev_dp = new_dp
                prev_cands = cands
                seg_frames.append(m)
                seg_backptrs.append(bps)
        _flush_segment()

        return F0Track(
            frame_times=frame_times,
            f0_hz=f0_hz,
            voiced_conf=voiced_conf,
            rms_db=frame_rms_db,
            sr=self.sr,
        )

    def compute_syllable_acoustic_features(
        self,
        f0_track: F0Track,
        spans: Sequence[Tuple[float, float]],
        base_syls: Sequence[str],
        post_pauses: Optional[Sequence[float]] = None,
        prev_high_probs: Optional[Sequence[float]] = None,
        next_high_probs: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        n_syl = len(spans)
        if n_syl == 0:
            return np.zeros((0, N_ACOUSTIC_FEATURES), dtype=np.float64)

        ft = f0_track.frame_times
        f0 = f0_track.f0_hz
        conf = f0_track.voiced_conf
        rms_db = f0_track.rms_db
        n_frames = len(ft)

        voiced_mask = (f0 > 0.0) & (conf >= self.voiced_conf_min)
        n_voiced = int(np.sum(voiced_mask))
        if n_voiced >= 3:
            vf0 = f0[voiced_mask]
            f0_med = float(np.median(vf0))
            f0_st_all = np.where(voiced_mask, 12.0 * np.log2(np.maximum(f0, 1.0) / max(1.0, f0_med)), 0.0)
            vst = f0_st_all[voiced_mask]
            p75, p25 = np.percentile(vst, [75.0, 25.0])
            f0_iqr_st = max(2.0, min(14.0, float(p75 - p25)))
            vt = ft[voiced_mask]
            t_mid_utt = float(np.mean(vt))
            dt = vt - t_mid_utt
            denom_t = float(np.sum(dt * dt))
            if denom_t > 1e-4:
                raw_slope = float(np.sum(dt * (vst - float(np.mean(vst)))) / denom_t)
                decl_slope = max(-6.0, min(2.0, raw_slope))
            else:
                decl_slope = 0.0
            rms_med_db = float(np.median(rms_db[voiced_mask]))
        else:
            f0_med = 160.0
            f0_st_all = np.zeros(n_frames, dtype=np.float64)
            f0_iqr_st = 4.0
            t_mid_utt = float(0.5 * (ft[0] + ft[-1])) if n_frames > 0 else 0.0
            decl_slope = 0.0
            rms_med_db = float(np.median(rms_db)) if n_frames > 0 else -40.0

        f0_detrend = f0_st_all - decl_slope * (ft - t_mid_utt)
        durs = [max(0.03, float(e) - float(s)) for s, e in spans]
        median_dur = float(np.median(durs)) if durs else 0.12

        nuc_st = np.zeros(n_syl, dtype=np.float64)
        nuc_voiced = np.zeros(n_syl, dtype=bool)
        whole_st = np.zeros(n_syl, dtype=np.float64)
        onset_minus_nuc = np.zeros(n_syl, dtype=np.float64)
        slopes = np.zeros(n_syl, dtype=np.float64)
        voiced_fracs = np.zeros(n_syl, dtype=np.float64)
        syl_rms_norms = np.zeros(n_syl, dtype=np.float64)

        for i, (s_raw, e_raw) in enumerate(spans):
            s = float(s_raw)
            e = max(s + 0.03, float(e_raw))
            dur = e - s
            i0 = int(np.searchsorted(ft, s, side='left'))
            i1 = int(np.searchsorted(ft, e, side='right'))
            if i1 <= i0:
                nearest = min(max(0, n_frames - 1), int(np.searchsorted(ft, 0.5 * (s + e))))
                i0, i1 = nearest, min(n_frames, nearest + 1)
            span_v = voiced_mask[i0:i1]
            voiced_fracs[i] = float(np.mean(span_v)) if i1 > i0 else 0.0
            syl_rms_norms[i] = max(-2.5, min(2.5, (float(np.max(rms_db[i0:i1])) - rms_med_db) / 10.0))

            if int(np.sum(span_v)) == 0:
                continue

            span_f0 = f0_detrend[i0:i1][span_v]
            span_w = conf[i0:i1][span_v]
            whole_st[i] = float(np.sum(span_f0 * span_w) / max(1e-8, np.sum(span_w)))

            t_nuc_s = s + 0.35 * dur
            t_nuc_e = s + 0.85 * dur
            ni0 = max(i0, int(np.searchsorted(ft, t_nuc_s, side='left')))
            ni1 = min(i1, int(np.searchsorted(ft, t_nuc_e, side='right')))
            nv = voiced_mask[ni0:ni1] if ni1 > ni0 else np.empty(0, dtype=bool)
            if int(np.sum(nv)) >= 1:
                nf0 = f0_detrend[ni0:ni1][nv]
                nw = conf[ni0:ni1][nv]
                nuc_st[i] = float(np.sum(nf0 * nw) / max(1e-8, np.sum(nw)))
            else:
                nuc_st[i] = whole_st[i]
            nuc_voiced[i] = True

            t_on_e = s + 0.30 * dur
            oi1 = min(i1, int(np.searchsorted(ft, t_on_e, side='right')))
            ov = voiced_mask[i0:oi1] if oi1 > i0 else np.empty(0, dtype=bool)
            if int(np.sum(ov)) >= 1:
                on_f0 = float(np.mean(f0_detrend[i0:oi1][ov]))
                onset_minus_nuc[i] = max(-3.0, min(3.0, (on_f0 - nuc_st[i]) / f0_iqr_st))

            t_sl_s = s + 0.25 * dur
            t_sl_e = s + 0.90 * dur
            si0 = max(i0, int(np.searchsorted(ft, t_sl_s, side='left')))
            si1 = min(i1, int(np.searchsorted(ft, t_sl_e, side='right')))
            sv = voiced_mask[si0:si1] if si1 > si0 else np.empty(0, dtype=bool)
            if int(np.sum(sv)) >= 2:
                st_vals = f0_st_all[si0:si1][sv]
                st_times = ft[si0:si1][sv]
                dt_s = st_times - float(np.mean(st_times))
                den_s = float(np.sum(dt_s * dt_s))
                if den_s > 1e-6:
                    sl = float(np.sum(dt_s * (st_vals - float(np.mean(st_vals)))) / den_s)
                    slopes[i] = max(-3.0, min(3.0, (sl * dur) / f0_iqr_st))

        feats = np.zeros((n_syl, N_ACOUSTIC_FEATURES), dtype=np.float64)
        for i in range(n_syl):
            pause_i = float(post_pauses[i]) if post_pauses is not None else (0.25 if i == 0 else max(0.0, float(spans[i][0]) - float(spans[i - 1][1])))
            prev_hp = float(prev_high_probs[i]) if prev_high_probs is not None else 0.0
            next_hp = float(next_high_probs[i]) if next_high_probs is not None else 0.0
            delta_prev = 0.0
            if i > 0 and nuc_voiced[i] and nuc_voiced[i - 1] and pause_i < 0.20:
                delta_prev = max(-3.0, min(3.0, (nuc_st[i] - nuc_st[i - 1]) / f0_iqr_st))
            delta_next = 0.0
            if i + 1 < n_syl and nuc_voiced[i] and nuc_voiced[i + 1]:
                next_gap = max(0.0, float(spans[i + 1][0]) - float(spans[i][1]))
                if next_gap < 0.20:
                    delta_next = max(-3.0, min(3.0, (nuc_st[i] - nuc_st[i + 1]) / f0_iqr_st))
            v_flag, voiced_flag, nasal_flag = onset_phonetic_flags(base_syls[i])
            feats[i, 0] = max(-3.5, min(3.5, nuc_st[i] / f0_iqr_st)) if nuc_voiced[i] else 0.0
            feats[i, 1] = max(-3.5, min(3.5, whole_st[i] / f0_iqr_st)) if nuc_voiced[i] else 0.0
            feats[i, 2] = onset_minus_nuc[i]
            feats[i, 3] = slopes[i]
            feats[i, 4] = delta_prev
            feats[i, 5] = delta_next
            feats[i, 6] = prev_hp
            feats[i, 7] = next_hp
            feats[i, 8] = voiced_fracs[i]
            feats[i, 9] = max(-2.0, min(2.0, math.log(durs[i] / max(0.03, median_dur))))
            feats[i, 10] = syl_rms_norms[i]
            feats[i, 11] = max(0.0, min(2.0, pause_i / 0.30))
            feats[i, 12] = float(i) / float(max(1, n_syl - 1))
            feats[i, 13] = v_flag
            feats[i, 14] = voiced_flag
            feats[i, 15] = nasal_flag
        return feats


class CTCFrameAlignmentHelper:
    @staticmethod
    def _to_numpy(arr: Any) -> np.ndarray:
        if hasattr(arr, 'detach'):
            return np.asarray(arr.detach().cpu().numpy(), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    @staticmethod
    def _logsumexp_1d(vals: np.ndarray) -> float:
        m = float(np.max(vals))
        return m + math.log(float(np.sum(np.exp(vals - m))))

    @classmethod
    def compute_margin_from_frame_span(
        cls,
        log_probs: Any,
        token_id_0: int,
        token_id_1: int,
        t_start: int,
        t_end: int,
        acute_token_id: Optional[int] = None,
    ) -> float:
        lp = cls._to_numpy(log_probs)
        if lp.ndim != 2:
            raise ValueError(f'Expected 2D (T, V) log_probs, got shape {lp.shape}')
        n_frames, vocab_size = lp.shape
        if not (0 <= token_id_0 < vocab_size and 0 <= token_id_1 < vocab_size):
            raise ValueError(f'Token ids ({token_id_0}, {token_id_1}) out of vocab range [0, {vocab_size})')
        if acute_token_id is not None and not (0 <= acute_token_id < vocab_size):
            raise ValueError(f'acute_token_id {acute_token_id} out of vocab range [0, {vocab_size})')
        t0 = max(0, min(n_frames - 1, int(t_start)))
        t1 = max(t0 + 1, min(n_frames, int(t_end)))
        if acute_token_id is None:
            if token_id_0 == token_id_1:
                return 0.0
            seg = lp[t0:t1]
            lse1 = cls._logsumexp_1d(seg[:, token_id_1])
            lse0 = cls._logsumexp_1d(seg[:, token_id_0])
            max1 = float(np.max(seg[:, token_id_1]))
            max0 = float(np.max(seg[:, token_id_0]))
            margin = 0.5 * (lse1 - lse0) + 0.5 * (max1 - max0)
            return max(-12.0, min(12.0, margin))

        t_v = t0 + int(np.argmax(lp[t0:t1, token_id_0]))
        w0 = t_v
        w1 = min(n_frames, max(t1 + 1, t_v + 3))
        acute_lp = float(np.max(lp[w0:w1, acute_token_id]))
        clipped_lp = min(-1e-7, acute_lp)
        complement_lp = math.log(max(1e-7, -math.expm1(clipped_lp)))
        return max(-12.0, min(12.0, acute_lp - complement_lp))


@dataclass
class SyllableObservation:
    utt_id: str
    chapter_id: str
    speaker_id: str
    syl_idx: int
    n_syls: int
    raw_token: str
    base_syl: str
    pred_tone: int
    start_sec: float
    end_sec: float
    post_pause_sec: float
    ctc_margin_01: float
    lm_margin_01: float = 0.0
    crf_margin_01: float = 0.0
    aux_ctc_margin_01: float = 0.0
    prev_high_prob: float = 0.0
    next_high_prob: float = 0.0
    p_rel: float = 1.0
    true_tone: Optional[int] = None
    acoustic_features: Optional[np.ndarray] = None


@dataclass
class CalibratorConfig:
    eb_kappa: float = 12.0
    global_reg: float = 2.0
    margin_reg: float = 1.0
    min_particle_count: int = 8
    particle_bias_reg: float = 6.0
    particle_f0_reg: float = 10.0
    p_rel_gate_min: float = 0.60
    inner_cv_folds: int = 3
    symmetry_penalty: float = 0.02
    flip_margin: float = 0.0
    margin_compress: str = 'asinh2'


def compress_margin(val: float, mode: str) -> float:
    """Smooth odd compression for ±12-clipped CTC/CRF log-odds margins (eliminates clip saturation)."""
    x = float(val)
    if not mode or mode == 'none':
        return x
    if mode == 'asinh2':
        return 2.0 * math.asinh(x / 2.0)
    if mode == 'asinh3':
        return 3.0 * math.asinh(x / 3.0)
    if mode == 'tanh8':
        return 8.0 * math.tanh(x / 8.0)
    if mode == 'tanh6':
        return 6.0 * math.tanh(x / 6.0)
    raise ValueError(f'Unknown margin_compress mode: {mode!r}')


@dataclass
class ParticleAdapter:
    base_syl: str
    count_train: int
    delta_bias: float
    delta_f0_slope: float
    eb_prior_lo: float
    effective_f0_shift_z: float


@dataclass
class CalibratedPrediction:
    utt_id: str
    syl_idx: int
    raw_token: str
    calibrated_token: str
    pred_tone_before: int
    pred_tone_after: int
    prob_high_tone: float
    calibrated_logit: float
    domain_gate: float


def _bce_loss_and_grad(
    w: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    reg_vec: np.ndarray,
    w_prior: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    z = np.clip(x @ w, -30.0, 30.0)
    losses = np.logaddexp(0.0, z) - y * z
    probs = expit(z)
    if sample_weights is None:
        n = float(max(1, y.shape[0]))
        data_loss = float(np.sum(losses)) / n
        grad_data = (x.T @ (probs - y)) / n
    else:
        w_sum = float(max(1e-8, np.sum(sample_weights)))
        data_loss = float(np.sum(sample_weights * losses)) / w_sum
        grad_data = (x.T @ (sample_weights * (probs - y))) / w_sum
    diff = w - w_prior
    reg_loss = 0.5 * float(np.sum(reg_vec * diff * diff))
    grad = grad_data + reg_vec * diff
    return data_loss + reg_loss, grad


def _particle_loss_and_grad(
    delta: np.ndarray,
    z_base: np.ndarray,
    f0_vals: np.ndarray,
    y: np.ndarray,
    reg_pair: np.ndarray,
) -> Tuple[float, np.ndarray]:
    n = float(max(1, y.shape[0]))
    z = np.clip(z_base + delta[0] + delta[1] * f0_vals, -30.0, 30.0)
    losses = np.logaddexp(0.0, z) - y * z
    probs = expit(z)
    err = probs - y
    data_loss = float(np.sum(losses)) / n
    reg_loss = 0.5 * float(np.sum((reg_pair / n) * delta * delta))
    grad = np.array(
        [
            float(np.sum(err)) / n + (reg_pair[0] / n) * delta[0],
            float(np.sum(err * f0_vals)) / n + (reg_pair[1] / n) * delta[1],
        ],
        dtype=np.float64,
    )
    return data_loss + reg_loss, grad


class RelHighToneCalibrator:
    def __init__(self, config: Optional[CalibratorConfig] = None, sr: int = 16000) -> None:
        self.cfg = replace(config) if config is not None else CalibratorConfig()
        self.f0_extractor = F0ContourExtractor(sr=sr)
        self.w_global = np.zeros(N_TOTAL_FEATURES, dtype=np.float64)
        self.scaler_mean = np.zeros(N_TOTAL_FEATURES - LOGIT_UNSCALED_COLS, dtype=np.float64)
        self.scaler_std = np.ones(N_TOTAL_FEATURES - LOGIT_UNSCALED_COLS, dtype=np.float64)
        self.global_prior_lo: float = 0.0
        self.eb_prior_table: Dict[str, float] = {}
        self.particles: Dict[str, ParticleAdapter] = {}
        self.prob_threshold: float = 0.5
        self.logit_threshold: float = 0.0
        self.is_fitted: bool = False

    def _ensure_acoustic_features(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
    ) -> np.ndarray:
        n = len(records)
        ac_out = np.zeros((n, N_ACOUSTIC_FEATURES), dtype=np.float64)
        missing_by_utt: Dict[str, List[int]] = defaultdict(list)
        for idx, obs in enumerate(records):
            if obs.acoustic_features is not None:
                ac_out[idx] = np.asarray(obs.acoustic_features, dtype=np.float64)[:N_ACOUSTIC_FEATURES]
            else:
                missing_by_utt[obs.utt_id].append(idx)
        if missing_by_utt:
            for utt_id, idxs in missing_by_utt.items():
                sorted_idxs = sorted(idxs, key=lambda k: records[k].syl_idx)
                if f0_tracks is not None and utt_id in f0_tracks:
                    track = f0_tracks[utt_id]
                    spans = [(records[k].start_sec, records[k].end_sec) for k in sorted_idxs]
                    bases = [records[k].base_syl for k in sorted_idxs]
                    pauses = [records[k].post_pause_sec for k in sorted_idxs]
                    prevs = [records[k].prev_high_prob for k in sorted_idxs]
                    nexts = [records[k].next_high_prob for k in sorted_idxs]
                    ac_utt = self.f0_extractor.compute_syllable_acoustic_features(
                        track, spans, bases, pauses, prevs, nexts
                    )
                    for local_j, rec_i in enumerate(sorted_idxs):
                        ac_out[rec_i] = ac_utt[local_j]
                else:
                    for rec_i in sorted_idxs:
                        v_flag, voiced_flag, nasal_flag = onset_phonetic_flags(records[rec_i].base_syl)
                        ac_out[rec_i, 6] = records[rec_i].prev_high_prob
                        ac_out[rec_i, 7] = records[rec_i].next_high_prob
                        ac_out[rec_i, 11] = max(0.0, min(2.0, records[rec_i].post_pause_sec / 0.30))
                        ac_out[rec_i, 12] = float(records[rec_i].syl_idx) / float(max(1, records[rec_i].n_syls - 1))
                        ac_out[rec_i, 13] = v_flag
                        ac_out[rec_i, 14] = voiced_flag
                        ac_out[rec_i, 15] = nasal_flag
        return ac_out

    def _assemble_raw_matrix(
        self,
        records: Sequence[SyllableObservation],
        ac_mat: np.ndarray,
        eb_table: Dict[str, float],
        default_prior_lo: float,
    ) -> np.ndarray:
        n = len(records)
        x = np.zeros((n, N_TOTAL_FEATURES), dtype=np.float64)
        x[:, 0] = 1.0
        mc = self.cfg.margin_compress
        for i, obs in enumerate(records):
            x[i, 1] = compress_margin(obs.ctc_margin_01, mc)
            x[i, 2] = obs.lm_margin_01
            x[i, 3] = compress_margin(obs.crf_margin_01, mc)
            x[i, 4] = compress_margin(obs.aux_ctc_margin_01, mc)
            x[i, 5] = eb_table.get(obs.base_syl, default_prior_lo)
        x[:, 6:22] = ac_mat
        x[:, 22] = ac_mat[:, 6] * ac_mat[:, 2]
        x[:, 23] = ac_mat[:, 13] * ac_mat[:, 2]
        x[:, 24] = ac_mat[:, 0] * ac_mat[:, 8]
        return x

    @staticmethod
    def _fit_scaler(x_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sub = x_raw[:, LOGIT_UNSCALED_COLS:]
        mean = np.mean(sub, axis=0)
        std = np.maximum(np.std(sub, axis=0), 1e-3)
        return mean, std

    @staticmethod
    def _apply_scaler(x_raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        x_scaled = np.array(x_raw, dtype=np.float64, copy=True)
        x_scaled[:, LOGIT_UNSCALED_COLS:] = (x_raw[:, LOGIT_UNSCALED_COLS:] - mean) / std
        return x_scaled

    def _build_reg_and_prior(self, n_samples: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        # Scale L2 penalty by 1 / N to match mean BCE loss and shrink toward w_prior = 0.
        n = float(max(1, int(n_samples)))
        reg = np.full(N_TOTAL_FEATURES, self.cfg.global_reg, dtype=np.float64)
        reg[0] = 0.05
        reg[1:5] = self.cfg.margin_reg
        reg[5] = 0.5 * self.cfg.margin_reg
        reg_scaled = reg / n
        w_prior = np.zeros(N_TOTAL_FEATURES, dtype=np.float64)
        return reg_scaled, w_prior

    def _fit_global_weights(self, x_scaled: np.ndarray, y: np.ndarray) -> np.ndarray:
        reg_scaled, w_prior = self._build_reg_and_prior(n_samples=int(y.shape[0]))
        res = minimize(
            _bce_loss_and_grad,
            w_prior.copy(),
            args=(x_scaled, y, reg_scaled, w_prior, None),
            jac=True,
            method='L-BFGS-B',
            options={'maxiter': 250, 'ftol': 1e-11, 'gtol': 1e-8},
        )
        return np.asarray(res.x, dtype=np.float64)

    def _compute_eb_priors(
        self,
        records: Sequence[SyllableObservation],
        y: np.ndarray,
        extra_eb_counts: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        counts_0: Dict[str, int] = defaultdict(int)
        counts_1: Dict[str, int] = defaultdict(int)
        if extra_eb_counts is not None:
            for base, (c0, c1) in extra_eb_counts.items():
                counts_0[base] += int(c0)
                counts_1[base] += int(c1)
        for r, label in zip(records, y):
            if label > 0.5:
                counts_1[r.base_syl] += 1
            else:
                counts_0[r.base_syl] += 1
        tot_0 = sum(counts_0.values())
        tot_1 = sum(counts_1.values())
        pi_rel = float(np.clip(float(tot_1) / float(max(1, tot_0 + tot_1)), 1e-4, 1.0 - 1e-4))
        pred_rate = float(np.clip(np.mean([1.0 if r.pred_tone == 1 else 0.0 for r in records]), 1e-4, 1.0 - 1e-4))
        model_lo = float(logit(pred_rate))
        global_lo = float(logit(pi_rel)) - model_lo
        kappa = self.cfg.eb_kappa
        table: Dict[str, float] = {}
        for base in set(counts_0.keys()) | set(counts_1.keys()):
            n0 = counts_0[base]
            n1 = counts_1[base]
            p_eb = (float(n1) + kappa * pi_rel) / (float(n0 + n1) + kappa)
            p_eb = float(np.clip(p_eb, 1e-4, 1.0 - 1e-4))
            table[base] = float(logit(p_eb)) - model_lo
        return global_lo, table

    @staticmethod
    def _fit_particles_on_subset(
        bases: Sequence[str],
        z_base: np.ndarray,
        f0_col: np.ndarray,
        y: np.ndarray,
        eb_table: Dict[str, float],
        global_prior_lo: float,
        w_f0_global: float,
        min_count: int,
        bias_reg: float,
        f0_reg: float,
    ) -> Dict[str, ParticleAdapter]:
        by_base: Dict[str, List[int]] = defaultdict(list)
        for i, b in enumerate(bases):
            by_base[b].append(i)
        reg_pair = np.array([bias_reg, f0_reg], dtype=np.float64)
        adapters: Dict[str, ParticleAdapter] = {}
        for b, idxs in by_base.items():
            if len(idxs) < min_count:
                continue
            idx_arr = np.asarray(idxs, dtype=np.int64)
            res = minimize(
                _particle_loss_and_grad,
                np.zeros(2, dtype=np.float64),
                args=(z_base[idx_arr], f0_col[idx_arr], y[idx_arr], reg_pair),
                jac=True,
                method='L-BFGS-B',
                options={'maxiter': 100, 'ftol': 1e-10, 'gtol': 1e-7},
            )
            db = float(res.x[0])
            ds = float(res.x[1])
            denom_slope = w_f0_global + ds
            if abs(denom_slope) < 0.15:
                denom_slope = 0.15 if denom_slope >= 0.0 else -0.15
            shift_z = -db / denom_slope
            adapters[b] = ParticleAdapter(
                base_syl=b,
                count_train=len(idxs),
                delta_bias=db,
                delta_f0_slope=ds,
                eb_prior_lo=eb_table.get(b, global_prior_lo),
                effective_f0_shift_z=shift_z,
            )
        return adapters

    def fit(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
        extra_eb_counts: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> 'RelHighToneCalibrator':
        train_recs = [r for r in records if r.true_tone in (0, 1)]
        if len(train_recs) < 10:
            raise ValueError(f'Need at least 10 labeled 0/1 syllables to fit calibrator, got {len(train_recs)}')

        y = np.asarray([1.0 if r.true_tone == 1 else 0.0 for r in train_recs], dtype=np.float64)
        ac_mat = self._ensure_acoustic_features(train_recs, f0_tracks=f0_tracks)
        self.global_prior_lo, self.eb_prior_table = self._compute_eb_priors(
            train_recs, y, extra_eb_counts=extra_eb_counts
        )
        x_raw = self._assemble_raw_matrix(train_recs, ac_mat, self.eb_prior_table, self.global_prior_lo)
        self.scaler_mean, self.scaler_std = self._fit_scaler(x_raw)
        x_scaled = self._apply_scaler(x_raw, self.scaler_mean, self.scaler_std)
        self.w_global = self._fit_global_weights(x_scaled, y)

        inner_folds = self._make_inner_splits(train_recs, n_splits=self.cfg.inner_cv_folds)
        z_global_inner = np.zeros(len(train_recs), dtype=np.float64)
        f0_col_inner = np.zeros(len(train_recs), dtype=np.float64)
        bases = [r.base_syl for r in train_recs]

        for tr_idx, va_idx in inner_folds:
            tr_recs = [train_recs[i] for i in tr_idx]
            tr_y = y[tr_idx]
            in_lo, in_eb = self._compute_eb_priors(tr_recs, tr_y, extra_eb_counts=extra_eb_counts)
            in_raw_tr = self._assemble_raw_matrix(tr_recs, ac_mat[tr_idx], in_eb, in_lo)
            in_mean, in_std = self._fit_scaler(in_raw_tr)
            in_x_tr = self._apply_scaler(in_raw_tr, in_mean, in_std)
            in_w = self._fit_global_weights(in_x_tr, tr_y)

            va_recs = [train_recs[i] for i in va_idx]
            in_raw_va = self._assemble_raw_matrix(va_recs, ac_mat[va_idx], in_eb, in_lo)
            in_x_va = self._apply_scaler(in_raw_va, in_mean, in_std)
            z_global_inner[va_idx] = in_x_va @ in_w
            f0_col_inner[va_idx] = in_x_va[:, F0_NUC_COL]

        self.particles = self._fit_particles_on_subset(
            bases=bases,
            z_base=z_global_inner,
            f0_col=x_scaled[:, F0_NUC_COL],
            y=y,
            eb_table=self.eb_prior_table,
            global_prior_lo=self.global_prior_lo,
            w_f0_global=float(self.w_global[F0_NUC_COL]),
            min_count=self.cfg.min_particle_count,
            bias_reg=self.cfg.particle_bias_reg,
            f0_reg=self.cfg.particle_f0_reg,
        )

        z_stage2_inner = z_global_inner.copy()
        for tr_idx, va_idx in inner_folds:
            tr_bases = [bases[i] for i in tr_idx]
            in_parts = self._fit_particles_on_subset(
                bases=tr_bases,
                z_base=z_global_inner[tr_idx],
                f0_col=f0_col_inner[tr_idx],
                y=y[tr_idx],
                eb_table=self.eb_prior_table,
                global_prior_lo=self.global_prior_lo,
                w_f0_global=float(self.w_global[F0_NUC_COL]),
                min_count=max(4, self.cfg.min_particle_count // 2),
                bias_reg=self.cfg.particle_bias_reg,
                f0_reg=self.cfg.particle_f0_reg,
            )
            for idx in va_idx:
                pa = in_parts.get(bases[idx])
                if pa is not None:
                    z_stage2_inner[idx] += pa.delta_bias + pa.delta_f0_slope * f0_col_inner[idx]

        p_inner = expit(z_stage2_inner)
        best_tau = 0.5
        best_obj = 1e18
        for tau in np.linspace(0.40, 0.65, 51):
            pred = p_inner >= tau
            fp = int(np.sum(pred & (y < 0.5)))
            fn = int(np.sum((~pred) & (y >= 0.5)))
            obj = float(fp + fn) + self.cfg.symmetry_penalty * float(abs(fp - fn)) + 1e-4 * abs(float(tau) - 0.5)
            if obj < best_obj:
                best_obj = obj
                best_tau = float(tau)

        self.prob_threshold = best_tau
        self.logit_threshold = float(logit(np.clip(best_tau, 1e-4, 1.0 - 1e-4)))
        self.is_fitted = True
        return self

    @staticmethod
    def _make_inner_splits(records: Sequence[SyllableObservation], n_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        by_chap: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(records):
            by_chap[r.chapter_id].append(i)
        if len(by_chap) >= n_splits:
            groups = sorted(by_chap.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        else:
            by_utt: Dict[str, List[int]] = defaultdict(list)
            for i, r in enumerate(records):
                by_utt[r.utt_id].append(i)
            groups = sorted(by_utt.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        buckets: List[List[int]] = [[] for _ in range(n_splits)]
        for _, idxs in groups:
            smallest = min(range(n_splits), key=lambda k: len(buckets[k]))
            buckets[smallest].extend(idxs)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(n_splits):
            va = np.asarray(sorted(buckets[k]), dtype=np.int64)
            tr_list = [idx for j in range(n_splits) if j != k for idx in buckets[j]]
            tr = np.asarray(sorted(tr_list), dtype=np.int64)
            if len(tr) > 0 and len(va) > 0:
                splits.append((tr, va))
        return splits

    def _score_centered_logits(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('Calibrator must be fitted or loaded before scoring')
        if not records:
            return np.zeros(0, dtype=np.float64)
        ac_mat = self._ensure_acoustic_features(records, f0_tracks=f0_tracks)
        x_raw = self._assemble_raw_matrix(records, ac_mat, self.eb_prior_table, self.global_prior_lo)
        x_scaled = self._apply_scaler(x_raw, self.scaler_mean, self.scaler_std)
        z = x_scaled @ self.w_global
        for i, obs in enumerate(records):
            pa = self.particles.get(obs.base_syl)
            if pa is not None:
                z[i] += pa.delta_bias + pa.delta_f0_slope * x_scaled[i, F0_NUC_COL]
        return z - self.logit_threshold

    def _apply_domain_gate(
        self,
        obs: SyllableObservation,
        z_centered: float,
    ) -> Tuple[int, float, float]:
        if obs.pred_tone not in (0, 1):
            p_fixed = 1.0 if obs.pred_tone == 1 else 0.0
            return obs.pred_tone, p_fixed, 0.0
        p_min = self.cfg.p_rel_gate_min
        gate = min(1.0, max(0.0, (obs.p_rel - p_min) / max(1e-6, 1.0 - p_min)))
        if gate <= 0.0:
            p_keep = 1.0 if obs.pred_tone == 1 else 0.0
            return obs.pred_tone, p_keep, 0.0
        mc = self.cfg.margin_compress
        base_ref = (
            compress_margin(obs.ctc_margin_01, mc)
            + obs.lm_margin_01
            + compress_margin(obs.crf_margin_01, mc)
            + compress_margin(obs.aux_ctc_margin_01, mc)
        )
        raw_anchor = max(base_ref, 0.25) if obs.pred_tone == 1 else min(base_ref, -0.25)
        z_final = raw_anchor + gate * (z_centered - raw_anchor)
        new_tone = 1 if z_final > 0.0 else 0
        if new_tone != obs.pred_tone and self.cfg.flip_margin > 0.0 and abs(z_final) < self.cfg.flip_margin:
            new_tone = obs.pred_tone
        return new_tone, float(expit(z_final)), gate

    def predict_syllables(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
    ) -> List[CalibratedPrediction]:
        z_centered_vec = self._score_centered_logits(records, f0_tracks=f0_tracks)
        results: List[CalibratedPrediction] = []
        for obs, zc in zip(records, z_centered_vec):
            new_tone, prob_high, gate = self._apply_domain_gate(obs, float(zc))
            if new_tone != obs.pred_tone:
                parsed = parse_fongbe_syllable(obs.raw_token)
                cal_tok = render_fongbe_syllable(parsed, new_tone)
            else:
                cal_tok = obs.raw_token
            results.append(
                CalibratedPrediction(
                    utt_id=obs.utt_id,
                    syl_idx=obs.syl_idx,
                    raw_token=obs.raw_token,
                    calibrated_token=cal_tok,
                    pred_tone_before=obs.pred_tone,
                    pred_tone_after=new_tone,
                    prob_high_tone=prob_high,
                    calibrated_logit=float(zc),
                    domain_gate=gate,
                )
            )
        return results

    def _build_text_observations(
        self,
        tokens: Sequence[str],
        utt_id: str,
        f0_track: Optional[F0Track],
        spans: Optional[Sequence[Tuple[float, float]]],
        ctc_margins: Optional[Sequence[float]],
        lm_margins: Optional[Sequence[float]],
        crf_margins: Optional[Sequence[float]],
        p_rel: float,
    ) -> Tuple[List[SyllableObservation], Dict[str, F0Track]]:
        n_tok = len(tokens)
        if n_tok == 0:
            return [], {}
        if spans is None:
            if f0_track is not None and len(f0_track.frame_times) > 0:
                voiced_idx = np.where((f0_track.f0_hz > 0.0) & (f0_track.voiced_conf >= 0.4))[0]
                if len(voiced_idx) >= 2:
                    t_start = max(0.0, float(f0_track.frame_times[voiced_idx[0]]) - 0.03)
                    t_end = min(float(f0_track.frame_times[-1]) + 0.02, float(f0_track.frame_times[voiced_idx[-1]]) + 0.03)
                else:
                    t_start = 0.0
                    t_end = max(0.2, float(f0_track.frame_times[-1]) + 0.01)
            else:
                t_start, t_end = 0.0, max(0.2, 0.14 * float(n_tok))
            step = (t_end - t_start) / float(n_tok)
            spans_use = [(t_start + i * step, t_start + (i + 1) * step) for i in range(n_tok)]
        else:
            spans_use = list(spans)

        parsed_list = [parse_fongbe_syllable(tok) for tok in tokens]
        obs_list: List[SyllableObservation] = []
        for i, (tok, parsed) in enumerate(zip(tokens, parsed_list)):
            prev_hp = 1.0 if (i > 0 and parsed_list[i - 1].tone == 1) else 0.0
            next_hp = 1.0 if (i + 1 < n_tok and parsed_list[i + 1].tone == 1) else 0.0
            pause = 0.25 if i == 0 else max(0.0, float(spans_use[i][0]) - float(spans_use[i - 1][1]))
            obs_list.append(
                SyllableObservation(
                    utt_id=utt_id,
                    chapter_id='infer',
                    speaker_id='infer',
                    syl_idx=i,
                    n_syls=n_tok,
                    raw_token=tok,
                    base_syl=parsed.base,
                    pred_tone=parsed.tone,
                    start_sec=float(spans_use[i][0]),
                    end_sec=float(spans_use[i][1]),
                    post_pause_sec=pause,
                    ctc_margin_01=float(ctc_margins[i]) if ctc_margins is not None else 0.0,
                    lm_margin_01=float(lm_margins[i]) if lm_margins is not None else 0.0,
                    crf_margin_01=float(crf_margins[i]) if crf_margins is not None else 0.0,
                    prev_high_prob=prev_hp,
                    next_high_prob=next_hp,
                    p_rel=p_rel,
                )
            )
        tracks = {utt_id: f0_track} if f0_track is not None else {}
        return obs_list, tracks

    def rescore_nbest_hypotheses(
        self,
        hyps: Sequence[Tuple[str, float]],
        waveform: Optional[Any] = None,
        f0_track: Optional[F0Track] = None,
        spans: Optional[Sequence[Tuple[float, float]]] = None,
        ctc_margins: Optional[Sequence[float]] = None,
        lm_margins: Optional[Sequence[float]] = None,
        crf_margins: Optional[Sequence[float]] = None,
        p_rel: float = 1.0,
        syllable_weight: float = 1.0,
        utt_id: str = 'nbest',
    ) -> List[Tuple[str, float]]:
        if not hyps:
            return []
        track_use = f0_track
        if track_use is None and waveform is not None:
            track_use = self.f0_extractor.extract_utterance_f0(waveform)
        gate = min(1.0, max(0.0, (p_rel - self.cfg.p_rel_gate_min) / max(1e-6, 1.0 - self.cfg.p_rel_gate_min)))
        if gate <= 0.0:
            return sorted(hyps, key=lambda item: item[1], reverse=True)

        scored: List[Tuple[str, float]] = []
        for text, base_score in hyps:
            tokens = text.split()
            if not tokens:
                scored.append((text, float(base_score)))
                continue
            local_spans = spans if (spans is not None and len(spans) == len(tokens)) else None
            local_ctc = ctc_margins if (ctc_margins is not None and len(ctc_margins) == len(tokens)) else None
            local_lm = lm_margins if (lm_margins is not None and len(lm_margins) == len(tokens)) else None
            local_crf = crf_margins if (crf_margins is not None and len(crf_margins) == len(tokens)) else None
            obs_list, tracks = self._build_text_observations(
                tokens, utt_id, track_use, local_spans, local_ctc, local_lm, local_crf, p_rel
            )
            z_vec = self._score_centered_logits(obs_list, f0_tracks=tracks)
            delta_score = 0.0
            mc = self.cfg.margin_compress
            for obs, zc in zip(obs_list, z_vec):
                if obs.pred_tone not in (0, 1):
                    continue
                base_ref = (
                    compress_margin(obs.ctc_margin_01, mc)
                    + obs.lm_margin_01
                    + compress_margin(obs.crf_margin_01, mc)
                    + compress_margin(obs.aux_ctc_margin_01, mc)
                )
                if obs.pred_tone == 1:
                    log_p_cal = -float(np.logaddexp(0.0, -float(zc)))
                    log_p_base = -float(np.logaddexp(0.0, -base_ref))
                else:
                    log_p_cal = -float(np.logaddexp(0.0, float(zc)))
                    log_p_base = -float(np.logaddexp(0.0, base_ref))
                delta_score += gate * syllable_weight * (log_p_cal - log_p_base)
            scored.append((text, float(base_score) + delta_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def generate_counterfactual_01_hyps(
        self,
        best_text: str,
        base_score: float = 0.0,
        waveform: Optional[Any] = None,
        f0_track: Optional[F0Track] = None,
        spans: Optional[Sequence[Tuple[float, float]]] = None,
        ctc_margins: Optional[Sequence[float]] = None,
        p_rel: float = 1.0,
        max_flip_positions: int = 4,
    ) -> List[Tuple[str, float]]:
        tokens = best_text.split()
        if not tokens:
            return [(best_text, float(base_score))]
        track_use = f0_track
        if track_use is None and waveform is not None:
            track_use = self.f0_extractor.extract_utterance_f0(waveform)
        obs_list, tracks = self._build_text_observations(
            tokens, 'cf', track_use, spans, ctc_margins, None, None, p_rel
        )
        z_vec = self._score_centered_logits(obs_list, f0_tracks=tracks)
        candidates: List[Tuple[float, int]] = []
        for i, (obs, zc) in enumerate(zip(obs_list, z_vec)):
            if obs.pred_tone not in (0, 1):
                continue
            disagree = (obs.pred_tone == 1 and zc < 0.0) or (obs.pred_tone == 0 and zc > 0.0)
            priority = abs(float(zc)) + (2.0 if disagree else 0.0)
            if disagree or abs(float(zc)) < 1.5:
                candidates.append((priority, i))
        candidates.sort(reverse=True)
        flip_idxs = [idx for _, idx in candidates[: max(0, int(max_flip_positions))]]

        parsed_tokens = [parse_fongbe_syllable(tok) for tok in tokens]
        hyps: List[Tuple[str, float]] = [(best_text, float(base_score))]
        n_flips = len(flip_idxs)
        for mask in range(1, 1 << n_flips):
            toks_new = list(tokens)
            score_adj = 0.0
            for bit, pos in enumerate(flip_idxs):
                if (mask >> bit) & 1:
                    old_tone = parsed_tokens[pos].tone
                    new_tone = 0 if old_tone == 1 else 1
                    toks_new[pos] = render_fongbe_syllable(parsed_tokens[pos], new_tone)
                    base_ref = compress_margin(obs_list[pos].ctc_margin_01, self.cfg.margin_compress)
                    if new_tone == 1:
                        score_adj += base_ref
                    else:
                        score_adj -= base_ref
            hyps.append((' '.join(toks_new), float(base_score) + score_adj))
        return self.rescore_nbest_hypotheses(
            hyps,
            f0_track=track_use,
            spans=spans,
            ctc_margins=ctc_margins,
            p_rel=p_rel,
        )

    def to_state_dict(self, compact: bool = True) -> Dict[str, Any]:
        def _r(val: float) -> float:
            return round(float(val), 6) if compact else float(val)

        return {
            'version': 2,
            'sr': self.f0_extractor.sr,
            'config': {
                'eb_kappa': self.cfg.eb_kappa,
                'global_reg': self.cfg.global_reg,
                'margin_reg': self.cfg.margin_reg,
                'min_particle_count': self.cfg.min_particle_count,
                'particle_bias_reg': self.cfg.particle_bias_reg,
                'particle_f0_reg': self.cfg.particle_f0_reg,
                'p_rel_gate_min': self.cfg.p_rel_gate_min,
                'inner_cv_folds': self.cfg.inner_cv_folds,
                'symmetry_penalty': self.cfg.symmetry_penalty,
                'flip_margin': self.cfg.flip_margin,
                'margin_compress': self.cfg.margin_compress,
            },
            'w_global': [_r(x) for x in self.w_global.tolist()],
            'scaler_mean': [_r(x) for x in self.scaler_mean.tolist()],
            'scaler_std': [_r(x) for x in self.scaler_std.tolist()],
            'global_prior_lo': _r(self.global_prior_lo),
            'eb_prior_table': {b: _r(v) for b, v in self.eb_prior_table.items()},
            'prob_threshold': _r(self.prob_threshold),
            'logit_threshold': _r(self.logit_threshold),
            'particles': {
                b: [
                    int(pa.count_train),
                    _r(pa.delta_bias),
                    _r(pa.delta_f0_slope),
                    _r(pa.eb_prior_lo),
                    _r(pa.effective_f0_shift_z),
                ]
                if compact
                else {
                    'count_train': pa.count_train,
                    'delta_bias': pa.delta_bias,
                    'delta_f0_slope': pa.delta_f0_slope,
                    'eb_prior_lo': pa.eb_prior_lo,
                    'effective_f0_shift_z': pa.effective_f0_shift_z,
                }
                for b, pa in self.particles.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> 'RelHighToneCalibrator':
        cfg_d = dict(state['config'])
        cfg_d.setdefault('flip_margin', 0.0)
        cfg_d.setdefault('margin_compress', 'none')
        cfg = CalibratorConfig(**cfg_d)
        obj = cls(config=cfg, sr=int(state.get('sr', 16000)))
        obj.w_global = np.asarray(state['w_global'], dtype=np.float64)
        obj.scaler_mean = np.asarray(state['scaler_mean'], dtype=np.float64)
        obj.scaler_std = np.asarray(state['scaler_std'], dtype=np.float64)
        obj.global_prior_lo = float(state['global_prior_lo'])
        obj.eb_prior_table = {str(k): float(v) for k, v in state['eb_prior_table'].items()}
        obj.prob_threshold = float(state['prob_threshold'])
        obj.logit_threshold = float(state['logit_threshold'])
        particles: Dict[str, ParticleAdapter] = {}
        for b, pd_val in state['particles'].items():
            if isinstance(pd_val, (list, tuple)):
                particles[str(b)] = ParticleAdapter(
                    base_syl=str(b),
                    count_train=int(pd_val[0]),
                    delta_bias=float(pd_val[1]),
                    delta_f0_slope=float(pd_val[2]),
                    eb_prior_lo=float(pd_val[3]),
                    effective_f0_shift_z=float(pd_val[4]),
                )
            else:
                particles[str(b)] = ParticleAdapter(
                    base_syl=str(b),
                    count_train=int(pd_val['count_train']),
                    delta_bias=float(pd_val['delta_bias']),
                    delta_f0_slope=float(pd_val['delta_f0_slope']),
                    eb_prior_lo=float(pd_val['eb_prior_lo']),
                    effective_f0_shift_z=float(pd_val['effective_f0_shift_z']),
                )
        obj.particles = particles
        obj.is_fitted = True
        return obj

    def save_json(self, path: Path, compact: bool = True) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_state_dict(compact=compact), ensure_ascii=False, separators=(',', ':'))
        p.write_text(payload, encoding='utf-8')
        return len(payload.encode('utf-8'))

    @classmethod
    def load_json(cls, path: Path) -> 'RelHighToneCalibrator':
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls.from_state_dict(data)


class RelHighToneCalibratorEnsemble:
    def __init__(
        self,
        calibrators: Sequence[RelHighToneCalibrator],
        chapter_to_fold: Optional[Mapping[str, int]] = None,
    ) -> None:
        if not calibrators:
            raise ValueError('Ensemble requires at least one fitted calibrator')
        self.calibrators = list(calibrators)
        self.chapter_to_fold: Dict[str, int] = (
            {str(k): int(v) for k, v in chapter_to_fold.items()} if chapter_to_fold is not None else {}
        )

    def predict_syllables_oof(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
    ) -> List[CalibratedPrediction]:
        """Strictly out-of-fold prediction using stored chapter_to_fold mapping (for _cv validation)."""
        if not self.chapter_to_fold:
            raise RuntimeError('Ensemble has no chapter_to_fold map; use predict_syllables() instead')
        if not records:
            return []
        shared_ac = self.calibrators[0]._ensure_acoustic_features(records, f0_tracks=f0_tracks)
        by_fold: Dict[int, List[int]] = defaultdict(list)
        for i, r in enumerate(records):
            if r.chapter_id not in self.chapter_to_fold:
                raise KeyError(f'Chapter {r.chapter_id!r} not in chapter_to_fold')
            by_fold[self.chapter_to_fold[r.chapter_id]].append(i)
        out: List[Optional[CalibratedPrediction]] = [None] * len(records)
        for f_idx, idxs in by_fold.items():
            sub_recs = [
                SyllableObservation(
                    utt_id=records[i].utt_id,
                    chapter_id=records[i].chapter_id,
                    speaker_id=records[i].speaker_id,
                    syl_idx=records[i].syl_idx,
                    n_syls=records[i].n_syls,
                    raw_token=records[i].raw_token,
                    base_syl=records[i].base_syl,
                    pred_tone=records[i].pred_tone,
                    start_sec=records[i].start_sec,
                    end_sec=records[i].end_sec,
                    post_pause_sec=records[i].post_pause_sec,
                    ctc_margin_01=records[i].ctc_margin_01,
                    lm_margin_01=records[i].lm_margin_01,
                    crf_margin_01=records[i].crf_margin_01,
                    aux_ctc_margin_01=records[i].aux_ctc_margin_01,
                    prev_high_prob=records[i].prev_high_prob,
                    next_high_prob=records[i].next_high_prob,
                    p_rel=records[i].p_rel,
                    true_tone=records[i].true_tone,
                    acoustic_features=shared_ac[i],
                )
                for i in idxs
            ]
            preds = self.calibrators[f_idx].predict_syllables(sub_recs)
            for loc_i, rec_i in enumerate(idxs):
                out[rec_i] = preds[loc_i]
        return [p for p in out if p is not None]

    def predict_syllables(
        self,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
    ) -> List[CalibratedPrediction]:
        if not records:
            return []
        shared_ac = self.calibrators[0]._ensure_acoustic_features(records, f0_tracks=f0_tracks)
        patched = [
            SyllableObservation(
                utt_id=r.utt_id,
                chapter_id=r.chapter_id,
                speaker_id=r.speaker_id,
                syl_idx=r.syl_idx,
                n_syls=r.n_syls,
                raw_token=r.raw_token,
                base_syl=r.base_syl,
                pred_tone=r.pred_tone,
                start_sec=r.start_sec,
                end_sec=r.end_sec,
                post_pause_sec=r.post_pause_sec,
                ctc_margin_01=r.ctc_margin_01,
                lm_margin_01=r.lm_margin_01,
                crf_margin_01=r.crf_margin_01,
                aux_ctc_margin_01=r.aux_ctc_margin_01,
                prev_high_prob=r.prev_high_prob,
                next_high_prob=r.next_high_prob,
                p_rel=r.p_rel,
                true_tone=r.true_tone,
                acoustic_features=shared_ac[i],
            )
            for i, r in enumerate(records)
        ]
        logit_sum = np.zeros(len(records), dtype=np.float64)
        for cal in self.calibrators:
            logit_sum += cal._score_centered_logits(patched)
        mean_logits = logit_sum / float(len(self.calibrators))
        ref_cal = self.calibrators[0]
        out: List[CalibratedPrediction] = []
        for obs, zc in zip(records, mean_logits):
            new_tone, prob_high, gate = ref_cal._apply_domain_gate(obs, float(zc))
            if new_tone != obs.pred_tone:
                cal_tok = render_fongbe_syllable(parse_fongbe_syllable(obs.raw_token), new_tone)
            else:
                cal_tok = obs.raw_token
            out.append(
                CalibratedPrediction(
                    utt_id=obs.utt_id,
                    syl_idx=obs.syl_idx,
                    raw_token=obs.raw_token,
                    calibrated_token=cal_tok,
                    pred_tone_before=obs.pred_tone,
                    pred_tone_after=new_tone,
                    prob_high_tone=prob_high,
                    calibrated_logit=float(zc),
                    domain_gate=gate,
                )
            )
        return out

    def to_state_dict(self, compact: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {'version': 2, 'folds': [c.to_state_dict(compact=compact) for c in self.calibrators]}
        if self.chapter_to_fold:
            payload['chapter_to_fold'] = dict(self.chapter_to_fold)
        return payload

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> 'RelHighToneCalibratorEnsemble':
        cals = [RelHighToneCalibrator.from_state_dict(fd) for fd in state['folds']]
        return cls(cals, chapter_to_fold=state.get('chapter_to_fold'))

    def save_json(self, path: Path, compact: bool = True) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_state_dict(compact=compact), ensure_ascii=False, separators=(',', ':'))
        p.write_text(payload, encoding='utf-8')
        return len(payload.encode('utf-8'))

    @classmethod
    def load_json(cls, path: Path) -> 'RelHighToneCalibratorEnsemble':
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls.from_state_dict(data)


@dataclass
class ParticleForensicRow:
    base_syl: str
    total_eval: int
    raw_fp_0to1: int
    raw_fn_1to0: int
    cal_fp_0to1: int
    cal_fn_1to0: int
    mean_f0_shift_z: float


@dataclass
class OOFReport:
    n_folds: int
    n_syllables: int
    folds_verified_disjoint: bool
    raw_fp_0to1: int
    raw_fn_1to0: int
    cal_fp_0to1: int
    cal_fn_1to0: int
    raw_bias_ratio: float
    cal_bias_ratio: float
    raw_rel_wer_01: float
    cal_rel_wer_01: float
    delta_rel_wer_01: float
    projected_comp_delta: float
    fixed_errors: int
    broken_errors: int
    particle_forensics: Dict[str, ParticleForensicRow] = field(default_factory=dict)
    ensemble: Optional[RelHighToneCalibratorEnsemble] = None


class ChapterDisjointOOFValidator:
    @staticmethod
    def make_chapter_folds(
        records: Sequence[SyllableObservation],
        n_folds: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        by_chap: Dict[str, List[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            by_chap[rec.chapter_id].append(idx)
        if len(by_chap) < n_folds:
            raise ValueError(f'Need at least {n_folds} distinct chapters for chapter-disjoint OOF, got {len(by_chap)}')
        sorted_chaps = sorted(by_chap.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        fold_buckets: List[List[int]] = [[] for _ in range(n_folds)]
        fold_chaps: List[set] = [set() for _ in range(n_folds)]
        for chap, idxs in sorted_chaps:
            target = min(range(n_folds), key=lambda k: len(fold_buckets[k]))
            fold_buckets[target].extend(idxs)
            fold_chaps[target].add(chap)

        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(n_folds):
            va = np.asarray(sorted(fold_buckets[k]), dtype=np.int64)
            tr_list = [i for j in range(n_folds) if j != k for i in fold_buckets[j]]
            tr = np.asarray(sorted(tr_list), dtype=np.int64)
            tr_chaps = set().union(*(fold_chaps[j] for j in range(n_folds) if j != k))
            if fold_chaps[k] & tr_chaps:
                raise AssertionError('Chapter overlap detected between train and validation folds')
            folds.append((tr, va))
        return folds

    @classmethod
    def run_oof(
        cls,
        records: Sequence[SyllableObservation],
        f0_tracks: Optional[Dict[str, F0Track]] = None,
        config: Optional[CalibratorConfig] = None,
        n_folds: int = 5,
        sr: int = 16000,
        rel_comp_weight: float = 0.32,
    ) -> OOFReport:
        eval_recs = [r for r in records if r.true_tone in (0, 1) and r.pred_tone in (0, 1)]
        if not eval_recs:
            raise ValueError('No 0/1 candidate syllables found in records')

        temp_cal = RelHighToneCalibrator(config=config, sr=sr)
        ac_all = temp_cal._ensure_acoustic_features(eval_recs, f0_tracks=f0_tracks)
        enriched = [
            SyllableObservation(
                utt_id=r.utt_id,
                chapter_id=r.chapter_id,
                speaker_id=r.speaker_id,
                syl_idx=r.syl_idx,
                n_syls=r.n_syls,
                raw_token=r.raw_token,
                base_syl=r.base_syl,
                pred_tone=r.pred_tone,
                start_sec=r.start_sec,
                end_sec=r.end_sec,
                post_pause_sec=r.post_pause_sec,
                ctc_margin_01=r.ctc_margin_01,
                lm_margin_01=r.lm_margin_01,
                crf_margin_01=r.crf_margin_01,
                aux_ctc_margin_01=r.aux_ctc_margin_01,
                prev_high_prob=r.prev_high_prob,
                next_high_prob=r.next_high_prob,
                p_rel=r.p_rel,
                true_tone=r.true_tone,
                acoustic_features=ac_all[i],
            )
            for i, r in enumerate(eval_recs)
        ]

        folds = cls.make_chapter_folds(enriched, n_folds=n_folds)
        oof_preds: List[Optional[CalibratedPrediction]] = [None] * len(enriched)
        fold_cals: List[RelHighToneCalibrator] = []
        chapter_to_fold: Dict[str, int] = {}
        disjoint_ok = True

        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            tr_chaps = {enriched[i].chapter_id for i in tr_idx}
            va_chaps = {enriched[i].chapter_id for i in va_idx}
            if tr_chaps & va_chaps:
                disjoint_ok = False
            for ch in va_chaps:
                chapter_to_fold[ch] = f_idx
            cal = RelHighToneCalibrator(config=config, sr=sr)
            cal.fit([enriched[i] for i in tr_idx])
            preds_va = cal.predict_syllables([enriched[i] for i in va_idx])
            for loc_i, rec_i in enumerate(va_idx):
                oof_preds[int(rec_i)] = preds_va[loc_i]
            fold_cals.append(cal)

        raw_fp = 0
        raw_fn = 0
        cal_fp = 0
        cal_fn = 0
        fixed = 0
        broken = 0
        part_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])

        for r, pred in zip(enriched, oof_preds):
            assert pred is not None
            y_true = int(r.true_tone if r.true_tone is not None else 0)
            y_raw = int(r.pred_tone)
            y_cal = int(pred.pred_tone_after)
            raw_err = y_raw != y_true
            cal_err = y_cal != y_true
            if raw_err and not cal_err:
                fixed += 1
            elif cal_err and not raw_err:
                broken += 1
            st = part_stats[r.base_syl]
            st[0] += 1
            if y_raw == 1 and y_true == 0:
                raw_fp += 1
                st[1] += 1
            elif y_raw == 0 and y_true == 1:
                raw_fn += 1
                st[2] += 1
            if y_cal == 1 and y_true == 0:
                cal_fp += 1
                st[3] += 1
            elif y_cal == 0 and y_true == 1:
                cal_fn += 1
                st[4] += 1

        n_total = len(enriched)
        raw_wer = float(raw_fp + raw_fn) / float(n_total)
        cal_wer = float(cal_fp + cal_fn) / float(n_total)
        delta_wer = cal_wer - raw_wer

        forensics: Dict[str, ParticleForensicRow] = {}
        top_bases = sorted(part_stats.items(), key=lambda kv: (-kv[1][0], kv[0]))[:12]
        track_keys = list(CORE_FORENSIC_PARTICLES) + [k for k, _ in top_bases if k not in CORE_FORENSIC_PARTICLES]
        for b in track_keys:
            if b not in part_stats:
                continue
            tot, rfp, rfn, cfp, cfn = part_stats[b]
            shifts = [cal.particles[b].effective_f0_shift_z for cal in fold_cals if b in cal.particles]
            mean_shift = float(np.mean(shifts)) if shifts else 0.0
            forensics[b] = ParticleForensicRow(
                base_syl=b,
                total_eval=tot,
                raw_fp_0to1=rfp,
                raw_fn_1to0=rfn,
                cal_fp_0to1=cfp,
                cal_fn_1to0=cfn,
                mean_f0_shift_z=mean_shift,
            )

        return OOFReport(
            n_folds=n_folds,
            n_syllables=n_total,
            folds_verified_disjoint=disjoint_ok,
            raw_fp_0to1=raw_fp,
            raw_fn_1to0=raw_fn,
            cal_fp_0to1=cal_fp,
            cal_fn_1to0=cal_fn,
            raw_bias_ratio=float(raw_fp) / float(max(1, raw_fn)),
            cal_bias_ratio=float(cal_fp) / float(max(1, cal_fn)),
            raw_rel_wer_01=raw_wer,
            cal_rel_wer_01=cal_wer,
            delta_rel_wer_01=delta_wer,
            projected_comp_delta=rel_comp_weight * delta_wer,
            fixed_errors=fixed,
            broken_errors=broken,
            particle_forensics=forensics,
            ensemble=RelHighToneCalibratorEnsemble(fold_cals, chapter_to_fold=chapter_to_fold),
        )


def _synthesize_f0_harmonic_segment(
    sr: int,
    f0_curve: np.ndarray,
    amp: float = 0.25,
) -> np.ndarray:
    phase = np.cumsum(2.0 * math.pi * f0_curve / float(sr))
    sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
    n = len(f0_curve)
    env = np.ones(n, dtype=np.float64)
    ramp = min(n // 4, int(0.012 * sr))
    if ramp > 1:
        win = 0.5 * (1.0 - np.cos(math.pi * np.arange(ramp, dtype=np.float64) / float(ramp)))
        env[:ramp] = win
        env[-ramp:] = win[::-1]
    return amp * sig * env


def self_test() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261205)

    test_tokens = [
        ('n' + OPEN_O_CHAR, 0, 'n' + OPEN_O_CHAR + '1', 'n' + OPEN_O_CHAR),
        ('n' + OPEN_O_CHAR + '1', 1, 'n' + OPEN_O_CHAR + '1', 'n' + OPEN_O_CHAR),
        ('n' + OPEN_O_CHAR + ACUTE_MARK, 1, 'n' + OPEN_O_CHAR + '1', 'n' + OPEN_O_CHAR),
        ('bo', 0, 'bo1', 'bo'),
        ('b' + OPEN_O_CHAR + '0', 0, 'b' + OPEN_O_CHAR + '1', 'b' + OPEN_O_CHAR),
        ('b' + OPEN_O_CHAR + ACUTE_MARK, 1, 'b' + OPEN_O_CHAR + '1', 'b' + OPEN_O_CHAR),
        ('ka', 0, 'ka1', 'ka'),
        ('ka1', 1, 'ka1', 'ka'),
        ('gb' + OPEN_O_CHAR + ACUTE_MARK + 'n', 1, 'gb' + OPEN_O_CHAR + 'n1', 'gb' + OPEN_O_CHAR + 'n'),
        ('m' + EPSILON_CHAR + GRAVE_MARK, 2, 'm' + EPSILON_CHAR + '1', 'm' + EPSILON_CHAR),
    ]
    for tok, exp_tone, exp_high, exp_low in test_tokens:
        parsed = parse_fongbe_syllable(tok)
        assert parsed.tone == exp_tone, (tok, parsed)
        assert parsed.style == 'syllabify', (tok, parsed)
        assert render_fongbe_syllable(parsed, 1) == exp_high, (tok, render_fongbe_syllable(parsed, 1), exp_high)
        assert render_fongbe_syllable(parsed, 0) == exp_low, (tok, render_fongbe_syllable(parsed, 0), exp_low)
        assert ACUTE_MARK not in render_fongbe_syllable(parsed, 1)
        assert not render_fongbe_syllable(parsed, 0).endswith('0')
        if exp_tone in (0, 1):
            flipped = render_fongbe_syllable(parsed, 1 - exp_tone)
            reparsed = parse_fongbe_syllable(flipped)
            assert reparsed.tone == 1 - exp_tone
            assert reparsed.base == parsed.base

    sr = 16000
    extractor = F0ContourExtractor(sr=sr)
    for target_hz in (135.0, 210.0):
        n_s = int(0.8 * sr)
        f0_arr = np.full(n_s, target_hz, dtype=np.float64)
        wav = _synthesize_f0_harmonic_segment(sr, f0_arr) + rng.normal(0.0, 0.008, n_s)
        tr = extractor.extract_utterance_f0(wav)
        assert tr.f0_hz.shape == tr.frame_times.shape == tr.voiced_conf.shape == tr.rms_db.shape
        assert np.all(np.isfinite(tr.f0_hz))
        valid = tr.f0_hz[tr.voiced_conf >= 0.5]
        assert len(valid) >= 30
        rel_err = abs(float(np.median(valid)) - target_hz) / target_hz
        assert rel_err < 0.03, (target_hz, rel_err)

    n_step = int(0.8 * sr)
    f0_step = np.concatenate([np.full(n_step // 2, 140.0), np.full(n_step - n_step // 2, 190.0)])
    tr_step = extractor.extract_utterance_f0(_synthesize_f0_harmonic_segment(sr, f0_step))
    early_mask = (tr_step.frame_times >= 0.05) & (tr_step.frame_times <= 0.35) & (tr_step.f0_hz > 0)
    late_mask = (tr_step.frame_times >= 0.45) & (tr_step.frame_times <= 0.75) & (tr_step.f0_hz > 0)
    assert float(np.mean(tr_step.f0_hz[late_mask]) - np.mean(tr_step.f0_hz[early_mask])) > 35.0

    for empty_sig in (np.zeros(0), np.zeros(100), np.zeros(8000)):
        tr_e = extractor.extract_utterance_f0(empty_sig)
        assert np.all(np.isfinite(tr_e.f0_hz))
        assert float(np.max(tr_e.voiced_conf)) == 0.0

    lp_raw = rng.normal(-4.0, 0.3, size=(24, 68))
    lp_raw[8:13, 12] = -0.3
    lp_raw[8:13, 13] = -2.2
    lp_raw -= np.log(np.sum(np.exp(lp_raw), axis=1, keepdims=True))
    assert CTCFrameAlignmentHelper.compute_margin_from_frame_span(lp_raw, 12, 13, 6, 15) < -1.0
    lp_raw_h = lp_raw.copy()
    lp_raw_h[8:13, 13] = -0.2
    lp_raw_h[8:13, 12] = -2.5
    lp_raw_h -= np.log(np.sum(np.exp(lp_raw_h), axis=1, keepdims=True))
    assert CTCFrameAlignmentHelper.compute_margin_from_frame_span(lp_raw_h, 12, 13, 6, 15) > 1.0
    dec_margin = CTCFrameAlignmentHelper.compute_margin_from_frame_span(lp_raw, 12, 13, 6, 15, acute_token_id=67)
    assert math.isfinite(dec_margin)

    w_chk = rng.normal(0.0, 0.3, size=N_TOTAL_FEATURES)
    x_chk = rng.normal(0.0, 1.0, size=(32, N_TOTAL_FEATURES))
    y_chk = rng.integers(0, 2, size=32).astype(np.float64)
    reg_chk = np.full(N_TOTAL_FEATURES, 1.5)
    prior_chk = np.zeros(N_TOTAL_FEATURES)
    _, grad_an = _bce_loss_and_grad(w_chk, x_chk, y_chk, reg_chk, prior_chk)
    assert np.all(np.isfinite(grad_an))
    eps = 1e-6
    grad_fd = np.zeros_like(w_chk)
    for j in range(N_TOTAL_FEATURES):
        dw = np.zeros_like(w_chk)
        dw[j] = eps
        lp_val, _ = _bce_loss_and_grad(w_chk + dw, x_chk, y_chk, reg_chk, prior_chk)
        lm_val, _ = _bce_loss_and_grad(w_chk - dw, x_chk, y_chk, reg_chk, prior_chk)
        grad_fd[j] = (lp_val - lm_val) / (2.0 * eps)
    assert float(np.max(np.abs(grad_an - grad_fd))) < 1e-5

    vocab_pool = (
        'n' + OPEN_O_CHAR,
        'bo',
        'b' + OPEN_O_CHAR,
        'ka',
        'm' + EPSILON_CHAR,
        RETRO_D_CHAR + 'o',
        'gb' + OPEN_O_CHAR,
        'w' + EPSILON_CHAR,
    )
    base_probs = {
        'n' + OPEN_O_CHAR: 0.22,
        'bo': 0.20,
        'b' + OPEN_O_CHAR: 0.24,
        'ka': 0.24,
        'm' + EPSILON_CHAR: 0.45,
        RETRO_D_CHAR + 'o': 0.44,
        'gb' + OPEN_O_CHAR: 0.46,
        'w' + EPSILON_CHAR: 0.48,
    }
    records: List[SyllableObservation] = []
    f0_tracks: Dict[str, F0Track] = {}
    n_chapters = 12
    utts_per_chap = 10
    for ch_i in range(n_chapters):
        chap_id = f'chap_{ch_i:02d}'
        for u_i in range(utts_per_chap):
            utt_id = f'{chap_id}_u{u_i:02d}'
            spk_id = f'spk_{(ch_i * 2 + (u_i % 2)):02d}'
            f0_base = float(rng.uniform(120.0, 220.0))
            n_syl = 8
            syl_bases = [vocab_pool[int(rng.integers(0, len(vocab_pool)))] for _ in range(n_syl)]
            true_tones = [1 if rng.random() < base_probs[b] else 0 for b in syl_bases]
            wav_chunks: List[np.ndarray] = []
            spans: List[Tuple[float, float]] = []
            pauses: List[float] = []
            cur_t = 0.04
            wav_chunks.append(rng.normal(0.0, 0.004, int(cur_t * sr)))
            naive_f0_st: List[float] = []
            for s_i in range(n_syl):
                base = syl_bases[s_i]
                tone = true_tones[s_i]
                dur = 0.105 if base in CORE_FORENSIC_PARTICLES and tone == 0 else float(rng.uniform(0.115, 0.145))
                pause = float(rng.uniform(0.16, 0.24)) if (s_i == 0 or (s_i == 4 and rng.random() < 0.5)) else 0.01
                if pause > 0.02 and s_i > 0:
                    wav_chunks.append(rng.normal(0.0, 0.004, int(pause * sr)))
                    cur_t += pause
                n_seg = int(round(dur * sr))
                t_local = np.arange(n_seg, dtype=np.float64) / float(sr)
                target_st = (3.1 if tone == 1 else -0.8) + float(rng.normal(0.0, 0.55))
                st_curve = np.full(n_seg, target_st, dtype=np.float64)
                if base == 'ka':
                    onset_n = min(n_seg, int(0.028 * sr))
                    st_curve[:onset_n] += 3.8 * np.exp(-np.linspace(0.0, 2.5, onset_n))
                if base in ('n' + OPEN_O_CHAR, 'bo', 'b' + OPEN_O_CHAR) and s_i > 0 and true_tones[s_i - 1] == 1:
                    carry_n = int(0.45 * n_seg)
                    if carry_n > 1:
                        st_curve[:carry_n] += np.linspace(3.0, 0.2, carry_n)
                if base in ('bo', 'b' + OPEN_O_CHAR) and pause > 0.12:
                    st_curve += 1.6
                t_global = cur_t + t_local
                decl_st = -2.2 * t_global
                f0_seg = f0_base * np.power(2.0, (st_curve + decl_st) / 12.0)
                wav_chunks.append(_synthesize_f0_harmonic_segment(sr, f0_seg) + rng.normal(0.0, 0.008, n_seg))
                spans.append((cur_t, cur_t + dur))
                pauses.append(pause)
                naive_f0_st.append(float(np.mean(st_curve)))
                cur_t += dur
            wav_chunks.append(rng.normal(0.0, 0.004, int(0.04 * sr)))
            wav = np.concatenate(wav_chunks)
            f0_tracks[utt_id] = extractor.extract_utterance_f0(wav)

            raw_ctcs: List[float] = []
            raw_tones: List[int] = []
            for s_i in range(n_syl):
                confound_bias = 0.58 + (0.28 if syl_bases[s_i] in CORE_FORENSIC_PARTICLES else 0.0)
                ctc_m = 0.45 * (naive_f0_st[s_i] - 0.8) + confound_bias + float(rng.normal(0.0, 0.85))
                raw_ctcs.append(ctc_m)
                raw_tones.append(1 if ctc_m > 0.0 else 0)
            for s_i in range(n_syl):
                parsed_dummy = parse_fongbe_syllable(syl_bases[s_i])
                tok = render_fongbe_syllable(parsed_dummy, raw_tones[s_i])
                lm_m = 0.70 * (1.0 if true_tones[s_i] == 1 else -1.0) + float(rng.normal(0.0, 1.15))
                crf_m = 0.55 * (1.0 if true_tones[s_i] == 1 else -1.0) + float(rng.normal(0.0, 1.10))
                records.append(
                    SyllableObservation(
                        utt_id=utt_id,
                        chapter_id=chap_id,
                        speaker_id=spk_id,
                        syl_idx=s_i,
                        n_syls=n_syl,
                        raw_token=tok,
                        base_syl=syl_bases[s_i],
                        pred_tone=raw_tones[s_i],
                        start_sec=spans[s_i][0],
                        end_sec=spans[s_i][1],
                        post_pause_sec=pauses[s_i],
                        ctc_margin_01=raw_ctcs[s_i],
                        lm_margin_01=lm_m,
                        crf_margin_01=crf_m,
                        prev_high_prob=1.0 if (s_i > 0 and raw_tones[s_i - 1] == 1) else 0.0,
                        next_high_prob=1.0 if (s_i + 1 < n_syl and raw_tones[s_i + 1] == 1) else 0.0,
                        p_rel=0.98,
                        true_tone=true_tones[s_i],
                    )
                )

    report = ChapterDisjointOOFValidator.run_oof(records, f0_tracks=f0_tracks, n_folds=5, sr=sr)
    assert report.folds_verified_disjoint is True
    assert report.n_syllables == n_chapters * utts_per_chap * 8
    assert report.raw_bias_ratio > 1.25, report.raw_bias_ratio
    assert report.cal_rel_wer_01 < report.raw_rel_wer_01, (report.raw_rel_wer_01, report.cal_rel_wer_01)
    assert abs(report.cal_bias_ratio - 1.0) < abs(report.raw_bias_ratio - 1.0), (
        report.raw_bias_ratio,
        report.cal_bias_ratio,
    )
    assert report.ensemble is not None

    core_raw_fp = sum(report.particle_forensics[b].raw_fp_0to1 for b in CORE_FORENSIC_PARTICLES)
    core_cal_fp = sum(report.particle_forensics[b].cal_fp_0to1 for b in CORE_FORENSIC_PARTICLES)
    assert core_cal_fp < core_raw_fp, (core_raw_fp, core_cal_fp)

    gen_test = [
        SyllableObservation(
            utt_id=r.utt_id,
            chapter_id=r.chapter_id,
            speaker_id=r.speaker_id,
            syl_idx=r.syl_idx,
            n_syls=r.n_syls,
            raw_token=r.raw_token,
            base_syl=r.base_syl,
            pred_tone=r.pred_tone,
            start_sec=r.start_sec,
            end_sec=r.end_sec,
            post_pause_sec=r.post_pause_sec,
            ctc_margin_01=r.ctc_margin_01,
            lm_margin_01=r.lm_margin_01,
            crf_margin_01=r.crf_margin_01,
            p_rel=0.10,
        )
        for r in records[:16]
    ]
    gen_preds = report.ensemble.predict_syllables(gen_test, f0_tracks=f0_tracks)
    for orig, gp in zip(gen_test, gen_preds):
        assert gp.pred_tone_after == orig.pred_tone
        assert gp.domain_gate == 0.0

    utt0 = records[0].utt_id
    utt0_recs = [r for r in records if r.utt_id == utt0]
    hyp_zero = ' '.join(render_fongbe_syllable(parse_fongbe_syllable(r.base_syl), 0) for r in utt0_recs[:4])
    hyp_high = ' '.join(render_fongbe_syllable(parse_fongbe_syllable(r.base_syl), 1) for r in utt0_recs[:4])
    cal0 = report.ensemble.calibrators[0]
    rescored = cal0.rescore_nbest_hypotheses(
        [(hyp_high, -1.0), (hyp_zero, -1.0)],
        f0_track=f0_tracks[utt0],
        spans=[(r.start_sec, r.end_sec) for r in utt0_recs[:4]],
        ctc_margins=[-0.5, -0.4, -0.6, -0.5],
        p_rel=0.98,
    )
    assert rescored[0][0] == hyp_zero
    cf_hyps = cal0.generate_counterfactual_01_hyps(
        hyp_high,
        base_score=-2.0,
        f0_track=f0_tracks[utt0],
        spans=[(r.start_sec, r.end_sec) for r in utt0_recs[:4]],
        ctc_margins=[-0.3, 0.1, -0.2, -0.4],
        p_rel=0.98,
        max_flip_positions=3,
    )
    assert len(cf_hyps) >= 2

    state = report.ensemble.to_state_dict()
    payload = json.dumps(state, ensure_ascii=False, separators=(',', ':'))
    assert len(payload.encode('utf-8')) < 150_000, len(payload.encode('utf-8'))
    reloaded = RelHighToneCalibratorEnsemble.from_state_dict(json.loads(payload))
    preds_a = report.ensemble.predict_syllables(records[:32], f0_tracks=f0_tracks)
    preds_b = reloaded.predict_syllables(records[:32], f0_tracks=f0_tracks)
    for pa, pb in zip(preds_a, preds_b):
        assert pa.pred_tone_after == pb.pred_tone_after
        assert abs(pa.prob_high_tone - pb.prob_high_tone) < 1e-5
    # Verify non-frozen global weights (reg/N with w_prior=0 learns LM, CRF, and F0 weights!)
    w_fold0 = report.ensemble.calibrators[0].w_global
    assert abs(float(w_fold0[2])) > 0.1 and abs(float(w_fold0[3])) > 0.1, w_fold0[:8]
    assert abs(float(w_fold0[F0_NUC_COL])) > 0.05, w_fold0[:10]

    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f'self_test took {elapsed:.3f}s (> 3.0s limit)'
    print(
        f'self_test OK in {elapsed:.3f}s | OOF N={report.n_syllables} '
        f'| raw_wer={report.raw_rel_wer_01:.4f} -> cal_wer={report.cal_rel_wer_01:.4f} '
        f'| bias={report.raw_bias_ratio:.2f}:1 -> {report.cal_bias_ratio:.2f}:1 '
        f'| core_0->1={core_raw_fp}->{core_cal_fp}'
    )


if __name__ == '__main__':
    self_test()
