"""Pure-NumPy audio loading and exact feature frontends for all 4 open-weight Fongbe CTC families.

Zero PyTorch / Transformers / NeMo / SpeechBrain / Librosa dependencies at runtime:
  1. `PureNumpyW2VBertFeaturizer`: 160-dim 50Hz Kaldi log-fbank (`facebook/w2v-bert-2.0`)
  2. `extract_whisper_log_mel_128`: 128-dim Whisper Slaney log-mel (`Qwen/Qwen3-ASR-0.6B`)
  3. `extract_nemo_log_mel_80`: 80-dim NeMo per-feature log-mel (`nvidia/stt_fr_fastconformer_hybrid_large_pc`)
  4. `SpeechBrainFbank80`: 80-dim SpeechBrain Hamming fbank (`whettenr/asr-fon-with-diacritics`)
  5. `extract_tonal_physics`: 12-dim declination-free Boersma NACF pitch + spectral-tilt frontend
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
TONAL_FEAT_DIM = 12


def load_audio_16k(path: str | Path) -> Tuple[np.ndarray, int]:
    """Load mono 16kHz float32 waveform using soundfile (+ scipy resample if needed)."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
        sr = SAMPLE_RATE
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


# ---------------------------------------------------------------------------
# 1. 12-dim Declination-Free Tonal & Phonetic Physics Frontend
# ---------------------------------------------------------------------------
def _interp_voiced(vals: np.ndarray, voiced: np.ndarray, fallback: float) -> np.ndarray:
    n = len(vals)
    idx = np.where(voiced)[0]
    if len(idx) == 0:
        return np.full(n, fallback, dtype=np.float32)
    if len(idx) == 1:
        return np.full(n, float(vals[idx[0]]), dtype=np.float32)
    return np.interp(np.arange(n, dtype=np.float32), idx.astype(np.float32), vals[idx].astype(np.float32)).astype(np.float32)


def _median3(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    p = np.pad(x, (1, 1), mode="edge")
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]], axis=0), axis=0).astype(np.float32)


def _sliding_voiced_mean(vals: np.ndarray, weights: np.ndarray, radius: int) -> np.ndarray:
    n = len(vals)
    if n == 0:
        return vals.copy()
    r = min(radius, max(1, n - 1))
    wv = vals * weights
    c_wv = np.concatenate([[0.0], np.cumsum(wv, dtype=np.float64)])
    c_w = np.concatenate([[0.0], np.cumsum(weights, dtype=np.float64)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - r)
    hi = np.minimum(n, idx + r + 1)
    num = c_wv[hi] - c_wv[lo]
    den = c_w[hi] - c_w[lo]
    global_mean = float(np.sum(wv) / max(float(np.sum(weights)), 1e-6))
    return np.where(den > 0.5, num / np.maximum(den, 1e-6), global_mean).astype(np.float32)


def extract_tonal_physics(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_samples: int = 320,
    win_samples: int = 640,
    fmin: float = 65.0,
    fmax: float = 480.0,
    voiced_median_only: bool = False,
) -> np.ndarray:
    """Extract (T, 12) float32 declination-free tonal & phonetic features from 16kHz mono wav."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    n = len(x)
    if n < win_samples:
        x = np.pad(x, (0, win_samples - n))
        n = len(x)
    n_frames = 1 + (n - win_samples) // hop_samples
    if n_frames <= 0:
        return np.zeros((1, TONAL_FEAT_DIM), dtype=np.float32)

    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win_samples), strides=(hop_samples * stride, stride))
    frames_zm = frames - frames.mean(axis=1, keepdims=True)
    energy = np.mean(frames_zm * frames_zm, axis=1) + 1e-8
    log_e = np.log(energy)
    log_e_z = np.clip((log_e - float(np.mean(log_e))) / (float(np.std(log_e)) + 1e-6), -4.0, 4.0).astype(np.float32)

    zcr = np.mean((frames_zm[:, 1:] * frames_zm[:, :-1]) < 0.0, axis=1).astype(np.float32)
    zcr_z = np.clip((zcr - float(np.mean(zcr))) / (float(np.std(zcr)) + 1e-5), -3.5, 3.5).astype(np.float32)

    win = np.hanning(win_samples).astype(np.float32)
    n_fft = 1 << (2 * win_samples - 1).bit_length()
    spec = np.fft.rfft(frames_zm * win[None, :], n=n_fft, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    acf = np.fft.irfft(power, n=n_fft, axis=1)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    e_low = np.log(np.mean(power[:, (freqs >= 60.0) & (freqs < 500.0)], axis=1) + 1e-8)
    e_mid = np.log(np.mean(power[:, (freqs >= 500.0) & (freqs < 1500.0)], axis=1) + 1e-8)
    e_hi = np.log(np.mean(power[:, (freqs >= 1500.0) & (freqs < 4000.0)], axis=1) + 1e-8)
    tilt_lm_raw = e_low - e_mid
    tilt_mh_raw = e_mid - e_hi
    tilt_lm = np.clip((tilt_lm_raw - float(np.mean(tilt_lm_raw))) / (float(np.std(tilt_lm_raw)) + 1e-5), -3.5, 3.5).astype(np.float32)
    tilt_mh = np.clip((tilt_mh_raw - float(np.mean(tilt_mh_raw))) / (float(np.std(tilt_mh_raw)) + 1e-5), -3.5, 3.5).astype(np.float32)

    centroid = np.sum(power * freqs[None, :], axis=1) / (np.sum(power, axis=1) + 1e-8)
    centroid_z = np.clip((centroid - float(np.mean(centroid))) / (float(np.std(centroid)) + 1e-4), -3.5, 3.5).astype(np.float32)

    r0 = acf[:, 0] + 1e-8
    lag_min = max(1, int(sr / fmax))
    lag_max = min(win_samples - 2, int(sr / fmin))
    w_spec = np.fft.rfft(win, n=n_fft)
    w_acf = np.fft.irfft(w_spec.real * w_spec.real + w_spec.imag * w_spec.imag, n=n_fft)
    rw = np.maximum(w_acf[lag_min : lag_max + 1] / (w_acf[0] + 1e-8), 0.15).astype(np.float32)
    nacf = np.clip((acf[:, lag_min : lag_max + 1] / r0[:, None]) / rw[None, :], -1.0, 1.0)
    lag_grid = np.arange(lag_min, lag_max + 1, dtype=np.float32)
    octave_bias = 1.0 - 0.03 * (lag_grid - lag_min) / max(1.0, float(lag_max - lag_min))
    best_rel = np.argmax(nacf * octave_bias[None, :], axis=1)
    peak_val = nacf[np.arange(n_frames), best_rel]

    lag = (lag_min + best_rel).astype(np.float32)
    interior = (best_rel > 0) & (best_rel < (nacf.shape[1] - 1))
    if np.any(interior):
        idx = np.where(interior)[0]
        k = best_rel[idx]
        ym, y0, yp = nacf[idx, k - 1], nacf[idx, k], nacf[idx, k + 1]
        denom = ym - 2.0 * y0 + yp
        lag[idx] += np.clip(np.where(np.abs(denom) > 1e-6, 0.5 * (ym - yp) / denom, 0.0), -0.5, 0.5)

    f0 = sr / np.maximum(lag, 1.0)
    voicing = np.clip(peak_val, 0.0, 1.0).astype(np.float32)
    hnr = np.clip(np.log(np.clip(peak_val, 1e-3, 0.995) / (1.0 - np.clip(peak_val, 1e-3, 0.995))) / 3.0, -2.5, 2.5).astype(np.float32)
    voiced = (voicing > 0.32) & (log_e > (float(np.percentile(log_e, 95)) - 6.5)) & (energy > 1e-6)

    log2_f0 = np.log2(np.clip(f0, fmin, fmax))
    if int(np.sum(voiced)) >= 4:
        med_log2 = float(np.median(log2_f0[voiced]))
        semi_raw = 12.0 * (log2_f0 - med_log2)
        if voiced_median_only:
            semi_v = semi_raw.copy()
            semi_v[voiced] = _median3(semi_raw[voiced])
            semi_cont = _interp_voiced(semi_v, voiced, fallback=0.0)
        else:
            semi_cont = _interp_voiced(_median3(semi_raw), voiced, fallback=0.0)
        semi_global = np.clip(semi_cont / 6.0, -3.0, 3.0).astype(np.float32)
        radius = max(8, int(round(0.75 * sr / hop_samples)))
        local_base = _sliding_voiced_mean(semi_cont, np.where(voiced, voicing, 0.0).astype(np.float32), radius=radius)
        semi_local = np.clip((semi_cont - local_base) / 4.0, -3.0, 3.0).astype(np.float32)
    else:
        semi_cont = np.zeros(n_frames, dtype=np.float32)
        semi_global = np.zeros(n_frames, dtype=np.float32)
        semi_local = np.zeros(n_frames, dtype=np.float32)

    d_semi = np.zeros(n_frames, dtype=np.float32)
    dd_semi = np.zeros(n_frames, dtype=np.float32)
    d_e = np.zeros(n_frames, dtype=np.float32)
    if n_frames >= 5:
        d_semi[2:-2] = np.clip((2.0 * (semi_cont[4:] - semi_cont[:-4]) + (semi_cont[3:-1] - semi_cont[1:-3])) / 10.0, -3.0, 3.0)
        dd_semi[2:-2] = np.clip((d_semi[4:] - d_semi[:-4]) * 0.5, -3.0, 3.0)
        d_e[1:-1] = np.clip(0.5 * (log_e_z[2:] - log_e_z[:-2]), -3.0, 3.0)
    elif n_frames >= 3:
        d_semi[1:-1] = np.clip(0.5 * (semi_cont[2:] - semi_cont[:-2]), -3.0, 3.0)
        d_e[1:-1] = np.clip(0.5 * (log_e_z[2:] - log_e_z[:-2]), -3.0, 3.0)

    v_soft = np.clip((voicing - 0.12) / 0.35, 0.0, 1.0).astype(np.float32)
    d_semi *= v_soft
    dd_semi *= v_soft

    return np.stack(
        [semi_global, semi_local, d_semi, dd_semi, voicing, hnr, log_e_z, d_e, tilt_lm, tilt_mh, centroid_z, zcr_z],
        axis=-1,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy W2V-BERT 160-dim 50Hz Kaldi Log-Fbank (SeamlessM4T parity)
# ---------------------------------------------------------------------------
def _kaldi_povey_window(frame_length: int = 400) -> np.ndarray:
    n = np.arange(frame_length, dtype=np.float64)
    return ((0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(frame_length - 1))) ** 0.85).astype(np.float64)


def _kaldi_mel_filters(
    num_frequency_bins: int = 257,
    num_mel_filters: int = 80,
    min_frequency: float = 20.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        return 1127.0 * np.log(1.0 + f / 700.0)

    mel_freqs = np.linspace(
        float(hz_to_mel(np.array(min_frequency, dtype=np.float64))),
        float(hz_to_mel(np.array(max_frequency, dtype=np.float64))),
        num_mel_filters + 2,
        dtype=np.float64,
    )
    fft_mels = hz_to_mel(np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64))[:, None]
    up = (fft_mels - mel_freqs[:-2][None, :]) / np.maximum(mel_freqs[1:-1][None, :] - mel_freqs[:-2][None, :], 1e-12)
    down = (mel_freqs[2:][None, :] - fft_mels) / np.maximum(mel_freqs[2:][None, :] - mel_freqs[1:-1][None, :], 1e-12)
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float64)


class PureNumpyW2VBertFeaturizer:
    """Exact pure-NumPy clone of HF SeamlessM4TFeatureExtractor for w2v-bert-2.0 (<2e-6 max diff)."""

    def __init__(self, basis_path: Optional[Path] = None):
        if basis_path is not None and Path(basis_path).is_file():
            with np.load(str(basis_path), allow_pickle=False) as z:
                self.window = z["window"].astype(np.float64)
                self.mel_filters = z["mel_filters"].astype(np.float64)
        else:
            self.window = _kaldi_povey_window(400)
            self.mel_filters = _kaldi_mel_filters(257, 80, 20.0, 8000.0, SAMPLE_RATE)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        w = np.squeeze(np.asarray(waveform, dtype=np.float64)) * float(2 ** 15)
        if len(w) < 400:
            w = np.pad(w, (0, 400 - len(w)), mode="constant")
        num_frames = 1 + (len(w) - 400) // 160
        s = w.strides[0]
        frames = np.lib.stride_tricks.as_strided(w, shape=(num_frames, 400), strides=(160 * s, s)).copy()
        frames -= np.mean(frames, axis=1, keepdims=True)
        frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        frames[:, 0] *= 0.03
        frames *= self.window[None, :]
        spec = np.fft.rfft(frames, n=512, axis=1)
        power = spec.real * spec.real + spec.imag * spec.imag
        feats = np.log(np.maximum(np.matmul(power, self.mel_filters), 1.192092955078125e-07))
        if feats.shape[0] > 1:
            mean = np.mean(feats, axis=0, keepdims=True)
            var = np.var(feats, axis=0, ddof=1, keepdims=True)
            feats = (feats - mean) / np.sqrt(var + 1e-7)
        else:
            feats = np.zeros_like(feats)
        raw_odd = (feats.shape[0] % 2 == 1)
        if raw_odd:
            feats = np.concatenate([feats, np.ones((1, feats.shape[1]), dtype=feats.dtype)], axis=0)
        out_len = feats.shape[0] // 2
        stacked = feats.reshape(out_len, feats.shape[1] * 2).astype(np.float32)
        valid_len = max(1, out_len - 1) if (raw_odd and out_len > 1) else out_len
        return stacked[:valid_len]


# ---------------------------------------------------------------------------
# 3. Whisper 128-Mel (Qwen3-AuT) & NeMo 80-Mel (FastConformer-FR)
# ---------------------------------------------------------------------------
def _slaney_hz_to_mel(freqs: np.ndarray | float) -> np.ndarray | float:
    f_sp, min_log_hz, logstep = 200.0 / 3.0, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    f = np.asarray(freqs, dtype=np.float64)
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, f / f_sp)


def _slaney_mel_to_hz(mels: np.ndarray | float) -> np.ndarray | float:
    f_sp, min_log_hz, logstep = 200.0 / 3.0, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    m = np.asarray(mels, dtype=np.float64)
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


_WHISPER_FB128: Optional[np.ndarray] = None
_WHISPER_HANN400: Optional[np.ndarray] = None


def extract_whisper_log_mel_128(wav: np.ndarray) -> np.ndarray:
    global _WHISPER_FB128, _WHISPER_HANN400
    if _WHISPER_FB128 is None:
        mel_pts = np.linspace(float(_slaney_hz_to_mel(0.0)), float(_slaney_hz_to_mel(8000.0)), 130, dtype=np.float64)
        ff = _slaney_mel_to_hz(mel_pts)
        fft_freqs = np.linspace(0.0, 8000.0, 201, dtype=np.float64)
        fdiff = np.diff(ff)
        slopes = ff[None, :] - fft_freqs[:, None]
        fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / fdiff[:-1], slopes[:, 2:] / fdiff[1:]))
        fb *= (2.0 / (ff[2:130] - ff[:128]))[None, :]
        _WHISPER_FB128 = fb
        _WHISPER_HANN400 = np.hanning(401)[:-1].astype(np.float64)
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if x.size == 0:
        return np.zeros((1, 128), dtype=np.float32)
    xp = np.pad(x, (200, 200), mode="constant" if x.size <= 200 else "reflect")
    n_use = max(1, (1 + (xp.size - 400) // 160) - 1)
    s = xp.strides[0]
    frames = np.lib.stride_tricks.as_strided(xp, shape=(n_use, 400), strides=(160 * s, s))
    spec = np.fft.rfft(frames * _WHISPER_HANN400[None, :], n=400, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    log_spec = np.log10(np.maximum(power @ _WHISPER_FB128, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


_NEMO_FB80: Optional[np.ndarray] = None
_NEMO_WIN512: Optional[np.ndarray] = None


def extract_nemo_log_mel_80(wav: np.ndarray) -> np.ndarray:
    global _NEMO_FB80, _NEMO_WIN512
    if _NEMO_FB80 is None:
        fftfreqs = np.fft.rfftfreq(512, d=1.0 / 16000.0).astype(np.float64)
        mels = np.linspace(float(_slaney_hz_to_mel(0.0)), float(_slaney_hz_to_mel(8000.0)), 82, dtype=np.float64)
        mel_f = _slaney_mel_to_hz(mels)
        fdiff = np.diff(mel_f)
        ramps = mel_f[:, None] - fftfreqs[None, :]
        w = np.zeros((80, len(fftfreqs)), dtype=np.float64)
        for i in range(80):
            w[i] = np.maximum(0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
        w *= (2.0 / (mel_f[2:82] - mel_f[:80]))[:, None]
        _NEMO_FB80 = w.astype(np.float32)
        _NEMO_WIN512 = np.pad(np.hanning(400).astype(np.float32), (56, 56), mode="constant").astype(np.float32)
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if len(x) == 0:
        return np.zeros((1, 80), dtype=np.float32)
    if len(x) > 1:
        x = np.concatenate([x[:1], x[1:] - 0.97 * x[:-1]])
    seq_len = max(1, len(x) // 160)
    xp = np.pad(x, (256, 256), mode="constant")
    need_len = (seq_len - 1) * 160 + 512
    if len(xp) < need_len:
        xp = np.pad(xp, (0, need_len - len(xp)), mode="constant")
    s = xp.strides[0]
    frames = np.lib.stride_tricks.as_strided(xp, shape=(seq_len, 512), strides=(160 * s, s))
    spec = np.fft.rfft(frames * _NEMO_WIN512[None, :], n=512, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    log_mel = np.log(power @ _NEMO_FB80.T + (2.0 ** -24)).astype(np.float32)
    mean = log_mel.mean(axis=0, keepdims=True)
    if seq_len > 1:
        std = np.sqrt(np.maximum(np.sum((log_mel - mean) ** 2, axis=0, keepdims=True) / float(seq_len - 1), 0.0)) + 1e-5
    else:
        std = np.full_like(mean, 1e-5)
    return ((log_mel - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. SpeechBrain 80-Mel Fbank (Whetten-Fon 101M)
# ---------------------------------------------------------------------------
class SpeechBrainFbank80:
    """Exact pure-NumPy SpeechBrain Fbank(n_fft=400, n_mels=80) + sentence InputNormalization."""

    def __init__(self, constants_path: Optional[Path] = None):
        if constants_path is not None and Path(constants_path).is_file():
            with np.load(str(constants_path), allow_pickle=False) as z:
                self.window = z["window"].astype(np.float64).reshape(400)
                self.mel = z["mel"].astype(np.float64).reshape(201, 80)
        else:
            self.window = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float64) / 400.0)).astype(np.float64)
            m_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + 8000.0 / 700.0), 82, dtype=np.float64)
            hz = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
            f_c = hz[1:-1][:, None]
            band = (hz[1:] - hz[:-1])[:-1][:, None]
            all_f = np.linspace(0.0, 8000.0, 201, dtype=np.float64)[None, :]
            slope = (all_f - f_c) / np.maximum(band, 1e-12)
            self.mel = np.maximum(0.0, np.minimum(slope + 1.0, 1.0 - slope)).T.astype(np.float64)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return np.zeros((1, 80), dtype=np.float32)
        xp = np.pad(x, (200, 200), mode="constant")
        n_frames = 1 + x.shape[0] // 160
        s = xp.strides[0]
        frames = np.lib.stride_tricks.as_strided(xp, shape=(n_frames, 400), strides=(160 * s, s))
        spec = np.fft.rfft(frames * self.window[None, :], n=400, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag
        db = 10.0 * np.log10(np.maximum(power @ self.mel, 1e-10))
        db = np.maximum(db, float(db.max()) - 80.0)
        mean = db.mean(axis=0, keepdims=True)
        std = np.sqrt(((db - mean) ** 2).mean(axis=0, keepdims=True))
        return ((db - mean) / np.maximum(std, 1e-10)).astype(np.float32)
