"""ONNX Runtime CPU inference engine for single models and 4-family cross-rate fusion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

from .features import (
    PureNumpyW2VBertFeaturizer,
    SAMPLE_RATE,
    SpeechBrainFbank80,
    extract_nemo_log_mel_80,
    extract_tonal_physics,
    extract_whisper_log_mel_128,
)
from .text import ctc_greedy_decode

DEFAULT_HF_REPO = "generallyjustmina/fongbe-tonal-asr"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_path: str
    input_mode: str  # w2vbert_mel | whisper_mel128 | nemo_mel80 | whetten_fbank80
    ensemble_weight: float
    tau: float
    description: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "mega-m1-v4": ModelSpec(
        key="mega-m1-v4",
        hf_path="onnx/mega_m1_v4_w2vbert_qint8.onnx",
        input_mode="w2vbert_mel",
        ensemble_weight=0.56,
        tau=1.15,
        description="facebook/w2v-bert-2.0 (581M, 50Hz CTC + 12ch Tonal FiLM, QInt8 ONNX, 594 MB, Val 0.0858)",
    ),
    "qwen3": ModelSpec(
        key="qwen3",
        hf_path="onnx/qwen3_w5_slerp_qint8.onnx",
        input_mode="whisper_mel128",
        ensemble_weight=0.22,
        tau=0.82,
        description="Qwen/Qwen3-ASR-0.6B (18L AuT, 26Hz CTC + 12ch Tonal FiLM, QInt8 ONNX, 234 MB, Val 0.1099)",
    ),
    "whetten": ModelSpec(
        key="whetten",
        hf_path="onnx/whetten_fon_101m_w5_qint8.onnx",
        input_mode="whetten_fbank80",
        ensemble_weight=0.12,
        tau=0.85,
        description="whettenr/asr-fon-with-diacritics (101M, 25Hz RoPE Conformer, QInt8 ONNX, 108 MB, Val 0.1317)",
    ),
    "fcfr": ModelSpec(
        key="fcfr",
        hf_path="onnx/fcfr_17l_w5_qint8.onnx",
        input_mode="nemo_mel80",
        ensemble_weight=0.10,
        tau=0.88,
        description="nvidia/stt_fr_fastconformer_hybrid_large_pc (17L, 12.5Hz CTC, QInt8 ONNX, 117 MB, Val 0.1485)",
    ),
}


def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + np.float32(1e-12))


def resample_logprobs_time(lp: np.ndarray, target_t: int) -> np.ndarray:
    """Linearly align frame-rate log-probs (e.g. 26Hz/25Hz/12.5Hz -> 50Hz) and renormalize."""
    if lp.shape[0] == target_t:
        return lp
    if lp.shape[0] <= 1:
        return np.repeat(lp, target_t, axis=0)
    src_idx = np.linspace(0.0, float(lp.shape[0] - 1), target_t, dtype=np.float32)
    lo = np.floor(src_idx).astype(np.int64)
    hi = np.minimum(lo + 1, lp.shape[0] - 1)
    frac = (src_idx - lo)[:, None]
    interp = (1.0 - frac) * lp[lo] + frac * lp[hi]
    return log_softmax_np(interp)


def load_ort_session(onnx_path: str | Path, num_threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.add_session_config_entry("session.set_denormal_as_zero", "1")
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


class OnnxFongbeModel:
    """Wrapper running one QInt8 ONNX Fongbe model with safe overlap-discard chunking."""

    def __init__(
        self,
        spec: ModelSpec,
        onnx_path: str | Path,
        num_threads: int = 1,
        w2v_basis_path: Optional[Path] = None,
        whetten_constants_path: Optional[Path] = None,
    ):
        self.spec = spec
        self.sess = load_ort_session(onnx_path, num_threads=num_threads)
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self.w2v_fe = PureNumpyW2VBertFeaturizer(w2v_basis_path) if spec.input_mode == "w2vbert_mel" else None
        self.sb_fe = SpeechBrainFbank80(whetten_constants_path) if spec.input_mode == "whetten_fbank80" else None

    def _run_slice(self, audio_seg: np.ndarray, tonal_seg: np.ndarray) -> np.ndarray:
        mode = self.spec.input_mode
        if mode == "w2vbert_mel":
            assert self.w2v_fe is not None
            x_in = self.w2v_fe(audio_seg)[None, :, :]
        elif mode == "whisper_mel128":
            x_in = extract_whisper_log_mel_128(audio_seg)[None, :, :]
        elif mode == "nemo_mel80":
            x_in = extract_nemo_log_mel_80(audio_seg)[None, :, :]
        elif mode == "whetten_fbank80":
            assert self.sb_fe is not None
            x_in = self.sb_fe(audio_seg)[None, :, :]
        else:
            raise ValueError(f"Unsupported input_mode={mode!r}")

        feed: Dict[str, np.ndarray] = {self.in_names[0]: x_in.astype(np.float32)}
        if len(self.in_names) > 1:
            feed[self.in_names[1]] = tonal_seg[None, :, :].astype(np.float32)
        logits = self.sess.run(None, feed)[0][0]
        return log_softmax_np(logits)

    def infer_logprobs(
        self,
        audio_16k: np.ndarray,
        max_chunk_sec: float = 22.0,
        overlap_sec: float = 2.0,
    ) -> np.ndarray:
        tonal_full = extract_tonal_physics(audio_16k, sr=SAMPLE_RATE, hop_samples=320)
        max_samples = int(max_chunk_sec * SAMPLE_RATE)
        if len(audio_16k) <= max_samples:
            return self._run_slice(audio_16k, tonal_full)

        stride_s = int((max_chunk_sec - overlap_sec) * SAMPLE_RATE)
        half_ov_s = int(0.5 * overlap_sec * SAMPLE_RATE)
        pieces: List[np.ndarray] = []
        pos = 0
        n = len(audio_16k)
        while pos < n:
            end = min(n, pos + max_samples)
            seg = audio_16k[pos:end]
            if len(seg) < 1600:
                break
            t0 = pos // 320
            t1 = min(len(tonal_full), max(t0 + 2, end // 320))
            lp = self._run_slice(seg, tonal_full[t0:t1])
            T = lp.shape[0]
            trim_l = int(T * (half_ov_s / len(seg))) if pos > 0 else 0
            trim_r = int(T * (half_ov_s / len(seg))) if end < n else 0
            end_t = T - trim_r if trim_r > 0 else T
            if end_t > trim_l:
                pieces.append(lp[trim_l:end_t])
            if end >= n:
                break
            pos += stride_s
        return np.concatenate(pieces, axis=0) if pieces else np.zeros((1, 68), dtype=np.float32)


def fuse_multi_family_logprobs(
    models: Sequence[OnnxFongbeModel],
    audio_16k: np.ndarray,
) -> np.ndarray:
    """Run one or more ONNX families and perform temperature-scaled cross-rate log-prob fusion."""
    assert len(models) >= 1
    lps = [m.infer_logprobs(audio_16k) for m in models]
    if len(lps) == 1:
        return lps[0]
    target_t = max(lp.shape[0] for lp in lps)
    acc = np.zeros((target_t, lps[0].shape[1]), dtype=np.float32)
    w_sum = 0.0
    for m, lp in zip(models, lps):
        aligned = resample_logprobs_time(lp, target_t)
        scaled = log_softmax_np(aligned / np.float32(m.spec.tau))
        acc += np.float32(m.spec.ensemble_weight) * scaled
        w_sum += m.spec.ensemble_weight
    return log_softmax_np(acc / np.float32(max(w_sum, 1e-6)))


def decode_greedy(log_probs: np.ndarray, id_to_tok: Sequence[str], blank_id: int = 0) -> str:
    return ctc_greedy_decode(np.argmax(log_probs, axis=-1), id_to_tok, blank_id=blank_id)
