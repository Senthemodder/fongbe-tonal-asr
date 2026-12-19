#!/usr/bin/env python3
"""Zero-PyTorch Pure ONNXRuntime + NumPy Dual-Causal (L2R + R2L) Phonological Syllable LM Scorer.

Imports ONLY stdlib + numpy + onnxruntime (100% compliant inside `infer_cpu_seq.py` subprocesses).
Scores a batch of B syllable hypotheses in ONE single vectorized ONNX call per direction:
    seg_l2r, tone_l2r, seg_r2l, tone_r2l = scorer.score_batch(syl_lists, is_religious)
Typical latency on 1-core CPU: ~8–15 ms for B=24 candidates (~0.001–0.002 RTF!).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

_VOWELS = frozenset("aeiou\u025b\u0254\u0259")
_TONE_DIGITS = frozenset("12345")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

TONE_PAD = 6
TONE_BOS = 7
TONE_EOS = 8


def decompose_syllable(syl: str) -> Tuple[str, str, str, int]:
    if not syl:
        return "", "<EMPTY>", "<EMPTY>", 0
    ch = syl[-1]
    if ch in _TONE_DIGITS:
        i = len(syl) - 1
        while i > 0 and syl[i - 1] in _TONE_DIGITS:
            i -= 1
        base = syl[:i]
        tone = int(syl[i])
    else:
        base = syl
        tone = 0
    if not base:
        return "", "<EMPTY>", "<EMPTY>", tone
    v_idx = -1
    for i, c in enumerate(base):
        if c in _VOWELS:
            v_idx = i
            break
    if v_idx == -1:
        return base, "<CONS>", base, tone
    onset = base[:v_idx] if v_idx > 0 else "<EMPTY>"
    rime = base[v_idx:]
    return base, onset, rime, tone


class DualCausalSylLMScorer:
    """Pure NumPy + ONNX Runtime scorer for L2R + R2L Phonological 4L RoPE Syllable LMs."""

    def __init__(
        self,
        vocab_json: Union[str, Path],
        l2r_onnx: Union[str, Path],
        r2l_onnx: Optional[Union[str, Path]] = None,
        num_threads: int = 1,
        max_len: int = 128,
    ):
        import onnxruntime as ort

        vd = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        self.base_to_id: Dict[str, int] = vd["base_to_id"]
        self.onset_to_id: Dict[str, int] = vd["onset_to_id"]
        self.rime_to_id: Dict[str, int] = vd["rime_to_id"]
        self.max_len = int(max_len)

        def _make_sess(p: Union[str, Path]):
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(num_threads)
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.set_denormal_as_zero", "1")
            return ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])

        self.sess_l2r = _make_sess(l2r_onnx)
        self.sess_r2l = _make_sess(r2l_onnx) if (r2l_onnx and Path(r2l_onnx).is_file()) else None

    def _encode_batch(
        self, syl_lists: Sequence[Sequence[str]], is_religious: bool, reverse: bool
    ) -> Dict[str, np.ndarray]:
        B = len(syl_lists)
        enc = []
        max_t = 2
        bmap = self.base_to_id
        omap = self.onset_to_id
        rmap = self.rime_to_id
        lim = self.max_len - 2
        for toks in syl_lists:
            seq = list(toks)[::-1] if reverse else list(toks)
            if len(seq) > lim:
                seq = seq[:lim]
            b_ids = [BOS_ID]
            o_ids = [BOS_ID]
            r_ids = [BOS_ID]
            t_ids = [TONE_BOS]
            for s in seq:
                b, o, r, t = decompose_syllable(s)
                b_ids.append(bmap.get(b, UNK_ID))
                o_ids.append(omap.get(o, UNK_ID))
                r_ids.append(rmap.get(r, UNK_ID))
                t_ids.append(t)
            b_ids.append(EOS_ID)
            o_ids.append(EOS_ID)
            r_ids.append(EOS_ID)
            t_ids.append(TONE_EOS)
            if len(b_ids) > max_t:
                max_t = len(b_ids)
            enc.append((b_ids, o_ids, r_ids, t_ids))

        b_arr = np.full((B, max_t), PAD_ID, dtype=np.int64)
        o_arr = np.full((B, max_t), PAD_ID, dtype=np.int64)
        r_arr = np.full((B, max_t), PAD_ID, dtype=np.int64)
        t_arr = np.full((B, max_t), TONE_PAD, dtype=np.int64)
        m_arr = np.zeros((B, max_t - 1), dtype=np.float32)
        for i, (bi, oi, ri, ti) in enumerate(enc):
            L = len(bi)
            b_arr[i, :L] = bi
            o_arr[i, :L] = oi
            r_arr[i, :L] = ri
            t_arr[i, :L] = ti
            m_arr[i, : L - 1] = 1.0
        dom = np.full((B,), 1 if is_religious else 0, dtype=np.int64)
        return {
            "base_ids": b_arr,
            "onset_ids": o_arr,
            "rime_ids": r_arr,
            "tone_ids": t_arr,
            "dom_id": dom,
            "valid_mask": m_arr,
        }

    def score_batch(
        self, syl_lists: Sequence[Sequence[str]], is_religious: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (seg_l2r, tone_l2r, seg_r2l, tone_r2l), each shape (B,) float32."""
        B = len(syl_lists)
        if B == 0:
            z = np.zeros((0,), dtype=np.float32)
            return z, z, z, z

        f_l2r = self._encode_batch(syl_lists, is_religious, reverse=False)
        seg_l2r, tone_l2r = self.sess_l2r.run(None, f_l2r)
        seg_l2r = np.asarray(seg_l2r, dtype=np.float32)
        tone_l2r = np.asarray(tone_l2r, dtype=np.float32)

        if self.sess_r2l is not None:
            f_r2l = self._encode_batch(syl_lists, is_religious, reverse=True)
            seg_r2l, tone_r2l = self.sess_r2l.run(None, f_r2l)
            seg_r2l = np.asarray(seg_r2l, dtype=np.float32)
            tone_r2l = np.asarray(tone_r2l, dtype=np.float32)
        else:
            seg_r2l = np.zeros((B,), dtype=np.float32)
            tone_r2l = np.zeros((B,), dtype=np.float32)

        return seg_l2r, tone_l2r, seg_r2l, tone_r2l
