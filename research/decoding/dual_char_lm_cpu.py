#!/usr/bin/env python3
"""1-Core Deterministic CPU ONNX Runtime Scorer for Dual-Causal Sub-Syllable Char LM.

Matches `train_dual_causal_char_lm.py` (`ONNXCharScorerWrapper`) verbatim:
  - Inputs: syllabified strings (`"e1 ɖo nɔ1 ..."`), domain flag (`is_religious`).
  - Returns decoupled `(seg_l2r, tone_l2r, seg_r2l, tone_r2l)` log-probabilities per candidate.
  - Zero PyTorch dependency; pure NumPy + ONNXRuntime (1-core sequential).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
TONE_DIGITS = frozenset("12345")


class DualCausalCharLMScorer:
    def __init__(
        self,
        vocab_path: str | Path,
        l2r_onnx: str | Path,
        r2l_onnx: Optional[str | Path] = None,
        num_threads: int = 1,
        max_len: int = 320,
    ):
        vd = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.id_to_ch: List[str] = list(vd["id_to_ch"])
        self.ch_to_id = {c: i for i, c in enumerate(self.id_to_ch)}
        self.tone_id_set = {self.ch_to_id[c] for c in TONE_DIGITS if c in self.ch_to_id}
        self.max_len = int(max_len)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess_l2r = ort.InferenceSession(str(l2r_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.sess_r2l = (
            ort.InferenceSession(str(r2l_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            if (r2l_onnx and Path(r2l_onnx).is_file())
            else None
        )

    def _encode_batch(self, syl_strings: Sequence[str], reverse: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        B = len(syl_strings)
        seqs: List[List[int]] = []
        g = self.ch_to_id.get
        lim = self.max_len - 2
        for s in syl_strings:
            t = s[::-1] if reverse else s
            ids = [BOS_ID]
            for ch in t[:lim]:
                ids.append(g(ch, UNK_ID))
            ids.append(EOS_ID)
            seqs.append(ids)
        T = max(len(x) for x in seqs)
        arr = np.zeros((B, T), dtype=np.int64)
        seg_mask = np.zeros((B, T - 1), dtype=np.float32)
        tone_mask = np.zeros((B, T - 1), dtype=np.float32)
        tset = self.tone_id_set
        for i, seq in enumerate(seqs):
            L = len(seq)
            arr[i, :L] = seq
            for j in range(1, L):
                tid = seq[j]
                if tid in tset:
                    tone_mask[i, j - 1] = 1.0
                else:
                    seg_mask[i, j - 1] = 1.0
        return arr, seg_mask, tone_mask

    def score_batch(
        self,
        syl_strings: Sequence[str],
        is_religious: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        B = len(syl_strings)
        if B == 0:
            z = np.zeros((0,), dtype=np.float32)
            return z, z, z, z
        dom = np.full((B,), 1 if is_religious else 0, dtype=np.int64)

        ids_f, sm_f, tm_f = self._encode_batch(syl_strings, reverse=False)
        seg_l2r, tone_l2r = self.sess_l2r.run(
            None, {"ids": ids_f, "dom_id": dom, "seg_mask": sm_f, "tone_mask": tm_f}
        )
        if self.sess_r2l is not None:
            ids_r, sm_r, tm_r = self._encode_batch(syl_strings, reverse=True)
            seg_r2l, tone_r2l = self.sess_r2l.run(
                None, {"ids": ids_r, "dom_id": dom, "seg_mask": sm_r, "tone_mask": tm_r}
            )
        else:
            seg_r2l = np.zeros_like(seg_l2r)
            tone_r2l = np.zeros_like(tone_l2r)
        return (
            seg_l2r.astype(np.float32),
            tone_l2r.astype(np.float32),
            seg_r2l.astype(np.float32),
            tone_r2l.astype(np.float32),
        )
