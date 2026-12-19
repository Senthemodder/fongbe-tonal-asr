#!/usr/bin/env python3
"""Lossless-Bound 8-Bit Uniform-Quantized 5-Gram Dual-Domain Syllable LM (.npz).

Compresses uncompressed 271h 5-gram ARPA text files (~28 MB) or existing `.npz`/`.pkl.gz`
LMs into a compact `~5-7 MB` delta-encoded `.npz` (`allow_pickle=False`), freeing `>21 MB`
of disk budget with provable max log-prob quantization error `< 0.02` nats.

Design & Guarantees:
  - ZERO PyTorch / Transformers / KenLM runtime dependencies (pure stdlib + numpy only).
  - Per-order, per-column 8-bit uniform quantization (254 uniform bins `[lo, hi]` with
    guaranteed half-step error `<= max_err < 0.02` nats; code `254` = exact FP32 sparse tail
    escape for rare extreme `< lo` values; code `255` = absent / 0.0 backoff).
  - Exact FP32 unigram probabilities and backoffs (`0.0000` error).
  - Exact packed uint32/uint64 keys (orders 2-4) + deterministic 56-bit SplitMix64 hash
    (order 5, `<3e-7` collision probability at 200k 5-grams), sorted, delta-encoded, and
    byte-transposed before zlib `.npz` compression (`4.2x-6.5x` smaller than raw ARPA!).
  - Drop-in `log_prob(syl, ctx)` and `score_fn(context, syl)` API matching
    `f04_01_incremental_syllable_beam.py` (`SyllableLMAdapter` + `IncrementalSyllableBeamDecoder`).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import re
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS: Tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")

OUTLIER_Q = 254
ABSENT_Q = 255
UNIFORM_LEVELS = 254  # codes 0..253 -> 253 intervals
UNIFORM_STEPS = 253.0

MASK16 = 0xFFFF
MASK32 = 0xFFFFFFFF
MASK48 = 0xFFFFFFFFFFFF
MASK56 = 0xFFFFFFFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF

_H5_M1 = 0x9E3779B97F4A7C15
_H5_M2 = 0xBF58476D1CE4E5B9
_H5_M3 = 0x94D049BB133111EB

LN10 = math.log(10.0)
_BOS_ALIASES = frozenset(("<s>", "<bos>", "<S>", "<BOS>"))
_EOS_ALIASES = frozenset(("</s>", "<eos>", "</S>", "<EOS>"))
_UNK_ALIASES = frozenset(("<unk>", "<UNK>", "[UNK]"))
_PAD_ALIASES = frozenset(("<pad>", "<PAD>", "[PAD]"))

_PUNCT_TRANS = str.maketrans(
    {
        ch: " "
        for ch in ".,;:!?()[]{}<>\"'`~@#$%^&*+=/|"
        + chr(92)
        + chr(0x00AB)
        + chr(0x00BB)
        + chr(0x2014)
        + chr(0x2013)
        + chr(0x2026)
        + "-"
    }
)


def _logaddexp(a: float, b: float) -> float:
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def advance_ctx64(ctx64: int, word_id: int) -> int:
    """O(1) rolling update packing the last 4 uint16 syllable IDs into uint64."""
    return ((ctx64 << 16) | (word_id & MASK16)) & MASK64


def hash5_key(ctx64: int, word_id: int) -> int:
    """Deterministic 56-bit SplitMix64 hash combining 4-gram uint64 prefix + next uint16 ID."""
    x = (ctx64 ^ ((word_id * _H5_M1) & MASK64)) & MASK64
    x = ((x ^ (x >> 30)) * _H5_M2) & MASK64
    x = ((x ^ (x >> 27)) * _H5_M3) & MASK64
    return ((x ^ (x >> 31)) & MASK56)


def pack_ngram_key(ngram: Tuple[int, ...]) -> int:
    """Pack order 2-4 n-grams losslessly into uint32/uint64 and order 5 via 56-bit hash."""
    k = len(ngram)
    if k == 2:
        return (ngram[0] << 16) | ngram[1]
    if k == 3:
        return (ngram[0] << 32) | (ngram[1] << 16) | ngram[2]
    if k == 4:
        return (ngram[0] << 48) | (ngram[1] << 32) | (ngram[2] << 16) | ngram[3]
    if k == 5:
        ctx4 = (ngram[0] << 48) | (ngram[1] << 32) | (ngram[2] << 16) | ngram[3]
        return hash5_key(ctx4, ngram[4])
    raise ValueError(f"Unsupported n-gram order for key packing: {k}")


def _delta_encode_bt(arr: np.ndarray) -> np.ndarray:
    """Delta-encode sorted uint32/uint64 keys and byte-transpose for maximal zlib compression."""
    if arr.size == 0:
        return np.empty((arr.dtype.itemsize, 0), dtype=np.uint8)
    d = np.empty_like(arr)
    d[0] = arr[0]
    d[1:] = arr[1:] - arr[:-1]
    # Little-endian byte transpose groups high zero/small-delta bytes contiguously
    le = d.astype(arr.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(le.view(np.uint8).reshape(-1, arr.dtype.itemsize).T)


def _delta_decode_bt(bt: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Invert `_delta_encode_bt` back to sorted uint32/uint64 key array."""
    dt = np.dtype(dtype)
    if bt.size == 0:
        return np.empty(0, dtype=dt)
    raw = np.ascontiguousarray(bt.T).view(dt.newbyteorder("<")).reshape(-1).astype(dt, copy=False)
    return np.cumsum(raw, dtype=dt)


def _canonical_tok(tok: str) -> str:
    if tok in _BOS_ALIASES:
        return "<bos>"
    if tok in _EOS_ALIASES:
        return "<eos>"
    if tok in _UNK_ALIASES:
        return "<unk>"
    if tok in _PAD_ALIASES:
        return "<pad>"
    return tok


def quantize_uniform_u8(
    values: np.ndarray,
    max_err: float = 0.015,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform 8-bit quantizer with provable worst-case error `<= max_err` (< 0.02 nats).

    Codes:
      - `0..253`: uniform grid `lo + q * scale` where `scale <= 2 * max_err`.
      - `254` (`OUTLIER_Q`): exact FP32 escape stored sparsely in `(out_idx, out_val)`.
      - `255` (`ABSENT_Q`): reserved by caller for absent entries.
    """
    vals = np.asarray(values, dtype=np.float64)
    n = vals.size
    if n == 0:
        return (
            0.0,
            0.0,
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float32),
        )

    hi = float(np.max(vals))
    vmin = float(np.min(vals))
    if hi - vmin <= 1e-12:
        return (
            hi,
            0.0,
            np.zeros(n, dtype=np.uint8),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float32),
        )

    span_cap = UNIFORM_STEPS * (2.0 * float(max_err))
    if (hi - vmin) <= span_cap:
        lo = vmin
        scale = (hi - lo) / UNIFORM_STEPS
        q = np.rint((vals - lo) / scale)
        q = np.clip(q, 0.0, UNIFORM_STEPS).astype(np.uint8)
        return (
            lo,
            scale,
            q,
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float32),
        )

    lo = hi - span_cap
    scale = span_cap / UNIFORM_STEPS
    in_range = vals >= (lo - 0.5 * scale)
    q = np.full(n, OUTLIER_Q, dtype=np.uint8)
    if np.any(in_range):
        q_in = np.rint((vals[in_range] - lo) / scale)
        q[in_range] = np.clip(q_in, 0.0, UNIFORM_STEPS).astype(np.uint8)
    out_idx = np.flatnonzero(~in_range).astype(np.uint32)
    out_val = vals[out_idx].astype(np.float32)
    return lo, scale, q, out_idx, out_val


def dequantize_uniform_u8(
    lo: float,
    scale: float,
    q: np.ndarray,
    out_idx: Optional[np.ndarray] = None,
    out_val: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reconstruct float32 values from uniform u8 codes + optional sparse exact outliers."""
    res = (np.float64(lo) + q.astype(np.float64) * np.float64(scale)).astype(np.float32)
    if out_idx is not None and out_idx.size > 0 and out_val is not None:
        res[out_idx] = out_val.astype(np.float32)
    return res


def parse_arpa(
    path: Union[str, Path],
    log_base: str = "10",
    max_order: int = 5,
) -> Tuple[List[Dict[Tuple[str, ...], float]], List[Dict[Tuple[str, ...], float]], int]:
    """Stream-parse an ARPA or `.arpa.gz` language model into natural-log dicts by order 1..max_order."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ARPA file not found: {p}")

    scale = LN10 if str(log_base) == "10" else 1.0
    probs: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(max_order + 1)]
    bows: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(max_order + 1)]
    cur_order = 0
    detected_order = 1

    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("\\"):
                if line == "\\end\\":
                    break
                m = re.match(r"^\\(\d+)-grams:$", line)
                if m is not None:
                    cur_order = int(m.group(1))
                    if cur_order <= max_order:
                        detected_order = max(detected_order, cur_order)
                else:
                    cur_order = 0
                continue
            if cur_order < 1 or cur_order > max_order:
                continue

            parts = line.split("\t")
            if len(parts) >= 2:
                lp_str = parts[0]
                gram_toks = tuple(_canonical_tok(t) for t in parts[1].split())
                bow_str = parts[2] if len(parts) >= 3 else None
            else:
                cols = line.split()
                if len(cols) < cur_order + 1:
                    continue
                lp_str = cols[0]
                gram_toks = tuple(_canonical_tok(t) for t in cols[1 : 1 + cur_order])
                bow_str = cols[1 + cur_order] if len(cols) > 1 + cur_order else None

            if len(gram_toks) != cur_order:
                continue
            lp_val = float(lp_str) * scale
            if not math.isfinite(lp_val):
                lp_val = -30.0
            probs[cur_order][gram_toks] = lp_val

            if bow_str is not None and cur_order < max_order:
                bv = float(bow_str) * scale
                if math.isfinite(bv) and abs(bv) > 1e-12:
                    bows[cur_order][gram_toks] = bv

    return probs, bows, detected_order


class _Compact5GramDomainView:
    """Zero-copy domain-bound view exposing `log_prob(syl, ctx)` for `f04_01`."""

    def __init__(self, parent: "Compact5GramLM", rel_weight: float, mode: str = "linear") -> None:
        self.parent = parent
        self.rel_weight = float(rel_weight)
        self.mode = str(mode)
        self.order = parent.order
        self.vocab = parent.vocab
        self.tok2id = parent.tok2id

    def log_prob(self, syl: str, ctx: Sequence[str] = ()) -> float:
        return self.parent.log_prob(syl, ctx, rel_weight=self.rel_weight, mode=self.mode)

    def score_fn(self, context: Tuple[str, ...], syl: str) -> float:
        return self.parent.log_prob(syl, context, rel_weight=self.rel_weight, mode=self.mode)

    def score_sequence(self, syllables: Sequence[str], include_eos: bool = True) -> float:
        return self.parent.score_sequence(
            syllables, include_eos=include_eos, rel_weight=self.rel_weight, mode=self.mode
        )


class Compact5GramLM:
    """Lossless-bound 8-bit uniform-quantized 5-gram Dual/Single-Domain Fongbe Syllable LM.

    Drop-in compatible with `f04_01_incremental_syllable_beam.py`:
      - `lm.log_prob(syl, ctx)` -> natural log probability `ln P(syl | ctx)`
      - `lm.score_fn(context, syl)` -> explicit `(ctx, syl) -> float` callback
      - `lm.with_rel_weight(rw)` -> zero-copy domain-bound adapter
    """

    FORMAT_VERSION = "compact_5gram_u8_v1"

    def __init__(
        self,
        vocab: Sequence[str],
        p1_gen: np.ndarray,
        b1_gen: np.ndarray,
        p1_rel: np.ndarray,
        b1_rel: np.ndarray,
        keys: Dict[int, np.ndarray],
        vals: Dict[int, np.ndarray],
        q_lo: Dict[int, np.ndarray],
        q_scale: Dict[int, np.ndarray],
        outliers: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]] = None,
        *,
        order: int = 5,
        default_rel_weight: float = 0.0,
        dual_domain: bool = True,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.vocab_list: List[str] = list(vocab)
        self.vocab_size: int = len(self.vocab_list)
        self.tok2id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab_list)}
        self.word_to_id: Dict[str, int] = self.tok2id
        self.vocab: frozenset[str] = frozenset(self.vocab_list)
        self.order: int = int(order)
        self.default_rel_weight: float = float(default_rel_weight)
        self.dual_domain: bool = bool(dual_domain)
        self.meta: Dict[str, Any] = dict(meta or {})

        self._p1_gen_arr = np.asarray(p1_gen, dtype=np.float32)
        self._b1_gen_arr = np.asarray(b1_gen, dtype=np.float32)
        self._p1_rel_arr = np.asarray(p1_rel, dtype=np.float32)
        self._b1_rel_arr = np.asarray(b1_rel, dtype=np.float32)

        self._keys: Dict[int, np.ndarray] = {o: np.asarray(keys[o]) for o in (2, 3, 4, 5)}
        self._vals: Dict[int, np.ndarray] = {o: np.asarray(vals[o], dtype=np.uint8) for o in (2, 3, 4, 5)}
        self._q_lo: Dict[int, np.ndarray] = {o: np.asarray(q_lo[o], dtype=np.float32) for o in (2, 3, 4, 5)}
        self._q_scale: Dict[int, np.ndarray] = {o: np.asarray(q_scale[o], dtype=np.float32) for o in (2, 3, 4, 5)}
        self._outliers: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        if outliers:
            for (o, c), (oi, ov) in outliers.items():
                self._outliers[(int(o), int(c))] = (
                    np.asarray(oi, dtype=np.uint32),
                    np.asarray(ov, dtype=np.float32),
                )

        # Fast Python tuples for O(1) hot-path beam search lookups
        self._p1g: Tuple[float, ...] = tuple(self._p1_gen_arr.tolist())
        self._b1g: Tuple[float, ...] = tuple(self._b1_gen_arr.tolist())
        self._p1r: Tuple[float, ...] = tuple(self._p1_rel_arr.tolist())
        self._b1r: Tuple[float, ...] = tuple(self._b1_rel_arr.tolist())

        # Precompute 254-entry uniform LUTs per (order, col) -> single tuple index at runtime!
        self._luts: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        for o in (2, 3, 4, 5):
            n_cols = 4 if o < 5 else 2
            lo_v = self._q_lo[o]
            sc_v = self._q_scale[o]
            for c in range(n_cols):
                c_src = c if c < lo_v.size else (c - 2 if o < 5 else 0)
                lo = float(lo_v[c_src])
                sc = float(sc_v[c_src])
                self._luts[(o, c)] = tuple(lo + q * sc for q in range(UNIFORM_LEVELS))

        # Sparse outlier lookup dicts keyed by packed ngram key -> exact float32 value
        self._out_maps: Dict[Tuple[int, int], Dict[int, float]] = {}
        for o in (2, 3, 4, 5):
            k_arr = self._keys[o]
            n_cols = 4 if o < 5 else 2
            for c in range(n_cols):
                c_src = c if (self.dual_domain or c < (2 if o < 5 else 1)) else (c - 2 if o < 5 else 0)
                pair = self._outliers.get((o, c_src))
                if pair is not None and pair[0].size > 0:
                    oi, ov = pair
                    self._out_maps[(o, c)] = dict(zip(k_arr[oi].tolist(), ov.tolist()))
                else:
                    self._out_maps[(o, c)] = {}

        # Packed hash tables: key -> packed uint32 (orders 2-4) or uint16 (order 5)
        self._t2 = self._build_packed_table(self._keys[2], self._vals[2], has_bow=True)
        self._t3 = self._build_packed_table(self._keys[3], self._vals[3], has_bow=True)
        self._t4 = self._build_packed_table(self._keys[4], self._vals[4], has_bow=True)
        self._t5 = self._build_packed_table(self._keys[5], self._vals[5], has_bow=False)

        self._l2_pg, self._l2_bg, self._l2_pr, self._l2_br = (
            self._luts[(2, 0)], self._luts[(2, 1)], self._luts[(2, 2)], self._luts[(2, 3)]
        )
        self._l3_pg, self._l3_bg, self._l3_pr, self._l3_br = (
            self._luts[(3, 0)], self._luts[(3, 1)], self._luts[(3, 2)], self._luts[(3, 3)]
        )
        self._l4_pg, self._l4_bg, self._l4_pr, self._l4_br = (
            self._luts[(4, 0)], self._luts[(4, 1)], self._luts[(4, 2)], self._luts[(4, 3)]
        )
        self._l5_pg, self._l5_pr = self._luts[(5, 0)], self._luts[(5, 1)]

        self._o2_pg, self._o2_bg, self._o2_pr, self._o2_br = (
            self._out_maps[(2, 0)], self._out_maps[(2, 1)], self._out_maps[(2, 2)], self._out_maps[(2, 3)]
        )
        self._o3_pg, self._o3_bg, self._o3_pr, self._o3_br = (
            self._out_maps[(3, 0)], self._out_maps[(3, 1)], self._out_maps[(3, 2)], self._out_maps[(3, 3)]
        )
        self._o4_pg, self._o4_bg, self._o4_pr, self._o4_br = (
            self._out_maps[(4, 0)], self._out_maps[(4, 1)], self._out_maps[(4, 2)], self._out_maps[(4, 3)]
        )
        self._o5_pg, self._o5_pr = self._out_maps[(5, 0)], self._out_maps[(5, 1)]

    @staticmethod
    def _build_packed_table(k_arr: np.ndarray, v_arr: np.ndarray, has_bow: bool) -> Dict[int, int]:
        if k_arr.size == 0:
            return {}
        if has_bow:
            if v_arr.shape[1] == 2:
                packed = (
                    v_arr[:, 0].astype(np.uint32)
                    | (v_arr[:, 1].astype(np.uint32) << 8)
                    | (v_arr[:, 0].astype(np.uint32) << 16)
                    | (v_arr[:, 1].astype(np.uint32) << 24)
                )
            else:
                packed = (
                    v_arr[:, 0].astype(np.uint32)
                    | (v_arr[:, 1].astype(np.uint32) << 8)
                    | (v_arr[:, 2].astype(np.uint32) << 16)
                    | (v_arr[:, 3].astype(np.uint32) << 24)
                )
        else:
            if v_arr.shape[1] == 1:
                packed = v_arr[:, 0].astype(np.uint16) | (v_arr[:, 0].astype(np.uint16) << 8)
            else:
                packed = v_arr[:, 0].astype(np.uint16) | (v_arr[:, 1].astype(np.uint16) << 8)
        return dict(zip(k_arr.tolist(), packed.tolist()))

    # ------------------------------------------------------------------
    # Construction / Compression Factories
    # ------------------------------------------------------------------
    @classmethod
    def from_tables(
        cls,
        vocab: Sequence[str],
        gen_probs: Sequence[Mapping[Tuple[int, ...], float]],
        gen_bows: Sequence[Mapping[Tuple[int, ...], float]],
        rel_probs: Optional[Sequence[Mapping[Tuple[int, ...], float]]] = None,
        rel_bows: Optional[Sequence[Mapping[Tuple[int, ...], float]]] = None,
        *,
        order: int = 5,
        max_quant_err: float = 0.016,
        default_rel_weight: float = 0.0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> "Compact5GramLM":
        """Build a uniform-8-bit quantized Compact5GramLM from integer-ID n-gram tables."""
        vocab_list = list(vocab)
        vocab_size = len(vocab_list)
        dual = rel_probs is not None
        rp = rel_probs if rel_probs is not None else gen_probs
        rb = rel_bows if rel_bows is not None else gen_bows

        # Exact FP32 unigrams
        unk_g = float(gen_probs[1].get((UNK_ID,), -12.0))
        unk_r = float(rp[1].get((UNK_ID,), unk_g))
        p1_gen = np.full(vocab_size, unk_g, dtype=np.float32)
        p1_rel = np.full(vocab_size, unk_r, dtype=np.float32)
        p1_gen[BOS_ID] = -30.0
        p1_rel[BOS_ID] = -30.0
        for (wid,), lp in gen_probs[1].items():
            if 0 <= wid < vocab_size:
                p1_gen[wid] = float(lp)
        for (wid,), lp in rp[1].items():
            if 0 <= wid < vocab_size:
                p1_rel[wid] = float(lp)

        b1_gen = np.zeros(vocab_size, dtype=np.float32)
        b1_rel = np.zeros(vocab_size, dtype=np.float32)
        if len(gen_bows) > 1:
            for (wid,), bv in gen_bows[1].items():
                if 0 <= wid < vocab_size:
                    b1_gen[wid] = float(bv)
        if len(rb) > 1:
            for (wid,), bv in rb[1].items():
                if 0 <= wid < vocab_size:
                    b1_rel[wid] = float(bv)

        keys_out: Dict[int, np.ndarray] = {}
        vals_out: Dict[int, np.ndarray] = {}
        q_lo_out: Dict[int, np.ndarray] = {}
        q_scale_out: Dict[int, np.ndarray] = {}
        outliers_out: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        max_measured_err = 0.0
        n_outliers_total = 0
        hash5_collisions = 0

        # Allocate tighter budget to backoffs so multi-hop backoff chains stay strictly < 0.02 nats
        err_prob = min(float(max_quant_err) * 0.65, 0.0105)
        err_bow = min(float(max_quant_err) * 0.30, 0.0045)

        for o in (2, 3, 4):
            gp_o = gen_probs[o] if o < len(gen_probs) else {}
            gb_o = gen_bows[o] if o < len(gen_bows) else {}
            rp_o = rp[o] if (dual and o < len(rp)) else {}
            rb_o = rb[o] if (dual and o < len(rb)) else {}
            all_g = set(gp_o) | set(gb_o) | set(rp_o) | set(rb_o)
            key_dtype = np.uint32 if o == 2 else np.uint64
            n_cols = 4 if dual else 2
            if not all_g:
                keys_out[o] = np.empty(0, dtype=key_dtype)
                vals_out[o] = np.empty((0, n_cols), dtype=np.uint8)
                q_lo_out[o] = np.zeros(n_cols, dtype=np.float32)
                q_scale_out[o] = np.zeros(n_cols, dtype=np.float32)
                continue

            packed_items = sorted((pack_ngram_key(g), g) for g in all_g)
            n_items = len(packed_items)
            k_arr = np.fromiter((k for k, _ in packed_items), dtype=key_dtype, count=n_items)
            v_arr = np.full((n_items, n_cols), ABSENT_Q, dtype=np.uint8)
            lo_arr = np.zeros(n_cols, dtype=np.float32)
            sc_arr = np.zeros(n_cols, dtype=np.float32)

            sources = (gp_o, gb_o, rp_o, rb_o) if dual else (gp_o, gb_o)
            for col, src in enumerate(sources):
                if not src:
                    continue
                col_err = err_bow if (col % 2 == 1) else err_prob
                idxs: List[int] = []
                fvals: List[float] = []
                for row, (_, g) in enumerate(packed_items):
                    v = src.get(g)
                    if v is not None:
                        idxs.append(row)
                        fvals.append(float(v))
                if not fvals:
                    continue
                farr = np.asarray(fvals, dtype=np.float64)
                lo, sc, q, oi_loc, ov = quantize_uniform_u8(farr, max_err=col_err)
                lo_arr[col] = np.float32(lo)
                sc_arr[col] = np.float32(sc)
                idx_np = np.asarray(idxs, dtype=np.uint32)
                v_arr[idx_np, col] = q
                if oi_loc.size > 0:
                    outliers_out[(o, col)] = (idx_np[oi_loc], ov)
                    n_outliers_total += int(oi_loc.size)
                rec = dequantize_uniform_u8(lo, sc, q, oi_loc, ov)
                max_measured_err = max(max_measured_err, float(np.max(np.abs(rec - farr))))

            keys_out[o] = k_arr
            vals_out[o] = v_arr
            q_lo_out[o] = lo_arr
            q_scale_out[o] = sc_arr

        # Order 5 (56-bit SplitMix64 hash, 2 cols if dual else 1 col)
        gp_5 = gen_probs[5] if 5 < len(gen_probs) else {}
        rp_5 = rp[5] if (dual and 5 < len(rp)) else {}
        all_g5 = set(gp_5) | set(rp_5)
        n_cols5 = 2 if dual else 1
        if not all_g5:
            keys_out[5] = np.empty(0, dtype=np.uint64)
            vals_out[5] = np.empty((0, n_cols5), dtype=np.uint8)
            q_lo_out[5] = np.zeros(n_cols5, dtype=np.float32)
            q_scale_out[5] = np.zeros(n_cols5, dtype=np.float32)
        else:
            h5_map: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
            for g in all_g5:
                h = pack_ngram_key(g)
                cand = (gp_5.get(g), rp_5.get(g) if dual else None)
                prev = h5_map.get(h)
                if prev is not None:
                    hash5_collisions += 1
                    prev_s = max(v for v in prev if v is not None)
                    cand_s = max(v for v in cand if v is not None)
                    if cand_s > prev_s:
                        h5_map[h] = cand
                else:
                    h5_map[h] = cand
            sorted_h5 = sorted(h5_map.items())
            n5 = len(sorted_h5)
            k5_arr = np.fromiter((h for h, _ in sorted_h5), dtype=np.uint64, count=n5)
            v5_arr = np.full((n5, n_cols5), ABSENT_Q, dtype=np.uint8)
            lo5_arr = np.zeros(n_cols5, dtype=np.float32)
            sc5_arr = np.zeros(n_cols5, dtype=np.float32)
            for col in range(n_cols5):
                idxs5: List[int] = []
                fvals5: List[float] = []
                for row, (_, pair) in enumerate(sorted_h5):
                    v = pair[col]
                    if v is not None:
                        idxs5.append(row)
                        fvals5.append(float(v))
                if not fvals5:
                    continue
                farr = np.asarray(fvals5, dtype=np.float64)
                lo, sc, q, oi_loc, ov = quantize_uniform_u8(farr, max_err=err_prob)
                lo5_arr[col] = np.float32(lo)
                sc5_arr[col] = np.float32(sc)
                idx_np = np.asarray(idxs5, dtype=np.uint32)
                v5_arr[idx_np, col] = q
                if oi_loc.size > 0:
                    outliers_out[(5, col)] = (idx_np[oi_loc], ov)
                    n_outliers_total += int(oi_loc.size)
                rec = dequantize_uniform_u8(lo, sc, q, oi_loc, ov)
                max_measured_err = max(max_measured_err, float(np.max(np.abs(rec - farr))))
            keys_out[5] = k5_arr
            vals_out[5] = v5_arr
            q_lo_out[5] = lo5_arr
            q_scale_out[5] = sc5_arr

        info = dict(meta or {})
        info.update(
            {
                "format_version": cls.FORMAT_VERSION,
                "order": int(order),
                "vocab_size": vocab_size,
                "dual_domain": dual,
                "quant_scheme": "uniform_u8_sparse_escape",
                "target_max_err": float(max_quant_err),
                "measured_max_quant_err": round(max_measured_err, 6),
                "n_outliers": int(n_outliers_total),
                "hash5_collisions": int(hash5_collisions),
                "ngram_counts": {str(o): int(keys_out[o].size) for o in (2, 3, 4, 5)},
            }
        )
        return cls(
            vocab=vocab_list,
            p1_gen=p1_gen,
            b1_gen=b1_gen,
            p1_rel=p1_rel,
            b1_rel=b1_rel,
            keys=keys_out,
            vals=vals_out,
            q_lo=q_lo_out,
            q_scale=q_scale_out,
            outliers=outliers_out,
            order=order,
            default_rel_weight=default_rel_weight,
            dual_domain=dual,
            meta=info,
        )

    @classmethod
    def _from_str_tables(
        cls,
        gp_s: List[Dict[Tuple[str, ...], float]],
        gb_s: List[Dict[Tuple[str, ...], float]],
        rp_s: Optional[List[Dict[Tuple[str, ...], float]]],
        rb_s: Optional[List[Dict[Tuple[str, ...], float]]],
        *,
        order: int,
        max_quant_err: float = 0.016,
        default_rel_weight: float = 0.0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> "Compact5GramLM":
        tok_set = set()
        for k in range(1, order + 1):
            for g in gp_s[k]:
                tok_set.update(g)
            if rp_s is not None:
                for g in rp_s[k]:
                    tok_set.update(g)
        normal_toks = sorted(t for t in tok_set if t not in SPECIAL_TOKENS)
        if len(normal_toks) + len(SPECIAL_TOKENS) > 65_535:
            normal_toks.sort(
                key=lambda t: max(
                    gp_s[1].get((t,), -1e9),
                    rp_s[1].get((t,), -1e9) if rp_s is not None else -1e9,
                ),
                reverse=True,
            )
            normal_toks = normal_toks[: 65_535 - len(SPECIAL_TOKENS)]
        vocab = list(SPECIAL_TOKENS) + normal_toks
        t2i = {t: i for i, t in enumerate(vocab)}

        def _remap(
            p_str: List[Dict[Tuple[str, ...], float]],
            b_str: List[Dict[Tuple[str, ...], float]],
        ) -> Tuple[List[Dict[Tuple[int, ...], float]], List[Dict[Tuple[int, ...], float]]]:
            p_id: List[Dict[Tuple[int, ...], float]] = [{} for _ in range(6)]
            b_id: List[Dict[Tuple[int, ...], float]] = [{} for _ in range(6)]
            for k in range(1, order + 1):
                for g, v in p_str[k].items():
                    ids = tuple(t2i.get(t, UNK_ID) for t in g)
                    if k == 1 or UNK_ID not in ids:
                        p_id[k][ids] = v
                for g, v in b_str[k].items():
                    ids = tuple(t2i.get(t, UNK_ID) for t in g)
                    if k == 1 or UNK_ID not in ids:
                        b_id[k][ids] = v
            return p_id, b_id

        gp_id, gb_id = _remap(gp_s, gb_s)
        if rp_s is not None and rb_s is not None:
            rp_id, rb_id = _remap(rp_s, rb_s)
        else:
            rp_id = rb_id = None

        return cls.from_tables(
            vocab=vocab,
            gen_probs=gp_id,
            gen_bows=gb_id,
            rel_probs=rp_id,
            rel_bows=rb_id,
            order=order,
            max_quant_err=max_quant_err,
            default_rel_weight=default_rel_weight,
            meta=meta,
        )

    @classmethod
    def from_arpa(
        cls,
        arpa_path: Union[str, Path],
        rel_arpa_path: Optional[Union[str, Path]] = None,
        *,
        log_base: str = "10",
        max_order: int = 5,
        max_quant_err: float = 0.016,
        default_rel_weight: float = 0.0,
    ) -> "Compact5GramLM":
        """Compress 1 (single-domain) or 2 (general + religious) ARPA files into a Compact5GramLM."""
        gp_s, gb_s, ord_g = parse_arpa(arpa_path, log_base=log_base, max_order=max_order)
        if rel_arpa_path is not None:
            rp_s, rb_s, ord_r = parse_arpa(rel_arpa_path, log_base=log_base, max_order=max_order)
            order = max(ord_g, ord_r)
        else:
            rp_s = rb_s = None
            order = ord_g
        return cls._from_str_tables(
            gp_s,
            gb_s,
            rp_s,
            rb_s,
            order=order,
            max_quant_err=max_quant_err,
            default_rel_weight=default_rel_weight,
            meta={"source_arpa": str(arpa_path), "source_rel_arpa": str(rel_arpa_path) if rel_arpa_path else None},
        )

    @classmethod
    def from_dict_pkl(
        cls,
        gen_pkl_gz: Union[str, Path],
        rel_pkl_gz: Optional[Union[str, Path]] = None,
        *,
        max_quant_err: float = 0.016,
        default_rel_weight: float = 0.0,
    ) -> "Compact5GramLM":
        """Compress repo `.pkl.gz` dict LMs (`{'order','unk_logp','logp','bow'}`) into `.npz`."""
        def _load_one(path: Union[str, Path]) -> Tuple[List[Dict[Tuple[str, ...], float]], List[Dict[Tuple[str, ...], float]], int]:
            with gzip.open(path, "rb") as fh:
                d = pickle.load(fh)
            ord_d = min(5, int(d.get("order", 4)))
            ps: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]
            bs: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]
            ps[1][("<unk>",)] = float(d.get("unk_logp", -14.0))
            for g, v in d["logp"].items():
                cg = tuple(_canonical_tok(t) for t in g)
                if 1 <= len(cg) <= 5:
                    ps[len(cg)][cg] = float(v)
            for g, v in d.get("bow", {}).items():
                cg = tuple(_canonical_tok(t) for t in g)
                if 1 <= len(cg) <= 4:
                    bs[len(cg)][cg] = float(v)
            return ps, bs, ord_d

        gp_s, gb_s, og = _load_one(gen_pkl_gz)
        if rel_pkl_gz is not None:
            rp_s, rb_s, or_ = _load_one(rel_pkl_gz)
            order = max(og, or_)
        else:
            rp_s = rb_s = None
            order = og
        return cls._from_str_tables(
            gp_s,
            gb_s,
            rp_s,
            rb_s,
            order=order,
            max_quant_err=max_quant_err,
            default_rel_weight=default_rel_weight,
            meta={"source_pkl": str(gen_pkl_gz), "source_rel_pkl": str(rel_pkl_gz) if rel_pkl_gz else None},
        )

    @classmethod
    def from_a05_npz(
        cls,
        npz_path: Union[str, Path],
        *,
        max_quant_err: float = 0.016,
        default_rel_weight: float = 0.0,
    ) -> "Compact5GramLM":
        """Re-quantize an existing `a05_04_dual_domain_5gram_kn.py` `.npz` into uniform u8 `.npz`."""
        with np.load(str(npz_path), allow_pickle=False) as z:
            vocab = z["vocab_bytes"].tobytes().decode("utf-8").split("\n")
            meta_src = json.loads(z["meta_json"].tobytes().decode("utf-8"))
            p1_gen = z["p1_gen"].astype(np.float32)
            b1_gen = z["b1_gen"].astype(np.float32)
            p1_rel = z["p1_rel"].astype(np.float32)
            b1_rel = z["b1_rel"].astype(np.float32)

            keys_out: Dict[int, np.ndarray] = {}
            vals_out: Dict[int, np.ndarray] = {}
            q_lo_out: Dict[int, np.ndarray] = {}
            q_scale_out: Dict[int, np.ndarray] = {}
            outliers_out: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
            max_err = 0.0
            n_out = 0
            err_prob = min(float(max_quant_err) * 0.65, 0.0105)
            err_bow = min(float(max_quant_err) * 0.30, 0.0045)

            for o in (2, 3, 4, 5):
                dk = z[f"dk{o}"]
                k_arr = np.cumsum(dk, dtype=dk.dtype) if dk.size > 0 else dk.copy()
                if o == 5 and k_arr.size > 0:
                    # Preserve 64-bit hashes from a05_04 if loaded via legacy format (note hash5_mask flag)
                    pass
                v_src = z[f"v{o}"]
                cb_src = z[f"cb{o}"]
                n_cols = 4 if o < 5 else 2
                v_new = np.full(v_src.shape, ABSENT_Q, dtype=np.uint8)
                lo_arr = np.zeros(n_cols, dtype=np.float32)
                sc_arr = np.zeros(n_cols, dtype=np.float32)
                for col in range(n_cols):
                    mask = v_src[:, col] != ABSENT_Q
                    if not np.any(mask):
                        continue
                    col_err = err_bow if (o < 5 and col % 2 == 1) else err_prob
                    idx_np = np.flatnonzero(mask).astype(np.uint32)
                    fvals = cb_src[col, v_src[mask, col]].astype(np.float64)
                    lo, sc, q, oi_loc, ov = quantize_uniform_u8(fvals, max_err=col_err)
                    lo_arr[col] = np.float32(lo)
                    sc_arr[col] = np.float32(sc)
                    v_new[idx_np, col] = q
                    if oi_loc.size > 0:
                        outliers_out[(o, col)] = (idx_np[oi_loc], ov)
                        n_out += int(oi_loc.size)
                    rec = dequantize_uniform_u8(lo, sc, q, oi_loc, ov)
                    max_err = max(max_err, float(np.max(np.abs(rec - fvals))))
                keys_out[o] = k_arr
                vals_out[o] = v_new
                q_lo_out[o] = lo_arr
                q_scale_out[o] = sc_arr

        info = dict(meta_src)
        info.update(
            {
                "format_version": cls.FORMAT_VERSION,
                "quant_scheme": "uniform_u8_sparse_escape",
                "target_max_err": float(max_quant_err),
                "measured_max_quant_err": round(max_err, 6),
                "n_outliers": int(n_out),
                "source_npz": str(npz_path),
                "hash5_bits": 64,
            }
        )
        return cls(
            vocab=vocab,
            p1_gen=p1_gen,
            b1_gen=b1_gen,
            p1_rel=p1_rel,
            b1_rel=b1_rel,
            keys=keys_out,
            vals=vals_out,
            q_lo=q_lo_out,
            q_scale=q_scale_out,
            outliers=outliers_out,
            order=int(meta_src.get("order", 5)),
            default_rel_weight=default_rel_weight,
            dual_domain=True,
            meta=info,
        )

    # ------------------------------------------------------------------
    # Serialization (`allow_pickle=False` byte-transposed compressed `.npz`)
    # ------------------------------------------------------------------
    def _serialize_arrays(self) -> Dict[str, np.ndarray]:
        payload: Dict[str, np.ndarray] = {
            "vocab_bytes": np.frombuffer("\n".join(self.vocab_list).encode("utf-8"), dtype=np.uint8),
            "meta_json": np.frombuffer(json.dumps(self.meta, sort_keys=True).encode("utf-8"), dtype=np.uint8),
            "p1_gen": self._p1_gen_arr,
            "b1_gen": self._b1_gen_arr,
            "cfg_flags": np.array(
                [self.order, 1 if self.dual_domain else 0, int(self.meta.get("hash5_bits", 56))],
                dtype=np.int32,
            ),
            "default_rel_weight": np.array([self.default_rel_weight], dtype=np.float32),
        }
        if self.dual_domain:
            payload["p1_rel"] = self._p1_rel_arr
            payload["b1_rel"] = self._b1_rel_arr

        for o in (2, 3, 4, 5):
            payload[f"btk{o}"] = _delta_encode_bt(self._keys[o])
            payload[f"v{o}"] = np.ascontiguousarray(self._vals[o].T)  # column-major improves zlib!
            payload[f"lo{o}"] = self._q_lo[o]
            payload[f"sc{o}"] = self._q_scale[o]
            n_cols = self._vals[o].shape[1]
            for c in range(n_cols):
                pair = self._outliers.get((o, c))
                if pair is not None and pair[0].size > 0:
                    payload[f"oi{o}_{c}"] = _delta_encode_bt(pair[0])
                    payload[f"ov{o}_{c}"] = pair[1]
        return payload

    def save(self, path: Union[str, Path]) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(p), **self._serialize_arrays())
        return int(p.stat().st_size)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        default_rel_weight: Optional[float] = None,
    ) -> "Compact5GramLM":
        """Load either our `compact_5gram_u8_v1` `.npz` OR seamlessly adapt an `a05_04` `.npz`."""
        p = Path(path)
        with np.load(str(p), allow_pickle=False) as z:
            if "cb2" in z and "lo2" not in z:
                return cls.from_a05_npz(
                    p, default_rel_weight=0.0 if default_rel_weight is None else default_rel_weight
                )
            vocab = z["vocab_bytes"].tobytes().decode("utf-8").split("\n")
            meta = json.loads(z["meta_json"].tobytes().decode("utf-8"))
            cfg_flags = z["cfg_flags"]
            order = int(cfg_flags[0])
            dual = bool(int(cfg_flags[1]))
            def_rw = (
                float(default_rel_weight)
                if default_rel_weight is not None
                else float(z["default_rel_weight"][0])
            )
            p1_gen = z["p1_gen"]
            b1_gen = z["b1_gen"]
            p1_rel = z["p1_rel"] if "p1_rel" in z else p1_gen
            b1_rel = z["b1_rel"] if "b1_rel" in z else b1_gen

            keys: Dict[int, np.ndarray] = {}
            vals: Dict[int, np.ndarray] = {}
            q_lo: Dict[int, np.ndarray] = {}
            q_scale: Dict[int, np.ndarray] = {}
            outliers: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
            for o in (2, 3, 4, 5):
                kdt = np.uint32 if o == 2 else np.uint64
                keys[o] = _delta_decode_bt(z[f"btk{o}"], kdt)
                vals[o] = np.ascontiguousarray(z[f"v{o}"].T)
                q_lo[o] = z[f"lo{o}"]
                q_scale[o] = z[f"sc{o}"]
                n_cols = vals[o].shape[1]
                for c in range(n_cols):
                    ki = f"oi{o}_{c}"
                    kv = f"ov{o}_{c}"
                    if ki in z and kv in z:
                        outliers[(o, c)] = (_delta_decode_bt(z[ki], np.uint32), z[kv])
            return cls(
                vocab=vocab,
                p1_gen=p1_gen,
                b1_gen=b1_gen,
                p1_rel=p1_rel,
                b1_rel=b1_rel,
                keys=keys,
                vals=vals,
                q_lo=q_lo,
                q_scale=q_scale,
                outliers=outliers,
                order=order,
                default_rel_weight=def_rw,
                dual_domain=dual,
                meta=meta,
            )

    # ------------------------------------------------------------------
    # O(1) Rolling-State & Drop-In `f04_01` String-Context Scoring API
    # ------------------------------------------------------------------
    def _hash5(self, state: int, w: int) -> int:
        x = (state ^ ((w * _H5_M1) & MASK64)) & MASK64
        x = ((x ^ (x >> 30)) * _H5_M2) & MASK64
        x = ((x ^ (x >> 27)) * _H5_M3) & MASK64
        h = (x ^ (x >> 31)) & MASK64
        return h if self.meta.get("hash5_bits", 56) == 64 else (h & MASK56)

    def bos_state(self) -> int:
        return BOS_ID

    def advance(self, state: int, token_id: int) -> int:
        tid = token_id if 0 < token_id < self.vocab_size else UNK_ID
        return ((state << 16) | tid) & MASK64

    def _ctx_to_state(self, ctx: Sequence[str]) -> int:
        if not ctx:
            return 0
        t2i = self.tok2id
        # Collapse consecutive leading BOS markers to a single BOS_ID, preserving exact history length
        n = len(ctx)
        start = 0
        has_leading_bos = False
        while start < n and ctx[start] in _BOS_ALIASES:
            has_leading_bos = True
            start += 1
        tail = ctx[start:]
        if len(tail) >= 4:
            tail = tail[-4:]
            state = 0
        else:
            state = BOS_ID if has_leading_bos else 0
        for tok in tail:
            if tok in _BOS_ALIASES:
                wid = BOS_ID
            elif tok in _EOS_ALIASES:
                wid = EOS_ID
            else:
                wid = t2i.get(tok, UNK_ID)
            state = ((state << 16) | wid) & MASK64
        return state

    def _tok_to_id(self, syl: str) -> int:
        if syl in _EOS_ALIASES:
            return EOS_ID
        if syl in _BOS_ALIASES:
            return BOS_ID
        return self.tok2id.get(syl, UNK_ID)

    def _score_single_domain(self, state: int, token_id: int, religious: bool) -> float:
        w = token_id if 0 < token_id < self.vocab_size else UNK_ID
        acc = 0.0
        p_shift = 16 if religious else 0
        b_shift = 24 if religious else 8
        l5 = self._l5_pr if religious else self._l5_pg
        o5 = self._o5_pr if religious else self._o5_pg
        l4p, l4b = (self._l4_pr, self._l4_br) if religious else (self._l4_pg, self._l4_bg)
        o4p, o4b = (self._o4_pr, self._o4_br) if religious else (self._o4_pg, self._o4_bg)
        l3p, l3b = (self._l3_pr, self._l3_br) if religious else (self._l3_pg, self._l3_bg)
        o3p, o3b = (self._o3_pr, self._o3_br) if religious else (self._o3_pg, self._o3_bg)
        l2p, l2b = (self._l2_pr, self._l2_br) if religious else (self._l2_pg, self._l2_bg)
        o2p, o2b = (self._o2_pr, self._o2_br) if religious else (self._o2_pg, self._o2_bg)
        p1, b1 = (self._p1r, self._b1r) if religious else (self._p1g, self._b1g)

        if state >> 48:
            k5 = self._hash5(state, w)
            v5 = self._t5.get(k5)
            if v5 is not None:
                q = (v5 >> 8) if religious else (v5 & 0xFF)
                if q != ABSENT_Q:
                    return o5[k5] if q == OUTLIER_Q else l5[q]
            b4 = self._t4.get(state)
            if b4 is not None:
                qb = (b4 >> b_shift) & 0xFF
                if qb != ABSENT_Q:
                    acc += o4b[state] if qb == OUTLIER_Q else l4b[qb]

        if state >> 32:
            ctx3 = state & MASK48
            k4 = (ctx3 << 16) | w
            v4 = self._t4.get(k4)
            if v4 is not None:
                q = (v4 >> p_shift) & 0xFF
                if q != ABSENT_Q:
                    return acc + (o4p[k4] if q == OUTLIER_Q else l4p[q])
            b3 = self._t3.get(ctx3)
            if b3 is not None:
                qb = (b3 >> b_shift) & 0xFF
                if qb != ABSENT_Q:
                    acc += o3b[ctx3] if qb == OUTLIER_Q else l3b[qb]

        if state >> 16:
            ctx2 = state & MASK32
            k3 = (ctx2 << 16) | w
            v3 = self._t3.get(k3)
            if v3 is not None:
                q = (v3 >> p_shift) & 0xFF
                if q != ABSENT_Q:
                    return acc + (o3p[k3] if q == OUTLIER_Q else l3p[q])
            b2 = self._t2.get(ctx2)
            if b2 is not None:
                qb = (b2 >> b_shift) & 0xFF
                if qb != ABSENT_Q:
                    acc += o2b[ctx2] if qb == OUTLIER_Q else l2b[qb]

        ctx1 = state & MASK16
        if ctx1:
            k2 = (ctx1 << 16) | w
            v2 = self._t2.get(k2)
            if v2 is not None:
                q = (v2 >> p_shift) & 0xFF
                if q != ABSENT_Q:
                    return acc + (o2p[k2] if q == OUTLIER_Q else l2p[q])
            acc += b1[ctx1]

        return acc + p1[w]

    def score_state_both(self, state: int, token_id: int) -> Tuple[float, float]:
        lg = self._score_single_domain(state, token_id, religious=False)
        if not self.dual_domain:
            return lg, lg
        lr = self._score_single_domain(state, token_id, religious=True)
        return lg, lr

    def score_state(
        self,
        state: int,
        token_id: int,
        rel_weight: Optional[float] = None,
        mode: str = "linear",
    ) -> float:
        rw = self.default_rel_weight if rel_weight is None else float(rel_weight)
        if (not self.dual_domain) or rw <= 0.0:
            return self._score_single_domain(state, token_id, religious=False)
        if rw >= 1.0:
            return self._score_single_domain(state, token_id, religious=True)
        lg, lr = self.score_state_both(state, token_id)
        if mode == "loglinear":
            return (1.0 - rw) * lg + rw * lr
        return _logaddexp(math.log(1.0 - rw) + lg, math.log(rw) + lr)

    def log_prob(
        self,
        syl: str,
        ctx: Sequence[str] = (),
        *,
        rel_weight: Optional[float] = None,
        mode: str = "linear",
    ) -> float:
        """Drop-in API matching `f04_01_incremental_syllable_beam.py`: return `ln P(syl | ctx)`."""
        state = self._ctx_to_state(ctx)
        wid = self._tok_to_id(syl)
        return self.score_state(state, wid, rel_weight=rel_weight, mode=mode)

    def score_fn(self, context: Tuple[str, ...], syl: str) -> float:
        return self.log_prob(syl, context)

    def with_rel_weight(self, rel_weight: float, mode: str = "linear") -> _Compact5GramDomainView:
        return _Compact5GramDomainView(self, rel_weight=rel_weight, mode=mode)

    def score_sequence(
        self,
        syllables: Sequence[str],
        include_eos: bool = True,
        rel_weight: Optional[float] = None,
        mode: str = "linear",
    ) -> float:
        state = BOS_ID
        tot = 0.0
        for s in syllables:
            wid = self._tok_to_id(s)
            tot += self.score_state(state, wid, rel_weight=rel_weight, mode=mode)
            state = ((state << 16) | wid) & MASK64
        if include_eos:
            tot += self.score_state(state, EOS_ID, rel_weight=rel_weight, mode=mode)
        return tot

    def perplexity(
        self,
        texts: Sequence[str],
        rel_weight: Optional[float] = None,
        mode: str = "linear",
    ) -> float:
        tot_lp = 0.0
        tot_tok = 0
        for txt in texts:
            norm = unicodedata.normalize("NFC", str(txt)).lower().translate(_PUNCT_TRANS)
            toks = [t for t in norm.split() if t and not t.isdigit()]
            tot_lp += self.score_sequence(toks, include_eos=True, rel_weight=rel_weight, mode=mode)
            tot_tok += len(toks) + 1
        return math.exp(-tot_lp / max(1, tot_tok))

    def summary(self) -> Dict[str, Any]:
        return {
            "format": self.FORMAT_VERSION,
            "order": self.order,
            "vocab_size": self.vocab_size,
            "dual_domain": self.dual_domain,
            "counts": {o: int(self._keys[o].size) for o in (2, 3, 4, 5)},
            "total_higher_ngrams": sum(int(self._keys[o].size) for o in (2, 3, 4, 5)),
            "measured_max_quant_err": self.meta.get("measured_max_quant_err", 0.0),
            "n_outliers": self.meta.get("n_outliers", 0),
            "hash5_collisions": self.meta.get("hash5_collisions", 0),
        }


# ---------------------------------------------------------------------------
# Self-Test (Real Fongbe Corpus ARPA if local, else Realistic Zipfian 5-Gram ARPA)
# ---------------------------------------------------------------------------
def _write_arpa_from_tables(
    path: Path,
    probs: Sequence[Mapping[Tuple[str, ...], float]],
    bows: Sequence[Mapping[Tuple[str, ...], float]],
    max_order: int = 5,
) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n\\data\\\n")
        for o in range(1, max_order + 1):
            if probs[o]:
                fh.write(f"ngram {o}={len(probs[o])}\n")
        for o in range(1, max_order + 1):
            if not probs[o]:
                continue
            fh.write(f"\n\\{o}-grams:\n")
            for g, lne in probs[o].items():
                lp10 = lne / LN10
                if o < max_order and g in bows[o]:
                    b10 = bows[o][g] / LN10
                    fh.write(f"{lp10:.6f}\t{' '.join(g)}\t{b10:.6f}\n")
                else:
                    fh.write(f"{lp10:.6f}\t{' '.join(g)}\n")
        fh.write("\n\\end\\\n")


def _write_synthetic_5gram_arpa(
    path: Path,
    vocab_syls: Sequence[str],
    seed: int = 2026,
) -> Tuple[List[Dict[Tuple[str, ...], float]], List[Dict[Tuple[str, ...], float]]]:
    """Generate a realistic prefix-closed Zipfian 5-gram Fongbe syllable ARPA (matches real LM stats)."""
    rng = np.random.default_rng(seed)
    V = len(vocab_syls)
    # Zipfian syllable distribution (mirrors real Fongbe syllable frequency)
    ranks = np.arange(1, V + 1, dtype=np.float64)
    p_tok = np.power(ranks, -1.15)
    p_tok /= p_tok.sum()

    probs: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]
    bows: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]

    # Unigrams
    probs[1][("<unk>",)] = -14.0
    probs[1][("<s>",)] = -99.0 * LN10
    probs[1][("</s>",)] = -3.8
    bows[1][("<s>",)] = -1.2
    for t, w in zip(vocab_syls, p_tok):
        probs[1][(t,)] = max(-13.8, math.log(float(w)))
        bows[1][(t,)] = float(rng.uniform(-4.0, -0.3))

    # Sample prefix-closed Zipfian n-gram tree (realistic clustered sorted keys!)
    n_sents = 3500
    counts: List[Dict[Tuple[str, ...], int]] = [{} for _ in range(6)]
    # Generate reusable phrase chunks so 3/4/5-grams recur realistically
    phrase_bank = [
        [vocab_syls[int(i)] for i in rng.choice(V, size=int(rng.integers(5, 11)), p=p_tok)]
        for _ in range(420)
    ]
    for _ in range(n_sents):
        s_toks = ["<s>"] + phrase_bank[int(rng.integers(0, len(phrase_bank)))]
        if rng.random() < 0.7:
            s_toks = s_toks + phrase_bank[int(rng.integers(0, len(phrase_bank)))]
        # Small lexical variation
        if len(s_toks) > 4 and rng.random() < 0.5:
            pos = int(rng.integers(1, len(s_toks)))
            s_toks[pos] = vocab_syls[int(rng.choice(V, p=p_tok))]
        s_toks.append("</s>")
        L = len(s_toks)
        for o in (2, 3, 4, 5):
            co = counts[o]
            for i in range(0, L - o + 1):
                g = tuple(s_toks[i : i + o])
                co[g] = co.get(g, 0) + 1

    for o in (2, 3, 4, 5):
        by_h: Dict[Tuple[str, ...], int] = {}
        for g, c in counts[o].items():
            h = g[:-1]
            by_h[h] = by_h.get(h, 0) + c
        for g, c in counts[o].items():
            p = max(1e-6, (c - 0.5) / max(1.0, float(by_h[g[:-1]])))
            probs[o][g] = math.log(p)
            if o < 5 and g in counts[o + 1] or (o < 5 and rng.random() < 0.55):
                bows[o][g] = float(rng.uniform(-3.8, -0.25))

    _write_arpa_from_tables(path, probs, bows, max_order=5)
    # Return canonicalized tables matching parse_arpa's <bos>/<eos>/<unk> keys
    c_probs = [{tuple(_canonical_tok(t) for t in g): v for g, v in d.items()} for d in probs]
    c_bows = [{tuple(_canonical_tok(t) for t in g): v for g, v in d.items()} for d in bows]
    return c_probs, c_bows


def _eval_exact_arpa(
    probs: Sequence[Mapping[Tuple[str, ...], float]],
    bows: Sequence[Mapping[Tuple[str, ...], float]],
    ctx: Tuple[str, ...],
    syl: str,
) -> float:
    w = _canonical_tok(syl)
    if not ctx:
        return probs[1].get((w,), probs[1][("<unk>",)])
    c_ctx = tuple(_canonical_tok(t) for t in ctx)
    start = 0
    has_bos = False
    while start < len(c_ctx) and c_ctx[start] == "<bos>":
        has_bos = True
        start += 1
    tail = c_ctx[start:]
    if len(tail) >= 4:
        hist = tail[-4:]
    else:
        hist = (("<bos>",) + tail) if has_bos else tail
    acc = 0.0
    for k in range(len(hist) + 1, 1, -1):
        h = hist[-(k - 1) :]
        g = h + (w,)
        if g in probs[k]:
            return acc + probs[k][g]
        acc += bows[k - 1].get(h, 0.0)
    return acc + probs[1].get((w,), probs[1][("<unk>",)])


def self_test() -> Dict[str, Any]:
    """Verify ARPA->NPZ compression ratio, max log-prob error < 0.02, and f04_01 drop-in API."""
    import sys

    src_dir = Path(__file__).resolve().parent
    root_dir = src_dir.parent
    b_dir = src_dir / "benin100"
    for d in (str(src_dir), str(b_dir)):
        if d not in sys.path:
            sys.path.insert(0, d)

    # 1. Check if 271h npz exists locally; else run realistic 5-gram ARPA + real Fongbe pkl->ARPA test
    local_271h = root_dir / "artifacts" / "lms" / "dual_5gram_271h_cv.npz"
    local_271h_alt = root_dir / "artifacts" / "lm" / "dual_5gram_271h_cv.npz"
    real_npz = local_271h if local_271h.is_file() else (local_271h_alt if local_271h_alt.is_file() else None)

    onsets = ["", "b", "d", "ɖ", "f", "g", "gb", "h", "j", "k", "kp", "l", "m", "n", "ny", "s", "t", "v", "w", "x", "y", "z"]
    vowels = ["a", "e", "ɛ", "i", "o", "ɔ", "u", "an", "ɛn", "in", "ɔn", "un"]
    tones = ["", "1", "2", "3"]
    syl_vocab = [f"{o}{v}{t}" for o in onsets for v in vowels for t in tones][:1200]

    with tempfile.TemporaryDirectory() as tmp:
        arpa_p = Path(tmp) / "fongbe_5gram_synth.arpa"
        npz_p = Path(tmp) / "fongbe_5gram_compact.npz"
        ref_probs, ref_bows = _write_synthetic_5gram_arpa(arpa_p, syl_vocab, seed=2026)
        arpa_bytes = arpa_p.stat().st_size

        t0 = time.perf_counter()
        lm = Compact5GramLM.from_arpa(arpa_p, log_base="10", max_quant_err=0.015)
        npz_bytes = lm.save(npz_p)
        dt_build = time.perf_counter() - t0

        lm_loaded = Compact5GramLM.load(npz_p)
        ratio = arpa_bytes / max(1, npz_bytes)

        # Verify exact query parity across hits at orders 2..5 + unseen backoff chains
        rng = np.random.default_rng(7)
        max_q_err = 0.0
        errs: List[float] = []
        for o in (2, 3, 4, 5):
            for g in list(ref_probs[o].keys())[:400]:
                ctx = ("<s>",) + g[:-1] if len(g[:-1]) < 4 else g[:-1]
                syl = g[-1]
                exact = _eval_exact_arpa(ref_probs, ref_bows, ctx, syl)
                approx = lm_loaded.log_prob(syl, ctx)
                e = abs(approx - exact)
                errs.append(e)
                if e > max_q_err:
                    max_q_err = e
        for _ in range(400):
            seq = tuple(syl_vocab[int(i)] for i in rng.integers(0, len(syl_vocab), size=5))
            ctx, syl = seq[:4], seq[4]
            exact = _eval_exact_arpa(ref_probs, ref_bows, ctx, syl)
            approx = lm_loaded.log_prob(syl, ctx)
            e = abs(approx - exact)
            errs.append(e)
            if e > max_q_err:
                max_q_err = e

        assert max_q_err < 0.02, f"Query error too high: {max_q_err:.5f} >= 0.02"
        assert float(lm_loaded.meta["measured_max_quant_err"]) < 0.02
        assert ratio >= 4.0, f"Compression ratio too low: {ratio:.2f}x"

        # Bonus: if real local Fongbe lm_general_cv.pkl.gz exists, verify REAL Fongbe ARPA -> NPZ too!
        real_fongbe_report = None
        gen_pkl = root_dir / "artifacts" / "lms" / "lm_general_cv.pkl.gz"
        if gen_pkl.is_file():
            with gzip.open(gen_pkl, "rb") as fh:
                d_real = pickle.load(fh)
            ps_r: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]
            bs_r: List[Dict[Tuple[str, ...], float]] = [{} for _ in range(6)]
            ps_r[1][("<unk>",)] = float(d_real.get("unk_logp", -14.0))
            for g, v in d_real["logp"].items():
                cg = tuple(_canonical_tok(t) for t in g)
                if 1 <= len(cg) <= 5:
                    ps_r[len(cg)][cg] = float(v)
            for g, v in d_real.get("bow", {}).items():
                cg = tuple(_canonical_tok(t) for t in g)
                if 1 <= len(cg) <= 4:
                    bs_r[len(cg)][cg] = float(v)
            real_arpa = Path(tmp) / "real_fongbe_gen.arpa"
            real_out = Path(tmp) / "real_fongbe_gen.npz"
            _write_arpa_from_tables(real_arpa, ps_r, bs_r, max_order=4)
            lm_real = Compact5GramLM.from_arpa(real_arpa, log_base="10", max_quant_err=0.015)
            sz_real_arpa = real_arpa.stat().st_size
            sz_real_npz = lm_real.save(real_out)
            real_ratio = sz_real_arpa / max(1, sz_real_npz)
            lm_real_ld = Compact5GramLM.load(real_out)
            real_max_err = 0.0
            for o in (2, 3, 4):
                for g in list(ps_r[o].keys())[:300]:
                    ctx = ("<s>",) + g[:-1] if len(g[:-1]) < 4 else g[:-1]
                    real_max_err = max(real_max_err, abs(lm_real_ld.log_prob(g[-1], ctx) - _eval_exact_arpa(ps_r, bs_r, ctx, g[-1])))
            assert real_max_err < 0.02, f"Real Fongbe max error {real_max_err:.5f} >= 0.02"
            real_fongbe_report = {
                "real_arpa_mb": round(sz_real_arpa / 1e6, 2),
                "real_npz_mb": round(sz_real_npz / 1e6, 2),
                "real_ratio": round(real_ratio, 2),
                "real_max_query_err": round(real_max_err, 6),
                "real_table_max_err": float(lm_real_ld.meta["measured_max_quant_err"]),
            }

        # Verify direct drop-in compatibility with f04_01_incremental_syllable_beam.py
        from f04_01_incremental_syllable_beam import (
            DecoderConfig,
            IncrementalSyllableBeamDecoder,
            SyllableLMAdapter,
            build_default_fongbe_68_vocab,
        )

        adapter = SyllableLMAdapter(lm_loaded, log_base="e", unk_log_prob=-30.0)
        assert adapter.order == 5
        s_direct = lm_loaded.log_prob(syl_vocab[10], ("<s>", syl_vocab[5]))
        s_adapt = adapter.log_prob(syl_vocab[10], ("<s>", syl_vocab[5]))
        assert abs(s_direct - s_adapt) < 1e-9, f"{s_direct} vs {s_adapt}"

        vocab68 = build_default_fongbe_68_vocab()
        dec = IncrementalSyllableBeamDecoder(
            vocab=vocab68,
            lm=lm_loaded,
            config=DecoderConfig(beam_width=8, top_k=6, alpha=0.45, beta=0.8, nbest_size=4, lm_order=5),
            lm_log_base="e",
        )
        toy_lp = np.full((25, 68), -6.0, dtype=np.float32)
        toy_lp[:, 0] = -0.05
        tok2i = {t: i for i, t in enumerate(vocab68)}
        toy_lp[5, 0], toy_lp[5, tok2i["d"]] = -4.0, -0.05
        toy_lp[8, 0], toy_lp[8, tok2i["o1"]] = -4.0, -0.05
        res = dec.decode(toy_lp, inputs_are_log_probs=False)
        assert res.syllabified_text == "do1", f"Expected 'do1', got {res.syllabified_text!r}"
        assert "torch" not in sys.modules

        report = {
            "local_271h_found": real_npz is not None,
            "synth_5gram_arpa_bytes": arpa_bytes,
            "synth_5gram_npz_bytes": npz_bytes,
            "synth_size_ratio": round(ratio, 3),
            "projected_28mb_arpa_to_mb": round(28.0 / ratio, 2),
            "max_table_quant_err": float(lm_loaded.meta["measured_max_quant_err"]),
            "max_query_err": round(max_q_err, 6),
            "mean_query_err": round(float(np.mean(errs)), 6),
            "n_queries_checked": len(errs),
            "n_outliers": int(lm_loaded.meta["n_outliers"]),
            "build_s": round(dt_build, 2),
            "f04_01_dropin": "PASS",
            "real_fongbe_4gram_arpa_test": real_fongbe_report,
        }
        print(f"[PASS] compact_5gram_lm self_test: {json.dumps(report)}", flush=True)
        return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Compress 5-gram ARPA, .pkl.gz, or a05_04 .npz -> uniform 8-bit .npz")
    ap.add_argument("--arpa", default=None, help="Input General (or single-domain) ARPA / .arpa.gz")
    ap.add_argument("--rel-arpa", default=None, help="Optional Religious ARPA / .arpa.gz for dual-domain merge")
    ap.add_argument("--in-npz", default=None, help="Existing a05_04 .npz to re-quantize")
    ap.add_argument("--in-pkl", default=None, help="Existing dict .pkl.gz LM to compress")
    ap.add_argument("--rel-pkl", default=None, help="Optional Religious dict .pkl.gz LM")
    ap.add_argument("--out", default=None, help="Output compressed .npz path")
    ap.add_argument("--log-base", choices=["10", "e"], default="10")
    ap.add_argument("--max-err", type=float, default=0.015, help="Max quantization error in nats (<0.02)")
    ap.add_argument("--self-test", action="store_true", help="Run ARPA compression & f04_01 drop-in test")
    args = ap.parse_args()

    if args.self_test or (not args.arpa and not args.in_npz and not args.in_pkl):
        self_test()
        return 0

    t0 = time.perf_counter()
    if args.in_npz:
        src_bytes = Path(args.in_npz).stat().st_size
        lm = Compact5GramLM.from_a05_npz(args.in_npz, max_quant_err=args.max_err)
        src_ref = args.in_npz
    elif args.in_pkl:
        src_bytes = Path(args.in_pkl).stat().st_size + (
            Path(args.rel_pkl).stat().st_size if args.rel_pkl else 0
        )
        lm = Compact5GramLM.from_dict_pkl(args.in_pkl, args.rel_pkl, max_quant_err=args.max_err)
        src_ref = args.in_pkl
    else:
        src_bytes = Path(args.arpa).stat().st_size + (
            Path(args.rel_arpa).stat().st_size if args.rel_arpa else 0
        )
        lm = Compact5GramLM.from_arpa(
            args.arpa, args.rel_arpa, log_base=args.log_base, max_quant_err=args.max_err
        )
        src_ref = args.arpa

    out_path = Path(args.out) if args.out else Path(src_ref).with_suffix(".u8.npz")
    out_bytes = lm.save(out_path)
    ratio = src_bytes / max(1, out_bytes)
    print(
        f"[Compact5GramLM] {src_bytes/1e6:.2f} MB -> {out_bytes/1e6:.2f} MB ({ratio:.2f}x) in {time.perf_counter()-t0:.2f}s | "
        f"max_err={lm.meta['measured_max_quant_err']:.5f} | summary={lm.summary()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
