#!/usr/bin/env python3
"""Selective Hybrid W4A8 (`MatMulNBits`) & Streaming Bit-Packed QInt4/QInt5/QInt6 (`qpack`) Exporter.

Production 1 GB-Pack 4-Model Enabler for 24-layer `w2v-BERT-2.0` (`T03`, `Soup SLERP`, Wave-4 `T03`)
in the Zindi Fongbe Frugal Tonal ASR Challenge (hard SI cap <= 1,000,000,000 B, 1-core Linux x86-64
RTF <= 1.0, Peak RSS <= 2,000,000,000 B, offline, zero GPU).

TWO SUPPORTED MODES:
  1. `--mode qpack` (RECOMMENDED PRODUCTION MODE — zero runtime slowdown!):
       - Re-quantizes selected `MatMulInteger` layers directly from exact FP32 weights using
         per-channel symmetric quantization with vectorized MSE-optimal clipping (`bits in {4, 5, 6}`,
         unmatched layers kept untouched in `QInt8_pc_rr` 7-bit `reduce_range=True`).
       - Packs weights bit-tight with 0% padding waste (`5-bit: 0.625 B/p`, `6-bit: 0.750 B/p`,
         `4-bit: 0.500 B/p`) into a clean bundle (`model.onnx` + `weights.qpack` + `qpack_manifest.json`)
         that frees 145-217 MB SI (`593.40 MB -> 376-449 MB`).
       - Loaded at inference time via zero-PyTorch `src/qpack_ort_loader.py` (streaming 1 tensor at a
         time into external data -> native `MatMulInteger` U8S8 AVX-VNNI/AVX2 kernels!):
           * 1-core runtime RTF = 1.00x IDENTICAL to QInt8_pc_rr (`~0.21` idle, zero MatMulNBits penalty!)
           * Continuous 10ms-polled Peak RSS = ~1.36 GB (+0.001 GB vs QInt8, << 2.00 GB Zindi cap)
           * 100% standard ONNX opset 17 (zero custom ops, universal Linux x86-64 ORT compatibility!)

  2. `--mode matmul_nbits` (Single-file `com.microsoft::MatMulNBits` W4A8/W4A32):
       - Two-stage hybrid quantization: Stage A `QInt8_pc_rr` on sensitive layers + Stage B
         `MatMulNBits` (`bits=4`, `block_size`, `is_symmetric`, `accuracy_level`) on selected FFN/middle
         layers, keeping `feature_projection`, `tonal_*`, `lm_head`, `sc18`, `wls`, `down` in FP32.
       - Note: Empirically measured 1.96x-2.89x slower on Conformer ASR large-M GEMMs (M=300-800 frames)
         on x86-64 ORT 1.32 CPU (`MatMulNBits` is optimized for LLM M=1 GEMV). Kept for benchmarking
         and future ORT versions.

Strict Hardware Safety:
  - CPU-only (`CUDA_VISIBLE_DEVICES="-1"`), single-threaded (`OMP/MKL/OPENBLAS/ORT_NUM_THREADS=1`),
    Windows `BELOW_NORMAL_PRIORITY_CLASS`, zero GPU touch.

Example Production CLIs (Wave-4 T03 -> Streaming QPack / Lossless Q7x):
    # Option 1 (Champion Z1 — saves 122.59 MB from T03 alone, +0.000167 vs FP16, +0.000393 vs Q8):
    python src/export_w4a8_selective.py --mode qpack \\
      --ckpt runs/t07_soup_t03s2_t03v4/soup_slerp_65_35.pt \\
      --out-onnx artifacts/onnx_qint8_pc_rr/soup65_qpack_z1_q6ffn_q7rest \\
      --qpack-spec "ffn1:0-23:6,ffn2:0-23:6,all:0-23:7"

    # Option 2 (Bit-Exact Lossless Q7x — 0.000000 drift, maxDiff=0.0, saves 71.36 MB on T03 / 47.57 MB on Qwen3+FC-FR+Whetten):
    python src/export_w4a8_selective.py --mode qpack_q7_inplace \\
      --q8-onnx artifacts/onnx_qint8_pc_rr/qwen3_w3_a100_qint8.onnx \\
      --out-onnx artifacts/onnx_qint8_pc_rr/qwen3_w3_a100_q7x_lossless
"""
from __future__ import annotations

import os
import sys

# STRICT CPU-ONLY & 1-THREAD HARDWARE GUARD (set BEFORE numpy / torch / ort imports!)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"
os.environ.setdefault("HF_HOME", r"./.cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")


def _set_below_normal_priority() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(),
                0x00004000,  # BELOW_NORMAL_PRIORITY_CLASS
            )
        except Exception:
            pass


_set_below_normal_priority()

import argparse
import gc
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR_DEFAULT = ROOT_DIR / "data"
for _p in (str(SRC_DIR), str(DATA_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Precision Spec Parser & Graph Node Classifier
# ---------------------------------------------------------------------------
MODULE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "ffn1": ("/ffn1/", ".ffn1."),
    "ffn2": ("/ffn2/", ".ffn2."),
    "ffn": ("/ffn1/", ".ffn1.", "/ffn2/", ".ffn2."),
    "self_attn": ("/self_attn/", ".self_attn."),
    "attn": ("/self_attn/", ".self_attn."),
    "conv_pw1": ("/pointwise_conv1/", ".pointwise_conv1."),
    "conv_pw2": ("/pointwise_conv2/", ".pointwise_conv2."),
    "conv_pw": ("/pointwise_conv1/", ".pointwise_conv1.", "/pointwise_conv2/", ".pointwise_conv2."),
    "all": (
        "/ffn1/", ".ffn1.", "/ffn2/", ".ffn2.",
        "/self_attn/", ".self_attn.",
        "/pointwise_conv1/", ".pointwise_conv1.", "/pointwise_conv2/", ".pointwise_conv2.",
    ),
}

_LAYER_RE = re.compile(r"(?:^|[/.])layers\.(\d+)(?:[/.]|$)")


def parse_layer_range(spec: str) -> Set[int]:
    """Parse layer index expression like '2-21', '0-23', '2-7,12-19', or 'none'."""
    s = (spec or "").strip().lower()
    if not s or s in ("none", "empty"):
        return set()
    out: Set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                lo, hi = hi, lo
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def parse_w4_spec(
    w4_spec: Optional[str],
    w4_modules: str = "ffn1,ffn2",
    w4_layers: str = "2-21",
) -> List[Tuple[str, Set[int]]]:
    """Parse selective W4A8 target rules -> list of (module_key, set_of_layer_indices)."""
    rules: List[Tuple[str, Set[int]]] = []
    if w4_spec is not None:
        raw = w4_spec.strip()
        if not raw or raw.lower() == "none":
            return []
        for item in raw.split(";"):
            for token in item.split(","):
                token = token.strip()
                if not token:
                    continue
                if ":" not in token:
                    raise ValueError(f"Invalid --w4-spec entry {token!r}; expected '<module>:<layers>'")
                mod_k, lyr_s = token.split(":", 1)
                mod_k = mod_k.strip().lower()
                if mod_k not in MODULE_PATTERNS:
                    raise ValueError(f"Unknown W4 module {mod_k!r}; valid: {sorted(MODULE_PATTERNS)}")
                lyrs = parse_layer_range(lyr_s)
                if lyrs:
                    rules.append((mod_k, lyrs))
        return rules

    lyrs = parse_layer_range(w4_layers)
    if not lyrs:
        return []
    for mod_k in [m.strip().lower() for m in w4_modules.split(",") if m.strip()]:
        if mod_k not in MODULE_PATTERNS:
            raise ValueError(f"Unknown --w4-modules entry {mod_k!r}; valid: {sorted(MODULE_PATTERNS)}")
        rules.append((mod_k, set(lyrs)))
    return rules


def parse_qpack_spec(qpack_spec: str) -> List[Tuple[int, List[Tuple[str, Set[int]]]]]:
    """Parse prioritized qpack tier rules, e.g. 'ffn1:2-21:5,ffn2:2-21:5,all:0-23:6' or 'all:0-23:5'.

    Each comma-separated entry is `<module>:<layers>:<bits>` where `bits in {4, 5, 6, 8}`.
    First matching entry wins for each encoder MatMulInteger node; unmatched nodes stay 8-bit (`QInt8_pc_rr`).
    """
    raw = (qpack_spec or "").strip()
    if not raw or raw.lower() == "none":
        return []
    tiers: List[Tuple[int, List[Tuple[str, Set[int]]]]] = []
    for token in raw.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid --qpack-spec entry {token!r}; expected '<module>:<layers>:<bits>'")
        mod_k, lyr_s, bits_s = parts[0].strip().lower(), parts[1].strip(), int(parts[2].strip())
        if mod_k not in MODULE_PATTERNS:
            raise ValueError(f"Unknown qpack module {mod_k!r}; valid: {sorted(MODULE_PATTERNS)}")
        if bits_s not in (4, 5, 6, 7, 8):
            raise ValueError(f"Unsupported qpack bits={bits_s}; valid: 4, 5, 6, 7, 8")
        lyrs = parse_layer_range(lyr_s)
        if lyrs:
            tiers.append((bits_s, [(mod_k, lyrs)]))
    return tiers


def _node_matches_w4_rules(node_name: str, rules: Sequence[Tuple[str, Set[int]]]) -> bool:
    if not rules:
        return False
    m = _LAYER_RE.search(node_name)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    low = node_name.lower()
    for mod_k, lyr_set in rules:
        if layer_idx in lyr_set and any(pat in low for pat in MODULE_PATTERNS[mod_k]):
            return True
    return False


def partition_fp32_matmul_nodes(
    fp32_onnx_path: Path,
    w4_rules: Sequence[Tuple[str, Set[int]]],
    extra_fp32_patterns: Sequence[str] = (),
) -> Dict[str, Any]:
    """Partition every weighted MatMul/Gemm in an FP32 ONNX graph into (fp32, w4, q8) disjoint sets."""
    import onnx
    from export_qint8_pc_rr import DEFAULT_FP32_PROTECT_PATTERNS

    model_proto = onnx.load(str(fp32_onnx_path), load_external_data=False)
    init_dims = {init.name: tuple(init.dims) for init in model_proto.graph.initializer}
    fp32_pats = tuple(p.lower() for p in (DEFAULT_FP32_PROTECT_PATTERNS + tuple(extra_fp32_patterns)))

    fp32_nodes: List[str] = []
    w4_nodes: List[str] = []
    q8_nodes: List[str] = []
    act_matmul_nodes: List[str] = []
    protected_convs: List[str] = []
    params_by_tier = {"fp32": 0, "w4": 0, "q8": 0}
    w4_layers_hit: Set[int] = set()

    for node in model_proto.graph.node:
        nm = node.name or ""
        init_inputs = [inp for inp in node.input if inp in init_dims]
        own_joined = " ".join([nm] + init_inputs).lower()

        if node.op_type == "Conv":
            if any(pat in own_joined for pat in fp32_pats):
                if nm:
                    protected_convs.append(nm)
            continue

        if node.op_type not in ("MatMul", "Gemm"):
            continue

        w_dims = None
        for inp in init_inputs:
            if len(init_dims[inp]) == 2:
                w_dims = init_dims[inp]
                break

        if w_dims is None:
            if nm:
                act_matmul_nodes.append(nm)
            continue

        n_params = int(w_dims[0]) * int(w_dims[1])
        if any(pat in own_joined for pat in fp32_pats):
            fp32_nodes.append(nm)
            params_by_tier["fp32"] += n_params
        elif _node_matches_w4_rules(nm, w4_rules):
            w4_nodes.append(nm)
            params_by_tier["w4"] += n_params
            lm = _LAYER_RE.search(nm)
            if lm is not None:
                w4_layers_hit.add(int(lm.group(1)))
        else:
            q8_nodes.append(nm)
            params_by_tier["q8"] += n_params

    return {
        "fp32_nodes": list(dict.fromkeys(fp32_nodes)),
        "w4_nodes": list(dict.fromkeys(w4_nodes)),
        "q8_nodes": list(dict.fromkeys(q8_nodes)),
        "act_matmul_nodes": list(dict.fromkeys(act_matmul_nodes)),
        "protected_convs": list(dict.fromkeys(protected_convs)),
        "params_by_tier": params_by_tier,
        "w4_layers_hit": sorted(w4_layers_hit),
    }


# ---------------------------------------------------------------------------
# Mode 1 (RECOMMENDED): Genuine Bit-Packed Per-Channel QInt4/5/6 Streaming Bundle
# ---------------------------------------------------------------------------
def quantize_weight_per_channel_sym(
    w_fp32: np.ndarray,
    bits: int,
    mse_clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Direct FP32 -> per-channel symmetric QIntK ([-qmax, +qmax]) with vectorized MSE-optimal clipping."""
    assert w_fp32.ndim == 2
    qmax = (1 << (bits - 1)) - 1  # 31 (6-bit), 15 (5-bit), 7 (4-bit)
    w = w_fp32.astype(np.float32, copy=False)
    amax = np.maximum(np.max(np.abs(w), axis=0), 1e-8)

    if (not mse_clip) or bits >= 7:
        sc = (amax / float(qmax)).astype(np.float32)
        q = np.clip(np.round(w / sc[None, :]), -qmax, qmax).astype(np.int8)
        return q, sc

    best_err = np.full(w.shape[1], np.inf, dtype=np.float64)
    best_sc = (amax / float(qmax)).astype(np.float32)
    alphas = (
        tuple(float(x) for x in np.linspace(0.68, 1.00, 17))
        if bits <= 5
        else tuple(float(x) for x in np.linspace(0.76, 1.00, 13))
    )
    for a in alphas:
        sc = (amax * a / float(qmax)).astype(np.float32)
        q_try = np.clip(np.round(w / sc[None, :]), -qmax, qmax)
        diff = w - q_try * sc[None, :]
        err = np.sum(diff * diff, axis=0, dtype=np.float64)
        better = err < best_err
        best_err[better] = err[better]
        best_sc[better] = sc[better]

    q = np.clip(np.round(w / best_sc[None, :]), -qmax, qmax).astype(np.int8)
    return q, best_sc


def export_fp32_to_qpack_bundle(
    fp32_onnx: Path,
    bundle_dir: Path,
    *,
    qpack_tiers: Sequence[Tuple[int, List[Tuple[str, Set[int]]]]],
    mse_clip: bool = True,
    extra_fp32_exclude: Sequence[str] = (),
    reduce_range: bool = True,
    per_channel: bool = True,
    existing_q8_onnx: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export FP32 ONNX -> Streaming Bit-Packed QPack bundle (`model.onnx` + `weights.qpack` + `qpack_manifest.json`).

    All FP32-protected boundary layers stay untouched FP32; all encoder MatMulInteger layers are
    quantized directly from exact FP32 weights into genuine 4/5/6/8-bit per-channel weights, packed
    bit-tight on disk, and unpacked tensor-by-tensor at load time into native U8S8 MatMulInteger!
    """
    import onnx
    from onnx import TensorProto, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from qpack_ort_loader import pack_int_tensor, qpack_bundle_size_bytes

    t0 = time.perf_counter()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    part = partition_fp32_matmul_nodes(fp32_onnx, w4_rules=[], extra_fp32_patterns=extra_fp32_exclude)
    fp32_excl = list(dict.fromkeys(part["fp32_nodes"] + part["protected_convs"]))

    # Load exact FP32 weights keyed by node name
    m_fp32 = onnx.load(str(fp32_onnx))
    fp32_inits = {i.name: i for i in m_fp32.graph.initializer}
    fp32_w_by_node: Dict[str, np.ndarray] = {}
    for n in m_fp32.graph.node:
        if n.op_type in ("MatMul", "Gemm"):
            for inp in n.input:
                if inp in fp32_inits and len(fp32_inits[inp].dims) == 2:
                    fp32_w_by_node[n.name] = numpy_helper.to_array(fp32_inits[inp]).astype(np.float32)
                    break
    del m_fp32, fp32_inits
    gc.collect()

    with tempfile.TemporaryDirectory(prefix=".tmp_qpack_q8_", dir=str(bundle_dir.parent)) as tmp:
        if existing_q8_onnx is not None and existing_q8_onnx.is_file():
            q8_path = existing_q8_onnx
            t_q8 = 0.0
        else:
            q8_path = Path(tmp) / "base_q8.onnx"
            t_q8_0 = time.perf_counter()
            quantize_dynamic(
                model_input=str(fp32_onnx),
                model_output=str(q8_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                per_channel=bool(per_channel),
                reduce_range=bool(reduce_range),
                weight_type=QuantType.QInt8,
                nodes_to_exclude=fp32_excl,
                extra_options={"MatMulConstBOnly": True},
            )
            t_q8 = time.perf_counter() - t_q8_0

        m = onnx.load(str(q8_path))

    init_map = {i.name: i for i in m.graph.initializer}
    ext_filename = "weights.bin"
    qpack_path = bundle_dir / "weights.qpack"
    manifest_tensors: List[Dict[str, Any]] = []
    counts_by_bits: Dict[int, int] = {8: 0, 7: 0, 6: 0, 5: 0, 4: 0}
    params_by_bits: Dict[int, int] = {8: 0, 7: 0, 6: 0, 5: 0, 4: 0}
    unpacked_offset = 0
    packed_offset = 0

    with open(qpack_path, "wb") as fq:
        for node in m.graph.node:
            if node.op_type == "MatMulInteger" and len(node.input) >= 2 and node.input[1] in init_map:
                orig_nm = node.name[:-6] if node.name.endswith("_quant") else node.name
                w_nm = node.input[1]
                init = init_map[w_nm]
                w_shape = tuple(int(d) for d in init.dims)
                numel = int(w_shape[0]) * int(w_shape[1])

                chosen_bits = 8
                for bits, rules in qpack_tiers:
                    if _node_matches_w4_rules(orig_nm, rules):
                        chosen_bits = bits
                        break

                counts_by_bits[chosen_bits] = counts_by_bits.get(chosen_bits, 0) + 1
                params_by_bits[chosen_bits] = params_by_bits.get(chosen_bits, 0) + numel

                if chosen_bits < 8:
                    if orig_nm not in fp32_w_by_node:
                        raise RuntimeError(f"FP32 weight not found for {node.name} (orig={orig_nm})")
                    q_arr, sc = quantize_weight_per_channel_sym(
                        fp32_w_by_node[orig_nm], bits=chosen_bits, mse_clip=mse_clip
                    )
                    s_name = w_nm.replace("_quantized", "_scale")
                    init_map[s_name].CopyFrom(numpy_helper.from_array(sc.astype(np.float32), name=s_name))
                    if len(node.input) >= 4 and node.input[3] in init_map:
                        zp_nm = node.input[3]
                        zp_old = numpy_helper.to_array(init_map[zp_nm])
                        init_map[zp_nm].CopyFrom(numpy_helper.from_array(np.zeros_like(zp_old), name=zp_nm))
                else:
                    q_arr = numpy_helper.to_array(init).astype(np.int8, copy=False)

                packed_bytes = pack_int_tensor(q_arr, chosen_bits)
                fq.write(packed_bytes)

                init.ClearField("raw_data")
                init.ClearField("int32_data")
                init.ClearField("external_data")
                init.data_location = TensorProto.EXTERNAL
                kv_loc = init.external_data.add()
                kv_loc.key, kv_loc.value = "location", ext_filename
                kv_off = init.external_data.add()
                kv_off.key, kv_off.value = "offset", str(unpacked_offset)
                kv_len = init.external_data.add()
                kv_len.key, kv_len.value = "length", str(numel)

                manifest_tensors.append({
                    "name": w_nm,
                    "node": orig_nm,
                    "shape": list(w_shape),
                    "numel": numel,
                    "bits": chosen_bits,
                    "packed_offset": packed_offset,
                    "packed_bytes": len(packed_bytes),
                    "unpacked_offset": unpacked_offset,
                })
                packed_offset += len(packed_bytes)
                unpacked_offset += numel

    skel_path = bundle_dir / "model.onnx"
    onnx.save(m, str(skel_path))
    manifest = {
        "format": "qpack_v1",
        "external_data_filename": ext_filename,
        "mse_clip": bool(mse_clip),
        "total_unpacked_bytes": unpacked_offset,
        "total_packed_bytes": packed_offset,
        "counts_by_bits": counts_by_bits,
        "params_M_by_bits": {str(k): round(v / 1e6, 2) for k, v in params_by_bits.items()},
        "tensors": manifest_tensors,
    }
    (bundle_dir / "qpack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    del m, fp32_w_by_node
    gc.collect()

    tot_b = qpack_bundle_size_bytes(bundle_dir)
    return {
        "quant_mode": f"QPack_stream_mse={'1' if mse_clip else '0'}",
        "stage_q8_s": round(t_q8, 2),
        "total_quantize_s": round(time.perf_counter() - t0, 2),
        "size_bytes": tot_b,
        "size_mb_si": round(tot_b / 1e6, 2),
        "model_onnx_bytes": int(skel_path.stat().st_size),
        "weights_qpack_bytes": int(qpack_path.stat().st_size),
        "counts_by_bits": counts_by_bits,
        "params_M_by_bits": {str(k): round(v / 1e6, 2) for k, v in params_by_bits.items()},
        "fp32_protected_nodes": len(part["fp32_nodes"]),
        "protected_convs": len(part["protected_convs"]),
        "linux_x86_64_ort_compat": {
            "min_ort_version": "1.14.0",
            "requires_custom_ops": False,
            "uses_standard_opset_17_matmul_integer": True,
            "zero_pytorch_loader": "src/qpack_ort_loader.py",
        },
    }


def export_existing_qint8_to_q7_bundle(
    q8_onnx: Path,
    bundle_dir: Path,
) -> Dict[str, Any]:
    """Bit-EXACT lossless 7-bit packing of any `QInt8(reduce_range=True)` ONNX model (`weights in [-64, +64]`).

    Packs the 7-bit payload (`[-64, +63]`, `0.875 B/param`) + sparse `uint32` indices for the
    ~0.04%-0.08% weights equal to `+64`, achieving 100.000000% BIT-FOR-BIT IDENTICAL reconstruction
    (`max_abs_diff == 0.0`, `cos == 1.0000000`, `0.000000` Val drift) while freeing ~12.2% of
    `MatMulInteger` weight bytes with zero FP32 checkpoint required!
    """
    import onnx
    from onnx import TensorProto, numpy_helper
    from qpack_ort_loader import pack_int_tensor, qpack_bundle_size_bytes

    t0 = time.perf_counter()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(q8_onnx))
    init_map = {i.name: i for i in m.graph.initializer}

    ext_filename = "weights.bin"
    qpack_path = bundle_dir / "weights.qpack"
    manifest_tensors: List[Dict[str, Any]] = []
    n_q7 = 0
    n_q8_kept = 0
    p_q7 = 0
    p_q8 = 0
    n_plus64 = 0
    plus64_total_bytes = 0
    unpacked_offset = 0
    packed_offset = 0

    with open(qpack_path, "wb") as fq:
        for node in m.graph.node:
            if node.op_type == "MatMulInteger" and len(node.input) >= 2 and node.input[1] in init_map:
                w_nm = node.input[1]
                init = init_map[w_nm]
                w_arr = numpy_helper.to_array(init).astype(np.int8, copy=False)
                numel = int(w_arr.size)
                mn, mx = int(w_arr.min()), int(w_arr.max())
                exc_bytes = b""
                # Bit-exact 7-bit pack tensors genuinely in reduce_range [-64, +64]; keep full-range [-128,127] at 8-bit!
                if mn >= -64 and mx <= 64:
                    chosen_bits = 7
                    exc_idx = np.flatnonzero(w_arr.ravel() == 64).astype(np.uint32)
                    exc_bytes = exc_idx.tobytes()
                    n_plus64 += int(exc_idx.size)
                    plus64_total_bytes += len(exc_bytes)
                    n_q7 += 1
                    p_q7 += numel
                else:
                    chosen_bits = 8
                    n_q8_kept += 1
                    p_q8 += numel

                packed_bytes = pack_int_tensor(w_arr, chosen_bits)
                fq.write(packed_bytes)
                if exc_bytes:
                    fq.write(exc_bytes)

                init.ClearField("raw_data")
                init.ClearField("int32_data")
                init.ClearField("external_data")
                init.data_location = TensorProto.EXTERNAL
                kv_loc = init.external_data.add()
                kv_loc.key, kv_loc.value = "location", ext_filename
                kv_off = init.external_data.add()
                kv_off.key, kv_off.value = "offset", str(unpacked_offset)
                kv_len = init.external_data.add()
                kv_len.key, kv_len.value = "length", str(numel)

                entry: Dict[str, Any] = {
                    "name": w_nm,
                    "node": node.name,
                    "shape": [int(d) for d in init.dims],
                    "numel": numel,
                    "bits": chosen_bits,
                    "packed_offset": packed_offset,
                    "packed_bytes": len(packed_bytes),
                    "unpacked_offset": unpacked_offset,
                }
                if exc_bytes:
                    entry["plus64_bytes"] = len(exc_bytes)
                manifest_tensors.append(entry)
                packed_offset += len(packed_bytes) + len(exc_bytes)
                unpacked_offset += numel

    skel_path = bundle_dir / "model.onnx"
    onnx.save(m, str(skel_path))
    manifest = {
        "format": "qpack_v1",
        "lossless_bit_exact": True,
        "source_qint8_onnx": str(q8_onnx),
        "external_data_filename": ext_filename,
        "total_unpacked_bytes": unpacked_offset,
        "total_packed_bytes": packed_offset,
        "counts_by_bits": {"7": n_q7, "8": n_q8_kept},
        "plus64_exact_count": n_plus64,
        "plus64_index_bytes": plus64_total_bytes,
        "tensors": manifest_tensors,
    }
    (bundle_dir / "qpack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    del m
    gc.collect()

    orig_b = int(q8_onnx.stat().st_size)
    tot_b = qpack_bundle_size_bytes(bundle_dir)
    return {
        "quant_mode": "QPack_Q7x_bit_exact_lossless_from_QInt8_rr",
        "lossless_bit_exact": True,
        "total_quantize_s": round(time.perf_counter() - t0, 2),
        "orig_size_bytes": orig_b,
        "size_bytes": tot_b,
        "saved_bytes": orig_b - tot_b,
        "size_mb_si": round(tot_b / 1e6, 2),
        "saved_mb_si": round((orig_b - tot_b) / 1e6, 2),
        "counts_by_bits": {7: n_q7, 8: n_q8_kept},
        "params_M_by_bits": {"7": round(p_q7 / 1e6, 2), "8": round(p_q8 / 1e6, 2)},
        "plus64_exact_count": n_plus64,
        "plus64_index_mb_si": round(plus64_total_bytes / 1e6, 3),
    }


# ---------------------------------------------------------------------------
# Mode 2: Single-File Hybrid QInt8_pc_rr + Selective MatMulNBits W4A8/W4A32
# ---------------------------------------------------------------------------
def quantize_fp32_to_hybrid_w4a8(
    fp32_onnx: Path,
    out_onnx: Path,
    *,
    w4_rules: Sequence[Tuple[str, Set[int]]],
    block_size: int = 64,
    is_symmetric: bool = False,
    accuracy_level: int = 4,
    algo: str = "default",
    extra_fp32_exclude: Sequence[str] = (),
    reduce_range: bool = True,
    per_channel: bool = True,
) -> Dict[str, Any]:
    """Two-stage single-file hybrid quantization: QInt8_pc_rr (q8_nodes) + MatMulNBits (w4_nodes)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization import matmul_nbits_quantizer as mnq

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    if out_onnx.exists():
        out_onnx.unlink()

    part = partition_fp32_matmul_nodes(fp32_onnx, w4_rules, extra_fp32_patterns=extra_fp32_exclude)
    fp32_nodes = part["fp32_nodes"]
    w4_nodes = part["w4_nodes"]
    q8_nodes = part["q8_nodes"]
    act_matmul_nodes = part["act_matmul_nodes"]

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".tmp_w4a8_stage_", dir=str(out_onnx.parent)) as tmp:
        stage_q8_path = Path(tmp) / "stage_q8.onnx"
        q8_exclude = list(dict.fromkeys(fp32_nodes + w4_nodes + part["protected_convs"]))
        if q8_nodes:
            quantize_dynamic(
                model_input=str(fp32_onnx),
                model_output=str(stage_q8_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                per_channel=bool(per_channel),
                reduce_range=bool(reduce_range),
                weight_type=QuantType.QInt8,
                nodes_to_exclude=q8_exclude,
                use_external_data_format=bool(w4_nodes),
                extra_options={"MatMulConstBOnly": True},
            )
        else:
            stage_q8_path = fp32_onnx

        t_stage_a = time.perf_counter() - t0
        t_b0 = time.perf_counter()
        if w4_nodes:
            stage_proto = onnx.load(str(stage_q8_path), load_external_data=False)
            w4_set = set(w4_nodes)
            present_names = {n.name for n in stage_proto.graph.node if n.name}
            missing_w4 = [n for n in w4_nodes if n not in present_names]
            if missing_w4:
                raise RuntimeError(f"Expected W4 nodes missing after Stage A QInt8: {missing_w4[:8]}")
            mnq_exclude = [n.name for n in stage_proto.graph.node if n.name and (n.name not in w4_set)]
            del stage_proto

            algo_l = algo.strip().lower()
            if algo_l == "default":
                cfg = mnq.DefaultWeightOnlyQuantConfig(
                    block_size=int(block_size),
                    is_symmetric=bool(is_symmetric),
                    accuracy_level=int(accuracy_level) if accuracy_level is not None else None,
                    bits=4,
                    op_types_to_quantize=("MatMul",),
                )
                quant = mnq.MatMulNBitsQuantizer(
                    model=str(stage_q8_path),
                    bits=4,
                    block_size=int(block_size),
                    is_symmetric=bool(is_symmetric),
                    accuracy_level=int(accuracy_level) if accuracy_level is not None else None,
                    nodes_to_exclude=mnq_exclude,
                    nodes_to_include=list(w4_nodes),
                    algo_config=cfg,
                )
            elif algo_l == "hqq":
                cfg = mnq.HQQWeightOnlyQuantConfig(
                    block_size=int(block_size),
                    bits=4,
                    axis=1,
                    op_types_to_quantize=("MatMul",),
                )
                quant = mnq.MatMulNBitsQuantizer(
                    model=str(stage_q8_path),
                    bits=4,
                    block_size=int(block_size),
                    is_symmetric=False,
                    accuracy_level=int(accuracy_level) if accuracy_level is not None else None,
                    nodes_to_exclude=mnq_exclude,
                    nodes_to_include=list(w4_nodes),
                    algo_config=cfg,
                )
            else:
                raise ValueError(f"Unsupported --algo {algo!r}")

            _mnq_log = logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer")
            _prev_lvl = _mnq_log.level
            _mnq_log.setLevel(logging.WARNING)
            try:
                quant.process()
            finally:
                _mnq_log.setLevel(_prev_lvl)

            if accuracy_level is not None and int(accuracy_level) > 0:
                for node in quant.model.model.graph.node:
                    if node.op_type == "MatMulNBits":
                        found = False
                        for attr in node.attribute:
                            if attr.name == "accuracy_level":
                                attr.i = int(accuracy_level)
                                found = True
                                break
                        if not found:
                            node.attribute.append(onnx.helper.make_attribute("accuracy_level", int(accuracy_level)))

            quant.model.save_model_to_file(str(out_onnx), use_external_data_format=False)
            del quant
        else:
            shutil.move(str(stage_q8_path), str(out_onnx))
        t_stage_b = time.perf_counter() - t_b0

    gc.collect()

    final_proto = onnx.load(str(out_onnx), load_external_data=False)
    n_nbits = n_mmint = n_mm_fp32_weighted = 0
    acc_levels_seen: Set[int] = set()
    block_sizes_seen: Set[int] = set()
    init_names = {i.name for i in final_proto.graph.initializer}
    for node in final_proto.graph.node:
        if node.op_type == "MatMulNBits":
            n_nbits += 1
            for attr in node.attribute:
                if attr.name == "accuracy_level":
                    acc_levels_seen.add(int(attr.i))
                elif attr.name == "block_size":
                    block_sizes_seen.add(int(attr.i))
        elif node.op_type == "MatMulInteger":
            n_mmint += 1
        elif node.op_type in ("MatMul", "Gemm"):
            if any(inp in init_names for inp in node.input):
                n_mm_fp32_weighted += 1

    opsets = {op.domain: int(op.version) for op in final_proto.opset_import}
    del final_proto
    gc.collect()

    if n_nbits != len(w4_nodes):
        raise RuntimeError(f"Post-quant audit mismatch: MatMulNBits={n_nbits} != expected {len(w4_nodes)}")
    if n_mmint != len(q8_nodes):
        raise RuntimeError(f"Post-quant audit mismatch: MatMulInteger={n_mmint} != expected {len(q8_nodes)}")

    sz_bytes = int(out_onnx.stat().st_size)
    return {
        "quant_mode": (
            f"W4A8_hybrid_algo={algo}_bs={block_size}_sym={'1' if is_symmetric else '0'}_acc={accuracy_level}"
            if w4_nodes
            else f"QInt8_pc={'1' if per_channel else '0'}_rr={'1' if reduce_range else '0'}"
        ),
        "stage_a_qint8_s": round(t_stage_a, 2),
        "stage_b_w4_s": round(t_stage_b, 2),
        "total_quantize_s": round(time.perf_counter() - t0, 2),
        "size_bytes": sz_bytes,
        "size_mb_si": round(sz_bytes / 1e6, 2),
        "counts": {
            "w4_matmul_nbits": n_nbits,
            "q8_matmul_integer": n_mmint,
            "fp32_weighted_matmul": n_mm_fp32_weighted,
            "act_matmul": len(act_matmul_nodes),
            "protected_convs": len(part["protected_convs"]),
        },
        "params_millions": {k: round(v / 1e6, 2) for k, v in part["params_by_tier"].items()},
        "w4_layers_hit": part["w4_layers_hit"],
        "w4_block_sizes_verified": sorted(block_sizes_seen),
        "w4_accuracy_levels_verified": sorted(acc_levels_seen),
        "opsets": opsets,
        "linux_x86_64_ort_compat": {
            "min_ort_version": "1.18.0" if n_nbits > 0 else "1.14.0",
            "requires_custom_ops": False,
            "uses_builtin_com_microsoft_mlas": n_nbits > 0,
            "single_file_self_contained": True,
        },
    }


# ---------------------------------------------------------------------------
# Stratified / Full Real Fongbe Val Evaluator & True Tree-RSS Probe
# ---------------------------------------------------------------------------
def build_stratified_val_subset(
    data_dir: Path,
    limit: int = 200,
) -> Tuple[List[Dict[str, Any]], float]:
    """Build deterministic stratified Val clip list (67.84% GEN + 32.16% REL when limit > 0, else ALL 3,707)."""
    from eval_cv import WEIGHT_GENERAL, build_val_splits

    vg, vb = build_val_splits(data_dir)
    if limit > 0 and limit < (len(vg) + len(vb)):
        n_gen = max(1, int(round(limit * WEIGHT_GENERAL)))
        n_rel = max(1, limit - n_gen)
        ig = np.linspace(0, len(vg) - 1, min(n_gen, len(vg)), dtype=int)
        ib = np.linspace(0, len(vb) - 1, min(n_rel, len(vb)), dtype=int)
        vg = vg.iloc[ig].reset_index(drop=True)
        vb = vb.iloc[ib].reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    tot_dur = 0.0
    for df in (vg, vb):
        for _, r in df.iterrows():
            wp = data_dir / str(r["audio_path"])
            with wave.open(str(wp)) as w:
                dur = float(w.getnframes()) / float(w.getframerate())
            tot_dur += dur
            rows.append({
                "id": str(r["id"]),
                "audio_path": str(wp),
                "domain": str(r["domain"]),
                "duration_s": dur,
            })
    return rows, tot_dur


def _tree_rss_bytes(pid: int) -> int:
    import psutil
    try:
        p = psutil.Process(pid)
        tot = p.memory_info().rss
        for ch in p.children(recursive=True):
            try:
                tot += ch.memory_info().rss
            except psutil.Error:
                pass
        return tot
    except psutil.Error:
        return 0


def _measure_isolated_rss_gb(target_path: Path, sample_shapes: Dict[str, Tuple[int, ...]]) -> Tuple[float, float]:
    """Measure TRUE 10ms-polled process-tree Peak RSS (SI GB, 1e9 B) across load + inference."""
    from qpack_ort_loader import is_qpack_bundle

    shape_code = ", ".join(f"{k!r}: np.zeros({tuple(v)!r}, np.float32)" for k, v in sample_shapes.items())
    if is_qpack_bundle(target_path):
        probe = (
            f"import os, sys, numpy as np; sys.path.insert(0, r'{SRC_DIR}'); "
            "from qpack_ort_loader import load_qpack_ort_session; "
            f"s, st = load_qpack_ort_session(r'{target_path}'); "
            f"_=s.run(None, {{{shape_code}}}); print(st['total_load_s'])"
        )
    else:
        probe = (
            "import os, time, numpy as np, onnxruntime as ort; "
            "os.environ['CUDA_VISIBLE_DEVICES']='-1'; "
            "o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1; "
            "o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL; "
            "o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL; "
            "o.add_session_config_entry('session.intra_op.allow_spinning','0'); "
            "o.add_session_config_entry('session.inter_op.allow_spinning','0'); "
            "o.add_session_config_entry('session.set_denormal_as_zero','1'); "
            "t0=time.perf_counter(); "
            f"s=ort.InferenceSession(r'{target_path}', sess_options=o, providers=['CPUExecutionProvider']); "
            "t_ld=time.perf_counter()-t0; "
            f"_=s.run(None, {{{shape_code}}}); print(f'{{t_ld:.3f}}')"
        )
    proc = subprocess.Popen(
        [sys.executable, "-c", probe],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            ONNXRUNTIME_NUM_THREADS="1",
        ),
    )
    peak = 0
    while proc.poll() is None:
        r = _tree_rss_bytes(proc.pid)
        if r > peak:
            peak = r
        time.sleep(0.01)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"RSS probe failed: {err}")
    t_ld = float(out.strip().splitlines()[-1])
    return round(t_ld, 3), round(peak / 1e9, 4)


def verify_target_vs_fp32(
    target_path: Path,
    fp32_onnx: Path,
    test_feeds: Sequence[Tuple[Dict[str, np.ndarray], float]],
    cos_threshold: float = 0.990,
    pin_core: int = -1,
) -> Dict[str, Any]:
    """1-core ORT cosine + RTF + continuous Peak RSS verifier supporting both .onnx and qpack bundles."""
    from export_qint8_pc_rr import compute_parity_metrics, make_1core_ort_session
    from qpack_ort_loader import is_qpack_bundle, load_qpack_ort_session, qpack_bundle_size_bytes

    sess_ref = make_1core_ort_session(fp32_onnx, pin_core=pin_core)
    t_r0 = time.perf_counter()
    ref_outs = [sess_ref.run(None, fd)[0].astype(np.float32) for fd, _ in test_feeds]
    t_ref = time.perf_counter() - t_r0
    del sess_ref
    gc.collect()

    is_qp = is_qpack_bundle(target_path)
    t_l0 = time.perf_counter()
    if is_qp:
        sess_q, ld_st = load_qpack_ort_session(target_path, pin_core=pin_core)
    else:
        sess_q = make_1core_ort_session(target_path, pin_core=pin_core)
        ld_st = {}
    t_ld = time.perf_counter() - t_l0

    _ = sess_q.run(None, test_feeds[0][0])
    tot_audio = sum(max(0.01, float(d)) for _, d in test_feeds)
    t_q0 = time.perf_counter()
    q_outs = [sess_q.run(None, fd)[0].astype(np.float32) for fd, _ in test_feeds]
    t_q = time.perf_counter() - t_q0
    del sess_q
    gc.collect()

    ms = [compute_parity_metrics(r, q) for r, q in zip(ref_outs, q_outs)]
    cos_g = float(np.mean([m["cos_global"] for m in ms]))
    cos_min = float(np.min([m["cos_global"] for m in ms]))
    cos_f = float(np.mean([m["cos_frame_mean"] for m in ms]))
    max_fd = max(test_feeds, key=lambda x: next(iter(x[0].values())).shape[1])[0]
    sub_ld, rss_peak = _measure_isolated_rss_gb(target_path, {k: tuple(v.shape) for k, v in max_fd.items()})
    sz = qpack_bundle_size_bytes(target_path) if is_qp else int(target_path.stat().st_size)
    return {
        "n_items": len(test_feeds),
        "audio_s": round(tot_audio, 2),
        "size_bytes": sz,
        "size_mb_si": round(sz / 1e6, 2),
        "ort_load_s": round(t_ld, 3),
        "load_detail": ld_st,
        "infer_s": round(t_q, 3),
        "rtf_1core": round(t_q / max(tot_audio, 1e-6), 4),
        "speedup_vs_fp32": round(t_ref / max(t_q, 1e-6), 3),
        "cos_global_mean": round(cos_g, 6),
        "cos_global_min": round(cos_min, 6),
        "cos_frame_mean": round(cos_f, 6),
        "rel_l2_mean": round(float(np.mean([m["rel_l2"] for m in ms])), 5),
        "logp_mae_mean": round(float(np.mean([m["logp_mae"] for m in ms])), 5),
        "argmax_agree_pct": round(100.0 * float(np.mean([m["argmax_agree"] for m in ms])), 2),
        "cos_threshold": float(cos_threshold),
        "cos_gate_passed": bool(cos_g > cos_threshold and cos_f > cos_threshold),
        "pure_ort_subproc_load_s": sub_ld,
        "pure_ort_true_peak_rss_gb": rss_peak,
    }


def eval_w2vbert_onnx_on_val(
    target_path: Path,
    *,
    data_dir: Path,
    vocab_path: Path,
    tonal_hop_samples: int = 320,
    tonal_voiced_median: bool = False,
    val_limit: int = 200,
    pin_core: int = -1,
    log_every: int = 100,
    save_preds_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Strictly 1-core ORT CPU greedy evaluation on real Fongbe Val clips (supports .onnx and qpack bundles)."""
    import soundfile as sf
    from eval_cv import evaluate_predictions
    from export_qint8_pc_rr import make_1core_ort_session
    from qpack_ort_loader import is_qpack_bundle, load_qpack_ort_session, qpack_bundle_size_bytes
    from tonal_physics import extract_tonal_physics
    from tonal_tokenizer import ctc_greedy_decode
    from w2vbert_featurizer_np import PureNumpyW2VBertFeaturizer

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id2tok = [""] * len(vocab)
    for k, v in vocab.items():
        id2tok[int(v)] = k

    rows, tot_audio_s = build_stratified_val_subset(data_dir, limit=val_limit)
    w2v_fe = PureNumpyW2VBertFeaturizer()

    is_qp = is_qpack_bundle(target_path)
    t_ld0 = time.perf_counter()
    if is_qp:
        sess, _ = load_qpack_ort_session(target_path, pin_core=pin_core)
    else:
        sess = make_1core_ort_session(target_path, pin_core=pin_core)
    t_load_s = time.perf_counter() - t_ld0
    in_names = [inp.name for inp in sess.get_inputs()]
    wants_tonal = "tonal_feats" in in_names
    main_in = in_names[0]

    preds: Dict[str, str] = {}
    t_fe_s = 0.0
    t_ort_s = 0.0
    t_wall0 = time.perf_counter()
    max_shapes: Dict[str, Tuple[int, ...]] = {}

    for idx, row in enumerate(rows):
        t0 = time.perf_counter()
        wav, sr = sf.read(row["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        x_feat, x_mask = w2v_fe(wav, sampling_rate=sr, return_attention_mask=True)
        valid_len = max(1, int(np.sum(x_mask)))
        x_arr = x_feat[:valid_len][None, :, :].astype(np.float32)
        feed: Dict[str, np.ndarray] = {main_in: x_arr}
        if wants_tonal:
            if tonal_voiced_median:
                tf = extract_tonal_physics(wav, sr=sr, hop_samples=tonal_hop_samples, voiced_median_only=True)
            else:
                tf = extract_tonal_physics(wav, sr=sr, hop_samples=tonal_hop_samples)
            feed["tonal_feats"] = tf[None, :, :].astype(np.float32)
        t_fe_s += time.perf_counter() - t0

        if (not max_shapes) or (x_arr.shape[1] > max_shapes[main_in][1]):
            max_shapes = {k: tuple(v.shape) for k, v in feed.items()}

        t1 = time.perf_counter()
        logits = sess.run(None, feed)[0][0]
        t_ort_s += time.perf_counter() - t1
        preds[row["id"]] = ctc_greedy_decode(np.argmax(logits, axis=-1).tolist(), id2tok, blank_id=0)

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(rows)):
            el = time.perf_counter() - t_wall0
            done_audio = sum(r["duration_s"] for r in rows[: idx + 1])
            print(
                f"  [Val {idx+1:4d}/{len(rows)}] ort_rtf={t_ort_s/max(done_audio,1e-6):.4f} "
                f"e2e_rtf={el/max(done_audio,1e-6):.4f} elapsed={el:.1f}s",
                flush=True,
            )

    t_wall_s = time.perf_counter() - t_wall0
    del sess
    gc.collect()

    rep = evaluate_predictions(preds, data_dir=data_dir)
    _, rss_peak_gb = _measure_isolated_rss_gb(target_path, max_shapes)
    sz = qpack_bundle_size_bytes(target_path) if is_qp else int(target_path.stat().st_size)

    if save_preds_json is not None:
        save_preds_json.parent.mkdir(parents=True, exist_ok=True)
        save_preds_json.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

    return {
        "target": str(target_path),
        "is_qpack": is_qp,
        "size_bytes": sz,
        "size_mb_si": round(sz / 1e6, 2),
        "n_clips": len(rows),
        "n_gen": int(rep["general_n"]),
        "n_rel": int(rep["religious_n"]),
        "audio_s": round(tot_audio_s, 2),
        "comp": float(rep["composite_test_weighted"]),
        "gen": float(rep["general"]["score"]),
        "rel": float(rep["religious"]["score"]),
        "ort_load_s": round(t_load_s, 3),
        "fe_s": round(t_fe_s, 2),
        "ort_infer_s": round(t_ort_s, 2),
        "wall_s": round(t_wall_s, 2),
        "ort_rtf_1core": round(t_ort_s / max(tot_audio_s, 1e-6), 4),
        "e2e_rtf_1core": round((t_load_s + t_wall_s) / max(tot_audio_s, 1e-6), 4),
        "true_peak_rss_gb": rss_peak_gb,
    }


# ---------------------------------------------------------------------------
# Self-Test (Verifies BOTH `qpack` AND `matmul_nbits` End-to-End!)
# ---------------------------------------------------------------------------
def self_test() -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from export_qint8_pc_rr import compute_parity_metrics, make_1core_ort_session
    from qpack_ort_loader import load_qpack_ort_session

    torch.set_num_threads(1)
    torch.manual_seed(0)

    r1 = parse_w4_spec("ffn1:2-21,ffn2:2-21")
    assert len(r1) == 2 and r1[0][0] == "ffn1" and len(r1[0][1]) == 20
    assert parse_w4_spec("none") == []
    qt = parse_qpack_spec("ffn1:2-21:5,ffn2:2-21:5,all:0-23:6")
    assert len(qt) == 3 and qt[0][0] == 5 and qt[2][0] == 6

    class _MiniLayer(nn.Module):
        def __init__(self, d: int = 128, h: int = 256):
            super().__init__()
            self.ffn1 = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))
            self.self_attn = nn.Linear(d, d)
            self.ffn2 = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + 0.5 * self.ffn1(x)
            x = x + self.self_attn(x)
            return x + 0.5 * self.ffn2(x)

    class _MiniNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_projection = nn.Linear(64, 128)
            self.layers = nn.ModuleList([_MiniLayer(128, 256) for _ in range(4)])
            self.lm_head = nn.Linear(128, 68)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.feature_projection(x)
            for lyr in self.layers:
                h = lyr(h)
            return self.lm_head(h)

    net = _MiniNet().eval()
    x_np = np.random.default_rng(7).standard_normal((1, 50, 64)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        fp32_p = Path(tmp) / "mini_fp32.onnx"
        hyb_p = Path(tmp) / "mini_w4a8.onnx"
        qp_dir = Path(tmp) / "mini_qpack"
        torch.onnx.export(
            net, (torch.randn(1, 40, 64),), str(fp32_p),
            input_names=["input_features"], output_names=["logits"],
            dynamic_axes={"input_features": {0: "b", 1: "t"}, "logits": {0: "b", 1: "t"}},
            opset_version=17, dynamo=False,
        )
        sess_ref = make_1core_ort_session(fp32_p)
        y_ref = sess_ref.run(None, {"input_features": x_np})[0]
        del sess_ref

        # Test Mode 2: MatMulNBits
        q_nb = quantize_fp32_to_hybrid_w4a8(
            fp32_p, hyb_p, w4_rules=parse_w4_spec("ffn1:1-2,ffn2:1-2"),
            block_size=32, is_symmetric=False, accuracy_level=4,
        )
        assert q_nb["counts"]["w4_matmul_nbits"] == 8 and q_nb["counts"]["q8_matmul_integer"] == 12
        sess_nb = make_1core_ort_session(hyb_p)
        pm_nb = compute_parity_metrics(y_ref, sess_nb.run(None, {"input_features": x_np})[0])
        del sess_nb
        assert pm_nb["cos_global"] > 0.98

        # Test Mode 1: Streaming QPack (5-bit FFN L1..2 + 6-bit rest!)
        q_qp = export_fp32_to_qpack_bundle(
            fp32_p, qp_dir, qpack_tiers=parse_qpack_spec("ffn1:1-2:5,ffn2:1-2:5,all:0-3:6"), mse_clip=True
        )
        assert q_qp["counts_by_bits"][5] == 8 and q_qp["counts_by_bits"][6] == 12
        sess_qp, st_qp = load_qpack_ort_session(qp_dir)
        pm_qp = compute_parity_metrics(y_ref, sess_qp.run(None, {"input_features": x_np})[0])
        del sess_qp
        assert pm_qp["cos_global"] > 0.995

        # Test Mode 1b: Bit-exact Lossless Q7x inplace on QInt8_pc_rr
        q8_ref_p = Path(tmp) / "mini_q8_rr.onnx"
        q7x_dir = Path(tmp) / "mini_q7x"
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(
            str(fp32_p), str(q8_ref_p), op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True, reduce_range=True, weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        s_q8r = make_1core_ort_session(q8_ref_p)
        y_q8r = s_q8r.run(None, {"input_features": x_np})[0]
        del s_q8r
        q7x_info = export_existing_qint8_to_q7_bundle(q8_ref_p, q7x_dir)
        s_q7x, _ = load_qpack_ort_session(q7x_dir)
        y_q7x = s_q7x.run(None, {"input_features": x_np})[0]
        del s_q7x
        q7x_max_diff = float(np.max(np.abs(y_q8r - y_q7x)))
        assert q7x_max_diff == 0.0, f"Q7x not bit-exact! max_diff={q7x_max_diff}"

        report = {
            "status": "PASS",
            "matmul_nbits_cos": round(pm_nb["cos_global"], 6),
            "qpack_5_6_cos": round(pm_qp["cos_global"], 6),
            "q7x_lossless_max_abs_diff": q7x_max_diff,
            "q7x_saved_bytes": q7x_info["saved_bytes"],
            "qpack_counts": q_qp["counts_by_bits"],
            "qpack_bundle_bytes": st_qp["bundle_bytes"],
        }
    print(f"[PASS] export_w4a8_selective self_test: {json.dumps(report)}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export w2v-BERT-2.0 (T03/Soup/Wave-4) to Streaming QPack (QInt5/QInt6) or MatMulNBits W4A8 ONNX."
    )
    ap.add_argument("--mode", default="qpack", choices=["qpack", "qpack_q7_inplace", "matmul_nbits"])
    ap.add_argument("--ckpt", default=None, help="Input PyTorch checkpoint (.pt)")
    ap.add_argument("--fp32-onnx", default=None, help="Existing FP32 ONNX path (skips PyTorch export)")
    ap.add_argument("--q8-onnx", default=None, help="Optional pre-built QInt8_pc_rr ONNX (accelerates --mode qpack)")
    ap.add_argument("--out-onnx", default=None, help="Output bundle dir (--mode qpack) or .onnx file (--mode matmul_nbits)")
    ap.add_argument("--arch", default="auto", choices=["auto", "t2", "w2vbert", "m1", "m2", "m3"])
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--allow-online", action="store_true")
    ap.add_argument("--opset", type=int, default=17)

    # Mode 1: QPack streaming knobs
    ap.add_argument(
        "--qpack-spec",
        default="ffn1:0-23:6,ffn2:0-23:6,all:0-23:7",
        help="Prioritized '<module>:<layers>:<bits>' rules (default Z1 winner: 'ffn1:0-23:6,ffn2:0-23:6,all:0-23:7')",
    )
    ap.add_argument("--no-mse-clip", action="store_true", help="Disable per-channel MSE-optimal clipping")

    # Mode 2: MatMulNBits W4A8 knobs
    ap.add_argument("--w4-spec", default=None)
    ap.add_argument("--w4-modules", default="ffn1,ffn2")
    ap.add_argument("--w4-layers", default="2-21")
    ap.add_argument("--block-size", type=int, default=64, choices=[16, 32, 64, 128, 256])
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--accuracy-level", type=int, default=4, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--algo", default="default", choices=["default", "hqq"])

    # Shared options
    ap.add_argument("--no-reduce-range", action="store_true")
    ap.add_argument("--extra-fp32-exclude", nargs="*", default=[])
    ap.add_argument("--keep-fp32", default=None)
    ap.add_argument("--verify-clips", type=int, default=6)
    ap.add_argument("--cos-threshold", type=float, default=0.990)
    ap.add_argument("--eval-val", action="store_true")
    ap.add_argument("--val-limit", type=int, default=200)
    ap.add_argument("--tonal-hop", type=int, default=320)
    ap.add_argument("--tonal-voiced-median", action="store_true")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--vocab", default=str(ROOT_DIR / "vocab.json"))
    ap.add_argument("--pin-core", type=int, default=-1)
    ap.add_argument("--report-json", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or (not args.ckpt and not args.fp32_onnx and not (args.mode == "qpack_q7_inplace" and args.q8_onnx)):
        self_test()
        return 0

    if args.mode == "qpack_q7_inplace":
        if not args.q8_onnx:
            raise ValueError("--mode qpack_q7_inplace requires --q8-onnx <existing_qint8_pc_rr.onnx>")
        q8_in = Path(args.q8_onnx).resolve()
        out_dir = Path(args.out_onnx) if args.out_onnx else q8_in.with_name(q8_in.stem + "_q7pack")
        q_info = export_existing_qint8_to_q7_bundle(q8_in, out_dir)
        print(
            f"[QPack Q7x Bit-Exact Lossless] {q8_in.name} -> {out_dir} | {q_info['size_bytes']:,d} B ({q_info['size_mb_si']:.2f} MB SI, "
            f"saved {q_info['saved_mb_si']:.2f} MB, +64 exact={q_info['plus64_exact_count']:,d} [{q_info['plus64_index_mb_si']:.3f} MB]) in {q_info['total_quantize_s']:.1f}s",
            flush=True,
        )
        out_dir.with_name(out_dir.name + ".meta.json").write_text(
            json.dumps({"mode": "qpack_q7_inplace", "export_info": q_info}, indent=2), encoding="utf-8"
        )
        return 0

    if args.allow_online:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    model_info: Optional[Dict[str, Any]] = None
    tmp_dir: Optional[Path] = None

    if args.fp32_onnx:
        fp32_path = Path(args.fp32_onnx).resolve()
        default_out = (
            fp32_path.with_name(fp32_path.stem + "_qpack")
            if args.mode == "qpack"
            else fp32_path.with_name(fp32_path.stem + "_w4a8.onnx")
        )
        out_target = Path(args.out_onnx) if args.out_onnx else default_out
        fp32_meta = fp32_path.with_suffix(".meta.json")
        if fp32_meta.is_file():
            try:
                model_info = json.loads(fp32_meta.read_text(encoding="utf-8")).get("model_info")
            except Exception:
                model_info = None
    else:
        import torch
        from export_qint8_pc_rr import (
            build_export_model,
            configure_cpu_limits,
            export_model_to_fp32_onnx,
            replace_pointwise_conv1d_with_linear,
        )

        configure_cpu_limits(threads=1, low_priority=True)
        ckpt_path = Path(args.ckpt).resolve()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model, arch, model_info = build_export_model(
            ckpt, arch_req=args.arch, model_id=args.model_id, local_files_only=not args.allow_online
        )
        del ckpt
        gc.collect()

        default_out = (
            ROOT_DIR / "artifacts" / "onnx_qint8_pc_rr" / f"{ckpt_path.stem}_qpack"
            if args.mode == "qpack"
            else ROOT_DIR / "artifacts" / "onnx_qint8_pc_rr" / f"{ckpt_path.stem}_w4a8.onnx"
        )
        out_target = Path(args.out_onnx) if args.out_onnx else default_out
        out_target.parent.mkdir(parents=True, exist_ok=True)
        n_pw = replace_pointwise_conv1d_with_linear(model)
        print(f"[Pointwise1x1->Linear] Converted {n_pw} encoder 1x1 Conv1d ops -> Linear/MatMul", flush=True)

        if args.keep_fp32:
            fp32_path = Path(args.keep_fp32).resolve()
            fp32_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_fp32_{out_target.stem}_", dir=str(out_target.parent)))
            fp32_path = tmp_dir / (out_target.stem + "_tmp_fp32.onnx")

        t_exp = export_model_to_fp32_onnx(model, model_info, fp32_path, opset=args.opset)
        print(f"[FP32 ONNX] {fp32_path} in {t_exp:.1f}s", flush=True)
        if args.keep_fp32:
            fp32_path.with_suffix(".meta.json").write_text(
                json.dumps({"ckpt": str(ckpt_path), "model_info": model_info}, indent=2), encoding="utf-8"
            )
        del model
        gc.collect()

    try:
        if args.mode == "qpack":
            tiers = parse_qpack_spec(args.qpack_spec)
            q_info = export_fp32_to_qpack_bundle(
                fp32_path,
                out_target,
                qpack_tiers=tiers,
                mse_clip=not args.no_mse_clip,
                extra_fp32_exclude=args.extra_fp32_exclude,
                reduce_range=not args.no_reduce_range,
                per_channel=True,
                existing_q8_onnx=Path(args.q8_onnx) if args.q8_onnx else None,
            )
            print(
                f"[QPack Stream] {out_target} | {q_info['size_bytes']:,d} B ({q_info['size_mb_si']:.2f} MB SI) | "
                f"counts={q_info['counts_by_bits']} | params_M={q_info['params_M_by_bits']} | t={q_info['total_quantize_s']:.1f}s",
                flush=True,
            )
        else:
            w4_rules = parse_w4_spec(args.w4_spec, w4_modules=args.w4_modules, w4_layers=args.w4_layers)
            q_info = quantize_fp32_to_hybrid_w4a8(
                fp32_path,
                out_target,
                w4_rules=w4_rules,
                block_size=args.block_size,
                is_symmetric=args.symmetric,
                accuracy_level=args.accuracy_level,
                algo=args.algo,
                extra_fp32_exclude=args.extra_fp32_exclude,
                reduce_range=not args.no_reduce_range,
                per_channel=True,
            )
            print(
                f"[MatMulNBits] {out_target} | {q_info['size_bytes']:,d} B ({q_info['size_mb_si']:.2f} MB SI) | "
                f"counts={q_info['counts']} | t={q_info['total_quantize_s']:.1f}s",
                flush=True,
            )

        ver_report = None
        if args.verify_clips > 0:
            from export_qint8_pc_rr import _build_feeds_from_val_clips

            v_info = model_info or {
                "input_mode": "w2vbert_mel",
                "tonal_dim": 12,
                "tonal_hop_samples": args.tonal_hop,
                "tonal_voiced_median": args.tonal_voiced_median,
                "right_pad_samples": 0,
            }
            feeds = _build_feeds_from_val_clips(v_info, Path(args.data_dir), n_clips=args.verify_clips)
            ver_report = verify_target_vs_fp32(
                out_target, fp32_path, feeds, cos_threshold=args.cos_threshold, pin_core=args.pin_core
            )
            print(f"[VERIFY 1-CORE vs FP32] {json.dumps(ver_report, indent=2)}", flush=True)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    val_report = None
    if args.eval_val:
        t_hop = int((model_info or {}).get("tonal_hop_samples", args.tonal_hop))
        t_vmed = bool((model_info or {}).get("tonal_voiced_median", args.tonal_voiced_median))
        val_report = eval_w2vbert_onnx_on_val(
            out_target,
            data_dir=Path(args.data_dir),
            vocab_path=Path(args.vocab),
            tonal_hop_samples=t_hop,
            tonal_voiced_median=t_vmed,
            val_limit=args.val_limit,
            pin_core=args.pin_core,
        )
        print(f"[VAL EVAL] {json.dumps(val_report, indent=2)}", flush=True)

    meta_payload = {
        "mode": args.mode,
        "ckpt": str(Path(args.ckpt).resolve()) if args.ckpt else None,
        "target": str(out_target),
        "quant_mode": q_info["quant_mode"],
        "qpack_spec": args.qpack_spec if args.mode == "qpack" else None,
        "w4_spec": (args.w4_spec if args.w4_spec is not None else f"{args.w4_modules}:{args.w4_layers}")
        if args.mode == "matmul_nbits"
        else None,
        "model_info": model_info,
        "export_info": q_info,
        "verify_report": ver_report,
        "val_report": val_report,
    }
    meta_out = (
        out_target.with_name(out_target.name + ".meta.json")
        if args.mode == "qpack"
        else out_target.with_suffix(".meta.json")
    )
    meta_out.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    print(f"[META] Wrote {meta_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
