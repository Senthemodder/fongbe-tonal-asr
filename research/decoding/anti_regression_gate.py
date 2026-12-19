#!/usr/bin/env python3
"""Unbribable Anti-Regression Gate for Fongbe ASR (`pre-train`, `pre-cache`, `pre-submit`).

Physically blocks repeating EVERY verified bug and regression from the campaign:
  1. `--mode pre-train`:
       - w2vbert (`train_fongbe_ctc.py` + `tonal_physics.py`):
           * B1-4: NO `* (z_const_sqrt / 2.6)` cancellation (4.89x CTC inflation)
           * B2-1: Epoch-constant `const_ctc_w` / `const_all_w` normalization (no `eff_w.sum()` REL starvation)
           * B3-3: Proper `chain_rule_sparse_kd_kl` (no raw asymmetric `sparse_support_temp_scale` in KD)
           * B1-5: Resume-safe `EMA` with `is_resume` (no Step-4 98.4% wipeout)
           * B1-6/B3-4: 3-level `layerdrop = 0.0` on `ep_cr_off`
           * B2-3: NO destructive `300.0 / (0.5 * sr)` 8th-order bandpass (-81.2 dB @ 100Hz)
           * B1-1/B2-7: Fixed-seed speaker-stratified `build_stratified_probe_df`
           * B2-3: `tonal_physics.py` supports `fmax` & `voiced_median_only`
       - qwen3 (`train_qwen3_aut_syl.py` / `run_qwen3_w3_kaggle.py`):
           * B4-1: `"conv_out"` in `PROTECT_KEYS`
           * B4-1: Per-clip `_align_tonal_1d` inside `CollateQwen3AuT` (no batch-pad F0 skew)
           * B3-3: Proper `chain_rule_sparse_kd_kl` in KD loop
           * B3-H2: Pre-LN `sc_norm` AND `<= 0.85 * sc_out_lens` (`max_ctc_fill_ratio`) guard
       - 3b (`train_3b_tpu.py` + `colab_run_3b_cuda.py`):
           * `ensure_transformers5` unconditionally installed/verified in launcher
           * Native BF16 return in `BF16LoRALinear.forward` (no FP32 cast bloat)
           * `drop_soft_kd_only=True` default & enforced
           * `--no-latent-softmax-uncertain` CLI flag & loss gate
           * `TrainableEMA` present & wired
           * Epoch-constant `w_norm_denom` + non-canceled `z_const_sqrt`
       - `--launcher`:
           * Effective batch-seconds >= 180s/step on A100 (blocks halved batch!)
           * Cosine step budget fits inside wall-clock `--time-budget-min`
           * Blocks `--freeze-bottom-layers > 0` killing in-loop `tonal_pre_l0` FiLMs (`freeze=12`)
  2. `--mode pre-cache`:
       - ONNX size within architecture budget (and <= 1,000 MB hard Zindi cap)
       - `vocab.json` MD5 == `5920aac9723560f5d89ead41b9284c0f` (exact 68 atomic tokens)
       - `.meta.json` `cos_gate_passed` / `cos_ok` AND `cos_min >= 0.998`
       - `"conv_out"` NOT quantized (`MatMulInteger` / `QLinearMatMul`) when `arch=qwen3`
       - ZERO dead `gate_alpha == 0.0` FiLMs exported in ONNX graph
       - FP16 -> INT8 Val greedy composite drift <= +0.0005 (<= +0.0008 for 26Hz Qwen3)
       - Logit calibration: `min_lp >= -35.0` (blocks over-sharpening) & GEN CTC NLL/char non-regression vs `--prev-int8-val`
  3. `--mode pre-submit`:
       - (a) Recipe feature stats sanity: ZERO `std > 1e4`, `|mu| > 1e4`, `NaN`, or `Inf` (blocks `-1e9` BiTone `std=1.9e7`!)
       - (b) Dead-feature check: `bt_crf_gap` not collapsed; `n_unks` health check
       - (c) Analytical fusion sanity: `gamma_ctc >= 0.85` (blocks `gamma_ctc=0.50` base-logit poisoning!)
       - (d) Candidate pool sanity: `max_cands >= 28` AND `oracle_full <= oracle_3fam + 0.00005` (blocks oracle eviction!)
       - (e) REL anti-overfit guard: `rel_selector` != `listnet_direct`, `score_char_rel` True & live, in-sample vs OOF gap < 0.00035
       - (f) Non-regression vs `--prev-report`: `comp_oof < prev`, `gen_oof <= prev + 0.0001`, `gen_cond_ter <= prev + 0.0002`, `|dL_g| <= 200` (and `<= |prev_dL_g| + 40`), AND stale calibrator detection (`sub8` on Sub #10+!)
       - (g) CSV compliance & integrity: exact 9,407 rows, exact Test.csv ID order, valid header, 0 NaN/empty/duplicate IDs, ZERO phone-number stripping!

Exit code:
  0 ONLY when 100% of checks PASS.
  1 on ANY violation, with exact actionable failure lines.
"""
from __future__ import annotations

import os

# Strict single-thread CPU-only guard (never interfere with active GPU training/decoding; "-1" required on Win32!)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("ONNXRUNTIME_NUM_THREADS", "1")

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# =============================================================================
# Constants & Canonical Ground Truth
# =============================================================================

EXPECTED_VOCAB_MD5 = "5920aac9723560f5d89ead41b9284c0f"
EXPECTED_VOCAB_CANON_MD5 = "8bda6b6772249696870d3d919e276bd1"
EXPECTED_VOCAB_SIZE = 68
EXPECTED_TEST_ROWS = 9407
HARD_ZINDI_MAX_BYTES = 1_000_000_000

ARCH_SIZE_BUDGET_MB: Dict[str, float] = {
    "w2vbert": 620.0,
    "t2": 620.0,
    "qwen3": 240.0,
    "whetten": 135.0,
    "fc": 140.0,
    "fastconformer": 140.0,
    "m1": 400.0,
    "m3": 400.0,
}

# Canonical 25 French phone-number Test clips (verified via sub6_raw vs sub6_clean)
# Maps Test ID -> stripped syllable count (sub6_clean). Unstripped predictions have >= stripped_len + 5 or match phone regex.
CANONICAL_PHONE_CLIPS_STRIPPED_LEN: Dict[str, int] = {
    "test_000032": 37,
    "test_000313": 19,
    "test_000431": 24,
    "test_000500": 15,
    "test_000522": 17,
    "test_001326": 17,
    "test_002199": 25,
    "test_002859": 22,
    "test_003314": 21,
    "test_003718": 22,
    "test_003777": 22,
    "test_004321": 19,
    "test_004389": 23,
    "test_004946": 16,
    "test_005773": 21,
    "test_006949": 29,
    "test_007142": 23,
    "test_007394": 24,
    "test_007396": 16,
    "test_007470": 12,
    "test_007613": 14,
    "test_007721": 17,
    "test_007810": 24,
    "test_008330": 24,
    "test_009015": 28,
}

_QUANTIZED_MATMUL_OPS = frozenset({
    "MatMulInteger",
    "QLinearMatMul",
    "DynamicQuantizeMatMul",
    "ConvInteger",
    "QLinearConv",
    "MatMulIntegerToFloat",
})

_CONV_OUT_SEG_RE = re.compile(r"(?:^|[/._])conv_out(?:$|[/._])", re.IGNORECASE)
_BAD_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SUB_NUM_RE = re.compile(r"(?:^|[^a-z0-9])sub[_\-]?(\d+)(?:[^0-9]|$)", re.IGNORECASE)
_MAX_K_RE = re.compile(r"max_K\s*=\s*(\d+)", re.IGNORECASE)


# =============================================================================
# Structured Reporting
# =============================================================================

@dataclass
class CheckResult:
    code: str
    status: str  # "PASS", "FAIL", "WARN"
    summary: str
    fix: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


class GateReporter:
    def __init__(self, mode: str, target: str):
        self.mode = mode
        self.target = target
        self.results: List[CheckResult] = []

    def add_pass(self, code: str, summary: str, evidence: Optional[Dict[str, Any]] = None) -> None:
        self.results.append(CheckResult(code=code, status="PASS", summary=summary, evidence=evidence or {}))

    def add_warn(self, code: str, summary: str, fix: str = "", evidence: Optional[Dict[str, Any]] = None) -> None:
        self.results.append(CheckResult(code=code, status="WARN", summary=summary, fix=fix, evidence=evidence or {}))

    def add_fail(self, code: str, summary: str, fix: str, evidence: Optional[Dict[str, Any]] = None) -> None:
        self.results.append(CheckResult(code=code, status="FAIL", summary=summary, fix=fix, evidence=evidence or {}))

    @property
    def n_pass(self) -> int:
        return sum(1 for r in self.results if r.status == "PASS")

    @property
    def n_warn(self) -> int:
        return sum(1 for r in self.results if r.status == "WARN")

    @property
    def n_fail(self) -> int:
        return sum(1 for r in self.results if r.status == "FAIL")

    @property
    def passed(self) -> bool:
        return self.n_fail == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "target": self.target,
            "passed": self.passed,
            "counts": {"pass": self.n_pass, "warn": self.n_warn, "fail": self.n_fail},
            "checks": [
                {
                    "code": r.code,
                    "status": r.status,
                    "summary": r.summary,
                    "fix": r.fix,
                    "evidence": r.evidence,
                }
                for r in self.results
            ],
        }

    def print_report(self) -> None:
        hdr = f"=== ANTI-REGRESSION GATE [{self.mode.upper()}] | {self.target} ==="
        print(hdr, flush=True)
        for r in self.results:
            tag = f"[{r.status}]"
            if r.status == "FAIL":
                print(f"  {tag} {r.code}: {r.summary}", flush=True)
                if r.fix:
                    print(f"         -> FIX: {r.fix}", flush=True)
            elif r.status == "WARN":
                print(f"  {tag} {r.code}: {r.summary}", flush=True)
                if r.fix:
                    print(f"         -> NOTE: {r.fix}", flush=True)
            else:
                print(f"  {tag} {r.code}: {r.summary}", flush=True)
        verdict = "PASS (EXIT 0)" if self.passed else f"BLOCKED — {self.n_fail} VIOLATION(S) (EXIT 1)"
        print(
            f"=== VERDICT: {verdict} | pass={self.n_pass} warn={self.n_warn} fail={self.n_fail} ===",
            flush=True,
        )


# =============================================================================
# AST Inspection Primitives (Comment- & Docstring-Immune)
# =============================================================================

def _parse_python(path: Path) -> Tuple[str, ast.Module]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    return src, tree


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts: List[str] = [fn.attr]
        cur = fn.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attr_chain(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _find_functions(tree: ast.AST, name: str) -> List[ast.FunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]


def _find_classes(tree: ast.AST, name: str) -> List[ast.ClassDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name]


def _find_method(cls_node: ast.ClassDef, name: str) -> Optional[ast.FunctionDef]:
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    return None


def _func_params(fn: ast.FunctionDef) -> Dict[str, Optional[ast.AST]]:
    """Map parameter name -> default AST node (or None if no default)."""
    pos_args = list(fn.args.posonlyargs) + list(fn.args.args)
    defaults = [None] * (len(pos_args) - len(fn.args.defaults)) + list(fn.args.defaults)
    out: Dict[str, Optional[ast.AST]] = {}
    for a, d in zip(pos_args, defaults):
        out[a.arg] = d
    for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        out[a.arg] = d
    return out


def _const_number(node: Optional[ast.AST]) -> Optional[float]:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_number(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_number(node.operand)
    return None


def _const_bool(node: Optional[ast.AST]) -> Optional[bool]:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return bool(node.value)
    return None


def _const_str(node: Optional[ast.AST]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _expr_contains_name(node: ast.AST, name: str) -> bool:
    return any(
        (isinstance(n, ast.Name) and n.id == name)
        or (isinstance(n, ast.Attribute) and n.attr == name)
        for n in ast.walk(node)
    )


def _calls_in(node: ast.AST, target_names: Iterable[str]) -> List[ast.Call]:
    tset = set(target_names)
    out: List[ast.Call] = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            cn = _call_name(n)
            tail = cn.split(".")[-1] if cn else ""
            if cn in tset or tail in tset:
                out.append(n)
    return out


def _get_kw(call: ast.Call, name: str) -> Optional[ast.AST]:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _find_z_const_cancellations(node: ast.AST) -> List[Tuple[int, str]]:
    """Detect B1-4 bug: multiplying loss/scale by `z_const_sqrt` (e.g. `* (z_const_sqrt / 2.6)` or `* z_const_sqrt`)."""
    bad: List[Tuple[int, str]] = []
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            for side in (n.left, n.right):
                if _expr_contains_name(side, "z_const_sqrt"):
                    # Legitimate case: `(2.6 * max(1.0, z_const_sqrt))` INSIDE a denominator of a Div.
                    # Check whether this Mult is ONLY multiplying a scalar constant with z_const_sqrt inside a denominator.
                    u = _unparse(n)
                    # If the *other* side is a numeric constant (like 2.6) and the Mult itself has NO loss/per_utt/scale/eff_w,
                    # check whether `n` is the right operand of an enclosing Div!
                    bad.append((getattr(n, "lineno", 0), u))
                    break
    # Filter out legitimate `(2.6 * max(1.0, z_const_sqrt))` denominators:
    # Build parent map to check if Mult sits strictly inside `Div.right`!
    parent_map: Dict[int, ast.AST] = {}
    for p in ast.walk(node):
        for ch in ast.iter_child_nodes(p):
            parent_map[id(ch)] = p

    filtered: List[Tuple[int, str]] = []
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            has_left = _expr_contains_name(n.left, "z_const_sqrt")
            has_right = _expr_contains_name(n.right, "z_const_sqrt")
            if not (has_left or has_right):
                continue
            # Check if `n` is inside the denominator of a `BinOp(Div)`
            cur: Optional[ast.AST] = n
            in_div_denom = False
            while cur is not None and id(cur) in parent_map:
                par = parent_map[id(cur)]
                if isinstance(par, ast.BinOp) and isinstance(par.op, ast.Div) and par.right is cur:
                    in_div_denom = True
                    break
                cur = par
            if in_div_denom:
                continue
            # Check if this is the dataset definition `z_const_sqrt = np.sum(w * np.sqrt(ns)) / ...` (doesn't reference z_const_sqrt on RHS)
            # Any remaining Mult involving `z_const_sqrt` outside a denominator is a cancellation bug!
            filtered.append((getattr(n, "lineno", 0), _unparse(n)))
    return filtered


def _find_z_const_in_div_denom(node: ast.AST) -> List[Tuple[int, str]]:
    hits: List[Tuple[int, str]] = []
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            if _expr_contains_name(n.right, "z_const_sqrt"):
                hits.append((getattr(n, "lineno", 0), _unparse(n)))
    return hits


def _detect_arch_from_script(script_path: Path, src: str, tree: ast.Module) -> str:
    name = script_path.name.lower()
    if "mwer" in name or _find_classes(tree, "SylEquivMWERLoss"):
        return "mwer"
    if "3b" in name or _find_classes(tree, "BF16LoRALinear") or "omniasr-ctc-3b" in src.lower():
        return "3b"
    if "qwen3" in name or _find_classes(tree, "CollateQwen3AuT") or "qwen3-asr" in src.lower():
        return "qwen3"
    return "w2vbert"


def _find_repo_root(hint: Path) -> Path:
    cur = hint.resolve()
    if cur.is_file():
        cur = cur.parent
    for _ in range(6):
        if (cur / "vocab.json").is_file() or ((cur / "src").is_dir() and (cur / "data").is_dir()):
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return hint.resolve().parent


# =============================================================================
# MODE 1: pre-train
# =============================================================================

def _check_pre_train_w2vbert(script_path: Path, src: str, tree: ast.Module, rep: GateReporter) -> None:
    # 1. B1-4: NO `* (z_const_sqrt / 2.6)` cancellation; z_const_sqrt must be in denominator
    cancels = _find_z_const_cancellations(tree)
    div_hits = _find_z_const_in_div_denom(tree)
    if cancels:
        rep.add_fail(
            "W2V_NO_Z_CONST_CANCEL",
            f"Found B1-4 z_const_sqrt cancellation multiplication(s): {cancels[:3]}",
            "Divide CTC scale by `max(1.0, z_const_sqrt)` and `/ 2.6`; NEVER multiply back by `(z_const_sqrt / 2.6)`!",
            {"cancellations": cancels},
        )
    elif not div_hits:
        rep.add_fail(
            "W2V_NO_Z_CONST_CANCEL",
            "Missing `z_const_sqrt` denominator normalization in `metric_sqrt_loss` CTC scaling!",
            "Compute `scale = (per_utt / n_syl.float().clamp(min=1.0).sqrt()) / max(1.0, z_const_sqrt)` and divide by `2.6`.",
        )
    else:
        rep.add_pass(
            "W2V_NO_Z_CONST_CANCEL",
            f"z_const_sqrt strictly in denominator (0 cancellations; L{div_hits[0][0]}: {div_hits[0][1][:90]})",
            {"div_hits": div_hits[:3]},
        )

    # 2. B2-1: Epoch-constant `const_ctc_w` and `const_all_w` normalization
    assigned_names: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigned_names.add(t.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            assigned_names.add(n.target.id)

    has_const_ctc = "const_ctc_w" in assigned_names
    has_const_all = "const_all_w" in assigned_names
    ctc_calls_with_const = [
        c for c in _calls_in(tree, ["_compute_atomic_ctc"])
        if _get_kw(c, "w_denom") is not None and _expr_contains_name(_get_kw(c, "w_denom"), "const_ctc_w")
    ]
    cr_calls_with_const = [
        c for c in _calls_in(tree, ["_compute_cr_kl"])
        if _get_kw(c, "w_denom") is not None and _expr_contains_name(_get_kw(c, "w_denom"), "const_all_w")
    ]
    ctc_fns = _find_functions(tree, "_compute_atomic_ctc")
    ctc_has_w_denom = any("w_denom" in _func_params(fn) for fn in ctc_fns)
    if not (has_const_ctc and has_const_all and ctc_has_w_denom and ctc_calls_with_const and cr_calls_with_const):
        rep.add_fail(
            "W2V_EPOCH_CONST_WEIGHT_NORM",
            (
                f"Epoch-constant weight norm incomplete: const_ctc_w={has_const_ctc}, const_all_w={has_const_all}, "
                f"_compute_atomic_ctc.w_denom={ctc_has_w_denom}, ctc_calls={len(ctc_calls_with_const)}, cr_calls={len(cr_calls_with_const)}"
            ),
            "Compute epoch-constant `const_ctc_w` and `const_all_w` before batch loop and pass `w_denom=const_ctc_w` / `w_denom=const_all_w` (never per-microbatch `eff_w.sum()`).",
        )
    else:
        rep.add_pass(
            "W2V_EPOCH_CONST_WEIGHT_NORM",
            f"const_ctc_w & const_all_w assigned and wired (ctc_calls={len(ctc_calls_with_const)}, cr_calls={len(cr_calls_with_const)})",
        )

    # 3. B3-3: Proper `chain_rule_sparse_kd_kl` (NO raw asymmetric `sparse_support_temp_scale` in KD)
    has_cr_kd_def = bool(_find_functions(tree, "chain_rule_sparse_kd_kl")) or any(
        isinstance(n, ast.ImportFrom) and any(a.name == "chain_rule_sparse_kd_kl" for a in n.names)
        for n in ast.walk(tree)
    )
    kd_fns = _find_functions(tree, "_compute_teacher_kd")
    kd_scope: ast.AST = kd_fns[0] if kd_fns else tree
    cr_kd_calls = _calls_in(kd_scope, ["chain_rule_sparse_kd_kl"])
    bad_old_kd_calls = _calls_in(kd_scope, ["sparse_support_temp_scale"])

    # Also check no outer `* (T_kd * T_kd)` or `* (T_kd ** 2)` on top of chain_rule_sparse_kd_kl inside _compute_teacher_kd
    outer_t2_mult = False
    for n in ast.walk(kd_scope):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            u = _unparse(n)
            if "T_kd * T_kd" in u or "T_kd ** 2" in u or "t_kd * t_kd" in u or "t_kd ** 2" in u:
                outer_t2_mult = True
                break

    if not has_cr_kd_def or not cr_kd_calls or bad_old_kd_calls or outer_t2_mult:
        rep.add_fail(
            "W2V_PROPER_SPARSE_KD",
            (
                f"Sparse-KD violation: def={has_cr_kd_def}, chain_rule_calls_in_kd={len(cr_kd_calls)}, "
                f"legacy_sparse_support_temp_scale_calls_in_kd={len(bad_old_kd_calls)}, outer_T2_mult={outer_t2_mult}"
            ),
            "Use `chain_rule_sparse_kd_kl(...)` inside `_compute_teacher_kd` with ZERO `sparse_support_temp_scale` calls and ZERO extra outer `T_kd**2`!",
        )
    else:
        rep.add_pass(
            "W2V_PROPER_SPARSE_KD",
            f"chain_rule_sparse_kd_kl defined & called in _compute_teacher_kd (L{cr_kd_calls[0].lineno}); 0 asymmetric sparse_support_temp_scale calls",
        )

    # 4. B1-5: Resume-safe EMA (`is_resume`)
    ema_classes = _find_classes(tree, "EMA")
    ema_ok = False
    ema_detail = "EMA class missing"
    if ema_classes:
        ema_cls = ema_classes[0]
        init_fn = _find_method(ema_cls, "__init__")
        step_fn = _find_method(ema_cls, "_step_decay") or _find_method(ema_cls, "update")
        has_init_arg = init_fn is not None and "is_resume" in _func_params(init_fn)
        has_step_arg = step_fn is not None and (
            "is_resume" in _func_params(step_fn) or _expr_contains_name(step_fn, "is_resume")
        )
        has_if_branch = step_fn is not None and any(
            isinstance(n, ast.If) and _expr_contains_name(n.test, "is_resume")
            for n in ast.walk(step_fn)
        )
        ema_inst_with_resume = [
            c for c in _calls_in(tree, ["EMA"])
            if _get_kw(c, "is_resume") is not None
        ]
        ema_ok = has_init_arg and has_step_arg and has_if_branch and bool(ema_inst_with_resume)
        ema_detail = (
            f"__init__.is_resume={has_init_arg}, step_branch={has_if_branch}, "
            f"instantiations_with_is_resume={len(ema_inst_with_resume)}"
        )
    if not ema_ok:
        rep.add_fail(
            "W2V_EMA_IS_RESUME",
            f"EMA lacks resume-safe warmup skip ({ema_detail})",
            "Add `is_resume: bool = False` to `EMA.__init__` and `EMA._step_decay` (return `decay` directly when `is_resume=True`) and pass `is_resume=bool(args.resume)`.",
        )
    else:
        rep.add_pass("W2V_EMA_IS_RESUME", f"EMA supports `is_resume` and is wired at instantiation ({ema_detail})")

    # 5. B1-6 / B3-4: 3-level `layerdrop = 0.0` on `ep_cr_off`
    found_levels: Set[str] = set()
    ep_cr_if_lines: List[int] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and _expr_contains_name(n.test, "ep_cr_off"):
            ep_cr_if_lines.append(getattr(n, "lineno", 0))
            for sub in ast.walk(n):
                if isinstance(sub, ast.Assign) and _const_number(sub.value) == 0.0:
                    for tgt in sub.targets:
                        ch = _attr_chain(tgt)
                        if ch.endswith(".layerdrop"):
                            found_levels.add(ch)
    req_levels = {
        "model.encoder.layerdrop",
        "model.encoder.config.layerdrop",
        "model.encoder.encoder.config.layerdrop",
    }
    missing_levels = sorted(req_levels - found_levels)
    if missing_levels:
        rep.add_fail(
            "W2V_LAYERDROP_3LEVEL_EP_CR_OFF",
            f"Missing 3-level layerdrop=0.0 in `if ep_cr_off:` block! Found={sorted(found_levels)}, Missing={missing_levels}",
            "Inside `if ep_cr_off:`, zero ALL 3: `model.encoder.layerdrop`, `model.encoder.config.layerdrop`, and `model.encoder.encoder.config.layerdrop`.",
        )
    else:
        rep.add_pass(
            "W2V_LAYERDROP_3LEVEL_EP_CR_OFF",
            f"All 3 layerdrop levels zeroed inside `if ep_cr_off:` (L{ep_cr_if_lines[0]})",
            {"levels": sorted(found_levels)},
        )

    # 6. B2-3: NO `300.0 / (0.5 * sr)` 8th-order bandpass
    butter_calls = _calls_in(tree, ["butter"])
    bad_bandpass: List[Tuple[int, str]] = []
    safe_bandpass: List[Tuple[int, str]] = []
    for c in butter_calls:
        order = _const_number(c.args[0]) if len(c.args) >= 1 else None
        wn_arg = c.args[1] if len(c.args) >= 2 else _get_kw(c, "Wn")
        btype_arg = _get_kw(c, "btype")
        btype_s = (_const_str(btype_arg) or "").lower()
        u = _unparse(c)
        low_hz: Optional[float] = None
        if isinstance(wn_arg, (ast.List, ast.Tuple)) and len(wn_arg.elts) >= 1:
            e0 = wn_arg.elts[0]
            if isinstance(e0, ast.BinOp) and isinstance(e0.op, ast.Div):
                low_hz = _const_number(e0.left)
            else:
                low_hz = _const_number(e0)
        is_bad = False
        if low_hz is not None and low_hz >= 150.0:
            is_bad = True
        if order is not None and order >= 4 and ("band" in btype_s or "high" in btype_s or low_hz is not None):
            is_bad = True
        if "300.0 / (0.5 * sr)" in u or "300 / (0.5 * sr)" in u:
            is_bad = True
        if is_bad:
            bad_bandpass.append((c.lineno, u))
        else:
            safe_bandpass.append((c.lineno, u))
    if bad_bandpass:
        rep.add_fail(
            "W2V_NO_300HZ_BANDPASS",
            f"Found destructive F0-killing bandpass call(s): {bad_bandpass}",
            "Replace 8th-order 300-3400Hz bandpass with F0-safe 2nd-order `butter(2, [70.0 / (0.5 * sr), 3400.0 / (0.5 * sr)], btype='band', output='sos')`.",
        )
    else:
        rep.add_pass(
            "W2V_NO_300HZ_BANDPASS",
            f"Zero destructive >=150Hz / >=4th-order bandpass filters ({len(safe_bandpass)} F0-safe butter calls verified)",
        )

    # 7. B1-1 / B2-7: Fixed-seed speaker-stratified `probe_df`
    probe_fn_defs = _find_functions(tree, "build_stratified_probe_df")
    probe_fn_ok = False
    probe_wired_ok = False
    if probe_fn_defs:
        pfn = probe_fn_defs[0]
        p_params = _func_params(pfn)
        has_seed_param = "seed" in p_params
        has_spk_strat = any(isinstance(n, ast.Constant) and n.value == "speaker_id" for n in ast.walk(pfn))
        probe_fn_ok = has_seed_param and has_spk_strat
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "probe_df" for t in n.targets):
                if isinstance(n.value, ast.Call) and _call_name(n.value).endswith("build_stratified_probe_df"):
                    seed_kw = _get_kw(n.value, "seed")
                    if seed_kw is not None and _const_number(seed_kw) is not None:
                        probe_wired_ok = True
    if not (probe_fn_ok and probe_wired_ok):
        rep.add_fail(
            "W2V_STRATIFIED_PROBE_DF",
            f"Fixed-seed stratified `probe_df` check failed (def_ok={probe_fn_ok}, wired_with_fixed_seed={probe_wired_ok})",
            "Define `build_stratified_probe_df(val_df, n_gen=200, n_rel=100, seed=42)` stratified by `speaker_id` and call it for `probe_df`.",
        )
    else:
        rep.add_pass(
            "W2V_STRATIFIED_PROBE_DF",
            f"`build_stratified_probe_df` (speaker_id stratified, fixed seed) defined & wired to `probe_df`",
        )

    # 8. B2-3: `tonal_physics.py` supports `fmax` & `voiced_median_only` AND trainer passes them
    tp_candidates = [
        script_path.resolve().parent / "tonal_physics.py",
        _find_repo_root(script_path) / "src" / "tonal_physics.py",
    ]
    tp_path = next((p for p in tp_candidates if p.is_file()), None)
    if tp_path is None:
        rep.add_fail(
            "W2V_TONAL_PHYSICS_FMAX_VOICED_MED",
            f"Could not locate `tonal_physics.py` alongside {script_path}",
            "Ensure `src/tonal_physics.py` with `fmax` and `voiced_median_only` exists next to the training script.",
        )
    else:
        _, tp_tree = _parse_python(tp_path)
        etp_fns = _find_functions(tp_tree, "extract_tonal_physics")
        if not etp_fns:
            rep.add_fail(
                "W2V_TONAL_PHYSICS_FMAX_VOICED_MED",
                f"`extract_tonal_physics` not found in {tp_path}",
                "Restore `extract_tonal_physics(..., fmax=480.0, voiced_median_only=False)` in `tonal_physics.py`.",
            )
        else:
            etp = etp_fns[0]
            etp_params = _func_params(etp)
            has_fmax = "fmax" in etp_params and _expr_contains_name(etp, "fmax")
            has_vmo = "voiced_median_only" in etp_params and any(
                isinstance(n, ast.If) and _expr_contains_name(n.test, "voiced_median_only")
                for n in ast.walk(etp)
            )
            trainer_calls = _calls_in(tree, ["extract_tonal_physics"])
            trainer_passes_fmax = any(_get_kw(c, "fmax") is not None for c in trainer_calls)
            trainer_passes_vmo = any(_get_kw(c, "voiced_median_only") is not None for c in trainer_calls)
            if not (has_fmax and has_vmo and trainer_passes_fmax and trainer_passes_vmo):
                rep.add_fail(
                    "W2V_TONAL_PHYSICS_FMAX_VOICED_MED",
                    (
                        f"tonal_physics mismatch: tp.fmax={has_fmax}, tp.voiced_median_only={has_vmo}, "
                        f"trainer_passes_fmax={trainer_passes_fmax}, trainer_passes_voiced_median_only={trainer_passes_vmo}"
                    ),
                    "Support `fmax` and `voiced_median_only` in `tonal_physics.extract_tonal_physics` and pass both from the dataset in `train_fongbe_ctc.py`.",
                )
            else:
                rep.add_pass(
                    "W2V_TONAL_PHYSICS_FMAX_VOICED_MED",
                    f"`tonal_physics.py` defines & uses `fmax` + `voiced_median_only`, and trainer passes both ({len(trainer_calls)} call sites)",
                )


def _check_pre_train_qwen3(script_path: Path, src: str, tree: ast.Module, rep: GateReporter) -> None:
    # Support checking `train_qwen3_aut_syl.py` directly OR a delegating launcher like `run_qwen3_w3_kaggle.py`
    trees_to_inspect: List[Tuple[str, ast.Module]] = [(script_path.name, tree)]
    delegates_to_core = any(
        isinstance(n, ast.ImportFrom) and (n.module or "").endswith("train_qwen3_aut_syl")
        for n in ast.walk(tree)
    )
    if delegates_to_core and script_path.name != "train_qwen3_aut_syl.py":
        core_cands = [
            script_path.resolve().parent / "train_qwen3_aut_syl.py",
            _find_repo_root(script_path) / "src" / "train_qwen3_aut_syl.py",
        ]
        core_p = next((p for p in core_cands if p.is_file()), None)
        if core_p is not None:
            _, core_tree = _parse_python(core_p)
            trees_to_inspect.append((core_p.name, core_tree))

    # 1. B4-1: `"conv_out"` in `PROTECT_KEYS`
    protect_found: Optional[Tuple[str, int, List[str]]] = None
    for fname, t in trees_to_inspect:
        for n in ast.walk(t):
            if isinstance(n, ast.Assign):
                if any(isinstance(tg, ast.Name) and tg.id == "PROTECT_KEYS" for tg in n.targets):
                    if isinstance(n.value, (ast.Tuple, ast.List, ast.Set)):
                        vals = [s for e in n.value.elts if (s := _const_str(e)) is not None]
                        protect_found = (fname, n.lineno, vals)
                        break
        if protect_found is not None:
            break

    if protect_found is None or "conv_out" not in protect_found[2]:
        rep.add_fail(
            "QWEN3_CONV_OUT_PROTECTED",
            f"`\"conv_out\"` missing from `PROTECT_KEYS` (found={protect_found})",
            "Add `\"conv_out\"` to `PROTECT_KEYS` in `export_qwen3_aut_onnx` so Qwen3 stem linear projection stays FP32!",
        )
    else:
        rep.add_pass(
            "QWEN3_CONV_OUT_PROTECTED",
            f"`\"conv_out\"` present in `PROTECT_KEYS` ({protect_found[0]}:L{protect_found[1]}, {len(protect_found[2])} keys)",
        )

    # 2. B4-1: Per-clip `_align_tonal_1d` inside `CollateQwen3AuT`
    collate_ok = False
    collate_detail = "CollateQwen3AuT not found"
    for fname, t in trees_to_inspect:
        cls_list = _find_classes(t, "CollateQwen3AuT")
        if cls_list:
            call_m = _find_method(cls_list[0], "__call__")
            if call_m is not None:
                align_calls = _calls_in(call_m, ["_align_tonal_1d"])
                has_loop = any(isinstance(n, ast.For) and _calls_in(n, ["_align_tonal_1d"]) for n in ast.walk(call_m))
                has_qwen_len = bool(_calls_in(call_m, ["qwen3_feat_out_len"]))
                collate_ok = bool(align_calls) and has_loop and has_qwen_len
                collate_detail = f"{fname}:L{cls_list[0].lineno} align_calls={len(align_calls)} in_loop={has_loop} qwen3_feat_out_len={has_qwen_len}"
            break

    if not collate_ok:
        rep.add_fail(
            "QWEN3_PER_CLIP_ALIGN_TONAL",
            f"Per-clip `_align_tonal_1d` missing in `CollateQwen3AuT` ({collate_detail})",
            "Align each clip's tonal features to `4 * qwen3_feat_out_len(mel_len_i)` via `_align_tonal_1d` BEFORE batch zero-padding (fixes B=1 vs B=2 F0 skew).",
        )
    else:
        rep.add_pass("QWEN3_PER_CLIP_ALIGN_TONAL", f"Per-clip `_align_tonal_1d` verified in `CollateQwen3AuT` ({collate_detail})")

    # 3. B3-3: `chain_rule_sparse_kd_kl` present & called (NO raw asymmetric `sparse_support_temp_scale` in KD loop)
    cr_kd_calls = _calls_in(tree, ["chain_rule_sparse_kd_kl"])
    # Check for calls to `sparse_support_temp_scale` inside training loop functions (ignore definition / self-test functions)
    bad_kd_calls: List[int] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and any(k in n.name.lower() for k in ("train", "worker", "run_stage", "ddp")):
            for c in _calls_in(n, ["sparse_support_temp_scale"]):
                bad_kd_calls.append(c.lineno)
    # Also check top-level/nested if any call in main training code passes `chain_rule_kd_fn=chain_rule_sparse_kd_kl`
    has_cr_kd_ref = bool(cr_kd_calls) or any(
        isinstance(n, ast.keyword) and _expr_contains_name(n.value, "chain_rule_sparse_kd_kl")
        for n in ast.walk(tree)
    )
    if not has_cr_kd_ref or bad_kd_calls:
        rep.add_fail(
            "QWEN3_PROPER_SPARSE_KD",
            f"Qwen3 Sparse-KD violation: chain_rule_refs={len(cr_kd_calls)} (wired={has_cr_kd_ref}), bad_sparse_support_temp_scale_lines={bad_kd_calls}",
            "Replace asymmetric `sparse_support_temp_scale` in the Qwen3 KD loop with `chain_rule_sparse_kd_kl` (and zero extra outer `T^2`).",
        )
    else:
        rep.add_pass(
            "QWEN3_PROPER_SPARSE_KD",
            f"`chain_rule_sparse_kd_kl` active in {script_path.name} (calls={len(cr_kd_calls)}, 0 legacy sparse_support_temp_scale KD calls)",
        )

    # 4. B3-H2: `sc_norm` AND `0.85 * sc_out_lens` (`max_ctc_fill_ratio`) guard
    has_sc_norm_def = False
    has_sc_norm_use = False
    has_fill_guard = False
    guard_detail = ""
    for fname, t in trees_to_inspect:
        for n in ast.walk(t):
            if isinstance(n, ast.Assign):
                for tg in n.targets:
                    if _attr_chain(tg) == "self.sc_norm":
                        if "LayerNorm" in _unparse(n.value):
                            has_sc_norm_def = True
            if isinstance(n, ast.Call) and _call_name(n) == "self.sc_norm":
                has_sc_norm_use = True
        sc_fns = _find_functions(t, "compute_sc_ctc_aux_loss")
        for sfn in sc_fns:
            params = _func_params(sfn)
            if "max_ctc_fill_ratio" in params:
                dval = _const_number(params["max_ctc_fill_ratio"])
                if dval is not None and 0.0 < dval <= 0.85:
                    # Confirm it is actually multiplied against `ol_all` / `sc_out_lens` / `sc_len` in body
                    for sub in ast.walk(sfn):
                        if isinstance(sub, ast.Compare):
                            u = _unparse(sub)
                            if "max_ctc_fill_ratio" in u and any(k in u for k in ("ol_all", "sc_out_lens", "sc_len")):
                                has_fill_guard = True
                                guard_detail = f"{fname}:L{sub.lineno} ({u})"
                                break
            if not has_fill_guard:
                for sub in ast.walk(sfn):
                    if isinstance(sub, ast.Compare):
                        u = _unparse(sub)
                        if "0.85" in u and any(k in u for k in ("ol_all", "sc_out_lens", "sc_len")):
                            has_fill_guard = True
                            guard_detail = f"{fname}:L{sub.lineno} ({u})"
                            break

    if not (has_sc_norm_def and has_sc_norm_use and has_fill_guard):
        rep.add_fail(
            "QWEN3_SC_NORM_AND_FILL_GUARD",
            f"SC-CTC safety incomplete: sc_norm_def={has_sc_norm_def}, sc_norm_use={has_sc_norm_use}, fill_guard_0.85={has_fill_guard}",
            "Add Pre-LN `self.sc_norm = nn.LayerNorm(self.d_model)` before `sc_head` AND guard `min_req_t <= 0.85 * sc_out_lens` (`max_ctc_fill_ratio=0.85`) in `compute_sc_ctc_aux_loss`.",
        )
    else:
        rep.add_pass(
            "QWEN3_SC_NORM_AND_FILL_GUARD",
            f"`sc_norm` LayerNorm defined & applied + 0.85 fill-ratio guard verified ({guard_detail})",
        )


def _check_pre_train_3b(
    script_path: Path,
    src: str,
    tree: ast.Module,
    launcher_path: Optional[Path],
    rep: GateReporter,
) -> None:
    # 1. Native BF16 return in `BF16LoRALinear.forward`
    lora_classes = _find_classes(tree, "BF16LoRALinear")
    bf16_ok = False
    bf16_detail = "BF16LoRALinear not found"
    if lora_classes:
        fwd = _find_method(lora_classes[0], "forward")
        if fwd is not None:
            has_autocast_guard = False
            for n in ast.walk(fwd):
                if isinstance(n, ast.If):
                    test_u = _unparse(n.test)
                    if ("_is_autocast_active" in test_u or "is_autocast_enabled" in test_u) and "bfloat16" in test_u:
                        # Must return `out` directly without `.to(x.dtype)` or `.float()`!
                        for sub in n.body:
                            if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Name) and sub.value.id == "out":
                                has_autocast_guard = True
                                bf16_detail = f"L{n.lineno}: `{test_u}` -> `return out` (native BF16)"
                                break
            bf16_ok = has_autocast_guard
            if not bf16_ok:
                bf16_detail = f"L{fwd.lineno}: missing autocast native-BF16 `return out` guard (FP32 cast leak!)"
    if not bf16_ok:
        rep.add_fail(
            "T3B_NATIVE_BF16_LORA",
            f"BF16LoRALinear.forward FP32 cast bug ({bf16_detail})",
            "Inside `BF16LoRALinear.forward`, add `if _is_autocast_active(x.device) and w_dt == torch.bfloat16: return out` so activations stay native BF16.",
        )
    else:
        rep.add_pass("T3B_NATIVE_BF16_LORA", f"BF16LoRALinear.forward returns native BF16 under autocast ({bf16_detail})")

    # 2. `drop_soft_kd_only=True` default & enforced
    drop_fn_ok = False
    drop_wired_ok = False
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            params = _func_params(fn)
            if "drop_soft_kd_only" in params:
                if _const_bool(params["drop_soft_kd_only"]) is True:
                    if any(isinstance(n, ast.If) and _expr_contains_name(n.test, "drop_soft_kd_only") for n in ast.walk(fn)):
                        drop_fn_ok = True
                        break
    for c in ast.walk(tree):
        if isinstance(c, ast.Call):
            kw = _get_kw(c, "drop_soft_kd_only")
            if kw is not None:
                # Must NOT be hardcoded False
                if _const_bool(kw) is not False:
                    drop_wired_ok = True
                    break
    if not (drop_fn_ok and drop_wired_ok):
        rep.add_fail(
            "T3B_DROP_SOFT_KD_ONLY",
            f"`drop_soft_kd_only=True` check failed (default_true_and_used={drop_fn_ok}, wired={drop_wired_ok})",
            "Default `drop_soft_kd_only: bool = True` in `load_training_dataframe` and filter out `soft_kd_only` clips when True.",
        )
    else:
        rep.add_pass("T3B_DROP_SOFT_KD_ONLY", "`drop_soft_kd_only=True` defaulted, filtered, and wired cleanly")

    # 3. `--no-latent-softmax-uncertain` CLI flag present & gated in loss
    has_cli_flag = False
    for c in _calls_in(tree, ["add_argument"]):
        if any(_const_str(a) == "--no-latent-softmax-uncertain" for a in c.args):
            act = _const_str(_get_kw(c, "action"))
            if act == "store_false":
                has_cli_flag = True
                break
    loss_fns = _find_functions(tree, "compute_tpu_fongbe_loss")
    loss_gates_lat = bool(
        loss_fns
        and "latent_softmax_uncertain" in _func_params(loss_fns[0])
        and any(isinstance(n, ast.If) and _expr_contains_name(n.test, "latent_softmax_uncertain") for n in ast.walk(loss_fns[0]))
    )
    if not (has_cli_flag and loss_gates_lat):
        rep.add_fail(
            "T3B_NO_LATENT_SOFTMAX_FLAG",
            f"`--no-latent-softmax-uncertain` incomplete (cli_flag={has_cli_flag}, loss_gated={loss_gates_lat})",
            "Add `--no-latent-softmax-uncertain` (`action='store_false'`, `dest='latent_softmax_uncertain'`) and gate `apply_latent_softmax_xla` in `compute_tpu_fongbe_loss`.",
        )
    else:
        rep.add_pass("T3B_NO_LATENT_SOFTMAX_FLAG", "`--no-latent-softmax-uncertain` flag & loss branch verified")

    # 4. `TrainableEMA` present & instantiated
    ema_cls = _find_classes(tree, "TrainableEMA")
    ema_inst = _calls_in(tree, ["TrainableEMA"])
    if not (ema_cls and ema_inst):
        rep.add_fail(
            "T3B_TRAINABLE_EMA",
            f"`TrainableEMA` missing or unused (class_def={bool(ema_cls)}, instantiations={len(ema_inst)})",
            "Define `class TrainableEMA` and instantiate it in `_tpu_worker` for trainable-only CPU FP32 EMA.",
        )
    else:
        rep.add_pass("T3B_TRAINABLE_EMA", f"`TrainableEMA` defined (L{ema_cls[0].lineno}) & instantiated (L{ema_inst[0].lineno})")

    # 5. `w_norm_denom` + non-canceled `z_const_sqrt`
    cancels = _find_z_const_cancellations(tree)
    div_hits = _find_z_const_in_div_denom(tree)
    has_w_norm_param = bool(loss_fns and "w_norm_denom" in _func_params(loss_fns[0]))
    w_norm_passed = any(
        _get_kw(c, "w_norm_denom") is not None
        for c in _calls_in(tree, ["compute_tpu_fongbe_loss", "_train_step_fn"])
    ) or any(
        isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "w_norm_denom" for t in n.targets)
        for n in ast.walk(tree)
    )
    if cancels or not div_hits or not (has_w_norm_param and w_norm_passed):
        rep.add_fail(
            "T3B_W_NORM_DENOM_AND_Z_CONST",
            (
                f"3B loss norm violation: z_const_cancellations={cancels}, z_const_div_hits={len(div_hits)}, "
                f"w_norm_denom_param={has_w_norm_param}, w_norm_denom_wired={w_norm_passed}"
            ),
            "Compute epoch-constant `w_norm_denom` and divide `scale` by `(2.6 * max(1.0, z_const_sqrt))` with ZERO cancellation multiplications!",
        )
    else:
        rep.add_pass(
            "T3B_W_NORM_DENOM_AND_Z_CONST",
            f"`w_norm_denom` wired + `z_const_sqrt` strictly in denominator (L{div_hits[0][0]}: {div_hits[0][1][:90]})",
        )

    # 6. `ensure_transformers5` (checked in launcher when provided; also check if launcher missing!)
    if launcher_path is not None and launcher_path.suffix.lower() == ".py":
        _, ltree = _parse_python(launcher_path)
        et5_defs = _find_functions(ltree, "ensure_transformers5")
        et5_calls = _calls_in(ltree, ["ensure_transformers5"])
        # Strictly verify `--no-latent-softmax-uncertain` is actually appended/extended into a CLI command in code (not docstring/markers!)
        has_no_lat_in_launcher = False
        for fn_node in ast.walk(ltree):
            if isinstance(fn_node, ast.FunctionDef) and fn_node.name in ("main", "run", "build_stage1_cmd", "build_cmd"):
                for sub in ast.walk(fn_node):
                    if isinstance(sub, (ast.List, ast.Tuple)):
                        if any(_const_str(elt) == "--no-latent-softmax-uncertain" for elt in sub.elts):
                            has_no_lat_in_launcher = True
                            break
                    elif isinstance(sub, ast.Call) and _call_name(sub).endswith((".append", ".extend")):
                        if any(isinstance(n, ast.Constant) and n.value == "--no-latent-softmax-uncertain" for n in ast.walk(sub)):
                            has_no_lat_in_launcher = True
                            break
                if has_no_lat_in_launcher:
                    break
        if not (et5_defs and et5_calls):
            rep.add_fail(
                "T3B_ENSURE_TRANSFORMERS5",
                f"`ensure_transformers5` missing or uncalled in launcher {launcher_path.name} (def={bool(et5_defs)}, calls={len(et5_calls)})",
                "Define `ensure_transformers5()` verifying `from transformers import OmniASRForCTC` with pinned torch/numpy constraints and call it unconditionally at startup.",
            )
        else:
            rep.add_pass(
                "T3B_ENSURE_TRANSFORMERS5",
                f"`ensure_transformers5` defined (L{et5_defs[0].lineno}) & called (L{et5_calls[0].lineno}) in {launcher_path.name}",
            )
        if not has_no_lat_in_launcher:
            rep.add_fail(
                "T3B_LAUNCHER_NO_LATENT_SOFTMAX",
                f"Launcher {launcher_path.name} does NOT pass `--no-latent-softmax-uncertain` when training on repaired uncertain CSV!",
                "Pass `--no-latent-softmax-uncertain` whenever `--uncertain-csv Train_uncertain_repaired_1b.csv` is used.",
            )
        else:
            rep.add_pass("T3B_LAUNCHER_NO_LATENT_SOFTMAX", f"Launcher {launcher_path.name} passes `--no-latent-softmax-uncertain`")
    else:
        rep.add_warn(
            "T3B_ENSURE_TRANSFORMERS5",
            "No `--launcher colab_run_3b_cuda.py` passed; skipped launcher `ensure_transformers5` & A100 batch checks.",
            "Pass `--launcher <path/to/colab_run_3b_cuda.py>` before launching 3B on Colab CUDA.",
        )


def _check_pre_train_mwer(script_path: Path, src: str, tree: ast.Module, rep: GateReporter) -> None:
    """AST anti-regression gate for Stage-3 SylEquiv-MWER (`train_sylequiv_mwer.py`) across B1-B6 + BF16."""
    # 1. B1-4: ZERO `z_const_sqrt` cancellation multiplications (incl. `self.z_const_sqrt`) + denominator present
    cancels = _find_z_const_cancellations(tree)
    div_hits = _find_z_const_in_div_denom(tree)
    if cancels:
        rep.add_fail(
            "MWER_NO_Z_CONST_CANCEL",
            f"Found B1-4 z_const_sqrt cancellation multiplication(s): {cancels[:4]}",
            "Divide auxiliary CTC/SC-CTC scale by `max(1.0, self.z_const_sqrt)` and `/ max(0.5, self.loss_norm_div)`; NEVER multiply back by `self.z_const_sqrt`!",
            {"cancellations": cancels},
        )
    elif not div_hits:
        rep.add_fail(
            "MWER_NO_Z_CONST_CANCEL",
            "Missing `z_const_sqrt` denominator normalization in SylEquivMWERLoss auxiliary CTC scaling!",
            "Compute `scale = (per_utt / ns_ok.sqrt()) / max(1.0, self.z_const_sqrt)` and divide by `loss_norm_div`.",
        )
    else:
        rep.add_pass(
            "MWER_NO_Z_CONST_CANCEL",
            f"z_const_sqrt strictly in denominator (0 cancellations; {len(div_hits)} div sites, L{div_hits[0][0]})",
        )

    # 2. B2-1: Epoch-constant `const_mwer_w` & `const_ctc_w` passed as `w_denom_mwer` / `w_denom_ctc`
    assigned_names: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigned_names.add(t.id)
    has_const_mwer = "const_mwer_w" in assigned_names
    has_const_ctc = "const_ctc_w" in assigned_names
    crit_calls_wired = [
        c for c in _calls_in(tree, ["criterion"])
        if _get_kw(c, "w_denom_mwer") is not None
        and _expr_contains_name(_get_kw(c, "w_denom_mwer"), "const_mwer_w")
        and _get_kw(c, "w_denom_ctc") is not None
        and _expr_contains_name(_get_kw(c, "w_denom_ctc"), "const_ctc_w")
    ]
    if not (has_const_mwer and has_const_ctc and crit_calls_wired):
        rep.add_fail(
            "MWER_EPOCH_CONST_WEIGHT_NORM",
            f"Epoch-constant weight norm incomplete: const_mwer_w={has_const_mwer}, const_ctc_w={has_const_ctc}, wired_calls={len(crit_calls_wired)}",
            "Compute epoch-constant `const_mwer_w` & `const_ctc_w` BEFORE DDP sharding and pass `w_denom_mwer=const_mwer_w, w_denom_ctc=const_ctc_w` into `criterion(...)`.",
        )
    else:
        rep.add_pass(
            "MWER_EPOCH_CONST_WEIGHT_NORM",
            f"const_mwer_w & const_ctc_w assigned and wired into criterion (L{crit_calls_wired[0].lineno})",
        )

    # 3. B1-5: Resume-safe EMA (`is_resume=True` on EVERY `EMA(...)` instantiation!)
    ema_calls = _calls_in(tree, ["EMA"])
    ema_bad = [c.lineno for c in ema_calls if _const_bool(_get_kw(c, "is_resume")) is not True]
    ret_calls = _calls_in(tree, ["EMA.estimate_init_retention", "estimate_init_retention"])
    ret_bad = [c.lineno for c in ret_calls if _const_bool(_get_kw(c, "is_resume")) is not True]
    if not ema_calls or ema_bad or ret_bad:
        rep.add_fail(
            "MWER_EMA_IS_RESUME",
            f"Stage-3 MWER EMA missing `is_resume=True` (ema_calls={len(ema_calls)}, bad_ema_lines={ema_bad}, bad_ret_lines={ret_bad})",
            "Pass `is_resume=True` to EVERY `EMA(...)` and `EMA.estimate_init_retention(...)` call (prevents Step-4 98.4% wipeout!).",
        )
    else:
        rep.add_pass(
            "MWER_EMA_IS_RESUME",
            f"All {len(ema_calls)} EMA instantiation(s) and {len(ret_calls)} retention check(s) enforce `is_resume=True`",
        )

    # 4. B1-6 / B3-4: 3-level `layerdrop` enforcement helper present & wired
    ld_fns = _find_functions(tree, "_enforce_3level_layerdrop")
    ld_calls = _calls_in(tree, ["_enforce_3level_layerdrop"])
    ld_attrs: Set[str] = set()
    for fn in ld_fns:
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign):
                for tg in sub.targets:
                    ch = _attr_chain(tg)
                    if ch.endswith(".layerdrop"):
                        ld_attrs.add(ch)
    if not (ld_fns and ld_calls and len(ld_attrs) >= 3):
        rep.add_fail(
            "MWER_LAYERDROP_3LEVEL",
            f"3-level layerdrop enforcement incomplete (fn={bool(ld_fns)}, calls={len(ld_calls)}, attrs={sorted(ld_attrs)})",
            "Define & call `_enforce_3level_layerdrop(model, float(layerdrop))` setting `enc.layerdrop`, `enc.config.layerdrop`, and `enc.encoder.config.layerdrop`.",
        )
    else:
        rep.add_pass(
            "MWER_LAYERDROP_3LEVEL",
            f"3-level layerdrop enforcement verified ({len(ld_calls)} call sites; attrs={sorted(ld_attrs)})",
        )

    # 5. B1-1 / B2-7: Fixed-seed speaker-stratified `build_stratified_probe_df` wired to `probe_df`
    probe_wired_ok = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "probe_df" for t in n.targets):
            if isinstance(n.value, ast.Call) and _call_name(n.value).endswith("build_stratified_probe_df"):
                seed_kw = _get_kw(n.value, "seed")
                if seed_kw is not None and _const_number(seed_kw) is not None:
                    probe_wired_ok = True
    if not probe_wired_ok:
        rep.add_fail(
            "MWER_STRATIFIED_PROBE_DF",
            "`probe_df` is NOT wired to fixed-seed `build_stratified_probe_df(..., seed=42)`!",
            "Import `build_stratified_probe_df` from `train_fongbe_ctc` and build `probe_df = build_stratified_probe_df(val_df, n_gen=200, n_rel=100, seed=42)`.",
        )
    else:
        rep.add_pass("MWER_STRATIFIED_PROBE_DF", "`probe_df` wired to fixed-seed speaker-stratified `build_stratified_probe_df`")

    # 6. B2-3: `augment_waveform(..., return_tonal_meta=True)` + `extract_tonal_physics(..., fmax=..., voiced_median_only=...)`
    aug_calls = _calls_in(tree, ["augment_waveform"])
    aug_ok = any(_const_bool(_get_kw(c, "return_tonal_meta")) is True for c in aug_calls)
    tp_calls = _calls_in(tree, ["extract_tonal_physics"])
    tp_ok = any(_get_kw(c, "fmax") is not None and _get_kw(c, "voiced_median_only") is not None for c in tp_calls)
    if not (aug_ok and tp_ok):
        rep.add_fail(
            "MWER_TONAL_PHYSICS_B23",
            f"B2-3 tonal physics/aug parity incomplete (return_tonal_meta={aug_ok}, extract_tonal_physics_fmax_vmo={tp_ok})",
            "Call `augment_waveform(..., return_tonal_meta=True)` and pass `fmax` + `voiced_median_only` to `extract_tonal_physics`.",
        )
    else:
        rep.add_pass("MWER_TONAL_PHYSICS_B23", "B2-3 clean `w_tonal` (`return_tonal_meta=True`) + `fmax` + `voiced_median_only` verified")

    # 7. B4-1 & B3-H2 (Qwen3 parity): per-clip `qwen3_feat_out_len` alignment, `sc_norm` applied, `max_ctc_fill_ratio <= 0.85`
    has_qwen_len = bool(_calls_in(tree, ["qwen3_feat_out_len"]))
    has_sc_norm = any(isinstance(n, ast.Attribute) and n.attr == "sc_norm" for n in ast.walk(tree))
    mwer_cls = _find_classes(tree, "SylEquivMWERLoss")
    fill_ok = False
    if mwer_cls:
        init_m = _find_method(mwer_cls[0], "__init__")
        if init_m is not None:
            fr_def = _const_number(_func_params(init_m).get("max_ctc_fill_ratio"))
            if fr_def is not None and 0.0 < fr_def <= 0.85:
                fill_ok = any(
                    isinstance(n, ast.Attribute) and n.attr == "max_ctc_fill_ratio"
                    for n in ast.walk(mwer_cls[0])
                )
    if not (has_qwen_len and has_sc_norm and fill_ok):
        rep.add_fail(
            "MWER_QWEN3_B41_B3H2",
            f"Qwen3 B4-1/B3-H2 parity incomplete: qwen3_feat_out_len={has_qwen_len}, sc_norm={has_sc_norm}, fill_085={fill_ok}",
            "Align Qwen3 tonal features per-clip with `4 * qwen3_feat_out_len`, apply `self.sc_norm`, and guard SC-CTC with `max_ctc_fill_ratio=0.85`.",
        )
    else:
        rep.add_pass("MWER_QWEN3_B41_B3H2", "Qwen3 B4-1 per-clip tonal alignment + B3-H2 `sc_norm` & `0.85` SC-CTC fill guard verified")

    # 8. A100 BF16 finite grad-norm guard inside `_run_optim_step`
    step_fns = _find_functions(tree, "_run_optim_step")
    bf16_guard_ok = bool(
        step_fns
        and any(
            isinstance(n, ast.If) and _expr_contains_name(n.test, "isfinite") and _expr_contains_name(n.test, "gnorm_v")
            for n in ast.walk(step_fns[0])
        )
    )
    if not bf16_guard_ok:
        rep.add_fail(
            "MWER_BF16_FINITE_GRAD_GUARD",
            "`_run_optim_step` missing `math.isfinite(gnorm_v)` skip guard before `scaler.step(optimizer)`!",
            "Check `if not math.isfinite(gnorm_v): optimizer.zero_grad(set_to_none=True); return gnorm_v, False` before stepping under BF16.",
        )
    else:
        rep.add_pass("MWER_BF16_FINITE_GRAD_GUARD", "BF16 finite grad-norm guard verified inside `_run_optim_step`")

    # 9. Canonical vocab_68 verification + zero Test/Val leakage guards
    has_v68_check = bool(_find_functions(tree, "_verify_canonical_atomic_vocab_68")) and bool(_calls_in(tree, ["_verify_canonical_atomic_vocab_68"]))
    has_test_guard = any(isinstance(n, ast.Constant) and n.value == "test_" for n in ast.walk(tree))
    if not (has_v68_check and has_test_guard):
        rep.add_fail(
            "MWER_VOCAB68_AND_ZERO_LEAK",
            f"Vocab-68 or zero-leakage guard missing (v68_check={has_v68_check}, test_id_guard={has_test_guard})",
            "Verify canonical 68-token atomic vocab MD5 and assert zero `test_*` IDs / train-val overlap.",
        )
    else:
        rep.add_pass("MWER_VOCAB68_AND_ZERO_LEAK", "Canonical 68-token atomic vocab MD5 check + hard zero-leakage guards verified")


def _check_launcher(launcher_path: Path, arch: str, rep: GateReporter) -> None:
    if not launcher_path.is_file():
        rep.add_fail("LAUNCHER_EXISTS", f"Launcher not found: {launcher_path}", "Provide a valid --launcher path.")
        return

    txt = launcher_path.read_text(encoding="utf-8", errors="replace")
    is_py = launcher_path.suffix.lower() == ".py"

    # A. Dead FiLM check: `--freeze-bottom-layers > 0` with `--use-tonal-physics` (without `--no-tonal-in-loop`)
    # Check both shell/bat command lines and Python arg builders
    if arch in ("w2vbert", "mwer"):
        # Check command lines in .bat/.ps1/.sh
        if not is_py:
            for ln_no, line in enumerate(txt.splitlines(), 1):
                if ("train_fongbe_ctc.py" in line or "train_sylequiv_mwer.py" in line) and "--no-tonal-in-loop" not in line:
                    m_fr = re.search(r"--freeze-bottom-layers\s+(\d+)", line)
                    if m_fr and int(m_fr.group(1)) > 0 and ("--use-tonal-physics" in line or "train_sylequiv_mwer.py" in line):
                        rep.add_fail(
                            "LAUNCHER_NO_DEAD_FILM_FREEZE",
                            f"{launcher_path.name}:L{ln_no} passes `--freeze-bottom-layers {m_fr.group(1)}` with in-loop tonal physics (freezes tonal_pre_l0.gate_alpha == 0.0 DEAD!)",
                            "Set `--freeze-bottom-layers 0` (with LLRD) so `tonal_pre_l0` & `tonal_mid` FiLMs actually train!",
                        )
        else:
            # Check Python launcher arg lists
            m_fr = re.findall(r'["\']--freeze-bottom-layers["\']\s*,\s*["\'](\d+)["\']', txt)
            bad_fr = [int(x) for x in m_fr if int(x) > 0]
            if bad_fr and ("--use-tonal-physics" in txt or arch == "mwer") and "--no-tonal-in-loop" not in txt:
                rep.add_fail(
                    "LAUNCHER_NO_DEAD_FILM_FREEZE",
                    f"{launcher_path.name} sets `--freeze-bottom-layers {bad_fr}` with in-loop tonal physics!",
                    "Set `--freeze-bottom-layers 0` when `tonal_pre_l0` in-loop FiLM is active.",
                )
            elif m_fr:
                rep.add_pass("LAUNCHER_NO_DEAD_FILM_FREEZE", f"{launcher_path.name} uses `--freeze-bottom-layers 0` (FiLMs unfrozen)")

    # B. Colab 3B A100 effective batch-seconds (>= 180s/step) & cosine step budget
    if is_py and ("BucketSpec" in txt or "colab_run_3b" in launcher_path.name.lower() or arch == "3b"):
        _, ltree = _parse_python(launcher_path)
        # Inspect A100-40GB bucket specs embedded in `build_cuda_patched_3b_script` (string literal) OR direct AST
        # Note: in colab_run_3b_cuda.py, the A100 buckets live in string constant `new_bkt` inside `build_cuda_patched_3b_script`!
        a100_block = ""
        m_a100 = re.search(r"elif\s+vram_gb\s*>=\s*35\.0\s*:(.*?)(?:else\s*:|print\()", txt, re.S)
        if m_a100:
            a100_block = m_a100.group(1)
        bsz_specs = re.findall(r"BucketSpec\s*\(\s*\d+\s*,\s*(\d+)\s*,[^)]*\bbsz_per_chip\s*=\s*(\d+)", a100_block)
        # Extract A100 grad_accum default (`4 if vram_gb >= 35.0`)
        m_ga = re.search(r"(\d+)\s+if\s+vram_gb\s*>=\s*35\.0", txt)
        a100_ga = int(m_ga.group(1)) if m_ga else None

        if bsz_specs and a100_ga is not None:
            # Typical clip fill inside each bucket is ~0.78 of max_sec (T * 0.02s); e.g. 448->8.96s*0.78=7.0s
            bucket_eff_secs: List[float] = []
            for t_str, b_str in bsz_specs:
                max_sec_b = int(t_str) * 0.02
                avg_sec_b = 0.78 * max_sec_b
                bucket_eff_secs.append(avg_sec_b * int(b_str) * a100_ga)
            mean_eff_sec = float(np.mean(bucket_eff_secs))
            min_eff_sec = float(np.min(bucket_eff_secs))
            if mean_eff_sec < 180.0 or min_eff_sec < 180.0:
                rep.add_fail(
                    "LAUNCHER_A100_BATCH_SEC",
                    (
                        f"A100 effective batch-seconds TOO LOW (halved batch bug!): "
                        f"buckets={bsz_specs}, grad_accum={a100_ga} -> per-bucket eff_sec={[round(x,1) for x in bucket_eff_secs]} "
                        f"(mean={mean_eff_sec:.1f}s, min={min_eff_sec:.1f}s < 180.0s/step!)"
                    ),
                    "Use A100-40GB buckets `[8, 6, 4, 3]` with `grad_accum=4` (or equivalent giving >= 180s/step on every bucket).",
                    {"buckets": bsz_specs, "grad_accum": a100_ga, "mean_eff_sec": round(mean_eff_sec, 1)},
                )
            else:
                rep.add_pass(
                    "LAUNCHER_A100_BATCH_SEC",
                    f"A100 effective batch-seconds PASS: buckets={[int(b) for _, b in bsz_specs]} x ga={a100_ga} -> mean={mean_eff_sec:.1f}s/step (min={min_eff_sec:.1f}s >= 180s)",
                    {"buckets": bsz_specs, "grad_accum": a100_ga, "mean_eff_sec": round(mean_eff_sec, 1)},
                )
        elif arch == "3b":
            rep.add_fail(
                "LAUNCHER_A100_BATCH_SEC",
                f"Could not verify A100 `BucketSpec` / `grad_accum` (>= 180s/step) in {launcher_path.name}!",
                "Explicitly configure A100 (`vram_gb >= 35.0`) `BucketSpec` with `bsz_per_chip=[8,6,4,3]` and `grad_accum=4`.",
            )

        # Cosine step budget vs time budget check for 3B Colab launcher
        cli_defaults: Dict[str, float] = {}
        for c in _calls_in(ltree, ["add_argument"]):
            if c.args:
                flag = _const_str(c.args[0]) or ""
                dval = _const_number(_get_kw(c, "default"))
                if flag.startswith("--") and dval is not None:
                    cli_defaults[flag] = dval

        s1_steps = cli_defaults.get("--stage1-max-steps")
        s1_budget = cli_defaults.get("--stage1-budget-min")
        s2_budget = cli_defaults.get("--stage2-budget-min")
        s2_epochs = cli_defaults.get("--stage2-epochs")
        if s1_steps is not None and s1_budget is not None:
            # Conservative A100-40GB 3B BF16 step time ~2.45s/step at effective batch ~236s/step
            est_s1_min = (s1_steps * 2.45) / 60.0
            if s1_steps <= 0:
                rep.add_fail(
                    "LAUNCHER_COSINE_BUDGET_S1",
                    f"Stage-1 `--stage1-max-steps={s1_steps}` is unbounded inside `{s1_budget} min` budget (cosine will NOT finish decay before timeout!)",
                    "Set `--stage1-max-steps` to fit cleanly inside `--stage1-budget-min` (e.g. 2600 steps ~= 106m <= 125m).",
                )
            elif est_s1_min > s1_budget * 1.05:
                rep.add_fail(
                    "LAUNCHER_COSINE_BUDGET_S1",
                    f"Stage-1 cosine steps ({int(s1_steps)} steps ~= {est_s1_min:.1f}m) EXCEED `--stage1-budget-min={s1_budget:.1f}m`!",
                    f"Lower `--stage1-max-steps` to <= {int(s1_budget * 60 / 2.45)} or raise `--stage1-budget-min` so cosine reaches 4% LR.",
                )
            else:
                rep.add_pass(
                    "LAUNCHER_COSINE_BUDGET_S1",
                    f"Stage-1 cosine budget fits: {int(s1_steps)} steps (~{est_s1_min:.1f}m) <= {s1_budget:.1f}m budget",
                )
        if s2_epochs is not None and s2_budget is not None:
            # 137h clean @ ~227s/step ~= 2,175 steps/epoch * ~1.85s/step ~= 67m/epoch
            s2_steps = cli_defaults.get("--stage2-max-steps", 0.0)
            eff_s2_steps = s2_steps if s2_steps > 0 else (s2_epochs * 2175.0)
            est_s2_min = (eff_s2_steps * 1.85) / 60.0
            if est_s2_min > s2_budget * 1.05:
                rep.add_fail(
                    "LAUNCHER_COSINE_BUDGET_S2",
                    f"Stage-2 cosine schedule ({int(eff_s2_steps)} steps ~= {est_s2_min:.1f}m) EXCEEDS `--stage2-budget-min={s2_budget:.1f}m`!",
                    "Reduce `--stage2-epochs` / `--stage2-max-steps` or increase `--stage2-budget-min` so cosine completes cleanly.",
                )
            else:
                rep.add_pass(
                    "LAUNCHER_COSINE_BUDGET_S2",
                    f"Stage-2 cosine budget fits: {int(eff_s2_steps)} steps (~{est_s2_min:.1f}m) <= {s2_budget:.1f}m budget",
                )
        return

    # C. Generic CLI launcher batch-seconds & cosine budget check (`.bat`/`.ps1`/`.py` with `--max-batch-sec` & `--grad-accum`)
    is_a100 = "a100" in launcher_path.name.lower() or "a100" in txt.lower()
    if not is_py:
        checked_cmds = 0
        for ln_no, line in enumerate(txt.splitlines(), 1):
            m_bs = re.search(r"--max-batch-sec\s+([0-9.]+)", line)
            m_ga = re.search(r"--grad-accum\s+(\d+)", line)
            if m_bs and m_ga:
                checked_cmds += 1
                bs = float(m_bs.group(1))
                ga = int(m_ga.group(1))
                m_ng = re.search(r"--nproc[_-]per[_-]node[=\s]+(\d+)", line)
                ng = int(m_ng.group(1)) if m_ng else 1
                eff_sec = bs * ga * ng
                if is_a100 and eff_sec < 180.0:
                    rep.add_fail(
                        "LAUNCHER_A100_BATCH_SEC",
                        f"{launcher_path.name}:L{ln_no} effective batch-seconds = {eff_sec:.1f}s/step ({bs}s * ga={ga} * gpus={ng}) < 180s/step on A100!",
                        "Increase `--max-batch-sec` or `--grad-accum` so effective batch-seconds >= 180s/step.",
                    )
                else:
                    rep.add_pass(
                        "LAUNCHER_BATCH_SEC",
                        f"{launcher_path.name}:L{ln_no} effective batch-seconds = {eff_sec:.1f}s/step ({bs}s * ga={ga} * gpus={ng})",
                    )
        if checked_cmds == 0:
            rep.add_warn("LAUNCHER_BATCH_SEC", f"No `--max-batch-sec` + `--grad-accum` pair found in {launcher_path.name}")
    else:
        # Generic Python launcher (e.g. run_t2v3_kaggle_2xt4.py or run_qwen3_w3_kaggle.py)
        m_bs_list = [float(x) for x in re.findall(r'["\']--max-batch-sec["\']\s*,\s*["\']([0-9.]+)["\']', txt)]
        m_ga_list = [int(x) for x in re.findall(r'["\']--grad-accum["\']\s*,\s*["\'](\d+)["\']', txt)]
        n_gpus = 2 if ("2xt4" in launcher_path.name.lower() or "nproc_per_node=2" in txt or '"2"' in txt and "nproc_per_node" in txt) else 1
        if m_bs_list and m_ga_list:
            eff_vals = [b * g * n_gpus for b, g in zip(m_bs_list, m_ga_list)]
            min_eff = min(eff_vals)
            if is_a100 and min_eff < 180.0:
                rep.add_fail(
                    "LAUNCHER_A100_BATCH_SEC",
                    f"{launcher_path.name} effective batch-seconds min={min_eff:.1f}s/step < 180s/step!",
                    "Raise `--max-batch-sec` or `--grad-accum` so effective batch-seconds >= 180s/step.",
                )
            else:
                rep.add_pass(
                    "LAUNCHER_BATCH_SEC",
                    f"{launcher_path.name} static batch-seconds={eff_vals} (gpus={n_gpus})",
                )


def run_pre_train(args: argparse.Namespace, rep: GateReporter) -> None:
    script_path = Path(args.script)
    if not script_path.is_file():
        rep.add_fail("SCRIPT_EXISTS", f"Training script not found: {script_path}", "Pass a valid `--script <path>`.")
        return

    try:
        src, tree = _parse_python(script_path)
    except SyntaxError as exc:
        rep.add_fail("PYTHON_SYNTAX", f"SyntaxError in {script_path}: {exc}", "Fix syntax error before training.")
        return
    rep.add_pass("PYTHON_SYNTAX", f"AST parsed cleanly ({script_path.name}, {len(src.splitlines()):,} lines)")

    arch = (args.arch or "").strip().lower()
    if not arch:
        arch = _detect_arch_from_script(script_path, src, tree)
    rep.add_pass("ARCH_RESOLVED", f"Architecture gate profile = `{arch}`")

    # RSI Guard (2026-12-07 Team 10 02:02 ICT bug): reject top-level CUDA_VISIBLE_DEVICES=""
    # in GPU trainers or their same-dir imported helper modules (e.g., nbest_pool_utils.py).
    cuda_blind_hits: List[str] = []
    files_to_scan: List[Path] = [script_path]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            cand = script_path.resolve().parent / f"{node.module.split('.')[0]}.py"
            if cand.is_file() and cand not in files_to_scan:
                files_to_scan.append(cand)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                cand = script_path.resolve().parent / f"{alias.name.split('.')[0]}.py"
                if cand.is_file() and cand not in files_to_scan:
                    files_to_scan.append(cand)
    for fpath in files_to_scan:
        try:
            _, ftree = _parse_python(fpath)
        except Exception:
            continue
        for stmt in ftree.body:
            if isinstance(stmt, ast.If) and "__main__" in _unparse(stmt.test):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign):
                    for tg in sub.targets:
                        if "CUDA_VISIBLE_DEVICES" in _unparse(tg):
                            val = _const_str(sub.value)
                            if val is not None and val.strip() in ("", "-1"):
                                cuda_blind_hits.append(f"{fpath.name}:L{sub.lineno} ({_unparse(sub)})")
    if cuda_blind_hits:
        rep.add_fail(
            "PRE_TRAIN_NO_TOPLEVEL_CUDA_BLIND",
            f"Top-level CUDA-blinding assignment found: {cuda_blind_hits}",
            "Move `os.environ['CUDA_VISIBLE_DEVICES'] = ...` strictly inside `if __name__ == '__main__':` so GPU trainers importing helper modules stay CUDA-enabled.",
        )
    else:
        rep.add_pass(
            "PRE_TRAIN_NO_TOPLEVEL_CUDA_BLIND",
            f"Zero top-level CUDA-blinding assignments across {len(files_to_scan)} scanned module(s)",
        )

    launcher_path = Path(args.launcher) if args.launcher else None
    if arch == "w2vbert":
        _check_pre_train_w2vbert(script_path, src, tree, rep)
    elif arch == "qwen3":
        _check_pre_train_qwen3(script_path, src, tree, rep)
    elif arch == "3b":
        _check_pre_train_3b(script_path, src, tree, launcher_path, rep)
    elif arch == "mwer":
        _check_pre_train_mwer(script_path, src, tree, rep)
    else:
        rep.add_fail("ARCH_VALID", f"Unsupported --arch `{arch}`", "Use `--arch w2vbert`, `qwen3`, `3b`, or `mwer`.")
        return

    if launcher_path is not None:
        _check_launcher(launcher_path, arch, rep)


# =============================================================================
# MODE 2: pre-cache
# =============================================================================

def _ctc_nll_numpy(log_probs: np.ndarray, targets: Sequence[int], blank: int = 0) -> float:
    """Exact pure-NumPy CTC negative log-likelihood (fallback when PyTorch isn't installed)."""
    T, V = log_probs.shape
    L = len(targets)
    if L == 0:
        return 0.0
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = np.asarray(targets, dtype=np.int64)
    neg_inf = -1e30
    alpha = np.full(S, neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs[0, blank])
    alpha[1] = float(log_probs[0, ext[1]])
    idx = np.arange(S)
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != blank and ext[s] != ext[s - 2]:
            can_skip[s] = True
    for t in range(1, T):
        lp_t = log_probs[t].astype(np.float64)
        a_same = alpha
        a_prev = np.concatenate(([neg_inf], alpha[:-1]))
        a_skip = np.where(can_skip, np.concatenate(([neg_inf, neg_inf], alpha[:-2])), neg_inf)
        m = np.maximum(np.maximum(a_same, a_prev), a_skip)
        m_safe = np.where(m > neg_inf * 0.5, m, 0.0)
        s_exp = (
            np.exp(np.clip(a_same - m_safe, -700.0, 0.0))
            + np.exp(np.clip(a_prev - m_safe, -700.0, 0.0))
            + np.exp(np.clip(a_skip - m_safe, -700.0, 0.0))
        )
        alpha = np.where(m > neg_inf * 0.5, m_safe + np.log(np.maximum(s_exp, 1e-300)) + lp_t[ext], neg_inf)
    a_end = max(alpha[S - 1], alpha[S - 2])
    if a_end <= neg_inf * 0.5:
        return float("inf")
    log_p = a_end + math.log(
        math.exp(max(-700.0, alpha[S - 1] - a_end)) + math.exp(max(-700.0, alpha[S - 2] - a_end))
    )
    return float(-log_p)


def _normalize_to_log_probs(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    # Probe first 8 frames for log-sum-exp ~= 0
    probe = a[: min(8, len(a))]
    m = probe.max(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(probe - m).sum(axis=-1))
    if float(np.mean(np.abs(lse))) <= 0.05:
        return a
    m_all = a.max(axis=-1, keepdims=True)
    return a - (m_all + np.log(np.exp(a - m_all).sum(axis=-1, keepdims=True)))


def _eval_val_cache_npz(
    npz_path: Path,
    vocab: Dict[str, int],
    data_dir: Path,
    allow_subset: bool = False,
) -> Dict[str, Any]:
    src_dir = Path(__file__).resolve().parent
    for p in (str(src_dir), str(data_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from eval_cv import build_val_splits, evaluate_predictions  # noqa: E402
    from tonal_tokenizer import ctc_greedy_decode, encode_atomic  # noqa: E402

    try:
        import torch
        import torch.nn.functional as F
        use_torch = True
    except Exception:
        use_torch = False

    id_to_tok = [""] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[int(v)] = k

    val_gen, val_bib = build_val_splits(data_dir)
    expected_ids = set(val_gen["id"].astype(str).tolist()) | set(val_bib["id"].astype(str).tolist())
    gen_targets = {
        str(r["id"]): encode_atomic(str(r["transcription"] or ""), vocab)
        for _, r in val_gen.iterrows()
    }

    preds: Dict[str, str] = {}
    min_lp = 0.0
    p001_mins: List[float] = []
    tot_nll = 0.0
    tot_chars = 0
    n_gen_nll = 0
    n_nan_inf = 0
    bad_vocab_dim: List[Tuple[str, Tuple[int, ...]]] = []

    with np.load(str(npz_path), allow_pickle=False) as z:
        is_csr_top8 = ("top8_idx" in z.files and "clip_ids" in z.files and "blank_lp" in z.files)
        if is_csr_top8:
            clip_ids = [str(c) for c in z["clip_ids"]]
            frame_offsets = z["frame_offsets"]
            active_offsets = z["active_offsets"]
            blank_lp_all = z["blank_lp"]
            active_frames_all = z["active_frames"]
            top8_idx_all = z["top8_idx"]
            top8_val_all = z["top8_val"]
            vocab_size = EXPECTED_VOCAB_SIZE

            def _iter_clips():
                for idx_c, uid in enumerate(clip_ids):
                    f0, f1 = int(frame_offsets[idx_c]), int(frame_offsets[idx_c + 1])
                    a0, a1 = int(active_offsets[idx_c]), int(active_offsets[idx_c + 1])
                    blp = blank_lp_all[f0:f1].astype(np.float32)
                    af = active_frames_all[a0:a1]
                    ti = top8_idx_all[a0:a1]
                    tv = top8_val_all[a0:a1]
                    T = len(blp)
                    if not (np.all(np.isfinite(blp)) and (len(tv) == 0 or np.all(np.isfinite(tv)))):
                        yield uid, None
                        continue
                    p_b = np.exp(np.clip(blp, -40.0, 0.0))
                    rem_inact = np.maximum(1e-12, 1.0 - p_b) / float(max(1, vocab_size - 1))
                    lp_rec = np.broadcast_to(np.log(rem_inact)[:, None], (T, vocab_size)).copy().astype(np.float32)
                    lp_rec[:, 0] = blp
                    if len(af) > 0:
                        af32 = af.astype(np.int32)
                        v32 = tv.astype(np.float32)
                        K = ti.shape[1]
                        p_top = np.sum(np.exp(np.clip(v32, -40.0, 0.0)), axis=1)
                        rem_act = np.maximum(1e-12, 1.0 - p_b[af32] - p_top) / float(max(1, vocab_size - 1 - K))
                        lp_rec[af32, :] = np.log(rem_act)[:, None]
                        lp_rec[af32, 0] = blp[af32]
                        lp_rec[af32[:, None], ti.astype(np.int32)] = v32
                    yield uid, lp_rec
        else:
            keys = [k for k in z.files if not k.startswith("__")]

            def _iter_clips():
                for uid in keys:
                    yield uid, z[uid]

        for uid, raw in _iter_clips():
            if raw is None:
                n_nan_inf += 1
                continue
            if raw.ndim != 2 or raw.shape[1] != EXPECTED_VOCAB_SIZE:
                bad_vocab_dim.append((uid, tuple(int(x) for x in raw.shape)))
                continue
            if not np.all(np.isfinite(raw)):
                n_nan_inf += 1
                continue
            lp = _normalize_to_log_probs(raw) if not is_csr_top8 else raw
            cur_min = float(lp.min())
            if cur_min < min_lp:
                min_lp = cur_min
            p001_mins.append(cur_min)
            argmax = np.argmax(lp, axis=-1)
            preds[uid] = ctc_greedy_decode(argmax, id_to_tok, blank_id=0)

            tgt = gen_targets.get(uid)
            if tgt:
                T = lp.shape[0]
                n_rep = sum(1 for j in range(1, len(tgt)) if tgt[j] == tgt[j - 1])
                if T >= len(tgt) + n_rep:
                    if use_torch:
                        lp_t = torch.from_numpy(lp).unsqueeze(1)
                        tg_t = torch.tensor(tgt, dtype=torch.long)
                        nll = float(
                            F.ctc_loss(
                                lp_t, tg_t,
                                torch.tensor([T], dtype=torch.long),
                                torch.tensor([len(tgt)], dtype=torch.long),
                                blank=0, reduction="sum", zero_infinity=True,
                            ).item()
                        )
                    else:
                        nll = _ctc_nll_numpy(lp, tgt, blank=0)
                    if math.isfinite(nll) and nll >= 0.0:
                        tot_nll += nll
                        tot_chars += len(tgt)
                        n_gen_nll += 1

    missing_ids = sorted(expected_ids - set(preds.keys()))
    rep = evaluate_predictions(preds, data_dir=data_dir, syllabified=False)
    gen_nll_pc = (tot_nll / float(tot_chars)) if tot_chars > 0 else float("nan")
    return {
        "n_clips": len(preds),
        "expected_clips": len(expected_ids),
        "missing_count": len(missing_ids),
        "missing_sample": missing_ids[:5],
        "bad_vocab_dim": bad_vocab_dim[:5],
        "n_nan_inf": n_nan_inf,
        "comp": rep["composite_test_weighted"],
        "gen": rep["general"]["score"] if rep.get("general") else None,
        "gen_ter": rep["general"]["TER_conditional"] if rep.get("general") else None,
        "rel": rep["religious"]["score"] if rep.get("religious") else None,
        "min_lp": round(min_lp, 4),
        "p01_clip_min_lp": round(float(np.percentile(p001_mins, 1)), 4) if p001_mins else 0.0,
        "gen_nll_per_char": round(gen_nll_pc, 6) if math.isfinite(gen_nll_pc) else None,
        "n_gen_nll": n_gen_nll,
        "allow_subset": allow_subset,
    }


def _inspect_onnx_graph(onnx_path: Path, arch: str, rep: GateReporter) -> None:
    try:
        import onnx
        from onnx import numpy_helper
    except Exception as exc:
        rep.add_fail(
            "ONNX_LIB_AVAILABLE",
            f"Cannot import `onnx` to audit graph invariants: {exc}",
            "Run with the Fongbe venv containing `onnx` (`python`).",
        )
        return

    model = onnx.load(str(onnx_path), load_external_data=False)

    # 1. Qwen3 `conv_out` MUST NOT be quantized (`MatMulInteger` / `QLinearMatMul`)
    if arch == "qwen3":
        quant_conv_out: List[Tuple[str, str]] = []
        fp32_conv_out: List[Tuple[str, str]] = []
        for n in model.graph.node:
            name_hit = bool(n.name and _CONV_OUT_SEG_RE.search(n.name))
            in_hit = any(_CONV_OUT_SEG_RE.search(i) for i in n.input)
            if not (name_hit or in_hit):
                continue
            if n.op_type in _QUANTIZED_MATMUL_OPS:
                quant_conv_out.append((n.op_type, n.name))
            elif n.op_type in ("MatMul", "Gemm"):
                fp32_conv_out.append((n.op_type, n.name))
        if quant_conv_out:
            rep.add_fail(
                "ONNX_QWEN3_CONV_OUT_FP32",
                f"Qwen3 `conv_out` WAS QUANTIZED ({quant_conv_out[:5]}) — causes stem PTQ drift!",
                "Add `\"conv_out\"` to `PROTECT_KEYS` in `train_qwen3_aut_syl.py:export_qwen3_aut_onnx` and re-export ONNX.",
                {"quantized_conv_out_nodes": quant_conv_out},
            )
        else:
            rep.add_pass(
                "ONNX_QWEN3_CONV_OUT_FP32",
                f"Qwen3 `conv_out` protected in FP32 (0 quantized ops; fp32_nodes={len(fp32_conv_out)})",
            )

    # 2. ZERO dead `gate_alpha == 0.0` FiLMs exported!
    dead_gates: List[Tuple[str, float]] = []
    live_gates: List[Tuple[str, float]] = []
    for init in model.graph.initializer:
        if "gate_alpha" in init.name.lower():
            arr = numpy_helper.to_array(init)
            max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
            if max_abs < 1e-7:
                dead_gates.append((init.name, max_abs))
            else:
                live_gates.append((init.name, round(max_abs, 6)))
    for n in model.graph.node:
        if n.op_type == "Constant" and (
            "gate_alpha" in (n.name or "").lower()
            or any("gate_alpha" in o.lower() for o in n.output)
        ):
            for attr in n.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
                    lbl = n.name or (n.output[0] if n.output else "Constant")
                    if max_abs < 1e-7:
                        dead_gates.append((lbl, max_abs))
                    else:
                        live_gates.append((lbl, round(max_abs, 6)))
    if dead_gates:
        rep.add_fail(
            "ONNX_NO_DEAD_FILM_GATE",
            f"Exported dead zero-gate FiLM(s) with |gate_alpha| < 1e-7: {dead_gates}!",
            "Check `freeze_bottom_layers` during training (use `freeze=0`) AND skip exporting dead `|gate_alpha| < 1e-7` FiLMs in `export_qint8_pc_rr.py`.",
            {"dead_gates": dead_gates, "live_gates": live_gates},
        )
    else:
        rep.add_pass(
            "ONNX_NO_DEAD_FILM_GATE",
            f"Zero dead `gate_alpha == 0.0` FiLMs in ONNX graph (live_gates={live_gates})",
            {"live_gates": live_gates},
        )


def run_pre_cache(args: argparse.Namespace, rep: GateReporter) -> None:
    onnx_path = Path(args.onnx)
    if not onnx_path.is_file():
        rep.add_fail("ONNX_EXISTS", f"ONNX file not found: {onnx_path}", "Pass a valid `--onnx <path>`.")
        return

    arch = (args.arch or "").strip().lower()
    if not arch:
        nm = onnx_path.name.lower()
        if "qwen3" in nm:
            arch = "qwen3"
        elif "whetten" in nm:
            arch = "whetten"
        elif "fc_" in nm or "fastconformer" in nm:
            arch = "fc"
        else:
            arch = "w2vbert"

    # 1. ONNX size budget
    sz_bytes = onnx_path.stat().st_size
    sz_mb = sz_bytes / 1e6
    budget_mb = float(args.size_budget_mb) if args.size_budget_mb > 0 else ARCH_SIZE_BUDGET_MB.get(arch, 650.0)
    if sz_bytes > HARD_ZINDI_MAX_BYTES or sz_mb > budget_mb:
        rep.add_fail(
            "ONNX_SIZE_BUDGET",
            f"ONNX size {sz_mb:.2f} MB ({sz_bytes:,} B) exceeds {arch} budget {budget_mb:.1f} MB (hard cap 1000 MB)!",
            "Check quantization (`QInt8_pc_rr`) and ensure no unquantized giant layers or training aux heads were exported.",
            {"size_bytes": sz_bytes, "size_mb": round(sz_mb, 2), "budget_mb": budget_mb},
        )
    else:
        rep.add_pass(
            "ONNX_SIZE_BUDGET",
            f"{onnx_path.name} size={sz_mb:.2f} MB <= {budget_mb:.1f} MB ({arch} budget)",
            {"size_bytes": sz_bytes, "size_mb": round(sz_mb, 2), "budget_mb": budget_mb},
        )

    # 2. vocab.json MD5 == 5920aac9723560f5d89ead41b9284c0f
    repo_root = _find_repo_root(onnx_path)
    vocab_cands: List[Path] = []
    if args.vocab:
        vocab_cands.append(Path(args.vocab))
    vocab_cands.extend([
        onnx_path.resolve().parent / "vocab.json",
        repo_root / "vocab.json",
    ])
    vocab_path = next((p for p in vocab_cands if p.is_file()), None)
    vocab_dict: Optional[Dict[str, int]] = None
    if vocab_path is None:
        rep.add_fail(
            "VOCAB_MD5",
            f"Could not locate `vocab.json` (checked {[str(p) for p in vocab_cands]})",
            "Pass `--vocab <path/to/vocab.json>` matching canonical MD5 `5920aac9723560f5d89ead41b9284c0f`.",
        )
    else:
        raw_b = vocab_path.read_bytes()
        raw_md5 = hashlib.md5(raw_b).hexdigest()
        lf_md5 = hashlib.md5(raw_b.replace(b"\r\n", b"\n")).hexdigest()
        vocab_dict = json.loads(raw_b.decode("utf-8"))
        canon_md5 = hashlib.md5(json.dumps(vocab_dict, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if raw_md5 == EXPECTED_VOCAB_MD5:
            rep.add_pass(
                "VOCAB_MD5",
                f"{vocab_path} MD5 == `{raw_md5}` (exact LF match, {len(vocab_dict)} tokens)",
                {"path": str(vocab_path), "raw_md5": raw_md5, "n_tokens": len(vocab_dict)},
            )
        elif lf_md5 == EXPECTED_VOCAB_MD5 and canon_md5 == EXPECTED_VOCAB_CANON_MD5 and len(vocab_dict) == EXPECTED_VOCAB_SIZE:
            rep.add_pass(
                "VOCAB_MD5",
                f"{vocab_path} LF-normalized MD5 == `{lf_md5}` (Windows CRLF raw={raw_md5}, exact 68 atomic tokens)",
                {"path": str(vocab_path), "raw_md5": raw_md5, "lf_md5": lf_md5, "n_tokens": len(vocab_dict)},
            )
        else:
            rep.add_fail(
                "VOCAB_MD5",
                f"Vocab MD5 MISMATCH in {vocab_path}: raw={raw_md5}, lf={lf_md5}, n={len(vocab_dict)} (expected `{EXPECTED_VOCAB_MD5}`, n=68)!",
                "Replace with the canonical 68-token atomic `vocab.json` (MD5 `5920aac9723560f5d89ead41b9284c0f`) — vocab misalignment silently corrupts CTC decoding!",
                {"path": str(vocab_path), "raw_md5": raw_md5, "lf_md5": lf_md5},
            )

    # 3. meta.json `cos_gate_passed` & `cos_min >= 0.998`
    meta_path = Path(args.meta) if args.meta else onnx_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        rep.add_fail(
            "META_COS_GATE",
            f"Missing export metadata file `{meta_path}`!",
            "Export with `export_qint8_pc_rr.py` (or pass `--meta <path.meta.json>`) so cosine parity >= 0.998 is auditable.",
        )
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vr = meta.get("verify_report") or {}
        bench = meta.get("bench") or {}
        cos_gate_flag: Optional[bool] = None
        cos_min: Optional[float] = None

        if "cos_gate_passed" in vr:
            cos_gate_flag = bool(vr["cos_gate_passed"])
            cos_min = vr.get("cos_global_min")
            if cos_min is None:
                cos_min = vr.get("cos_frame_mean")
        elif "cos_ok" in vr or "q8_cos_min" in vr:
            cos_gate_flag = bool(vr.get("cos_ok", vr.get("passed", False)))
            cos_min = vr.get("q8_cos_min")
        elif isinstance(bench.get("ort_checks"), list) and bench["ort_checks"]:
            cvals = [float(x["cos"]) for x in bench["ort_checks"] if "cos" in x]
            if cvals:
                cos_min = min(cvals)
                cos_gate_flag = cos_min >= 0.998
        elif "cos_gate_passed" in meta and "cos_min" in meta:
            cos_gate_flag = bool(meta["cos_gate_passed"])
            cos_min = float(meta["cos_min"])

        if cos_min is None or cos_gate_flag is None:
            rep.add_fail(
                "META_COS_GATE",
                f"Could not extract `cos_gate_passed`/`cos_min` from {meta_path}!",
                "Ensure export meta.json records `verify_report.cos_gate_passed` + `cos_global_min` (or `bench.ort_checks`).",
            )
        elif (not cos_gate_flag) or float(cos_min) < 0.998:
            rep.add_fail(
                "META_COS_GATE",
                f"Cosine parity gate FAILED in {meta_path.name}: cos_gate_passed={cos_gate_flag}, cos_min={float(cos_min):.6f} < 0.998!",
                "Inspect quantized layers (`PROTECT_KEYS`), re-export with `QInt8_pc_rr`, and verify cos_min >= 0.998 before caching.",
                {"cos_gate_passed": cos_gate_flag, "cos_min": float(cos_min)},
            )
        else:
            rep.add_pass(
                "META_COS_GATE",
                f"{meta_path.name}: cos_gate_passed={cos_gate_flag}, cos_min={float(cos_min):.6f} >= 0.998",
                {"cos_gate_passed": cos_gate_flag, "cos_min": float(cos_min)},
            )

    # 4. ONNX Graph invariants (Qwen3 `conv_out` FP32 + zero dead `gate_alpha == 0.0` FiLMs)
    _inspect_onnx_graph(onnx_path, arch, rep)

    # 5. Val cache parity & calibration checks
    fp16_path = Path(args.fp16_val) if args.fp16_val else None
    int8_path = Path(args.int8_val) if args.int8_val else None
    prev_path = Path(args.prev_int8_val) if args.prev_int8_val else None

    if fp16_path is None and int8_path is None:
        rep.add_warn("VAL_CACHE_AUDIT", "No `--fp16-val` / `--int8-val` passed; skipped val drift & calibration audit.")
        return

    data_dir = Path(args.data_dir) if args.data_dir else (repo_root / "data")
    if vocab_dict is None:
        rep.add_fail("VAL_CACHE_AUDIT", "Cannot evaluate val caches without valid `vocab.json`.", "Fix `VOCAB_MD5` first.")
        return
    if not (data_dir / "Train_reliable.csv").is_file() or not (data_dir / "Train_religious.csv").is_file():
        rep.add_fail(
            "VAL_CACHE_DATA_DIR",
            f"Missing official validation CSVs in `{data_dir}`!",
            "Pass `--data-dir <path/to/data>` containing `Train_reliable.csv`, `Train_religious.csv`, `score.py`, `syllabify.py`.",
        )
        return

    fp16_stats = None
    int8_stats = None
    if fp16_path is not None:
        if not fp16_path.is_file():
            rep.add_fail("FP16_VAL_EXISTS", f"FP16 val cache not found: {fp16_path}", "Pass valid `--fp16-val <npz>`.")
        else:
            fp16_stats = _eval_val_cache_npz(fp16_path, vocab_dict, data_dir, allow_subset=args.allow_subset)
    if int8_path is not None:
        if not int8_path.is_file():
            rep.add_fail("INT8_VAL_EXISTS", f"INT8 val cache not found: {int8_path}", "Pass valid `--int8-val <npz>`.")
        else:
            int8_stats = _eval_val_cache_npz(int8_path, vocab_dict, data_dir, allow_subset=args.allow_subset)

    for lbl, st in (("FP16", fp16_stats), ("INT8", int8_stats)):
        if st is None:
            continue
        if st["n_nan_inf"] > 0 or st["bad_vocab_dim"]:
            rep.add_fail(
                f"{lbl}_VAL_INTEGRITY",
                f"{lbl} val cache corrupted: nan_inf_clips={st['n_nan_inf']}, bad_shape_clips={st['bad_vocab_dim']}",
                "Re-dump val logits and verify finite `(T, 68)` arrays.",
                st,
            )
        elif (not args.allow_subset) and st["missing_count"] > 0:
            rep.add_fail(
                f"{lbl}_VAL_COVERAGE",
                f"{lbl} val cache missing {st['missing_count']} / {st['expected_clips']} official val clips (sample={st['missing_sample']})",
                "Re-cache all 3,707 validation clips (2,396 GEN + 1,311 REL) before decoding.",
                st,
            )
        else:
            rep.add_pass(
                f"{lbl}_VAL_INTEGRITY",
                f"{lbl} val cache: {st['n_clips']}/{st['expected_clips']} clips | comp={st['comp']:.6f} (gen={st['gen']:.6f}, rel={st['rel']:.6f}) | min_lp={st['min_lp']:.2f} | GEN_NLL/ch={st['gen_nll_per_char']}",
                st,
            )

    # FP16 -> INT8 greedy composite drift
    if fp16_stats is not None and int8_stats is not None and fp16_stats["comp"] is not None and int8_stats["comp"] is not None:
        drift = float(int8_stats["comp"]) - float(fp16_stats["comp"])
        max_drift = float(args.max_drift) if args.max_drift > 0 else (0.0008 if arch == "qwen3" else 0.0005)
        if drift > max_drift:
            rep.add_fail(
                "VAL_PTQ_DRIFT",
                f"FP16->INT8 Val greedy composite drift = {drift:+.6f} EXCEEDS +{max_drift:.4f} (fp16={fp16_stats['comp']:.6f} -> int8={int8_stats['comp']:.6f})!",
                "Check `PROTECT_KEYS` (especially `conv_out`, `tonal_*`, `lm_head`) and verify ONNX frontend preprocessing matches PyTorch bit-for-bit.",
                {"fp16_comp": fp16_stats["comp"], "int8_comp": int8_stats["comp"], "drift": round(drift, 6), "max_drift": max_drift},
            )
        else:
            rep.add_pass(
                "VAL_PTQ_DRIFT",
                f"FP16->INT8 Val greedy composite drift = {drift:+.6f} <= +{max_drift:.4f} (fp16={fp16_stats['comp']:.6f} -> int8={int8_stats['comp']:.6f})",
                {"fp16_comp": fp16_stats["comp"], "int8_comp": int8_stats["comp"], "drift": round(drift, 6)},
            )

    # Logit calibration & over-sharpening check
    if int8_stats is not None:
        min_lp = float(int8_stats["min_lp"])
        if min_lp < float(args.min_lp_floor):
            rep.add_fail(
                "VAL_LOGIT_CALIBRATION_MIN_LP",
                f"INT8 logits OVER-SHARPENED: min_lp={min_lp:.2f} < {args.min_lp_floor:.1f} (causes CTC beam collapse & fusion dominance!)",
                "Check for B1-4 4.89x CTC inflation, B3-3 asymmetric KD overconfidence, or missing blank-entropy hinge; recalibrate temperature or retrain with fixed loss.",
                {"min_lp": min_lp, "p01_clip_min_lp": int8_stats["p01_clip_min_lp"], "floor": args.min_lp_floor},
            )
        else:
            rep.add_pass(
                "VAL_LOGIT_CALIBRATION_MIN_LP",
                f"INT8 logit range calibrated: min_lp={min_lp:.2f} >= {args.min_lp_floor:.1f} (p01_clip_min_lp={int8_stats['p01_clip_min_lp']:.2f})",
            )

        if prev_path is not None:
            if not prev_path.is_file():
                rep.add_fail("PREV_INT8_VAL_EXISTS", f"Previous INT8 val cache not found: {prev_path}", "Pass a valid `--prev-int8-val`.")
            else:
                prev_stats = _eval_val_cache_npz(prev_path, vocab_dict, data_dir, allow_subset=args.allow_subset)
                cur_nll = int8_stats.get("gen_nll_per_char")
                prv_nll = prev_stats.get("gen_nll_per_char")
                if cur_nll is not None and prv_nll is not None:
                    d_nll = float(cur_nll) - float(prv_nll)
                    if d_nll > float(args.max_nll_regression):
                        rep.add_fail(
                            "VAL_GEN_CTC_NLL_REGRESSION",
                            f"GEN CTC NLL/char REGRESSED vs previous cache: {cur_nll:.5f} vs prev {prv_nll:.5f} (delta={d_nll:+.5f} > +{args.max_nll_regression:.4f})!",
                            "Higher CTC NLL despite similar greedy WER signals over-sharpened/miscalibrated posteriors that hurt 3-family CTC fusion. Do NOT promote to Test cache!",
                            {"cur_gen_nll": cur_nll, "prev_gen_nll": prv_nll, "delta": round(d_nll, 6)},
                        )
                    else:
                        rep.add_pass(
                            "VAL_GEN_CTC_NLL_REGRESSION",
                            f"GEN CTC NLL/char non-regressed: {cur_nll:.5f} vs prev {prv_nll:.5f} (delta={d_nll:+.5f} <= +{args.max_nll_regression:.4f})",
                            {"cur_gen_nll": cur_nll, "prev_gen_nll": prv_nll, "delta": round(d_nll, 6)},
                        )


# =============================================================================
# MODE 3: pre-submit
# =============================================================================

def _load_recipe_any(path: Path) -> Tuple[Dict[str, Any], List[str], Dict[str, np.ndarray]]:
    """Load V5 recipe from EITHER `.npz` (production) OR `.json` (serialized/synthetic)."""
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        meta = dict(raw.get("meta", raw))
        fnames = [str(x) for x in raw.get("feature_names", meta.get("feature_names", []))]
        arrays: Dict[str, np.ndarray] = {}
        for k, v in raw.items():
            if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                arrays[k] = np.asarray(v, dtype=np.float64)
            elif isinstance(v, dict) and k in ("arrays", "feature_stats", "weights"):
                for ak, av in v.items():
                    if isinstance(av, list):
                        arrays[ak] = np.asarray(av, dtype=np.float64)
        return meta, fnames, arrays

    # Production `.npz`
    with np.load(str(path), allow_pickle=True) as z:
        meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}
        fnames = [str(x) for x in z["feature_names"].tolist()] if "feature_names" in z.files else []
        arrays = {}
        for k in z.files:
            if k in ("meta_json", "feature_names") or k.endswith("_meta_json"):
                continue
            arr = z[k]
            if np.issubdtype(arr.dtype, np.number):
                arrays[k] = np.asarray(arr, dtype=np.float64)
    return meta, fnames, arrays


def _extract_final_oof(report: Mapping[str, Any], meta: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    ab = report.get("ablation_table") or {}
    for k, v in ab.items():
        if isinstance(v, dict) and ("FINAL" in k.upper() or k.startswith("(e)")):
            return dict(v)
    if meta and isinstance(meta.get("oof_summary"), dict) and isinstance(meta["oof_summary"].get("final_oof"), dict):
        return dict(meta["oof_summary"]["final_oof"])
    if isinstance(report.get("final_oof"), dict):
        return dict(report["final_oof"])
    return None


def _extract_oracles(report: Mapping[str, Any], meta: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[int]]:
    ab = report.get("ablation_table") or {}
    o3 = None
    ofull = None
    max_k_from_key: Optional[int] = None
    for k, v in ab.items():
        if not isinstance(v, dict):
            continue
        ku = k.upper()
        if "ORACLE" in ku and "3-FAM" in ku:
            o3 = dict(v)
        elif "ORACLE" in ku and "FULL" in ku:
            ofull = dict(v)
            m = _MAX_K_RE.search(k)
            if m:
                max_k_from_key = int(m.group(1))
    if meta and isinstance(meta.get("oof_summary"), dict):
        os_d = meta["oof_summary"]
        if o3 is None and isinstance(os_d.get("oracle_3fam"), dict):
            o3 = dict(os_d["oracle_3fam"])
        if ofull is None and isinstance(os_d.get("oracle_full"), dict):
            ofull = dict(os_d["oracle_full"])
    return o3, ofull, max_k_from_key


def _extract_gamma_ctc(par: Any) -> Optional[float]:
    if isinstance(par, Mapping):
        for k in ("gamma_ctc", "gamma"):
            if k in par and par[k] is not None:
                return float(par[k])
        return None
    if isinstance(par, (list, tuple)):
        if len(par) >= 9:
            return float(par[8])
        if len(par) == 8:
            return float(par[7])
    return None


def _extract_sub_num(text: str) -> Optional[int]:
    m = _SUB_NUM_RE.search(text or "")
    return int(m.group(1)) if m else None


def _collect_calibrator_refs(
    report: Mapping[str, Any],
    meta: Mapping[str, Any],
    report_path: Path,
    csv_path: Path,
    explicit_calibrators: Sequence[str],
    pipeline_script: Optional[Path],
) -> List[Tuple[str, str]]:
    """Return list of `(source, calibrator_filename_or_path)` references."""
    refs: List[Tuple[str, str]] = []
    for c in explicit_calibrators:
        if c:
            refs.append(("--calibrator", str(c)))

    # Inspect report & recipe meta fields directly
    def _scan_dict(obj: Any, prefix: str) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                kl = str(k).lower()
                if isinstance(v, str) and ("calibrator" in kl or "rel_cal" in kl or "rel_hightone_calibrator" in v.lower()):
                    refs.append((f"{prefix}.{k}", v))
                elif isinstance(v, (Mapping, list)):
                    _scan_dict(v, f"{prefix}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                if isinstance(v, str) and "rel_hightone_calibrator" in v.lower():
                    refs.append((f"{prefix}[{idx}]", v))
                elif isinstance(v, (Mapping, list)):
                    _scan_dict(v, f"{prefix}[{idx}]")

    _scan_dict(report, "report")
    _scan_dict(meta, "recipe.meta")

    # Inspect explicit pipeline script or auto-discovered `run_<tag>*.bat` in repo root
    cand_scripts: List[Path] = []
    if pipeline_script is not None and pipeline_script.is_file():
        cand_scripts.append(pipeline_script)
    elif not refs:
        repo_root = _find_repo_root(report_path)
        tag = str(report.get("tag") or meta.get("tag") or "")
        sub_num = _extract_sub_num(tag) or _extract_sub_num(report_path.name) or _extract_sub_num(csv_path.name)
        stem_short = re.sub(r"_v\d+$", "", tag)
        patterns = []
        if tag:
            patterns.extend([f"run_{tag}*.bat", f"run_{stem_short}*.bat", f"run_{tag}*.ps1"])
        if sub_num is not None:
            patterns.extend([f"run_sub{sub_num}_*.bat", f"run_sub{sub_num}.bat"])
        seen_p: Set[Path] = set()
        for pat in patterns:
            for p in sorted(repo_root.glob(pat)):
                if p.is_file() and p not in seen_p:
                    # Prefer exact tag-substring match when multiple `run_sub10_*.bat` exist
                    if tag and stem_short and stem_short.lower() in p.name.lower():
                        cand_scripts.insert(0, p)
                    else:
                        cand_scripts.append(p)
                    seen_p.add(p)

    for sp in cand_scripts[:2]:
        try:
            stxt = sp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"--rel-calibrator-(?:cv|full)\s+([^\s\"']+)", stxt):
            refs.append((f"script:{sp.name}", m.group(1)))
        for m in re.finditer(r"(rel_hightone_calibrator[^\s\"']+\.json)", stxt, re.IGNORECASE):
            val = m.group(1)
            if not any(val in r[1] for r in refs):
                refs.append((f"script:{sp.name}", val))
        if refs:
            break

    return refs


def _check_phone_preservation(csv_rows: Dict[str, str], repo_root: Path) -> Tuple[int, int, List[str]]:
    """Verify ZERO French phone-number stripping across all 25 canonical phone Test clips."""
    src_dir = Path(__file__).resolve().parent
    strip_fn = None
    for p in (str(src_dir), str(repo_root / "src"), str(repo_root / "data")):
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)
    try:
        from fongbe_forensic_postproc import strip_french_phone_span_syl
        strip_fn = strip_french_phone_span_syl
    except Exception:
        strip_fn = None

    # Fallback French digit syllable regex if fongbe_forensic_postproc is unavailable
    fr_num_re = re.compile(
        r"\b(?:ze|ro|ɛn|dø|twa|ka|tr|sɛn|si|sɛ|wi|nɛ|di|on|du|trɛ|va|vɛn|tran|ka|ran|sɛn|kan|swa|san|ka|tr|vɛn)\d?\b",
        re.IGNORECASE,
    )

    preserved = 0
    missing_clips: List[str] = []
    for uid, stripped_len in CANONICAL_PHONE_CLIPS_STRIPPED_LEN.items():
        if uid not in csv_rows:
            missing_clips.append(f"{uid}(missing)")
            continue
        txt = csv_rows[uid]
        would_strip = bool(strip_fn is not None and strip_fn(txt) != txt)
        len_ok = len(txt.split()) >= (stripped_len + 4)
        regex_ok = len(fr_num_re.findall(txt)) >= 5 if strip_fn is None else False
        if would_strip or len_ok or regex_ok:
            preserved += 1
        else:
            missing_clips.append(f"{uid}(len={len(txt.split())}, stripped_base={stripped_len})")
    return preserved, len(CANONICAL_PHONE_CLIPS_STRIPPED_LEN), missing_clips


def run_pre_submit(args: argparse.Namespace, rep: GateReporter) -> None:
    report_path = Path(args.report)
    recipe_path = Path(args.recipe)
    csv_path = Path(args.csv)

    for code, p in (("REPORT_EXISTS", report_path), ("RECIPE_EXISTS", recipe_path), ("CSV_EXISTS", csv_path)):
        if not p.is_file():
            rep.add_fail(code, f"Required file not found: {p}", f"Provide a valid path for {code}.")
    if not (report_path.is_file() and recipe_path.is_file() and csv_path.is_file()):
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    meta, fnames, arrays = _load_recipe_any(recipe_path)
    repo_root = _find_repo_root(report_path)

    prev_report: Optional[Dict[str, Any]] = None
    prev_meta: Optional[Dict[str, Any]] = None
    if args.prev_report:
        prp = Path(args.prev_report)
        if not prp.is_file():
            rep.add_fail("PREV_REPORT_EXISTS", f"Previous report not found: {prp}", "Provide a valid `--prev-report`.")
            return
        prev_report = json.loads(prp.read_text(encoding="utf-8"))
    if args.prev_recipe:
        prcp = Path(args.prev_recipe)
        if not prcp.is_file():
            rep.add_fail("PREV_RECIPE_EXISTS", f"Previous recipe not found: {prcp}", "Provide a valid `--prev-recipe`.")
            return
        prev_meta, _, _ = _load_recipe_any(prcp)

    # -------------------------------------------------------------------------
    # (a) Feature normalization stats & array finiteness sanity
    # -------------------------------------------------------------------------
    nan_inf_hits: List[str] = []
    extreme_stats: List[Dict[str, Any]] = []
    for k, arr in sorted(arrays.items()):
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        if n_nan > 0 or n_inf > 0:
            nan_inf_hits.append(f"{k}(nan={n_nan},inf={n_inf})")
            continue
        if k.endswith("_std") and arr.ndim == 1:
            for idx in range(arr.shape[0]):
                v = float(arr[idx])
                if v > 1e4 or v <= 0.0:
                    fn = fnames[idx] if idx < len(fnames) else f"feat_{idx}"
                    extreme_stats.append({"array": k, "idx": idx, "feature": fn, "std": v})
        elif k.endswith("_mu") and arr.ndim == 1:
            for idx in range(arr.shape[0]):
                v = float(arr[idx])
                if abs(v) > 1e4:
                    fn = fnames[idx] if idx < len(fnames) else f"feat_{idx}"
                    extreme_stats.append({"array": k, "idx": idx, "feature": fn, "mu": v})

    if nan_inf_hits or extreme_stats:
        # Compact unique summary per feature, prioritizing gen_dir / rel_dir arrays first
        by_feat: Dict[str, List[Tuple[int, str]]] = {}
        for item in extreme_stats:
            fn = item["feature"]
            ak = item["array"]
            prio = 0 if ak in ("gen_dir_std", "rel_dir_std", "gen_dir_mu", "rel_dir_mu") else 1
            if "std" in item:
                by_feat.setdefault(fn, []).append((prio, f"{ak}={item['std']:.3g}"))
            else:
                by_feat.setdefault(fn, []).append((prio, f"{ak}={item['mu']:.3g}"))
        feat_desc = "; ".join(
            f"{fn}({', '.join(s for _, s in sorted(vals, key=lambda t: (t[0], t[1]))[:6])})"
            for fn, vals in list(by_feat.items())[:8]
        )
        rep.add_fail(
            "SUBMIT_FEATURE_STATS_SANITY",
            f"POISONED feature normalization stats in {recipe_path.name}! nan_inf={nan_inf_hits} | extreme(|mu|>1e4 or std>1e4): {feat_desc}",
            "Sanitize `-1e9` / missing sentinel scores (e.g. BiTone fallback -> `0.0` / median, NEVER `-1e9`!) before computing z-scores and `_gap_to_best_other`!",
            {"nan_inf": nan_inf_hits, "extreme_count": len(extreme_stats), "offending_features": list(by_feat.keys())},
        )
    else:
        rep.add_pass(
            "SUBMIT_FEATURE_STATS_SANITY",
            f"All {len(arrays)} recipe numeric arrays finite; 0 features with |mu|>1e4 or std>1e4 ({len(fnames)} features)",
        )

    # -------------------------------------------------------------------------
    # (b) Dead-feature check: `bt_crf_gap` collapse & `n_unks` check
    # -------------------------------------------------------------------------
    f_idx = {fn: i for i, fn in enumerate(fnames)}
    if "bt_crf_gap" in f_idx:
        bi = f_idx["bt_crf_gap"]
        bt_collapsed: List[str] = []
        bt_summary: Dict[str, Any] = {}
        for dom in ("gen", "rel"):
            for kind in ("dir", "res"):
                wk, sk, mk = f"{dom}_{kind}_w", f"{dom}_{kind}_std", f"{dom}_{kind}_mu"
                if wk in arrays and sk in arrays and bi < arrays[wk].shape[0]:
                    w_val = float(arrays[wk][bi])
                    s_val = float(arrays[sk][bi])
                    m_val = float(arrays[mk][bi]) if mk in arrays else 0.0
                    bt_summary[f"{dom}_{kind}"] = {"w": round(w_val, 6), "std": s_val, "mu": m_val}
                    if s_val > 1e4 or (abs(w_val) < 1e-3 and s_val > 100.0):
                        bt_collapsed.append(f"{dom}_{kind}(w={w_val:+.2e}, std={s_val:.3g}, mu={m_val:.3g})")
        # Also catch silent zero-weight when BiTone is enabled
        if (
            not bt_collapsed
            and bool(meta.get("has_bitone", True))
            and "gen_dir_w" in arrays
            and "gen_res_w" in arrays
            and abs(float(arrays["gen_dir_w"][bi])) < 1e-4
            and abs(float(arrays["gen_res_w"][bi])) < 1e-4
        ):
            bt_collapsed.append(
                f"gen_dead(dir_w={float(arrays['gen_dir_w'][bi]):+.2e}, res_w={float(arrays['gen_res_w'][bi]):+.2e})"
            )
        if bt_collapsed:
            rep.add_fail(
                "SUBMIT_BT_CRF_GAP_DEAD",
                f"`bt_crf_gap` silently COLLAPSED due to poisoned scale: {', '.join(bt_collapsed)}",
                "Fix BiTone `-1e9` sentinel poisoning in `decode_3fam_v5.py` / `bitone_acoustic_viterbi_v2.py` and refit reranker.",
                bt_summary,
            )
        else:
            rep.add_pass("SUBMIT_BT_CRF_GAP_DEAD", f"`bt_crf_gap` healthy & active: {bt_summary}", bt_summary)

    # `n_unks` check if present
    n_unks_dead: List[str] = []
    for uname in ("n_unks_raw", "n_unks_dmin"):
        if uname in f_idx:
            ui = f_idx[uname]
            all_dead = True
            for dom in ("gen", "rel"):
                mk, sk, wk = f"{dom}_dir_mu", f"{dom}_dir_std", f"{dom}_dir_w"
                if mk in arrays and sk in arrays and wk in arrays:
                    if not (abs(float(arrays[mk][ui])) < 1e-9 and abs(float(arrays[sk][ui]) - 1.0) < 1e-6 and abs(float(arrays[wk][ui])) < 1e-9):
                        all_dead = False
            if all_dead:
                n_unks_dead.append(uname)
    if n_unks_dead:
        if args.strict_n_unks:
            rep.add_fail(
                "SUBMIT_N_UNKS_HEALTH",
                f"Dead all-zero `n_unks` features in recipe: {n_unks_dead} (mu=0, std=1, w=0 on GEN & REL)",
                "Ensure `n_unks` is populated from the 5-gram/syllable LM scorer in `val-decode` and `test-decode`.",
            )
        else:
            rep.add_warn(
                "SUBMIT_N_UNKS_HEALTH",
                f"`n_unks` features are identically zero across GEN & REL: {n_unks_dead} (pass `--strict-n-unks` to hard-block)",
                "Verify `n_unks` extraction in `decode_3fam_v5.py` if UNK-rate signal is expected.",
            )
    elif "n_unks_raw" in f_idx or "n_unks_dmin" in f_idx:
        rep.add_pass("SUBMIT_N_UNKS_HEALTH", "`n_unks` features active & non-degenerate")

    # -------------------------------------------------------------------------
    # (c) Analytical fusion sanity: `gamma_ctc >= 0.85`
    # -------------------------------------------------------------------------
    par_gen = report.get("par_gen", meta.get("par_gen"))
    par_rel = report.get("par_rel", meta.get("par_rel"))
    gamma_gen = _extract_gamma_ctc(par_gen)
    gamma_rel = _extract_gamma_ctc(par_rel)
    recipe_gamma_gen = _extract_gamma_ctc(meta.get("par_gen"))
    if gamma_gen is None:
        rep.add_fail(
            "SUBMIT_GAMMA_CTC",
            f"Could not extract `gamma_ctc` from `par_gen` ({par_gen})!",
            "Ensure `par_gen` is recorded in report & recipe with `gamma_ctc >= 0.85`.",
        )
    elif recipe_gamma_gen is not None and abs(gamma_gen - recipe_gamma_gen) > 1e-6:
        rep.add_fail(
            "SUBMIT_GAMMA_CTC",
            f"Report/recipe MISMATCH on `gamma_ctc`: report={gamma_gen:.4f} vs recipe={recipe_gamma_gen:.4f}!",
            "Pass matching `v5_report_*.json` and `v5_recipe_*.npz` from the exact same `fit-rerank` run.",
        )
    elif gamma_gen < 0.85 or (gamma_rel is not None and gamma_rel < 0.85):
        rep.add_fail(
            "SUBMIT_GAMMA_CTC",
            f"Analytical fusion `gamma_ctc` TOO LOW: gamma_ctc_gen={gamma_gen:.3f}, gamma_ctc_rel={gamma_rel} (minimum required >= 0.85)!",
            "Raise `gamma_ctc` search floor to `>= 0.85` (blocks `gamma_ctc=0.50` base-logit poisoning of exact CTC posteriors!).",
            {"gamma_ctc_gen": gamma_gen, "gamma_ctc_rel": gamma_rel, "par_gen": par_gen},
        )
    else:
        rep.add_pass(
            "SUBMIT_GAMMA_CTC",
            f"Analytical fusion `gamma_ctc` healthy: gen={gamma_gen:.3f}, rel={gamma_rel} (>= 0.85)",
            {"gamma_ctc_gen": gamma_gen, "gamma_ctc_rel": gamma_rel},
        )

    # -------------------------------------------------------------------------
    # (d) Candidate pool sanity: `max_cands >= 28` AND `oracle_full <= oracle_3fam + 0.00005`
    # -------------------------------------------------------------------------
    o3, ofull, max_k_key = _extract_oracles(report, meta)
    max_cands = meta.get("max_cands") or meta.get("max_pool_k") or report.get("max_cands") or max_k_key
    if max_cands is None:
        rep.add_fail(
            "SUBMIT_MAX_CANDS",
            "Missing `max_cands` / `max_pool_k` in report & recipe!",
            "Record `max_cands >= 28` in V5 recipe metadata.",
        )
    elif int(max_cands) < 28:
        if args.allow_small_pool and args.allow_small_pool.strip():
            rep.add_warn(
                "SUBMIT_MAX_CANDS",
                f"`max_cands={int(max_cands)} < 28` overridden via `--allow-small-pool`: {args.allow_small_pool.strip()}",
            )
        else:
            rep.add_fail(
                "SUBMIT_MAX_CANDS",
                f"Candidate pool cap `max_cands={int(max_cands)} < 28` (causes oracle beam eviction when stitching/BiTone inject candidates!)",
                "Run `val-decode` and `test-decode` with `--max-cands 32` (>= 28) — or pass `--allow-small-pool '<reason>'` ONLY with explicit justification.",
                {"max_cands": int(max_cands)},
            )
    else:
        rep.add_pass("SUBMIT_MAX_CANDS", f"Candidate pool size `max_cands={int(max_cands)} >= 28`")

    if o3 is not None and ofull is not None and "comp" in o3 and "comp" in ofull:
        o3_c = float(o3["comp"])
        of_c = float(ofull["comp"])
        d_ora = of_c - o3_c
        if of_c > o3_c + 0.00005:
            rep.add_fail(
                "SUBMIT_ORACLE_POOL_EVICTION",
                f"Full pool ORACLE REGRESSED vs 3-Fam Beams: oracle_full={of_c:.6f} > oracle_3fam={o3_c:.6f} + 0.00005 (eviction loss={d_ora:+.6f})!",
                "Increase `--max-cands >= 32` and stop popping 3-Fam beam hypotheses when injecting BiTone/Span-MBR candidates!",
                {"oracle_3fam": o3_c, "oracle_full": of_c, "delta": round(d_ora, 6)},
            )
        else:
            rep.add_pass(
                "SUBMIT_ORACLE_POOL_EVICTION",
                f"Zero oracle eviction: oracle_full={of_c:.6f} <= oracle_3fam={o3_c:.6f} + 0.00005 (delta={d_ora:+.6f})",
                {"oracle_3fam": o3_c, "oracle_full": of_c, "delta": round(d_ora, 6)},
            )
    else:
        rep.add_fail(
            "SUBMIT_ORACLE_POOL_EVICTION",
            "Missing `ORACLE 3-Fam Beams` or `ORACLE Full Pool` entries in report ablation table!",
            "Ensure `fit-rerank` logs both `ORACLE 3-Fam Beams` and `ORACLE Full Pool` in `ablation_table`.",
        )

    # -------------------------------------------------------------------------
    # (e) REL anti-overfit guard: selector != listnet_direct, score_char_rel == True, in_sample vs oof < 0.00035
    # -------------------------------------------------------------------------
    rel_sel = report.get("rel_selector") or meta.get("rel_selector") or {}
    rel_method = str(rel_sel.get("method", "")).strip()
    if not rel_method or rel_method == "listnet_direct":
        rep.add_fail(
            "SUBMIT_REL_SELECTOR_ANCHORED",
            f"REL selector is unanchored `{rel_method or 'MISSING'}` (overfits 1,311-clip 1KI validation set!)",
            "Restrict REL selector candidates to anchored residual/blend selectors (`listnet_resid`, `blend_resid`, `v5_blend`, `analytical`), NEVER `listnet_direct`!",
            {"rel_selector": rel_sel},
        )
    else:
        rep.add_pass(
            "SUBMIT_REL_SELECTOR_ANCHORED",
            f"REL selector is anchored (`{rel_method}` + `{rel_sel.get('mode')}`, T={rel_sel.get('temp')})",
            {"rel_selector": rel_sel},
        )

    # `score_char_rel` check (explicit metadata + physical char-LM feature liveness in REL vs GEN!)
    explicit_scr = report.get("score_char_rel", meta.get("score_char_rel"))
    char_collapsed_ev: Dict[str, Any] = {}
    char_physically_dead = False
    char_both_dead = False
    if "cs_dmax" in f_idx and "gen_dir_mu" in arrays and "rel_dir_mu" in arrays and "gen_dir_std" in arrays and "rel_dir_std" in arrays:
        ci = f_idx["cs_dmax"]
        g_mu, r_mu = float(arrays["gen_dir_mu"][ci]), float(arrays["rel_dir_mu"][ci])
        g_sd, r_sd = float(arrays["gen_dir_std"][ci]), float(arrays["rel_dir_std"][ci])
        mu_ratio = abs(r_mu) / max(1e-6, abs(g_mu))
        sd_ratio = r_sd / max(1e-6, g_sd)
        char_collapsed_ev = {
            "cs_dmax_gen_mu": round(g_mu, 5),
            "cs_dmax_rel_mu": round(r_mu, 5),
            "mu_ratio": round(mu_ratio, 5),
            "cs_dmax_gen_std": round(g_sd, 5),
            "cs_dmax_rel_std": round(r_sd, 5),
            "sd_ratio": round(sd_ratio, 5),
        }
        if abs(g_mu) < 1e-6 and abs(r_mu) < 1e-6 and (abs(g_sd - 1.0) < 1e-6 or g_sd < 1e-6):
            char_physically_dead = True
            char_both_dead = True
        elif abs(g_mu) > 0.5 and mu_ratio < 0.05 and sd_ratio < 0.15:
            char_physically_dead = True

    if explicit_scr is False or char_physically_dead or explicit_scr is None:
        reason_parts = []
        if explicit_scr is False:
            reason_parts.append("metadata `score_char_rel=False`")
        elif explicit_scr is None:
            reason_parts.append("metadata `score_char_rel` missing (legacy False default)")
        if char_both_dead:
            reason_parts.append(
                f"BOTH GEN & REL char-LM `cs_dmax` are 100% DEAD/ZERO "
                f"(GEN mu={char_collapsed_ev['cs_dmax_gen_mu']}, std={char_collapsed_ev['cs_dmax_gen_std']}; "
                f"REL mu={char_collapsed_ev['cs_dmax_rel_mu']}, std={char_collapsed_ev['cs_dmax_rel_std']}) — "
                f"nonexistent `--chr-l2r`/`--chr-r2l`/`--chr-vocab` path in `val-decode`?!"
            )
        elif char_physically_dead:
            reason_parts.append(
                f"REL char-LM `cs_dmax` collapsed {1.0 / max(1e-9, char_collapsed_ev['mu_ratio']):.0f}x "
                f"(REL mu={char_collapsed_ev['cs_dmax_rel_mu']} vs GEN mu={char_collapsed_ev['cs_dmax_gen_mu']}, "
                f"REL std={char_collapsed_ev['cs_dmax_rel_std']} vs GEN std={char_collapsed_ev['cs_dmax_gen_std']})"
            )
        rep.add_fail(
            "SUBMIT_SCORE_CHAR_REL",
            f"`score_char_rel` / Char-LM check FAILED: {'; '.join(reason_parts)}!",
            "Verify `--chr-vocab`/`--chr-l2r`/`--chr-r2l` point to EXISTING files on disk AND set `--score-char-rel` (`score_char_rel=True`) in `val-decode` & `test-decode`.",
            {"explicit_score_char_rel": explicit_scr, "char_both_dead": char_both_dead, **char_collapsed_ev},
        )
    else:
        rep.add_pass(
            "SUBMIT_SCORE_CHAR_REL",
            f"`score_char_rel=True` verified in metadata & live REL char-LM stats ({char_collapsed_ev})",
            {"explicit_score_char_rel": explicit_scr, **char_collapsed_ev},
        )

    # In-sample vs OOF gap check (when reported)
    gap_checked = False
    for container_lbl, container in (("report", report), ("recipe.meta", meta)):
        if not isinstance(container, Mapping):
            continue
        for ins_k, oof_k in (
            ("in_sample_comp", "oof_comp"),
            ("in_sample", "oof"),
            ("rel_in_sample", "rel_oof"),
            ("train_comp", "oof_comp"),
        ):
            if ins_k in container and oof_k in container:
                v_in = container[ins_k]
                v_oof = container[oof_k]
                if isinstance(v_in, Mapping):
                    v_in = v_in.get("comp")
                if isinstance(v_oof, Mapping):
                    v_oof = v_oof.get("comp")
                if isinstance(v_in, (int, float)) and isinstance(v_oof, (int, float)):
                    gap_checked = True
                    gap = float(v_oof) - float(v_in)
                    if gap >= 0.00035:
                        rep.add_fail(
                            "SUBMIT_INSAMPLE_OOF_GAP",
                            f"Overfit gap in {container_lbl} (`{oof_k}` - `{ins_k}`) = {gap:+.6f} >= 0.00035 (in={v_in:.6f}, oof={v_oof:.6f})!",
                            "Increase regularization / restrict feature count / avoid unanchored direct rerankers.",
                            {"in_sample": v_in, "oof": v_oof, "gap": round(gap, 6)},
                        )
                    else:
                        rep.add_pass(
                            "SUBMIT_INSAMPLE_OOF_GAP",
                            f"In-sample vs OOF gap healthy: {gap:+.6f} < 0.00035 (in={v_in:.6f}, oof={v_oof:.6f})",
                        )
        if "in_sample_oof_gap" in container and isinstance(container["in_sample_oof_gap"], (int, float)):
            gap_checked = True
            gap = float(container["in_sample_oof_gap"])
            if gap >= 0.00035:
                rep.add_fail(
                    "SUBMIT_INSAMPLE_OOF_GAP",
                    f"Reported `in_sample_oof_gap` = {gap:+.6f} >= 0.00035!",
                    "Increase reranker regularization and re-check 5-fold OOF generalization.",
                )
            else:
                rep.add_pass("SUBMIT_INSAMPLE_OOF_GAP", f"Reported `in_sample_oof_gap` = {gap:+.6f} < 0.00035")

    # -------------------------------------------------------------------------
    # (f) Non-regression vs `--prev-report` + length-drift `dL_g` + stale calibrator
    # -------------------------------------------------------------------------
    cur_oof = _extract_final_oof(report, meta)
    if cur_oof is None:
        rep.add_fail(
            "SUBMIT_FINAL_OOF_PRESENT",
            "Missing `(e) FINAL ...` OOF winner metrics in report!",
            "Ensure `fit-rerank` writes the final OOF row into `ablation_table`.",
        )
    else:
        cur_comp = float(cur_oof["comp"])
        cur_gen = float(cur_oof["gen"])
        cur_gen_ter = float(cur_oof["gen_ter"])
        cur_dlg = float(cur_oof["dL_g"])

        # Absolute length-drift check (calibrated against Sub #11 live LB 0.070661 @ dL_g=+276
        # & Sub #12 experiment proving forced dL_g<=195 clamp hurt GEN +0.0005 while dL_g=+262 won -0.000399!)
        prev_abs_dlg: Optional[float] = None
        if prev_report is not None:
            _p_oof = _extract_final_oof(prev_report, prev_meta)
            if _p_oof is not None:
                prev_abs_dlg = abs(float(_p_oof["dL_g"]))
        if abs(cur_dlg) > 320.0:
            rep.add_fail(
                "SUBMIT_DL_G_ABS",
                f"GEN length bias `dL_g={cur_dlg:+.0f}` exceeds `|dL_g| <= 320` (severe >0.5% insertion/deletion runaway!)",
                "Fix length-prior / `gamma_ctc` / blank-entropy / over-sharpened acoustic logits before submitting.",
                {"dL_g": cur_dlg, "limit": 320},
            )
        elif abs(cur_dlg) > 200.0 and (prev_abs_dlg is None or abs(cur_dlg) > prev_abs_dlg):
            rep.add_warn(
                "SUBMIT_DL_G_ABS",
                f"GEN length bias `dL_g={cur_dlg:+.0f}` is elevated (200 < |dL_g| <= 320; prev={prev_abs_dlg}); verify non-regressing vs prev.",
                {"dL_g": cur_dlg, "prev_abs_dL_g": prev_abs_dlg},
            )
        else:
            rep.add_pass(
                "SUBMIT_DL_G_ABS",
                f"GEN length bias `dL_g={cur_dlg:+.0f}` healthy (<=320 & non-worse than prev {prev_abs_dlg})",
            )

        # RSI Guard (2026-12-07 Sub #12 Public LB +0.000373 regression):
        # Block nonlinear GEN selectors (`mlp_resid`, `blend_resid`, `v5_blend`) that beat linear `listnet_resid` by < 0.00030 OOF!
        gen_sel = report.get("gen_selector") or meta.get("gen_selector") or {}
        gen_method = str(gen_sel.get("method", "")).strip()
        gen_mode = str(gen_sel.get("mode", "")).strip()
        gen_temp = gen_sel.get("temp")
        ab_tbl = report.get("ablation_table") or meta.get("ablation_table") or {}
        lin_gen_rows: List[Tuple[float, str]] = []
        if isinstance(ab_tbl, Mapping):
            for ak, av in ab_tbl.items():
                if "listnet_resid" in str(ak).lower() and isinstance(av, Mapping) and "gen" in av:
                    try:
                        lin_gen_rows.append((float(av["gen"]), str(ak)))
                    except (TypeError, ValueError):
                        pass
        best_lin_gen: Optional[float] = None
        best_lin_key: Optional[str] = None
        if lin_gen_rows:
            lin_gen_rows.sort(key=lambda t: t[0])
            best_lin_gen, best_lin_key = lin_gen_rows[0]

        nonlinear_gen_methods = frozenset({"mlp_resid", "blend_resid", "v5_blend"})
        min_nonlin_gain = 0.00030
        if gen_method in nonlinear_gen_methods:
            nonlin_gen = cur_gen
            matched_nonlin_key: Optional[str] = None
            if isinstance(ab_tbl, Mapping):
                t_tag = f"t={gen_temp}" if gen_temp is not None else ""
                for ak, av in ab_tbl.items():
                    akl = str(ak).lower()
                    if (
                        gen_method in akl
                        and (not gen_mode or f"+ {gen_mode.lower()}" in akl)
                        and (not t_tag or t_tag in akl)
                        and isinstance(av, Mapping)
                        and "gen" in av
                    ):
                        nonlin_gen = float(av["gen"])
                        matched_nonlin_key = str(ak)
                        break
            if best_lin_gen is None:
                rep.add_fail(
                    "SUBMIT_NO_NONLINEAR_MICRO_OVERFIT",
                    f"Nonlinear GEN selector `{gen_method}` ({gen_mode}, T={gen_temp}) selected, but `ablation_table` has NO linear `listnet_resid` baseline to verify >= {min_nonlin_gain:.5f} OOF gain!",
                    "Log linear `listnet_resid` rows in `ablation_table` or lock GEN selector to linear `listnet_resid`.",
                    {"gen_selector": gen_sel, "nonlin_gen": nonlin_gen},
                )
            else:
                gain_vs_lin = best_lin_gen - nonlin_gen
                if gain_vs_lin < min_nonlin_gain - 1e-12:
                    rep.add_fail(
                        "SUBMIT_NO_NONLINEAR_MICRO_OVERFIT",
                        (
                            f"Sub #12 Val micro-overfit BLOCKED: nonlinear GEN selector `{gen_method}` "
                            f"({gen_mode}, T={gen_temp}, gen={nonlin_gen:.6f}) beat best linear `listnet_resid` "
                            f"(`{best_lin_key}`, gen={best_lin_gen:.6f}) by only {gain_vs_lin:+.6f} < {min_nonlin_gain:.5f} OOF!"
                        ),
                        (
                            "Lock linear `listnet_resid` for GEN unless a nonlinear selector clears >= 0.00030 OOF GEN gain "
                            "(Sub #12 `mlp_resid` -0.000087 Val micro-gain caused +0.000373 Public LB regression!)."
                        ),
                        {
                            "gen_selector": gen_sel,
                            "matched_nonlin_key": matched_nonlin_key,
                            "nonlin_gen": nonlin_gen,
                            "best_linear_key": best_lin_key,
                            "best_linear_gen": best_lin_gen,
                            "gain_vs_linear": round(gain_vs_lin, 6),
                            "min_required_gain": min_nonlin_gain,
                        },
                    )
                else:
                    rep.add_pass(
                        "SUBMIT_NO_NONLINEAR_MICRO_OVERFIT",
                        (
                            f"Nonlinear GEN selector `{gen_method}` clears >= {min_nonlin_gain:.5f} OOF bar vs linear `listnet_resid`: "
                            f"{nonlin_gen:.6f} vs {best_lin_gen:.6f} (gain={gain_vs_lin:+.6f})"
                        ),
                        {
                            "gen_selector": gen_sel,
                            "nonlin_gen": nonlin_gen,
                            "best_linear_key": best_lin_key,
                            "best_linear_gen": best_lin_gen,
                            "gain_vs_linear": round(gain_vs_lin, 6),
                        },
                    )
        else:
            rep.add_pass(
                "SUBMIT_NO_NONLINEAR_MICRO_OVERFIT",
                f"GEN selector is linear/anchored (`{gen_method or 'unknown'}` + `{gen_mode}`, T={gen_temp}) — immune to nonlinear Val micro-overfit",
                {"gen_selector": gen_sel, "best_linear_gen": best_lin_gen},
            )

        # RSI Guard (2026-12-07 Sub #12 Public LB +0.000373 regression): 15-param V5.1 `par_gen` `T_lm5_gen > 2.4` overfit check
        par_gen_vec = report.get("par_gen") or meta.get("par_gen")
        if isinstance(par_gen_vec, (list, tuple)) and len(par_gen_vec) >= 15:
            tlm5_gen_v = float(par_gen_vec[14])
            if tlm5_gen_v > 2.4 + 1e-12:
                allow_reason = str(getattr(args, "allow_high_tlm5_gen", "") or "").strip()
                if allow_reason:
                    rep.add_warn(
                        "SUBMIT_V51_GEN_TEMP_LOCK",
                        f"15-param V5.1 `par_gen` has elevated `T_lm5_gen={tlm5_gen_v:.2f} > 2.4` (overridden via `--allow-high-tlm5-gen`: {allow_reason})",
                        "Verify fold-stability and zero Public LB drift when decoupling `T_lm5_gen > 2.4`.",
                        {"par_gen_len": len(par_gen_vec), "T_lm5_gen": tlm5_gen_v, "limit": 2.4},
                    )
                else:
                    rep.add_fail(
                        "SUBMIT_V51_GEN_TEMP_LOCK",
                        f"15-param V5.1 `par_gen` overfit risk: `T_lm5_gen={tlm5_gen_v:.2f} > 2.4` (Sub #12 `T_lm5_gen=3.4` contributed to +0.000373 Public LB regression!)",
                        "Run `fit-rerank` with `--no-decoupled-temps` (12-param regularized V5) or cap `T_lm5_gen <= 2.4` (pass `--allow-high-tlm5-gen '<reason>'` ONLY if explicitly verified).",
                        {"par_gen_len": len(par_gen_vec), "T_lm5_gen": tlm5_gen_v, "limit": 2.4},
                    )
            else:
                rep.add_pass(
                    "SUBMIT_V51_GEN_TEMP_LOCK",
                    f"15-param V5.1 `par_gen` cleanly bounded: T_lm5_gen={tlm5_gen_v:.2f} (<= 2.4)",
                    {"par_gen_len": len(par_gen_vec), "T_lm5_gen": tlm5_gen_v},
                )
        else:
            n_pg = len(par_gen_vec) if isinstance(par_gen_vec, (list, tuple)) else 0
            rep.add_pass(
                "SUBMIT_V51_GEN_TEMP_LOCK",
                f"Regularized {n_pg}-param `par_gen` (no 15-param decoupled `T_lm5_gen > 2.4` overfit)",
                {"par_gen_len": n_pg},
            )

        # RSI Guard (2026-12-07 Sub #12 v1 03:24 ICT regression): V5.1 clean Bible REL must lock T_lm5_rel<=1.65 & beta_rel<=1.25
        par_rel_vec = report.get("par_rel") or meta.get("par_rel")
        if isinstance(par_rel_vec, (list, tuple)) and len(par_rel_vec) >= 15:
            beta_rel_v = float(par_rel_vec[10])
            tlm5_rel_v = float(par_rel_vec[14])
            if tlm5_rel_v > 1.65 or beta_rel_v > 1.25:
                rep.add_fail(
                    "SUBMIT_V51_REL_TEMP_LOCK",
                    f"V5.1 REL params unlocked/drifted: T_lm5_rel={tlm5_rel_v:.2f} (>1.65) or beta_rel={beta_rel_v:.2f} (>1.25) — caused +0.00076 REL regression on Sub #12 v1!",
                    "Lock `tlm_s1=(1.6,)` and `beta_grid=(1.20,)` on REL in `oracle_gap_v51_upgrades.py`.",
                    {"T_lm5_rel": tlm5_rel_v, "beta_rel": beta_rel_v},
                )
            else:
                rep.add_pass(
                    "SUBMIT_V51_REL_TEMP_LOCK",
                    f"V5.1 REL locked cleanly: T_lm5_rel={tlm5_rel_v:.2f} (<=1.65), beta_rel={beta_rel_v:.2f} (<=1.25)",
                )

        # RSI Guard (2026-12-08 REG-05 Sub #14 +6.94 bps LB regression):
        # 1. Block `z_ctc_alpha > 0.0` (Sub #14 `z_ctc_alpha=0.5` compressed M1's real lead & triggered GEN deletion collapse!)
        z_ctc_g = float(par_gen_vec[11]) if (isinstance(par_gen_vec, (list, tuple)) and len(par_gen_vec) >= 12) else 0.0
        z_ctc_r = float(par_rel_vec[11]) if (isinstance(par_rel_vec, (list, tuple)) and len(par_rel_vec) >= 12) else 0.0
        if z_ctc_g > 0.0 + 1e-12 or z_ctc_r > 0.0 + 1e-12:
            rep.add_fail(
                "SUBMIT_REG05_NO_Z_CTC_ALPHA",
                f"REG-05 BLOCKED: `z_ctc_alpha` non-zero (gen={z_ctc_g:.2f}, rel={z_ctc_r:.2f} > 0.0) — Sub #14 `z_ctc_alpha=0.5` compressed M1 lead and caused GEN deletion collapse!",
                "Re-run `fit-rerank` with `--no-z-ctc-alpha` so `par_gen[11] == 0.0` and `par_rel[11] == 0.0`.",
                {"z_ctc_alpha_gen": z_ctc_g, "z_ctc_alpha_rel": z_ctc_r},
            )
        else:
            rep.add_pass(
                "SUBMIT_REG05_NO_Z_CTC_ALPHA",
                f"REG-05 `z_ctc_alpha` locked at 0.0 (gen={z_ctc_g:.2f}, rel={z_ctc_r:.2f})",
                {"z_ctc_alpha_gen": z_ctc_g, "z_ctc_alpha_rel": z_ctc_r},
            )

        # 2. Block non-`span_mbr` GEN selector (Sub #14 `mbr(T=0.8)` allowed vowel-stripped consonant-soup collapses!)
        if gen_mode != "span_mbr":
            rep.add_fail(
                "SUBMIT_REG05_GEN_SPAN_MBR",
                f"REG-05 BLOCKED: GEN selector mode is `{gen_mode or 'MISSING'}` != `span_mbr` (`{gen_method}`, T={gen_temp})!",
                "Re-run `fit-rerank` with `--lock-gen-span-mbr` so GEN strictly uses `listnet_resid` + `span_mbr`.",
                {"gen_selector": gen_sel},
            )
        else:
            rep.add_pass(
                "SUBMIT_REG05_GEN_SPAN_MBR",
                f"REG-05 GEN selector locked to `span_mbr` (`{gen_method}` + `span_mbr`, T={gen_temp})",
                {"gen_selector": gen_sel},
            )

        # 3. Block `argmax` REL selector (Sub #14 `argmax` flipped `test_002383` & `test_007493` under z=+7.42 outlier!)
        rel_mode = str(rel_sel.get("mode", "")).strip()
        if not rel_mode or rel_mode == "argmax":
            rep.add_fail(
                "SUBMIT_REG05_REL_NO_ARGMAX",
                f"REG-05 BLOCKED: REL selector mode is `{rel_mode or 'MISSING'}` (`argmax` is banned on REL — caused `test_002383`/`test_007493` flips!)",
                "Re-run `fit-rerank` with `--lock-rel-mbr` so REL uses `mbr` or `span_mbr`, NEVER `argmax`.",
                {"rel_selector": rel_sel},
            )
        else:
            rep.add_pass(
                "SUBMIT_REG05_REL_NO_ARGMAX",
                f"REG-05 REL selector uses MBR (`{rel_method}` + `{rel_mode}`, T={rel_sel.get('temp')}, never argmax)",
                {"rel_selector": rel_sel},
            )

        # 4. Block Clean_dL_g deletion collapse outside [-110, +80] (Sub #14 hit -132!)
        clean_dl_g: Optional[int] = None
        if cur_oof.get("clean_dL_g") is not None:
            clean_dl_g = int(cur_oof["clean_dL_g"])
        else:
            oof_json_p: Optional[Path] = Path(args.oof_json) if getattr(args, "oof_json", "") else None
            if oof_json_p is None:
                _guess_oof = report_path.parent / report_path.name.replace("v5_report_", "v5_oof_")
                if _guess_oof.is_file():
                    oof_json_p = _guess_oof
            tr_rel_csv = repo_root / "data" / "Train_reliable.csv"
            if oof_json_p is not None and oof_json_p.is_file() and tr_rel_csv.is_file():
                try:
                    import pandas as _pd
                    sys.path.insert(0, str(repo_root / "data"))
                    from syllabify import syllabify as _syl_fn
                    _oof_preds = json.loads(oof_json_p.read_text(encoding="utf-8"))
                    _df_rel = _pd.read_csv(tr_rel_csv)
                    _vg = _df_rel[_df_rel["recommended_validation"] == 1]
                    _vg_clean = _vg[~_vg["transcription"].fillna("").astype(str).str.contains(r"\d", regex=True)]
                    _dl_sum = 0
                    _n_hit = 0
                    for _, _rr in _vg_clean.iterrows():
                        _u = str(_rr["id"])
                        if _u in _oof_preds:
                            _rt = _syl_fn(str(_rr["transcription"] or "")).split()
                            _ht = str(_oof_preds[_u] or "").split()
                            _dl_sum += len(_ht) - len(_rt)
                            _n_hit += 1
                    if _n_hit >= 2000:
                        clean_dl_g = int(_dl_sum)
                except Exception:
                    clean_dl_g = None
        if clean_dl_g is None:
            rep.add_warn(
                "SUBMIT_REG05_CLEAN_DL_G",
                "Could not determine `clean_dL_g` (missing in report & no `--oof-json` found); pass `--oof-json` or use updated `decode_3fam_v5.py`.",
            )
        elif clean_dl_g < -110 or clean_dl_g > 80:
            rep.add_fail(
                "SUBMIT_REG05_CLEAN_DL_G",
                f"REG-05 BLOCKED: `Clean_dL_g={clean_dl_g:+d}` outside safe band `[-110, +80]` (Sub #14 deletion collapse hit `-132`!)",
                "Fix deletion bias (`--no-z-ctc-alpha`, `--lock-gen-span-mbr`, check `a_lm` / `beta_dom`) before submitting.",
                {"clean_dL_g": clean_dl_g, "min_allowed": -110, "max_allowed": 80},
            )
        else:
            rep.add_pass(
                "SUBMIT_REG05_CLEAN_DL_G",
                f"REG-05 `Clean_dL_g={clean_dl_g:+d}` cleanly inside `[-110, +80]` (zero deletion collapse)",
                {"clean_dL_g": clean_dl_g},
            )

        if prev_report is not None:
            prev_oof = _extract_final_oof(prev_report, prev_meta)
            if prev_oof is None:
                rep.add_fail("SUBMIT_PREV_OOF_PRESENT", "Could not extract final OOF row from `--prev-report`!", "Pass a valid V5 `--prev-report`.")
            else:
                prev_comp = float(prev_oof["comp"])
                prev_gen = float(prev_oof["gen"])
                prev_gen_ter = float(prev_oof["gen_ter"])
                prev_dlg = float(prev_oof["dL_g"])

                # 1. comp_oof < prev_comp_oof
                if not (cur_comp < prev_comp):
                    rep.add_fail(
                        "SUBMIT_NONREG_COMP",
                        f"Composite OOF did NOT beat previous: {cur_comp:.6f} >= prev {prev_comp:.6f} (delta={cur_comp - prev_comp:+.6f})!",
                        "Do NOT submit a worse/tied OOF candidate.",
                        {"cur": cur_comp, "prev": prev_comp, "delta": round(cur_comp - prev_comp, 6)},
                    )
                else:
                    rep.add_pass(
                        "SUBMIT_NONREG_COMP",
                        f"Composite OOF improved: {cur_comp:.6f} < prev {prev_comp:.6f} (delta={cur_comp - prev_comp:+.6f})",
                    )

                # 2. gen_oof <= prev_gen_oof + 0.0001
                if cur_gen > prev_gen + 0.0001:
                    rep.add_fail(
                        "SUBMIT_NONREG_GEN",
                        f"GEN OOF REGRESSED: {cur_gen:.6f} > prev {prev_gen:.6f} + 0.0001 (delta={cur_gen - prev_gen:+.6f})!",
                        "Inspect GEN-slice regression (67.84% of Test weight!) before submitting.",
                        {"cur": cur_gen, "prev": prev_gen, "delta": round(cur_gen - prev_gen, 6)},
                    )
                else:
                    rep.add_pass(
                        "SUBMIT_NONREG_GEN",
                        f"GEN OOF non-regressed: {cur_gen:.6f} vs prev {prev_gen:.6f} (delta={cur_gen - prev_gen:+.6f} <= +0.0001)",
                    )

                # 3. gen_cond_ter <= prev_gen_cond_ter + 0.0002
                d_ter = cur_gen_ter - prev_gen_ter
                if cur_gen_ter > prev_gen_ter + 0.0002 + 1e-12:
                    rep.add_fail(
                        "SUBMIT_NONREG_GEN_TER",
                        f"GEN cond_TER REGRESSED: {cur_gen_ter:.4f} > prev {prev_gen_ter:.4f} + 0.0002 (delta={d_ter:+.4f})!",
                        "Tone accuracy degraded on GEN (exact Sub #10 regression signature: +0.0005 GEN cond_TER!). Fix BiTone/tone calibration first.",
                        {"cur_gen_ter": cur_gen_ter, "prev_gen_ter": prev_gen_ter, "delta": round(d_ter, 6)},
                    )
                else:
                    rep.add_pass(
                        "SUBMIT_NONREG_GEN_TER",
                        f"GEN cond_TER non-regressed: {cur_gen_ter:.4f} vs prev {prev_gen_ter:.4f} (delta={d_ter:+.4f} <= +0.0002)",
                    )

                # 4. |dL_g| <= |prev_dL_g| + 40
                if abs(cur_dlg) > abs(prev_dlg) + 40.0:
                    rep.add_fail(
                        "SUBMIT_NONREG_DL_G",
                        f"GEN length drift `|dL_g|={abs(cur_dlg):.0f}` jumped by {abs(cur_dlg) - abs(prev_dlg):+.0f} > +40 vs prev `|dL_g|={abs(prev_dlg):.0f}` (cur={cur_dlg:+.0f}, prev={prev_dlg:+.0f})!",
                        "Severe length-bias shift vs previous submission (`dL_g=+264` vs `+122` in Sub #10!). Check `gamma_ctc` and over-sharpened CTC logits.",
                        {"cur_dL_g": cur_dlg, "prev_dL_g": prev_dlg},
                    )
                else:
                    rep.add_pass(
                        "SUBMIT_NONREG_DL_G",
                        f"GEN length drift delta OK: |dL_g|={abs(cur_dlg):.0f} <= |prev|({abs(prev_dlg):.0f}) + 40",
                    )

    # Stale calibrator check
    use_rel_cal = bool(meta.get("use_rel_calibrator", meta.get("use_rel_hightone_calibrator", bool(report.get("rel_calibrator")))))
    tag = str(report.get("tag") or meta.get("tag") or "")
    sub_num = _extract_sub_num(tag) or _extract_sub_num(report_path.name) or _extract_sub_num(csv_path.name)
    cal_refs = _collect_calibrator_refs(
        report=report,
        meta=meta,
        report_path=report_path,
        csv_path=csv_path,
        explicit_calibrators=args.calibrator or [],
        pipeline_script=Path(args.pipeline_script) if args.pipeline_script else None,
    )
    if use_rel_cal:
        stale_hits: List[str] = []
        for src_lbl, ref_str in cal_refs:
            cal_num = _extract_sub_num(Path(ref_str).name)
            is_sub8 = "sub8" in Path(ref_str).name.lower()
            if (sub_num is not None and cal_num is not None and cal_num <= sub_num - 2) or (
                is_sub8 and (sub_num is None or sub_num >= 10)
            ):
                stale_hits.append(f"{src_lbl} -> `{ref_str}` (cal=sub{cal_num}, target=sub{sub_num})")
        if stale_hits:
            rep.add_fail(
                "SUBMIT_STALE_CALIBRATOR",
                f"STALE RelHighToneCalibrator detected on Sub #{sub_num}: {'; '.join(stale_hits)}!",
                f"Refit `rel_hightone_calibrator.py` on the CURRENT Sub #{sub_num} val records (`rel_hightone_calibrator_sub{sub_num}_cv.json` / `_full.json`) — NEVER reuse stale `sub8` calibrator!",
                {"sub_num": sub_num, "stale_refs": stale_hits},
            )
        elif not cal_refs:
            if sub_num is not None and sub_num >= 10:
                rep.add_fail(
                    "SUBMIT_STALE_CALIBRATOR",
                    f"`use_rel_calibrator=True` on Sub #{sub_num}, but NO calibrator filename was recorded in report/recipe/pipeline!",
                    "Persist `rel_calibrator_cv` / `rel_calibrator_full` in report/recipe OR pass `--calibrator <path>` so stale `sub8` reuse is impossible.",
                )
            else:
                rep.add_warn("SUBMIT_STALE_CALIBRATOR", "No calibrator filename recorded; pass `--calibrator <path>` to verify freshness.")
        else:
            rep.add_pass(
                "SUBMIT_STALE_CALIBRATOR",
                f"RelHighToneCalibrator fresh for Sub #{sub_num}: {[r[1] for r in cal_refs]}",
            )

    # -------------------------------------------------------------------------
    # (g) CSV compliance & integrity
    # -------------------------------------------------------------------------
    # Read CSV with csv.reader to avoid pandas mangling NaNs or quoting
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            rep.add_fail("SUBMIT_CSV_HEADER", f"CSV {csv_path} is completely empty!", "Regenerate submission CSV.")
            return
        rows = list(reader)

    # Header check
    sample_sub_path: Optional[Path] = Path(args.sample_sub) if args.sample_sub else (repo_root / "data" / "SampleSubmission.csv")
    sample_header: Optional[List[str]] = None
    sample_ids: Optional[List[str]] = None
    if sample_sub_path.is_file():
        with open(sample_sub_path, "r", encoding="utf-8-sig", newline="") as sfh:
            sr = csv.reader(sfh)
            sample_header = next(sr, None)
            sample_ids = [r[0] for r in sr if r]

    if args.expected_header:
        exp_hdr = [c.strip() for c in args.expected_header.split(",")]
        hdr_ok = header == exp_hdr
        hdr_msg = f"expected `{','.join(exp_hdr)}`"
    elif sample_header is not None:
        # Official Zindi SampleSubmission.csv uses `ID,Target`; accept exact match to SampleSubmission OR explicit `id,transcription` only if SampleSubmission uses it
        hdr_ok = header == sample_header
        hdr_msg = f"SampleSubmission.csv expects `{','.join(sample_header)}`"
    else:
        hdr_ok = header in (["ID", "Target"], ["id", "transcription"])
        hdr_msg = "expected `ID,Target` (Zindi SampleSubmission) or `id,transcription`"

    if not hdr_ok:
        rep.add_fail(
            "SUBMIT_CSV_HEADER",
            f"Invalid CSV header `{','.join(header)}` ({hdr_msg})!",
            f"Write submission CSV with exact required header ({hdr_msg}).",
            {"header": header},
        )
    else:
        rep.add_pass("SUBMIT_CSV_HEADER", f"CSV header exact match: `{','.join(header)}`")

    # Row count check
    if len(rows) != EXPECTED_TEST_ROWS:
        rep.add_fail(
            "SUBMIT_CSV_ROW_COUNT",
            f"CSV row count = {len(rows):,} != exact {EXPECTED_TEST_ROWS:,}!",
            "Decode all 9,407 Test clips without `--limit` or truncation.",
            {"rows": len(rows), "expected": EXPECTED_TEST_ROWS},
        )
    else:
        rep.add_pass("SUBMIT_CSV_ROW_COUNT", f"Exact {len(rows):,} Test rows verified")

    # Column width, duplicate IDs, NaN/empty/corrupted rows
    ids_list: List[str] = []
    seen_ids: Set[str] = set()
    dup_ids: List[str] = []
    bad_rows: List[Tuple[int, str, str]] = []
    csv_map: Dict[str, str] = {}
    for i, r in enumerate(rows, 2):
        if len(r) != 2:
            bad_rows.append((i, str(r[:1]), f"ncols={len(r)}"))
            continue
        uid, txt = r[0].strip(), r[1]
        ids_list.append(uid)
        if uid in seen_ids:
            dup_ids.append(uid)
        seen_ids.add(uid)
        t_clean = txt.strip()
        if (
            not t_clean
            or t_clean.lower() in ("nan", "none", "null")
            or _BAD_CONTROL_RE.search(t_clean)
        ):
            bad_rows.append((i, uid, repr(txt[:60])))
        csv_map[uid] = t_clean

    if dup_ids or bad_rows:
        rep.add_fail(
            "SUBMIT_CSV_INTEGRITY",
            f"CSV integrity violation: duplicate_ids={len(dup_ids)} (sample={dup_ids[:5]}), empty/NaN/corrupted_rows={len(bad_rows)} (sample={bad_rows[:5]})!",
            "Fix fallback decoding / CSV quoting so every row has a unique ID and non-empty clean transcription.",
            {"n_dups": len(dup_ids), "n_bad_rows": len(bad_rows)},
        )
    else:
        rep.add_pass("SUBMIT_CSV_INTEGRITY", "0 duplicate IDs, 0 NaN/empty/whitespace/control-char rows")

    # Exact Test.csv ID order check
    test_csv_path: Optional[Path] = Path(args.test_csv) if args.test_csv else (repo_root / "data" / "Test.csv")
    ref_ids: Optional[List[str]] = None
    ref_label = ""
    if test_csv_path.is_file():
        with open(test_csv_path, "r", encoding="utf-8-sig", newline="") as tfh:
            tr = csv.reader(tfh)
            _ = next(tr, None)
            ref_ids = [r[0].strip() for r in tr if r]
            ref_label = test_csv_path.name
    elif sample_ids is not None:
        ref_ids = sample_ids
        ref_label = sample_sub_path.name

    if ref_ids is None:
        rep.add_warn("SUBMIT_CSV_ID_ORDER", "Neither `--test-csv` nor `data/SampleSubmission.csv` found; skipped verbatim ID order check.")
    elif ids_list != ref_ids:
        mismatch_idx = next((i for i, (a, b) in enumerate(zip(ids_list, ref_ids)) if a != b), min(len(ids_list), len(ref_ids)))
        rep.add_fail(
            "SUBMIT_CSV_ID_ORDER",
            f"CSV ID order MISMATCH vs `{ref_label}` at row {mismatch_idx + 1} (got={ids_list[mismatch_idx] if mismatch_idx < len(ids_list) else 'EOF'}, expected={ref_ids[mismatch_idx] if mismatch_idx < len(ref_ids) else 'EOF'})!",
            "Re-index submission CSV strictly to `Test.csv` / `SampleSubmission.csv` order.",
        )
    else:
        rep.add_pass("SUBMIT_CSV_ID_ORDER", f"Exact verbatim ID order matches `{ref_label}` ({len(ref_ids):,} IDs)")

    # ZERO phone-number stripping check (recipe flag + 25 canonical phone-number Test clips)
    keep_phone_cfg = (meta.get("base_5stream_cfg") or {}).get("keep_phone_spans", True)
    pres_cnt, tot_phones, missing_phones = _check_phone_preservation(csv_map, repo_root)
    if keep_phone_cfg is False or pres_cnt < (tot_phones - 1):
        rep.add_fail(
            "SUBMIT_NO_PHONE_STRIP",
            f"Phone-number stripping DETECTED! keep_phone_spans={keep_phone_cfg}, preserved={pres_cnt}/{tot_phones} (missing/stripped={missing_phones[:6]})!",
            "Disable `strip_french_phone_span` (`keep_phone_spans=True`) — Zindi references KEEP spoken French phone numbers (Sub #6c lost +0.0004 LB from stripping!).",
            {"keep_phone_spans": keep_phone_cfg, "preserved": pres_cnt, "total": tot_phones, "stripped_sample": missing_phones[:6]},
        )
    else:
        rep.add_pass(
            "SUBMIT_NO_PHONE_STRIP",
            f"ZERO phone-number stripping: keep_phone_spans={keep_phone_cfg}, {pres_cnt}/{tot_phones} canonical French phone clips preserved",
            {"preserved": pres_cnt, "total": tot_phones},
        )

    # RSI Guard (2026-12-07 BUG-B7-4): Val vs Test logit-cache tail-floor parity check
    # Blocks pairing unclipped dense FP16 Val caches (min_lp ~ -64.8, e.g. whetten_fon_val_int8_fp16.npz)
    # with CSR Top-8 Test caches (reconstructed floor ~ -31.8), which causes exact-CTC train-serve skew!
    raw_pairs: List[Tuple[str, str]] = []
    for spec in (getattr(args, "cache_pair", None) or []):
        s = str(spec).strip()
        if "::" in s:
            vp, tp = s.split("::", 1)
            raw_pairs.append((vp.strip(), tp.strip()))
        elif "|" in s:
            vp, tp = s.split("|", 1)
            raw_pairs.append((vp.strip(), tp.strip()))
    if raw_pairs:
        def _probe_npz_floor(p: Path) -> Tuple[str, float]:
            with np.load(p, allow_pickle=False) as z:
                files = set(z.files)
                if "frame_offsets" in files and "top8_idx" in files:
                    # CSR Top-8 reconstruct floor: log(1e-12 / 59) = -31.71 (or top8_val min)
                    tv_min = float(np.min(z["top8_val"][: min(20000, len(z["top8_val"]))])) if len(z["top8_val"]) else -31.71
                    return "CSR_TOP8", min(-31.71, tv_min)
                if "offsets" in files and "top_ids" in files:
                    rl_min = float(np.min(z["rest_lp"][: min(20000, len(z["rest_lp"]))])) if "rest_lp" in files and len(z["rest_lp"]) else -16.0
                    return "SPARSE_NATIVE", rl_min
                mins = [float(np.min(z[k])) for k in list(z.files)[:20]]
                return "DENSE_FP16", (min(mins) if mins else 0.0)

        skew_fails: List[str] = []
        pair_details: List[Dict[str, Any]] = []
        for vp_s, tp_s in raw_pairs:
            vp, tp = Path(vp_s), Path(tp_s)
            if not vp.is_file() or not tp.is_file():
                skew_fails.append(f"missing_file(val={vp.name}:{vp.is_file()}, test={tp.name}:{tp.is_file()})")
                continue
            v_kind, v_min = _probe_npz_floor(vp)
            t_kind, t_min = _probe_npz_floor(tp)
            gap = abs(v_min - t_min)
            pair_details.append({"val": vp.name, "val_kind": v_kind, "val_min": round(v_min, 2), "test": tp.name, "test_kind": t_kind, "test_min": round(t_min, 2), "floor_gap": round(gap, 2)})
            if gap > 15.0:
                skew_fails.append(f"{vp.name}({v_kind},min={v_min:.1f}) vs {tp.name}({t_kind},min={t_min:.1f}) gap={gap:.1f}>15.0")
        if skew_fails:
            rep.add_fail(
                "SUBMIT_VAL_TEST_CACHE_SCHEMA_PARITY",
                f"Val-vs-Test logit-cache tail-floor skew DETECTED (BUG-B7-4): {'; '.join(skew_fails)}!",
                "Convert dense FP16 Val cache via `src/convert_val_fp16_to_csr_top8.py` so Val and Test share identical CSR Top-8 floor (~ -31.8).",
                {"pairs": pair_details},
            )
        else:
            rep.add_pass(
                "SUBMIT_VAL_TEST_CACHE_SCHEMA_PARITY",
                f"All {len(pair_details)} Val/Test logit-cache pair(s) share aligned tail floors (gap <= 15.0)",
                {"pairs": pair_details},
            )

    # RSI Guard (2026-12-08 REG-05): Consonant-soup detector on Test CSV (`>=5`-consonant vowel-stripped blobs + 6 sentinel clips)
    _reg05_vowels_y = set("aeiouɛɔy")
    _reg05_tones = set("12345")

    def _max_cons_run_reg05(tok: str) -> int:
        best = cur = 0
        for ch in tok.lower():
            if ch in _reg05_tones:
                continue
            if ch in _reg05_vowels_y or not ch.isalpha():
                cur = 0
            else:
                cur += 1
                if cur > best:
                    best = cur
        return best

    _soup_hits: List[Tuple[str, str, int]] = []
    for _uid, _txt in csv_map.items():
        for _tok in _txt.split():
            _cr = _max_cons_run_reg05(_tok)
            if _cr >= 5:
                _soup_hits.append((_uid, _tok, _cr))
    _sentinel_checks = {
        "test_002383": ("ymyye", "kmya"),
        "test_007493": ("sfwso",),
        "test_001574": ("wnɖgble",),
        "test_003789": ("gtwmɛ",),
        "test_002963": ("wntɖi",),
        "test_009239": ("mprnne",),
    }
    _sentinel_hits: List[str] = []
    for _suid, _bad_subs in _sentinel_checks.items():
        _stxt = csv_map.get(_suid, "").lower()
        for _bs in _bad_subs:
            if _bs in _stxt:
                _sentinel_hits.append(f"{_suid} contains `{_bs}`")
    if _sentinel_hits or len(_soup_hits) > 3:
        rep.add_fail(
            "SUBMIT_REG05_NO_CONSONANT_SOUP",
            f"REG-05 CONSONANT SOUP DETECTED: sentinel_hits={_sentinel_hits}, >=5-cons blobs={len(_soup_hits)} (> 3 allowed) sample={_soup_hits[:8]}!",
            "Fix `z_ctc_alpha=0.0`, `span_mbr`, `rel_mbr`, `dist_top1<=1.5`, and check vowel-stripped consonant-soup candidates.",
            {"sentinel_hits": _sentinel_hits, "soup_count": len(_soup_hits), "soup_sample": _soup_hits[:12]},
        )
    else:
        rep.add_pass(
            "SUBMIT_REG05_NO_CONSONANT_SOUP",
            f"REG-05 consonant-soup scan CLEAN: 0/6 sentinel hits, {len(_soup_hits)} <= 3 >=5-cons blobs on 9,407 clips ({_soup_hits})",
            {"soup_count": len(_soup_hits), "soup_sample": _soup_hits},
        )

    # RSI Guard (2026-12-08 REG-05): Val vs Test Char-LM architecture parity check
    _val_chr = str(getattr(args, "val_chr_l2r", "") or report.get("val_chr_l2r") or meta.get("val_chr_l2r") or "").strip()
    _tst_chr = str(getattr(args, "test_chr_l2r", "") or "").strip()
    if not _tst_chr and args.pipeline_script and Path(args.pipeline_script).is_file():
        _ps_txt = Path(args.pipeline_script).read_text(encoding="utf-8", errors="ignore")
        _m_chr = re.search(r"--chr-l2r\s+[\"\']?([^\s\"\']+)", _ps_txt)
        if _m_chr:
            _tst_chr = _m_chr.group(1).strip()
    if _val_chr and _tst_chr:
        _vp_chr = Path(_val_chr) if Path(_val_chr).is_absolute() else (repo_root / _val_chr)
        _tp_chr = Path(_tst_chr) if Path(_tst_chr).is_absolute() else (repo_root / _tst_chr)
        _v_sz = _vp_chr.stat().st_size if _vp_chr.is_file() else -1
        _t_sz = _tp_chr.stat().st_size if _tp_chr.is_file() else -1
        _v_is6l = ("6l" in _vp_chr.name.lower()) or (_v_sz >= 4_500_000)
        _t_is6l = ("6l" in _tp_chr.name.lower()) or (_t_sz >= 4_500_000)
        _t_is_cv = ("_cv" in _tp_chr.name.lower())
        _sz_mismatch = (_v_sz > 0 and _t_sz > 0 and abs(_v_sz - _t_sz) > 250_000)
        if _t_is_cv or (_v_is6l != _t_is6l) or _sz_mismatch:
            rep.add_fail(
                "SUBMIT_REG05_CHAR_LM_PARITY",
                f"REG-05 Char-LM Val/Test mismatch: val={_vp_chr.name}(6L={_v_is6l},sz={_v_sz}) vs test={_tp_chr.name}(6L={_t_is6l},cv={_t_is_cv},sz={_t_sz})!",
                "Pair matched 6L `_cv` (Val) and 6L `_full` (Test) Char-LM models with matching architecture & ONNX size.",
                {"val_chr": _val_chr, "test_chr": _tst_chr, "val_bytes": _v_sz, "test_bytes": _t_sz},
            )
        else:
            rep.add_pass(
                "SUBMIT_REG05_CHAR_LM_PARITY",
                f"REG-05 Char-LM Val/Test parity verified: val={_vp_chr.name}(6L={_v_is6l},sz={_v_sz}) <-> test={_tp_chr.name}(6L={_t_is6l},sz={_t_sz})",
                {"val_chr": _val_chr, "test_chr": _tst_chr, "val_bytes": _v_sz, "test_bytes": _t_sz},
            )
    elif _val_chr:
        rep.add_warn(
            "SUBMIT_REG05_CHAR_LM_PARITY",
            f"Val Char-LM recorded (`{Path(_val_chr).name}`), but `--test-chr-l2r` not provided to verify Test Char-LM parity.",
            "Pass `--test-chr-l2r <path>` (or `--pipeline-script`) to `--mode pre-submit`.",
        )


# =============================================================================
# CLI Entrypoint
# =============================================================================

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unbribable Anti-Regression Gate (`pre-train`, `pre-cache`, `pre-submit`) for Fongbe ASR.",
    )
    ap.add_argument("--mode", required=True, choices=["pre-train", "pre-cache", "pre-submit"])
    ap.add_argument("--out-json", default="", help="Optional path to write full machine-readable gate report JSON.")

    # Mode 1: pre-train
    ap.add_argument("--script", default="", help="[pre-train] Path to training script (.py)")
    ap.add_argument("--launcher", default="", help="[pre-train] Optional path to launcher (.py/.bat/.ps1)")
    ap.add_argument("--arch", default="", help="[pre-train|pre-cache] Architecture: w2vbert|qwen3|3b|whetten|fc")

    # Mode 2: pre-cache
    ap.add_argument("--onnx", default="", help="[pre-cache] Path to exported ONNX model")
    ap.add_argument("--meta", default="", help="[pre-cache] Optional explicit .meta.json path (defaults to <onnx>.meta.json)")
    ap.add_argument("--vocab", default="", help="[pre-cache] Optional explicit vocab.json path")
    ap.add_argument("--data-dir", default="", help="[pre-cache] Path to data/ dir with official CSVs + score.py")
    ap.add_argument("--fp16-val", default="", help="[pre-cache] Path to FP16 val logits .npz")
    ap.add_argument("--int8-val", default="", help="[pre-cache] Path to INT8 val logits .npz")
    ap.add_argument("--prev-int8-val", default="", help="[pre-cache] Optional previous INT8 val logits .npz for NLL regression check")
    ap.add_argument("--size-budget-mb", type=float, default=0.0, help="[pre-cache] Optional override ONNX size budget in MB")
    ap.add_argument("--max-drift", type=float, default=0.0, help="[pre-cache] Optional override FP16->INT8 max composite drift")
    ap.add_argument("--min-lp-floor", type=float, default=-35.0, help="[pre-cache] Minimum allowed log-prob before over-sharpening flag (default -35.0)")
    ap.add_argument("--max-nll-regression", type=float, default=0.005, help="[pre-cache] Max allowed GEN CTC NLL/char regression vs prev (default 0.005)")
    ap.add_argument("--allow-subset", action="store_true", help="[pre-cache] Allow subset val cache (for fast unit tests only)")

    # Mode 3: pre-submit
    ap.add_argument("--report", default="", help="[pre-submit] Path to v5_report_*.json")
    ap.add_argument("--recipe", default="", help="[pre-submit] Path to v5_recipe_*.npz (or .json)")
    ap.add_argument("--csv", default="", help="[pre-submit] Path to submission .csv")
    ap.add_argument("--prev-report", default="", help="[pre-submit] Optional previous submission v5_report_*.json")
    ap.add_argument("--prev-recipe", default="", help="[pre-submit] Optional previous submission v5_recipe_*.npz/.json")
    ap.add_argument("--test-csv", default="", help="[pre-submit] Optional path to official data/Test.csv")
    ap.add_argument("--sample-sub", default="", help="[pre-submit] Optional path to official data/SampleSubmission.csv")
    ap.add_argument("--calibrator", action="append", default=[], help="[pre-submit] Explicit calibrator path(s) used for this submission")
    ap.add_argument("--cache-pair", action="append", default=[], help="[pre-submit] Repeatable `val_cache.npz::test_cache.npz` pair to verify tail-floor parity (BUG-B7-4)")
    ap.add_argument("--pipeline-script", default="", help="[pre-submit] Optional submission pipeline .bat/.ps1 script for calibrator audit")
    ap.add_argument("--allow-small-pool", default="", help="[pre-submit] Explicit written justification to allow max_cands < 28")
    ap.add_argument("--allow-high-tlm5-gen", default="", help="[pre-submit] Explicit written justification to allow 15-param par_gen T_lm5_gen > 2.4")
    ap.add_argument("--expected-header", default="", help="[pre-submit] Override expected CSV header (e.g. 'ID,Target' or 'id,transcription')")
    ap.add_argument("--strict-n-unks", action="store_true", help="[pre-submit] Hard-fail if n_unks features are all-zero")
    ap.add_argument("--oof-json", default="", help="[pre-submit] Optional v5_oof_*.json path to compute Clean_dL_g if absent from report")
    ap.add_argument("--val-chr-l2r", default="", help="[pre-submit] Optional Val Char-LM L2R path for REG-05 Char-LM parity check")
    ap.add_argument("--test-chr-l2r", default="", help="[pre-submit] Optional Test Char-LM L2R path for REG-05 Char-LM parity check")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = build_argparser()
    args = ap.parse_args(argv)

    target = args.script or args.onnx or args.report or ""
    rep = GateReporter(mode=args.mode, target=str(target))

    if args.mode == "pre-train":
        if not args.script:
            rep.add_fail("CLI_ARGS", "`--script <path>` is required for `--mode pre-train`", "Pass `--script <path>`.")
        else:
            run_pre_train(args, rep)
    elif args.mode == "pre-cache":
        if not args.onnx:
            rep.add_fail("CLI_ARGS", "`--onnx <path>` is required for `--mode pre-cache`", "Pass `--onnx <path>`.")
        else:
            run_pre_cache(args, rep)
    elif args.mode == "pre-submit":
        if not (args.report and args.recipe and args.csv):
            rep.add_fail(
                "CLI_ARGS",
                "`--report`, `--recipe`, and `--csv` are all required for `--mode pre-submit`",
                "Pass `--report <json> --recipe <npz|json> --csv <sub.csv>`.",
            )
        else:
            run_pre_submit(args, rep)

    rep.print_report()
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote gate report JSON -> {out_p}", flush=True)

    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
