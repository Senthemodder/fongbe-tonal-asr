#!/usr/bin/env python3
"""CPU-Only (< 20s) WiSE-FT Weight-Space Merger for M3-CleanFast + M2 + Blank Re-Centering.

Zero CUDA / GPU usage (forces CUDA_VISIBLE_DEVICES="" before importing torch).

Exact merge rule:
  - For every key present in BOTH M3 and M2 with IDENTICAL shape (floating-point):
      theta_merged[k] = alpha * theta_m3[k] + (1.0 - alpha) * theta_m2[k]
    (Optionally supports per-group SA-Merge alphas via --group-alphas JSON.)
  - For every M3-only key or shape-mismatched key (e.g., `tonal_l0.*`, `tonal_mid.*`,
    `wls_logits`, `sc18_proj.*`, `inter12_base_head.*`, `inter18_atom_head.*`,
    `tone_aux_head.*`):
      theta_merged[k] = theta_m3[k].clone()  (preserved untouched!)
  - Optional CTC blank bias re-centering on `lm_head.bias[0]` (or `ctc_head.bias[0]`):
      * Direct scalar `--blank-bias-shift <delta>`
      * OR closed-form from cached OOF logits `--recenter-ref-npz` + `--recenter-merged-npz`
        matching parent mean non-silence blank log-odds margin `z_0 - logsumexp(z_{1..V-1})`.
"""
from __future__ import annotations

import os

# HARD HARDWARE GUARD: must be set BEFORE importing torch!
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _set_cpu_gentle(threads: int = 2) -> None:
    torch.set_num_threads(max(1, int(threads)))
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
            )
        except Exception:
            pass


def sa7_group_name(key: str) -> str:
    """7-group functional partition (s82) aligned with M2's freeze_bottom_layers=6 boundary."""
    if "lm_head" in key or "ctc_head" in key:
        return "g6_ctc_head"
    m = re.search(r"layers\.(\d+)\.", key)
    if not m:
        return "g0_pos_low6" if ("subsampling" in key or "encode_positions" in key) else "g5_top_enc"
    li = int(m.group(1))
    if li < 6:
        return "g0_pos_low6"
    if li < 12:
        return "g1_l6_11_attn" if ("attention" in key or ".layer_norm." in key) else "g2_l6_11_ffn"
    if li < 18:
        return "g3_l12_17_attn" if ("attention" in key or ".layer_norm." in key) else "g4_l12_17_ffn"
    return "g5_top_enc"


def compute_blank_margin_from_npz(npz_path: Path, max_utts: int = 200) -> float:
    """Mean non-silence blank log-odds margin z_0 - logsumexp(z_{1..V-1}) over up to max_utts."""
    margins: List[float] = []
    with np.load(npz_path) as z:
        keys = sorted(z.files)[:max_utts]
        for k in keys:
            arr = z[k].astype(np.float32)  # (T, V) log-probs or logits
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
                continue
            z0 = arr[:, 0]
            zr = arr[:, 1:]
            rmax = np.max(zr, axis=-1)
            lse_r = rmax + np.log(np.sum(np.exp(zr - rmax[:, None]), axis=-1) + 1e-12)
            m = z0 - lse_r
            # Focus on non-deep-silence frames (m < 7.0) so speech boundaries dominate
            active = m < 7.0
            if np.any(active):
                margins.append(float(np.mean(m[active])))
    if not margins:
        return 0.0
    return float(np.mean(margins))


def wise_ft_merge_state_dicts(
    sd_m3: Dict[str, torch.Tensor],
    sd_m2: Dict[str, torch.Tensor],
    alpha: float,
    group_alphas: Optional[Dict[str, float]] = None,
    blank_bias_shift: float = 0.0,
    out_dtype: str = "preserve",
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Merge M3 and M2 state dicts in weight space on CPU.

    For every floating-point key present in BOTH sd_m3 and sd_m2 with identical shape:
        merged[k] = a * sd_m3[k] + (1 - a) * sd_m2[k]
    M3-only keys and shape-mismatched keys are preserved untouched.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    g_map = dict(group_alphas or {})

    merged: Dict[str, torch.Tensor] = {}
    merged_keys: List[str] = []
    m3_only_keys: List[str] = []
    shape_mismatch_keys: List[str] = []
    non_float_keys: List[str] = []
    group_counts: Dict[str, int] = {}
    total_l2_diff_sq = 0.0

    for k, v3 in sd_m3.items():
        if not isinstance(v3, torch.Tensor):
            merged[k] = v3
            continue

        target_dtype = v3.dtype
        if v3.is_floating_point():
            if out_dtype == "fp32":
                target_dtype = torch.float32
            elif out_dtype == "fp16":
                target_dtype = torch.float16

        if k in sd_m2:
            v2 = sd_m2[k]
            if not isinstance(v2, torch.Tensor) or v2.shape != v3.shape:
                shape_mismatch_keys.append(k)
                merged[k] = v3.detach().cpu().to(target_dtype).clone()
                continue
            if not (v3.is_floating_point() and v2.is_floating_point()):
                non_float_keys.append(k)
                merged[k] = v3.detach().cpu().clone()
                continue
            grp = sa7_group_name(k)
            a = float(g_map.get(grp, alpha))
            if not (0.0 <= a <= 1.0):
                raise ValueError(f"Group alpha for {grp} must be in [0.0, 1.0], got {a}")
            f3 = v3.detach().float().cpu()
            f2 = v2.detach().float().cpu()
            res = f3.mul(a).add(f2, alpha=(1.0 - a))
            if not bool(torch.isfinite(res).all().item()):
                raise RuntimeError(f"Non-finite values encountered after merging key '{k}'")
            total_l2_diff_sq += float((res - f3).pow(2).sum().item())
            merged[k] = res.to(target_dtype)
            merged_keys.append(k)
            group_counts[grp] = group_counts.get(grp, 0) + 1
        else:
            m3_only_keys.append(k)
            merged[k] = v3.detach().cpu().to(target_dtype).clone()

    # Optional CTC blank bias re-centering (lm_head.bias[0] or ctc_head.bias[0])
    blank_key_shifted = None
    blank_before = None
    blank_after = None
    if blank_bias_shift != 0.0:
        for cand_k in ("lm_head.bias", "ctc_head.bias"):
            if cand_k in merged and merged[cand_k].ndim == 1 and merged[cand_k].shape[0] >= 1:
                b_f = merged[cand_k].float().clone()
                blank_before = float(b_f[0].item())
                b_f[0] = b_f[0] + float(blank_bias_shift)
                blank_after = float(b_f[0].item())
                merged[cand_k] = b_f.to(merged[cand_k].dtype)
                blank_key_shifted = cand_k
                break
        if blank_key_shifted is None:
            raise KeyError("blank_bias_shift requested, but neither 'lm_head.bias' nor 'ctc_head.bias' found")

    stats = {
        "alpha": float(alpha),
        "group_alphas": g_map,
        "total_keys_out": len(merged),
        "merged_shared_keys": len(merged_keys),
        "m3_only_keys_preserved": len(m3_only_keys),
        "shape_mismatch_keys_preserved": len(shape_mismatch_keys),
        "non_float_keys_preserved": len(non_float_keys),
        "m3_only_sample": m3_only_keys[:15],
        "shape_mismatch_sample": shape_mismatch_keys[:15],
        "group_counts": group_counts,
        "l2_delta_from_m3": round(float(total_l2_diff_sq ** 0.5), 4),
        "blank_bias_shift": float(blank_bias_shift),
        "blank_key_shifted": blank_key_shifted,
        "blank_bias_before": blank_before,
        "blank_bias_after": blank_after,
    }
    return merged, stats


def _extract_sd(obj: dict) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Unsupported checkpoint payload type: {type(obj)}")


def merge_checkpoints(
    m3_path: Path,
    m2_path: Path,
    out_path: Path,
    alpha: float = 0.75,
    group_alphas: Optional[Dict[str, float]] = None,
    blank_bias_shift: float = 0.0,
    recenter_ref_npz: Optional[Path] = None,
    recenter_merged_npz: Optional[Path] = None,
    out_dtype: str = "preserve",
) -> dict:
    t0 = time.perf_counter()
    ck3 = torch.load(str(m3_path), map_location="cpu", weights_only=False)
    ck2 = torch.load(str(m2_path), map_location="cpu", weights_only=False)
    sd3 = _extract_sd(ck3)
    sd2 = _extract_sd(ck2)

    eff_shift = float(blank_bias_shift)
    recenter_info = None
    if recenter_ref_npz is not None and recenter_merged_npz is not None:
        m_ref = compute_blank_margin_from_npz(recenter_ref_npz)
        m_mrg = compute_blank_margin_from_npz(recenter_merged_npz)
        auto_shift = float(np.clip(m_ref - m_mrg, -1.0, 1.0))
        eff_shift += auto_shift
        recenter_info = {
            "ref_margin": round(m_ref, 5),
            "merged_margin": round(m_mrg, 5),
            "auto_shift": round(auto_shift, 5),
            "total_shift": round(eff_shift, 5),
        }

    merged_sd, stats = wise_ft_merge_state_dicts(
        sd3,
        sd2,
        alpha=alpha,
        group_alphas=group_alphas,
        blank_bias_shift=eff_shift,
        out_dtype=out_dtype,
    )
    stats["recenter_info"] = recenter_info

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": merged_sd,
        "vocab": ck3.get("vocab", ck2.get("vocab")),
        "args": ck3.get("args", {}),
        "wise_ft_meta": {
            "m3_path": str(m3_path),
            "m2_path": str(m2_path),
            **stats,
        },
    }

    # Atomic save (prevents partial files if interrupted)
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp_out))
    os.replace(str(tmp_out), str(out_path))

    elapsed = time.perf_counter() - t0
    stats["elapsed_s"] = round(elapsed, 2)
    stats["out_path"] = str(out_path)
    stats["out_size_mb"] = round(out_path.stat().st_size / 1e6, 2)
    print(f"[WiSE-FT] Merged in {elapsed:.2f}s -> {out_path} ({stats['out_size_mb']:.1f} MB)", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def self_test() -> None:
    """Comprehensive CPU unit test: exact alpha math, M3-only & shape-mismatch preservation, blank shift."""
    torch.manual_seed(42)
    sd_m3 = {
        "encoder.subsampling.projection.weight": torch.full((4, 4), 2.0, dtype=torch.float32),
        "encoder.layers.12.feed_forward.w1.weight": torch.full((4, 4), 10.0, dtype=torch.float32),
        "lm_head.weight": torch.full((68, 4), 4.0, dtype=torch.float32),
        "lm_head.bias": torch.zeros(68, dtype=torch.float32),
        # M3-only modules (MUST be untouched!)
        "tonal_l0.c3.weight": torch.full((64, 12, 3), 3.25, dtype=torch.float32),
        "tonal_mid.proj.weight": torch.full((8, 128), -1.5, dtype=torch.float32),
        "wls_logits": torch.tensor([-4.0, -4.0, -4.0, -4.0, 4.0], dtype=torch.float32),
        "sc18_proj.weight": torch.full((4, 68), 0.75, dtype=torch.float32),
        # Shape mismatch vs M2 (M3 has 6 tone classes, M2 had 5!)
        "tone_aux_head.weight": torch.full((6, 4), 9.0, dtype=torch.float32),
        # Non-floating tensor
        "step_counter": torch.tensor(1234, dtype=torch.long),
    }
    sd_m2 = {
        "encoder.subsampling.projection.weight": torch.full((4, 4), 6.0, dtype=torch.float32),
        "encoder.layers.12.feed_forward.w1.weight": torch.full((4, 4), 2.0, dtype=torch.float32),
        "lm_head.weight": torch.full((68, 4), 0.0, dtype=torch.float32),
        "lm_head.bias": torch.full((68,), 2.0, dtype=torch.float32),
        # Legacy M2-only module (MUST NOT leak into M3!)
        "tonal_sidecar.net.0.weight": torch.full((128, 6, 5), 7.0, dtype=torch.float32),
        # Shape mismatch vs M3
        "tone_aux_head.weight": torch.full((5, 4), 1.0, dtype=torch.float32),
        "step_counter": torch.tensor(999, dtype=torch.long),
    }

    alpha = 0.75
    merged, stats = wise_ft_merge_state_dicts(sd_m3, sd_m2, alpha=alpha, blank_bias_shift=-0.35)

    # 1. Exact alpha * theta_m3 + (1 - alpha) * theta_m2 on shared matching keys
    assert torch.allclose(merged["encoder.subsampling.projection.weight"], torch.full((4, 4), 0.75 * 2.0 + 0.25 * 6.0))
    assert torch.allclose(merged["encoder.layers.12.feed_forward.w1.weight"], torch.full((4, 4), 0.75 * 10.0 + 0.25 * 2.0))
    assert torch.allclose(merged["lm_head.weight"], torch.full((68, 4), 3.0))
    # 2. Exact blank bias re-centering on lm_head.bias[0] only
    expected_b0 = (0.75 * 0.0 + 0.25 * 2.0) - 0.35  # 0.50 - 0.35 = 0.15
    assert abs(float(merged["lm_head.bias"][0]) - expected_b0) < 1e-6
    assert abs(float(merged["lm_head.bias"][1]) - 0.50) < 1e-6
    # 3. M3-only keys preserved verbatim
    assert torch.equal(merged["tonal_l0.c3.weight"], sd_m3["tonal_l0.c3.weight"])
    assert torch.equal(merged["tonal_mid.proj.weight"], sd_m3["tonal_mid.proj.weight"])
    assert torch.equal(merged["wls_logits"], sd_m3["wls_logits"])
    assert torch.equal(merged["sc18_proj.weight"], sd_m3["sc18_proj.weight"])
    # 4. Shape mismatch key preserved verbatim from M3 (zero crash!)
    assert torch.equal(merged["tone_aux_head.weight"], sd_m3["tone_aux_head.weight"])
    # 5. M2-only key does NOT leak into merged
    assert "tonal_sidecar.net.0.weight" not in merged
    # 6. Non-float key preserved from M3
    assert int(merged["step_counter"].item()) == 1234
    assert stats["merged_shared_keys"] == 4
    assert stats["m3_only_keys_preserved"] == 4
    assert stats["shape_mismatch_keys_preserved"] == 1

    # 7. Round-trip disk save/load test
    with tempfile.TemporaryDirectory() as tmp:
        p3 = Path(tmp) / "m3.pt"
        p2 = Path(tmp) / "m2.pt"
        po = Path(tmp) / "merged.pt"
        torch.save({"model": sd_m3, "vocab": {"[PAD]": 0}, "args": {"right_pad_samples": 480}}, p3)
        torch.save({"model": sd_m2, "vocab": {"[PAD]": 0}, "args": {}}, p2)
        st = merge_checkpoints(p3, p2, po, alpha=0.75, blank_bias_shift=-0.35)
        ck_out = torch.load(po, map_location="cpu", weights_only=False)
        assert ck_out["args"]["right_pad_samples"] == 480
        assert abs(float(ck_out["model"]["lm_head.bias"][0]) - expected_b0) < 1e-6
        assert st["merged_shared_keys"] == 4

    print("[PASS] wise_ft_merge.py self_test: all 7 assertions PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only WiSE-FT(M3, M2) weight-space merger + blank bias re-centering.")
    ap.add_argument("--m3", default=None, help="Path to M3 checkpoint (.pt)")
    ap.add_argument("--m2", default=None, help="Path to M2 checkpoint (.pt)")
    ap.add_argument("--out", default=None, help="Output merged checkpoint (.pt)")
    ap.add_argument("--alpha", type=float, default=0.75, help="Weight on M3: alpha*M3 + (1-alpha)*M2")
    ap.add_argument("--group-alphas", default=None, help="Optional JSON dict or file mapping sa7 group -> alpha")
    ap.add_argument("--blank-bias-shift", type=float, default=0.0, help="Additive shift to lm_head.bias[0]")
    ap.add_argument("--recenter-ref-npz", default=None, help="Optional ref OOF logits .npz for closed-form blank recenter")
    ap.add_argument("--recenter-merged-npz", default=None, help="Optional merged OOF logits .npz for closed-form blank recenter")
    ap.add_argument("--dtype", default="preserve", choices=["preserve", "fp32", "fp16"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic shape-mismatch unit test")
    args = ap.parse_args()

    _set_cpu_gentle(args.threads)
    if args.self_test:
        self_test()
        return 0

    if not (args.m3 and args.m2 and args.out):
        ap.error("--m3, --m2, and --out are required unless --self-test is given")

    g_alphas = None
    if args.group_alphas:
        gp = Path(args.group_alphas)
        g_alphas = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else json.loads(args.group_alphas)

    merge_checkpoints(
        m3_path=Path(args.m3),
        m2_path=Path(args.m2),
        out_path=Path(args.out),
        alpha=args.alpha,
        group_alphas=g_alphas,
        blank_bias_shift=args.blank_bias_shift,
        recenter_ref_npz=Path(args.recenter_ref_npz) if args.recenter_ref_npz else None,
        recenter_merged_npz=Path(args.recenter_merged_npz) if args.recenter_merged_npz else None,
        out_dtype=args.dtype,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
