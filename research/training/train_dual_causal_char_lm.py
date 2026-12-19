#!/usr/bin/env python3
"""Train & Export Orthogonal Dual-Causal (L2R + R2L) Sub-Syllable Character RoPE-Transformer LM.

Runs 100% on Aspire 7's GTX 1650 (4 GB VRAM, ~0 G16 GPU cost!) using CSV transcripts only.
Operates directly on canonical `syllabify()` strings (`V <= 40`: letters + ɖ/ɛ/ɔ + digits 1..5 + space):
  - ZERO OOV ever on French loanwords, Benin proper nouns, or unseen Bible names (1KI)!
  - Orthogonal to word/syllable-level 5-gram and 6L Syllable Transformer LMs.
  - Naturally decouples segmental log-prob vs tone-digit/boundary log-prob for MBR fusion.
  - Compact 6L d=256 RoPE-Transformer (~3.9M params/dir -> ~8.0 MB total QUInt8 ONNX!).
  - Stage 1 (271h: reliable + religious + Train_uncertain_repaired_m3) -> Stage 2 (Clean-Only Cooldown).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
for p in (str(SRC_DIR), str(DATA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_cv import VAL_RELIGIOUS_BOOK  # noqa: E402
from syllabify import syllabify  # noqa: E402
from train_dual_causal_syl_lm import CausalRoPEBlock, LengthBucketBatchSampler, RMSNorm, _build_rope_cache  # noqa: E402

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
TONE_DIGITS = frozenset("12345")


class CharVocab:
    def __init__(self, chars: Sequence[str]):
        self.id_to_ch = ["<pad>", "<bos>", "<eos>", "<unk>"] + list(chars)
        self.ch_to_id = {c: i for i, c in enumerate(self.id_to_ch)}
        self.tone_ids = sorted(self.ch_to_id[c] for c in TONE_DIGITS if c in self.ch_to_id)
        self.space_id = self.ch_to_id.get(" ", -1)

    @classmethod
    def fit(cls, texts: Sequence[str]) -> "CharVocab":
        s = set()
        for t in texts:
            s.update(t)
        return cls(sorted(s))

    def encode(self, text: str, reverse: bool = False, max_len: int = 384) -> List[int]:
        if reverse:
            text = text[::-1]
        ids = [BOS_ID]
        g = self.ch_to_id.get
        for ch in text[: max_len - 2]:
            ids.append(g(ch, UNK_ID))
        ids.append(EOS_ID)
        return ids

    def to_dict(self) -> Dict:
        return {"id_to_ch": self.id_to_ch}

    @classmethod
    def from_dict(cls, d: Dict) -> "CharVocab":
        return cls(d["id_to_ch"][4:])


class CharLMDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[int], int, float]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_char(batch):
    B = len(batch)
    T = max(len(x[0]) for x in batch)
    ids = np.zeros((B, T), dtype=np.int64)
    dom = np.zeros((B,), dtype=np.int64)
    wts = np.zeros((B,), dtype=np.float32)
    for i, (seq, d, w) in enumerate(batch):
        ids[i, : len(seq)] = seq
        dom[i] = d
        wts[i] = w
    return torch.from_numpy(ids), torch.from_numpy(dom), torch.from_numpy(wts)


class SubSylCausalCharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_head: int = 4,
        d_ff: int = 768,
        max_seq: int = 400,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.emb_dom = nn.Embedding(2, d_model)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_head, d_ff, dropout) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight tying!

        cos, sin = _build_rope_cache(max_seq, d_model // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        mask = torch.triu(torch.full((max_seq, max_seq), -1e4, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward_logits(self, ids: torch.Tensor, dom_id: torch.Tensor) -> torch.Tensor:
        x_in = ids[:, :-1]
        T = x_in.shape[1]
        x = self.in_drop(self.emb(x_in) + self.emb_dom(dom_id).unsqueeze(1))
        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        cb = self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin, cb)
        return self.head(self.norm_f(x))


class ONNXCharScorerWrapper(nn.Module):
    def __init__(self, core: SubSylCausalCharLM):
        super().__init__()
        self.core = core

    def forward(
        self,
        ids: torch.Tensor,
        dom_id: torch.Tensor,
        seg_mask: torch.Tensor,
        tone_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.core.forward_logits(ids, dom_id)  # (B, T-1, V)
        tgt = ids[:, 1:]
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
        seg_lp = (tok_lp * seg_mask).sum(dim=-1)
        tone_lp = (tok_lp * tone_mask).sum(dim=-1)
        return seg_lp, tone_lp


@torch.no_grad()
def eval_char_lm(model: SubSylCausalCharLM, loader: DataLoader, device: torch.device, tone_id_set: set) -> Dict[str, float]:
    model.eval()
    tot_nll = 0.0
    tot_chars = 0
    tot_syls = 0
    for ids, dom, _ in loader:
        ids, dom = ids.to(device), dom.to(device)
        tgt = ids[:, 1:]
        mask = (tgt != PAD_ID).float()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model.forward_logits(ids, dom)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)
        tot_nll += float((loss * mask).sum().item())
        tot_chars += int(mask.sum().item())
        # Approx syllables = spaces + EOS
        tot_syls += int(((tgt == EOS_ID) | (tgt == 4)).sum().item())
    bpc = tot_nll / max(1, tot_chars) / math.log(2.0)
    nll_char = tot_nll / max(1, tot_chars)
    return {"nll_char": nll_char, "bpc": bpc, "ppl_char": math.exp(min(15.0, nll_char))}


def load_syl_strings(data_dir: Path, repaired_csv: Path, include_val: bool = False):
    rel = pd.read_csv(data_dir / "Train_reliable.csv")
    bib = pd.read_csv(data_dir / "Train_religious.csv")
    val_g = rel[rel["recommended_validation"] == 1]
    tr_g = rel if include_val else rel[rel["recommended_validation"] == 0]
    val_b = bib[bib["book"] == VAL_RELIGIOUS_BOOK]
    tr_b = bib if include_val else bib[bib["book"] != VAL_RELIGIOUS_BOOK]

    def _conv(series):
        out = []
        for s in series.fillna("").astype(str):
            sy = syllabify(s).strip()
            if sy:
                out.append(sy)
        return out

    gen_tr = _conv(tr_g["transcription"])
    bib_tr = _conv(tr_b["transcription"])
    gen_va = _conv(val_g["transcription"])
    bib_va = _conv(val_b["transcription"])

    rep_tr: List[str] = []
    if repaired_csv.is_file():
        df_u = pd.read_csv(repaired_csv)
        if "repair_quality" in df_u.columns:
            df_u = df_u[df_u["repair_quality"] != "drop"]
        col = "transcription" if "transcription" in df_u.columns else df_u.columns[-1]
        rep_tr = _conv(df_u[col])
    return gen_tr, bib_tr, rep_tr, gen_va, bib_va


def train_dir(
    direction: str,
    vocab: CharVocab,
    gen_tr: List[str],
    bib_tr: List[str],
    rep_tr: List[str],
    gen_va: List[str],
    bib_va: List[str],
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    rev = (direction == "r2l")
    t0 = time.time()
    print(f"\n================ TRAINING {direction.upper()} SUB-SYL CHAR RoPE-LM ================", flush=True)

    def _pack(xs: Sequence[str], dom: int, w: float):
        return [(vocab.encode(s, reverse=rev, max_len=args.max_len), dom, w) for s in xs]

    s1 = _pack(gen_tr, 0, 1.0) + _pack(bib_tr, 1, 1.4) + _pack(rep_tr, 0, 0.65)
    s2 = _pack(gen_tr, 0, 1.0) + _pack(bib_tr, 1, 1.2)
    vg = _pack(gen_va, 0, 1.0)
    vb = _pack(bib_va, 1, 1.0)

    dl_s1 = DataLoader(CharLMDataset(s1), batch_sampler=LengthBucketBatchSampler([len(x[0]) for x in s1], args.batch_size, seed=args.seed), num_workers=0, collate_fn=collate_char)
    dl_s2 = DataLoader(CharLMDataset(s2), batch_sampler=LengthBucketBatchSampler([len(x[0]) for x in s2], args.batch_size, seed=args.seed + 1), num_workers=0, collate_fn=collate_char)
    dl_vg = DataLoader(CharLMDataset(vg), batch_size=96, shuffle=False, num_workers=0, collate_fn=collate_char)
    dl_vb = DataLoader(CharLMDataset(vb), batch_size=96, shuffle=False, num_workers=0, collate_fn=collate_char)

    model = SubSylCausalCharLM(
        vocab_size=len(vocab.id_to_ch),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_head=args.n_head,
        d_ff=args.d_ff,
        max_seq=args.max_len + 8,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [{direction.upper()}] V={len(vocab.id_to_ch)} params={n_params/1e6:.2f}M | s1={len(s1):,} s2={len(s2):,}", flush=True)

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tone_id_t = torch.tensor(vocab.tone_ids, device=device, dtype=torch.long)

    best_score = 1e9
    best_state = None
    best_metrics = None

    def _run(dl: DataLoader, epochs: int, lr_max: float, lr_min: float, stage: str):
        nonlocal best_score, best_state, best_metrics
        opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.02, betas=(0.9, 0.98))
        tot_steps = max(1, epochs * len(dl))
        warmup = max(30, int(0.05 * tot_steps))
        step = 0
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            te = time.time()
            for ids, dom, wts in dl:
                step += 1
                if step <= warmup:
                    lr = lr_max * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, tot_steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                ids, dom, wts = ids.to(device), dom.to(device), wts.to(device)
                tgt = ids[:, 1:]
                mask = (tgt != PAD_ID).float()
                is_tone = torch.isin(tgt, tone_id_t).float()
                # 1.5x emphasis on tone digit characters
                cw = mask * (1.0 + 0.5 * is_tone)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model.forward_logits(ids, dom)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none", label_smoothing=0.01).view_as(tgt)
                    per_utt = (ce * cw).sum(dim=-1) / cw.sum(dim=-1).clamp(min=1.0)
                    loss = (per_utt * wts).sum() / wts.sum().clamp(min=1e-6)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                n_b += 1

            mg = eval_char_lm(model, dl_vg, device, set(vocab.tone_ids))
            mb = eval_char_lm(model, dl_vb, device, set(vocab.tone_ids))
            comp_nll = 0.678431 * mg["nll_char"] + 0.321569 * mb["nll_char"]
            mark = ""
            if comp_nll < best_score:
                best_score = comp_nll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"gen": mg, "rel": mb, "comp_nll_char": comp_nll, "stage": stage, "epoch": ep}
                mark = " *BEST*"
            print(
                f"  [{direction.upper()} {stage} Ep {ep}/{epochs} ({time.time()-te:.1f}s)] "
                f"loss={ep_loss/max(1,n_b):.4f} | GEN bpc={mg['bpc']:.4f} ppl={mg['ppl_char']:.3f} | "
                f"REL bpc={mb['bpc']:.4f} ppl={mb['ppl_char']:.3f} | comp={comp_nll:.4f}{mark}",
                flush=True,
            )

    _run(dl_s1, args.s1_epochs, args.lr, args.lr * 0.12, "S1-271h")
    if args.s2_epochs > 0:
        if best_state is not None:
            model.load_state_dict(best_state)
        _run(dl_s2, args.s2_epochs, args.lr * 0.15, args.lr * 0.015, "S2-Clean")

    if best_state is not None:
        model.load_state_dict(best_state)

    pt_path = out_dir / f"{args.prefix}_{direction}.pt"
    torch.save({"state_dict": best_state, "vocab": vocab.to_dict(), "args": vars(args), "metrics": best_metrics}, pt_path)

    # Export ONNX -> QUInt8!
    model_cpu = model.cpu().eval()
    wrapper = ONNXCharScorerWrapper(model_cpu).eval()
    fp32_onnx = out_dir / f"{args.prefix}_{direction}_fp32.onnx"
    q8_onnx = out_dir / f"{args.prefix}_{direction}_quint8.onnx"

    d_ids = torch.ones((2, 32), dtype=torch.long)
    d_dom = torch.zeros((2,), dtype=torch.long)
    d_sm = torch.ones((2, 31), dtype=torch.float32)
    d_tm = torch.zeros((2, 31), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (d_ids, d_dom, d_sm, d_tm),
            str(fp32_onnx),
            input_names=["ids", "dom_id", "seg_mask", "tone_mask"],
            output_names=["seg_logp", "tone_logp"],
            dynamic_axes={
                "ids": {0: "B", 1: "T"},
                "dom_id": {0: "B"},
                "seg_mask": {0: "B", 1: "Tm1"},
                "tone_mask": {0: "B", 1: "Tm1"},
                "seg_logp": {0: "B"},
                "tone_logp": {0: "B"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(q8_onnx),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    if fp32_onnx.is_file():
        fp32_onnx.unlink()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(q8_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    b12 = np.ones((12, 84), dtype=np.int64)
    m12 = np.ones((12, 83), dtype=np.float32)
    t_b0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, {"ids": b12, "dom_id": np.zeros((12,), dtype=np.int64), "seg_mask": m12, "tone_mask": m12})
    ms12 = (time.perf_counter() - t_b0) * 1000.0 / 10.0

    sz_mb = q8_onnx.stat().st_size / 1e6
    print(f"  [{direction.upper()} EXPORTED] {q8_onnx.name} ({sz_mb:.2f} MB) | 1-core 12-cand={ms12:.1f} ms/utt (~{ms12/8000:.4f} RTF) | elapsed={time.time()-t0:.1f}s", flush=True)
    return {"direction": direction, "onnx": str(q8_onnx), "size_mb": round(sz_mb, 3), "ms_12cand": round(ms12, 2), "best_metrics": best_metrics}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repaired-csv", default=str(DATA_DIR / "Train_uncertain_repaired_m3.csv"))
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "artifacts" / "neural_lm"))
    ap.add_argument("--prefix", default="dual_char_lm_6L_cv")
    ap.add_argument("--include-val-in-train", action="store_true")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--s1-epochs", type=int, default=8)
    ap.add_argument("--s2-epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_tr, bib_tr, rep_tr, gen_va, bib_va = load_syl_strings(DATA_DIR, Path(args.repaired_csv), include_val=args.include_val_in_train)
    print(f"Loaded syl strings: gen_tr={len(gen_tr):,} bib_tr={len(bib_tr):,} rep_tr={len(rep_tr):,} | val_g={len(gen_va):,} val_b={len(bib_va):,}", flush=True)

    vocab = CharVocab.fit(gen_tr + bib_tr + rep_tr)
    (out_dir / f"{args.prefix}_vocab.json").write_text(json.dumps(vocab.to_dict(), ensure_ascii=False), encoding="utf-8")
    print(f"CharVocab V={len(vocab.id_to_ch)}: {repr(''.join(vocab.id_to_ch[4:]))}", flush=True)

    r_l2r = train_dir("l2r", vocab, gen_tr, bib_tr, rep_tr, gen_va, bib_va, out_dir, args, device)
    r_r2l = train_dir("r2l", vocab, gen_tr, bib_tr, rep_tr, gen_va, bib_va, out_dir, args, device)
    summary = {
        "prefix": args.prefix,
        "total_size_mb": round(r_l2r["size_mb"] + r_r2l["size_mb"], 3),
        "total_ms_12cand": round(r_l2r["ms_12cand"] + r_r2l["ms_12cand"], 2),
        "l2r": r_l2r,
        "r2l": r_r2l,
    }
    (out_dir / f"{args.prefix}_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DUAL-CAUSAL CHAR-LM COMPLETE: {summary['total_size_mb']:.2f} MB, {summary['total_ms_12cand']:.1f} ms/utt ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
