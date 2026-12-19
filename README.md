# Fongbe Tonal ASR — Open-Weight Multi-Paradigm Speech Recognition

Open-weight models, pure-CPU ONNX Runtime inference engine, training/quantization pipelines, and empirical research ledger for **tonal Automatic Speech Recognition (ASR) in Fongbe (`fon`)**, built for the Zindi *Frugal Tonal ASR Challenge for Fongbe* (`1-core x86-64 CPU`, `<= 1.0 GB` disk, `<= 2.0 GB` RAM, `RTF <= 1.0`).

- **Open Weights (Hugging Face):** [`generallyjustmina/fongbe-tonal-asr`](https://huggingface.co/generallyjustmina/fongbe-tonal-asr) (`~4.7 GB` full release: QInt8 ONNX 4-family stack + FP16/BF16 PyTorch checkpoints + Whisper-large-v3-turbo Fongbe + auxiliary LMs/BiTone/CRF/T09v2 AED)
- **Best Public Leaderboard Score:** **`0.06968`** Syllable-WER (Sub #15 4-family ensemble, `0.075695` 3,707-clip Val OOF)
- **Empirical Research Ledger:** [`docs/KNOWLEDGE_LEDGER.md`](docs/KNOWLEDGE_LEDGER.md) (`27` verified facts + `11` falsified dead ends)

---

## Quickstart (Pure CPU ONNX — Zero PyTorch Required)

```bash
git clone https://github.com/Senthemodder/fongbe-tonal-asr.git
cd fongbe-tonal-asr
pip install -r requirements.txt

# 1. Flagship single model (w2v-bert-2.0 QInt8 ONNX, 594 MB, ~0.39 RTF on 1 CPU core)
python transcribe.py path/to/fongbe_clip.wav --syllabify

# 2. Ultra-lightweight model (Whetten-Fon 101M QInt8 ONNX, 108 MB)
python transcribe.py path/to/fongbe_clip.wav --model whetten --syllabify

# 3. 4-Family cross-rate CTC ensemble (w2v-bert + Qwen3-AuT + Whetten-Fon + FastConformer-FR)
python transcribe.py path/to/fongbe_clip.wav --model ensemble --syllabify

# 4. Standalone Whisper-large-v3-turbo Fongbe (809M BF16 PyTorch, GPU recommended)
pip install -r requirements-train.txt
python transcribe_whisper.py path/to/fongbe_clip.wav --domain general --syllabify
```

Weights download automatically from [`generallyjustmina/fongbe-tonal-asr`](https://huggingface.co/generallyjustmina/fongbe-tonal-asr) and cache locally. Pass `--model-dir ./weights` for 100% offline inference.

---

## Model Zoo & Verified Benchmarks

All validation metrics are measured verbatim across **all 3,707 official dual-slice validation clips** (`2,396` unseen-speaker General clips weighted `0.678431` + `1,311` held-out Religious `1KI` clips weighted `0.321569`; lower Syllable-WER is better):

| Model / CLI Flag | Upstream Backbone (License) | Architecture / Frame Rate | ONNX (QInt8) | PyTorch | Val Comp (Greedy) | Val General | Val Religious |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Sub #15 Full 4-Family Stack** | 4 CTC families + 5-gram/6L Neural LMs + BiTone + Joint CRF + T09v2 AED | Cross-Rate MBR + Span-MBR | `1,052 MB` (4 ONNX) | — | **`0.075695` OOF** (`0.06968` LB) | **`0.100316`** | **`0.0244`** |
| **Mega-M1 V4** (`--model mega-m1-v4`) | [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0) (MIT, 581M) | 24L Conformer CTC (50 Hz) + 12-ch Tonal FiLM + WLS + SC-CTC | `593.7 MB` | `1,165.0 MB` | **`0.085816`** (`0.080529` w/ Word 5-gram) | `0.112826` | `0.028833` |
| **Whisper-v3-turbo Fongbe P-02C** (`transcribe_whisper.py`) | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT, 809M) | Autoregressive Seq2Seq (32L enc + 4L dec, Byte-BPE) | — | `1,669.6 MB` (BF16) | **`0.106541`** | `0.131624` | `0.053623` (`TER 0.0190`) |
| **Qwen3-ASR-0.6B Wave-5 SLERP** (`--model qwen3`) | [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (Apache-2.0) | 18L AuT CTC (26 Hz) + 12-ch Tonal FiLM | `234.0 MB` | `377.1 MB` | **`0.109852`** | `0.142061` | `0.041898` |
| **Whetten-Fon 101M Wave-5** (`--model whetten`) | [`whettenr/asr-fon-with-diacritics`](https://huggingface.co/whettenr/asr-fon-with-diacritics) (Apache-2.0) | 12L RoPE Conformer CTC (25 Hz) + Tonal FiLM | `108.1 MB` | `210.4 MB` | **`0.131727`** | `0.169409` | `0.052227` |
| **FastConformer-FR 17L Wave-5** (`--model fcfr`) | [`nvidia/stt_fr_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_fr_fastconformer_hybrid_large_pc) (CC-BY-4.0) | 17L FastConformer CTC (12.5 Hz) + Tonal FiLM | `116.6 MB` | `221.6 MB` | **`0.148480`** | `0.185785` | `0.069777` |

### Auxiliary Open-Weight Artifacts (in `aux/` on Hugging Face)
- `aux/vocab.json` — Canonical 68-symbol atomic vowel+tone CTC vocabulary (`MD5: 5920aac9723560f5d89ead41b9284c0f`).
- `aux/w2vbert_fbank_basis.npz` (`160 KB`) & `aux/whetten_fbank80_constants.npz` (`65 KB`) — Exact pure-NumPy filterbank constants (`< 2e-6` max abs diff vs. HF `SeamlessM4TFeatureExtractor` and SpeechBrain `Fbank`).
- `aux/dual_5gram_324h_1b_full.npz` (`4.66 MB`) & `aux/dual_5gram_r2_all67k_180_full.npz` (`5.21 MB`) — 8-bit uniform-quantized Kneser-Ney 5-gram syllable LMs (`< 0.02` nats error, zero KenLM dependency).
- `aux/dual_char_lm_6L_full_1b_{l2r,r2l}_quint8.onnx` (`4.74 MB × 2`) & `aux/dual_syl_lm_6L_full_1b_{l2r,r2l}_quint8.onnx` (`9.63 MB × 2`) — Bidirectional 6-layer causal neural LMs.
- `aux/bitone_8L_full_1b_quint8.onnx` (`9.78 MB`) & `aux/joint_crf_6L_full_1b_quint8.onnx` (`8.70 MB`) — Bidirectional tone & joint syllable CRF rescorers.
- `aux/t09_v2_d384_s1b/*.onnx` (`35.0 MB` total) — Dual-direction (L2R/R2L) neural AED candidate rescorer.
- `aux/v5_recipe_sub15_full.npz`, `aux/rel_hightone_calibrator_sub15_full.json`, `aux/domain_router.npz` — Sub #15 ensemble recipe, calibrator, and leak-free acoustic domain router.

---

## Key Technical Highlights & Empirical Lessons

1. **Atomic Vowel+Tone CTC Tokenization (`vocab.json`, 68 tokens):** In tonal speech, F0 pitch is produced simultaneously with the vowel nucleus. Binding tone digits atomically onto vowels (`a1`, `ɔ1`, `ɛ3`, `n1`) beat NFD separate combining-mark CTC by **`-156.7 bps`** composite (`-199.1 bps` general, `-1,448 bps` low-tone TER) in controlled A/B tests (`H-007`).
2. **12-Channel Declination-Free Tonal Physics (`fongbe_asr/features.py`):** Pure-NumPy Boersma window-corrected NACF pitch + `±0.75 s` local sliding-window declination-free semitones + `±2`-frame rising-tone slopes + sub-band spectral tilt (`< 2.5 ms` per 8s utterance on 1 CPU core).
3. **Selective Per-Channel QInt8 ONNX Quantization (`research/export/export_qint8_pc_rr.py`):** Protecting 22–26 sensitive front-end/output nodes preserves `cos >= 0.9998` and `99.48%` argmax agreement (`+2.74 bps` quant tax on Mega-M1 V4, `0.39` 1-core CPU RTF).
4. **Cross-Paradigm Self-Distillation Law (`K-035`):** Distilling `Mega-M1 V4` pseudo-labels into `Whisper-large-v3-turbo` improved solo Whisper greedy WER by **`-55.6 bps`** (`0.1121 -> 0.1065`) and expanded pairwise oracle to **`-92.7 bps`** (`579` beats), *but* lost **`65%`** of its additive ensemble gain when stacked back onto `Mega-M1 V4` (`-1.57 bps` vs. Pure-Gold Whisper `-4.46 bps`).
5. **Full-Rank 809M Whisper Fine-Tuning on 8 GB VRAM (`K-033`):** Uniform BF16 + stochastic-rounding 8-bit AdamW + manual KV-cached greedy decoding (bypassing HF `WhisperGenerationMixin` `begin_suppress_tokens` traps) fits full-rank 809M Whisper fine-tuning inside `5.72 GB` peak VRAM.

---

## Repository Layout

```text
fongbe-tonal-asr/
├── transcribe.py               # Standalone pure-CPU ONNX CLI (auto-downloads HF weights)
├── transcribe_whisper.py       # Standalone PyTorch CLI for Whisper-large-v3-turbo Fongbe
├── vocab.json                  # Canonical 68-symbol atomic tonal CTC vocabulary
├── fongbe_asr/                 # Zero-PyTorch runtime library
│   ├── text.py                 # Fon NFD normalization, atomic decoding, and syllabify()
│   ├── features.py             # Pure-NumPy frontends (W2V-BERT, Whisper, NeMo, SB, Tonal Physics)
│   └── decoder.py              # Single-model & 4-family cross-rate ONNX inference
├── research/                   # Reproducible training, export, and rescoring scripts
│   ├── training/               # CTC, Whisper, BiTone, Joint CRF, Neural LM, SLERP trainers
│   ├── export/                 # Protected QInt8 & selective W4A8 ONNX exporters
│   └── decoding/               # Compact 5-gram LM, cross-rate fusion, MBR/Span-MBR, gate
├── docs/
│   └── KNOWLEDGE_LEDGER.md     # Complete 42-entry empirical falsification ledger
├── LICENSE                     # MIT License (original code)
└── THIRD_PARTY_LICENSES.md     # Upstream backbone licenses (MIT / Apache-2.0 / CC-BY-4.0)
```

---

## License & Dataset Notice

- Original code and scripts are licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- Fine-tuned open weights inherit their respective upstream licenses (**MIT**, **Apache-2.0**, **CC-BY-4.0**) — see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- **No competition audio or transcript datasets are redistributed** in this repository or on Hugging Face.
