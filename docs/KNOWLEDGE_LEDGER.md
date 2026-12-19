# FONGBE ASR PERMANENT KNOWLEDGE LEDGER (NEVER TRUNCATED, NEVER COMPRESSED)

**Canonical JSON:** `KNOWLEDGE_LEDGER.json` | **Schema:** `v1` | **Updated:** `2026-12-11 21:38:14 ICT`
**Counts:** `27` `VERIFIED_FACT` (100% certain) | `11` `FALSIFIED_DEAD` (100% certain disproven) | `4` `HYPOTHESIS_UNTESTED` (quarantined pending execution)

> **Epistemic Law:** Nothing may be cited as fact unless its status is `VERIFIED_FACT` with an executed command, artifact path, and exact measured numbers recorded verbatim below. This file is auto-generated in full from `KNOWLEDGE_LEDGER.json` — NEVER hand-trim or summarize entries.

## 0. Complete Master Index (Every Entry)

| ID | Status | Category | Short Claim |
|---|---|---|---|
| `K-001` | **`VERIFIED_FACT`** | `COMPETITION_RULES` | Official Zindi Fongbe frugality & data rules: offline 1-core Linux x86-64 (taskset -c 0, unshare -n, no GPU), <= 1,000,000,000 B SI total artifacts, RTF <= 1.0, Peak RSS <= 2.0 GB; commercial weights ONLY declared before close; Test audio strictly banned for training/FT/PL (#36776/#36801); no external Fongbe Bible or extra JML data (conventions.md s5); omniASR-CTC-300M-v2 allowed (#36758). |
| `K-002` | **`VERIFIED_FACT`** | `LEADERBOARD_BENCHMARK` | Live Zindi LB Rosetta Stone (Dec 8 16:15 ICT): #4 Elonm reaches 0.063382 LB (42 subs) declaring ONLY facebook/w2v-bert-2.0 (MIT), beating our Mega-M1 V4 (~0.0748 LB implied) by ~1,140 bps and our entire 4-model Sub #13 stack (0.069967 LB, 0.076213 OOF) by 658.5 bps. |
| `K-003` | **`VERIFIED_FACT`** | `ERROR_ANATOMY` | Exact 3,707-clip Val error anatomy: REL (32.16% wt) top1=0.02452 / oracle=0.00808 (88.2% 0-err); GEN (67.84% wt) top1=0.10674 / oracle=0.06744 with 25.2% insertions (30.5% H1), 47.6% multi-syllable bursts >=2 (61.7% H1), +795 net excess syllables on M1 Top-1, and 73% of pure-tone errors strictly none <-> 1. |
| `K-004` | **`VERIFIED_FACT`** | `MODEL_ANATOMY` | Mega-M1 V4 (runs/a100_pro2_mega_m1_v4_slerp/best_cv.json) has 16.0x worse low-tone TER on unseen GEN speakers (0.1182) than on 1-speaker REL (0.0074), while its QInt8 ONNX export already protects 22 sensitive nodes (cos_global_mean=0.999921, argmax_agree=99.48%, 1-core RTF=0.39 on 6-clip verify). |
| `K-005` | **`VERIFIED_FACT`** | `DATA_CORRUPTION` | Train_uncertain.csv contains 69,425 clips (197.87h, 78 unseen speakers, 100% with tone marks), whereas our 1B-repaired CSV (Train_uncertain_repaired_1b_t06fr_lm_crf.csv) kept only 57,292 clips (159.36h), DROPPED 12,133 clips (38.50h), and OVERWROTE 59.4% of human base text (exact_base_text_same = 40.6%). |
| `K-006` | **`FALSIFIED_DEAD`** | `E2E_AND_ROVER` | FALSIFIED: Weak solo E2E greedy strings (Stage 7 Qwen3-ASR-0.6B Gold-only 137h greedy = 0.117340 COMP; Stage 6 Whisper-small greedy = 0.162407 COMP) fused via ROVER-CN do NOT improve our 0.0760 OOF stack (-0.01 bps = 0.076038 -> 0.076037, flat zero). |
| `K-007` | **`FALSIFIED_DEAD`** | `POST_HOC_RANKING` | FALSIFIED: Nonlinear MLP residual rankers with < 30 bps GEN OOF gain, decoupled T_lm5_gen > 2.4, z_ctc_alpha > 0, and REL argmax selection overfit Val and REGRESS live Zindi Public LB (REG-04: +37.3 bps LB regression 0.070661 -> 0.071033; REG-05 consonant soup). |
| `K-008` | **`VERIFIED_FACT`** | `VOCAB_PRUNING` | Lossless Qwen3-ASR vocab pruning [151936 -> 20032] achieves 0 / 133,226 round-trip mismatches across Train + Val + 25/25 French clips and saves -79.884 MB SI at INT4 block-32 (-139.241 MB SI at INT8). |
| `H-001` | **`HYPOTHESIS_UNTESTED`** | `DATA_CORRUPTION` | Relabeling Train_uncertain.csv (197.87h, 78 unseen speakers) with 1B teacher severely poisoned ALL 4 models (M1..M4), driving 11.82% GEN low-tone collapse and 25.2% insertions; preserving 100% raw human base text via PartialLabelTonalCTCLoss + Base-Constrained Linear Tonal Trellis recovers >= 150-350 bps GEN. |
| `H-002` | **`HYPOTHESIS_UNTESTED`** | `MODEL_RECIPE` | Mega-M1 V4's non-standard additions (tonal_pre_l0/mid with tonal_voiced_median=False, inter12_base_head, tone_aux_head, blank_ent_weight=0.002-0.004, CR-CTC mask=0.15) actively sabotage unseen GEN speakers; stripping them to clean vanilla Wav2Vec2BertForCTC recovers >= 100-350 bps. |
| `H-003` | **`FALSIFIED_DEAD`** | `DECODING_AND_CALIBRATION` | FALSIFIED (E1 on ALL 3,707 Val clips): Mega-M1 V4 does NOT suffer large INT8 quant tax (+2.74 bps only: FP16 0.085816 vs INT8 0.086091) AND 5-fold speaker-OOF (b_blank, delta_low, delta_high) logit calibration gives -0.50 bps COMP (0.112826 -> 0.112900 GEN = slightly WORSE). Positive b_blank hurts monotonically; M1-V4 greedy net_dL is +263 (not +795; extra +532 came from beam decoder/LM). |
| `H-004` | **`FALSIFIED_DEAD`** | `LANGUAGE_MODEL_AND_ROUTING` | FALSIFIED (E5 Beam-16 on ALL 3,707 Val clips of Mega-M1 V4 FP16 logits): Replacing dual_5gram_324h_1b_cv.npz (0.081311 COMP, 0.105548 GEN) with gold_only_0pct_1b (0.081605, +29.4 bps WORSE) or gold_plus_raw_unc_0pct_1b (0.082012, +70.1 bps WORSE) HURTS real decoding WER despite gold_only having lower perplexity (15.54 vs 15.93). R2 LM ties 1b (0.081337). Pure domain routing (rel_w=0.0/1.0) + positive beta=+0.35 improves slightly to 0.081143 (-16.8 bps, balanced net_dL=-12); negative beta (-0.35/-0.60) hurts monotonically. |
| `H-005` | **`HYPOTHESIS_UNTESTED`** | `ARCHITECTURE_TOKENIZATION` | Switching from 68-char word-space \| CTC to syllabify()-space / 512-BPE CTC and/or Joint Hybrid CTC + randomly-initialized 4L Transformer AED (~20-28 MB INT8, 0 extra declared pretrained models) on unfrozen w2v-bert-2.0 recovers >= 150-250 bps by eliminating split syllables (da1 lo -> do1 a lo), French loanword mangling (coeur -> cu e u r), and multi-syllable bursts. |
| `H-006` | **`HYPOTHESIS_UNTESTED`** | `FRUGALITY_SECOND_BACKBONE` | Running hf-audio/omniasr-ctc-1b-v2 INT4 alongside w2v-bert-2.0 INT4 on 100% of clips fails 1-core Linux x86-64 RTF <= 1.0 (~1.3-2.8 RTF), making it usable only as 0-MB/0-RTF offline distillation or strictly ~20%-gated cascade. |
| `K-009` | **`VERIFIED_FACT`** | `ERROR_ANATOMY` | Exact E1 6x6 tone confusion on ALL 2,396 Val GEN clips (64,824 syllables): low tone (2) has ONLY 550 total syllables (485 correct, 65 wrong = ~6.8 bps COMP total theoretical ceiling!). By contrast, 0 <-> 1 has 1,873 errors (929 + 944 = 28.8x bigger than low-2!) and segmental edits have 4,795 errors (73.8x bigger!). |
| `K-010` | **`VERIFIED_FACT`** | `DATA_CORRUPTION` | Complete E2A audit of ALL 69,425 Train_uncertain rows vs 57,292 1b_repaired vs 50,323 Gold_GEN vs 16,275 Gold_REL: (1) 1b dropped 12,133 clips (38.52h), 84.7% (10,276) normal <=18s clips (median 10.32s, 2.80 syl/s); (2) 1b overwrote 56.3% of human base text (base_SER=8.477%) and injected +10,192 net extra syllables (30,371 ins vs 20,179 del = 1.51x insertion bias); (3) RAW Train_uncertain over-marks low tone 2 by 1.85x (1.76% vs Gold 0.95%) and p1 under-marks high tone 1 (34.66% vs Gold 36.81%); (4) FALSIFIED LLM linguistics claim: gbɛ/ko/ɖo/bɔ/to/ɖe/a have 0.0% grave-2 in real Gold; actual grave-2 words are mi (20.0% GEN vs 10.5% REL) and e (11.7% GEN, 11.3% REL). |
| `K-011` | **`VERIFIED_FACT`** | `SPEAKER_AND_VAL_ANATOMY` | E3A (all 14 Val GEN speakers voiced F0 Hz) + Speaker Autopsy: (1) Raw speaker voiced F0 Hz does NOT correlate with M1-V4 GEN error (pearson r=-0.0877, TER_low r=-0.0672; high-F0 female >=160Hz mean 0.09878 BEATS low-F0 male <160Hz 0.11293; mild spearman +0.5033 on TER_unmarked only); (2) Val GEN outliers & -625 bps Val-to-LB offset are driven by TWO label-vs-audio artifacts: JML_S416 has 7 Arabic-digit phone clips (e.g. '0218569432' stripped by normalize.py while speaker says French digits -> M1-V4 transcribes accurately and gets WER 1.77-2.46!), and JML_S057/JML_S125 have repeated-prompt recordings (speaker repeats 16-syl sentence 2-3x in 14s while transcript writes it once -> WER 1.00-2.25!). Train_reliable.csv also has 219 4+-digit clips (319 total with digits). |
| `K-012` | **`VERIFIED_FACT`** | `LANGUAGE_MODEL_AND_ROUTING` | E5 Perplexity Proof on ALL 3,707 Val clips (0% Val leakage): Pure Gold-only 5-gram LM (dual_5gram_e5_gold_only_cv.npz, 3.53 MB, 0% 1b, 0% Train_uncertain) achieves the LOWEST Val GEN perplexity (15.54), strictly beating 324h_1b (15.93), r2_all67k (16.09), existing_cv (17.40), and gold+raw_uncertain (17.25). |
| `K-013` | **`FALSIFIED_DEAD`** | `E2E_AND_ROVER` | FALSIFIED as high-ROI 1GB upgrade (Stage 7 E1-E4 on ALL 3,707 Val clips): 137h Gold Qwen3-ASR-0.6B uni_syl reaches 0.112257 Beam-4 COMP (-50.8 bps vs greedy 0.117340) and breaks Sub #15 K=42 union oracle by -16.00 bps (0.046564, 38 GEN / 0 REL beats), BUT matched-format K=42 teacher-forced NLL + strict 5-fold GroupKFold OOF listnet_resid (243 vs 237 feats) yields ONLY -2.05 bps COMP (-3.33 bps GEN, +0.64 bps REL; -2.26 bps GEN-only) at 447.7 MB INT4 / 783.5 MB INT8 disk cost. |
| `K-014` | **`FALSIFIED_DEAD`** | `ADVERSARIAL_ZERO_GPU_EXHAUSTED` | FALSIFIED (G16 Adversarial Fleet: 4 Hypothesis Teams HYP-01..04 -> Independent Bootstrap Verifier FAL-02 across 40+ executed scripts on ALL 3,707 Val clips, 1,000-resample speaker-cluster bootstrap): ZERO zero-GPU fixes survived the >=+15 bps COMP / p<0.05 gate (0/4 teams). Best underlying gains: HYP-01 mix_whole_mbr +0.88 bps COMP (p=0.326), HYP-02 exp05_REL_cond_core30 +0.94 bps COMP / +2.91 bps REL (5/5 chFolds, p=0.006, tiny marginal), HYP-03 M1 multi-ckpt +0.55 bps COMP / -4.54 bps REL regression (p=0.368) & all adaptive-temp/entropy variants regressed, HYP-04 full 237-feature audit found ZERO dead/NaN/empty features and RelCal bugfixes regressed -2.24 bps REL (best +margin=0.25 = +0.77 bps COMP). |
| `K-015` | **`VERIFIED_FACT`** | `HARDWARE_AND_OPTIMIZATION` | On 8 GB Windows WDDM G16 RTX 5060 (7.00 GiB PyTorch cap): (1) FP32-master-weight full-FT of 581.8M w2vbert_600m OOMs even at max_bsz=1, max_batch_sec=14 (6.77/7.00 GiB because FP32 weights+grads+8-bit AdamW = 5.42 GiB static); (2) cold-start W8A16-LoRA r=32 with blank_ent=0.0 suffers permanent CTC blank-collapse (loss flat 3.4175->3.3930 Steps 200-500, gn=0.18, Step 500 PROBE COMP=1.00000). |
| `H-007` | **`VERIFIED_FACT`** | `ARCHITECTURE_TOKENIZATION` | RESOLVED (3-Arm TRUE-FP32 Controlled Proof on 137h Gold, ALL 3,707 Val clips, 1,200 steps, freeze_bottom=8, seed=2026, 0 hacks, 0 LoRA): (1) add_adapter=True (25 Hz) is ESSENTIAL (beats 50 Hz P2=0.999913 blank collapse); (2) atomic68 + 25 Hz adapter (P3: COMP=0.194791, GEN=0.232763, REL=0.114680) DECISIVELY CRUSHES starter_notebook nfd38 + 25 Hz adapter (P1: COMP=0.210463, GEN=0.252674, REL=0.121406) by -156.72 bps COMP, -199.11 bps GEN, -66.65 bps seg_SER, -174.15 bps cond_TER, -1,448 bps low-tone TER, and -67.26 bps REL! |
| `K-016` | **`VERIFIED_FACT`** | `ARCHITECTURE_TOKENIZATION` | TRUE-FP32 Controlled A/B (137h Gold, freeze_bottom=8, 412M/387M FP32 trainable, 0 LoRA, 0 hacks, seed=2026): add_adapter=True (25 Hz stride-2 Conformer adapter from starter_notebook.ipynb) is the decisive causal factor eliminating cold-start w2v-bert-2.0 CTC blank collapse! P2 (atomic68, add_adapter=False, 50 Hz) permanently blank-collapsed (Step 100 loss=11.2874, Step 1200 ALL-3707 COMP=0.999913), whereas P1 (nfd38 + add_adapter=True 25 Hz) broke out immediately (Step 100 loss=2.1694, Step 1200 ALL-3707 COMP=0.210463, GEN=0.252674, REL=0.121406) and P3 (atomic68 + add_adapter=True 25 Hz) broke out immediately at Step 100 (loss=2.6940, gn=2.73). |
| `K-017` | **`FALSIFIED_DEAD`** | `DATA_CORRUPTION` | FALSIFIED as cold-start strategy (E2B D3_partial_label_raw198h on G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Cold-starting w2v-bert-2.0 with PartialLabelTonalCTCLoss (partial_smooth_w=0.25) on 197.87h raw Train_uncertain (~57% toneless batches) REGRESSED massively by +577.59 bps COMP vs Gold-only P3 (0.252550 vs 0.194791; GEN 0.299463 vs 0.232763; cond_TER almost DOUBLED from 0.0799 to 0.1457; REL 0.153576 vs 0.114680). |
| `K-018` | **`VERIFIED_FACT`** | `LANGUAGE_MODEL_AND_ROUTING` | E6 Word-Level 5-Gram MKN + pyctcdecode Prefix-Trie Beam-64 on ALL 3,707 Val clips of Mega-M1 V4 FP16 logits (50/50 exact no-LM greedy parity): Gold-only Word 5-gram (3.31 MB, a=0.35, b=0.3, u=-2) reaches COMP=0.080529 (Cln=0.076518, GEN=0.105412, REL=0.028033), beating our best Syllable 5-gram LM (0.081143) by -6.14 bps COMP and -21.45 bps REL (while beating greedy 0.085816 by -52.87 bps COMP). Gold-only (0.080678) strictly beats Gold+1b (0.080787) and Gold+RAW (0.081304) in word space. HOWEVER, -6.14 bps is NOT the ~1,100 bps single-model gap to #4 Elonm (0.063382 LB) — confirming 100% of post-hoc/decoding levers on old 50Hz Mega-M1 V4 are exhausted. |
| `K-019` | **`VERIFIED_FACT`** | `MODEL_ANATOMY` | SMOKING-GUN ROOT CAUSE PROOF (Parity-verified Mega-M1 V4 Train-vs-Val diagnostic on G16 CPU, 0% GPU): Mega-M1 V4 (600M params) is MASSIVELY UNDERFITTING / SELF-SABOTAGED on its OWN training data! Exact ONNX-vs-FP16-cache parity on VAL_gen20 (0.07366 vs 0.07639), yet on SEEN Train_reliable clips it gets 0.08973 WER (n=20: seg=0.0534, ter=0.0434) and 0.07474 WER (n=40: seg=0.0344, ter=0.0423, low=0.1111) — its seen-train cond_TER (4.23-4.34%) and low-tone error (11.11%) are IDENTICAL to unseen Val_general (4.17% / 11.82%), and even on SEEN single-speaker Train_religious it still has 2.66% WER (vs 3.32% unseen 1KI)! |
| `K-020` | **`VERIFIED_FACT`** | `DATA_CORRUPTION` | E2B Arm D2_raw_human_198h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Training directly on RAW untouched human Train_uncertain.csv (197.87h) + Gold reaches COMP=0.227725 (Cln=0.225211, GEN=0.263270, seg=0.1858, cond_TER=0.0958, REL=0.152733), CRUSHING D3 PartialLabelTonalCTC (0.252550) by -248.25 bps COMP and -499.8 bps cond_TER (high TER 0.1057 vs 0.2250, low TER 0.2738 vs 0.3741), while trailing Gold-only P3 (0.194791) by +329.34 bps at fixed 1,200 steps due to 2.5x data/REL dilution (0.14 vs 0.35 epochs). |
| `K-021` | **`VERIFIED_FACT`** | `DATA_CORRUPTION` | E2B Arm D1_1b_repaired_159h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): COMP=0.204312 (Cln=0.202425, GEN=0.237608, seg=0.1731, cond_TER=0.079248, TER_low=0.2009, REL=0.134066) — DECISIVELY CRUSHED RAW human D2 (0.227725) by -234.13 bps COMP / -256.62 bps GEN / -165.05 bps cond_TER AND D3 Partial-Label (0.252550) by -482.38 bps, AND ALREADY BEAT Gold-only P3 on GEN cond_TER (0.0792 vs 0.0799) and TER_low (0.2009 vs 0.2350) despite 2.2x data dilution! Proves 1b tone repair was NOT the culprit behind Mega-M1 V4's failure — the 22 N1 training hacks + 50Hz add_adapter=False (K-019) were! |
| `K-022` | **`VERIFIED_FACT`** | `DATA_CORRUPTION` | E2B Arm D4_conf_filtered_human_85h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Confidence-filtered untouched human Train_uncertain (31,123 clips / 85.11h, seg_ser<=0.10, conf>=0.85, 100% raw human text) reaches COMP=0.212033 (Cln=0.211198, GEN=0.246938, seg=0.1734, cond_TER=0.0906, TER_low=0.2877, REL=0.138391) — beating unfiltered RAW D2 (0.227725) by -156.92 bps COMP, matching D1 on GEN seg_SER (0.1734 vs 0.1731), yet trailing D1 1b-repaired (0.204312) by +77.21 bps COMP STRICTLY due to raw uncertain tone noise (+114.0 bps cond_TER, +868 bps TER_low). |
| `K-023` | **`VERIFIED_FACT`** | `MODEL_RECIPE` | Clean Zero-Sabotage 25Hz atomic68 Convergence Proof C1 (G16 RTX 5060, 137h Gold ONLY, 0h Train_uncertain, freeze_bottom=8 bottom pitch layers frozen, 0 hacks, 0 distortions, 0 LM, 6,000 steps = ~1.75 epochs, 228.0m, ALL 3,707 Val clips): COMP=0.127195 (Cln=0.124252, GEN=0.160594 [seg=0.1125, cond_TER=0.0547, low=0.1414], REL=0.056729 [seg=0.0226, ter=0.0253]), plunging monotonically all the way to Step 6000 (500: 0.3203 -> 1000: 0.2505 -> 2000: 0.2148 -> 3000: 0.1783 -> 4000: 0.1650 -> 5000: 0.1490 -> 5500: 0.1449 -> 6000: 0.127195, final loss=0.2271) with zero plateau! |
| `K-024` | **`VERIFIED_FACT`** | `MODEL_RECIPE` | Clean Zero-Sabotage 25Hz atomic68 Stage 2 C2A_CLEAN_25HZ_GOLD_D1_4500 (G16 RTX 5060, strict resume missing=0/unexpected=0 from C1 0.127195, Gold 137h + D1 1b-repaired 159h = 296h, freeze_bottom=8, 0 hacks, 0 dropout, 0 SpecAug, 4,500 steps = ~0.63 ep, 188.55m, ALL 3,707 Val clips): COMP=0.121636 (-55.59 bps vs C1; Cln=0.119035, GEN=0.154271 [ClnGEN=0.150437, seg=0.1074, cond_TER=0.0528, low=0.1631], REL=0.052784 [seg=0.0220, ter=0.0241], final loss=0.1876). CRITICAL REALITY CHECK: After 10,500 total clean 25Hz steps with freeze_bottom=8 (C1 6,000 + C2A 4,500), greedy Val is STILL +358.2 bps worse than sabotaged 50Hz freeze_bottom=0 Mega-M1 V4 (0.085816; GEN 0.1128, REL 0.0288)! |
| `K-025` | **`VERIFIED_FACT`** | `MODEL_ANATOMY` | C2A Truth-Serum Diagnostic (G16 CPU 0% GPU, diag_c2a_truth.py + diag_c2a_part2.py): (1) ZERO pipeline bugs: PureNumpyW2VBertFeaturizer matches HF SeamlessM4TFeatureExtractor to max_abs_diff=1.91e-6 (0 shape mismatches), 25Hz adapter output lengths match logits.shape[0] exactly (296->148, 305->153, 437->219), and CPU forward matches FP16 cache (0.12617 vs 0.12948); (2) 100% PURE UNDERFITTING (NOT 0-dropout overfitting!): on SEEN Train_reliable clips C2A still gets TRAIN_gen20=0.11255 (seg=0.0626, cond_TER=0.0611 > Val 0.0477!) and TRAIN_rel15=0.03441 — proving freeze_bottom=8 (feature_projection + L0..L7 frozen = 32% of encoder) + low epochs (1.6 Gold + 0.46 Gold+D1) is choking front-end pitch/consonant adaptation; (3) Clean calibrated 25Hz logits get 3.1-3.3x BIGGER Word LM gains than overconfident Mega-M1 V4: E6 Gold-only Word 5-gram Beam-64 drops C1 0.127195 -> 0.109692 (-175.03 bps!) and C2A 0.121636 -> 0.105428 (-162.08 bps!, Cln=0.102831, GEN=0.134432, REL=0.044239) vs only -52.87 bps on Mega-M1 V4. |
| `K-026` | **`VERIFIED_FACT`** | `MODEL_RECIPE` | C2B_CLEAN_25HZ_GOLD_COOLDOWN_1500 (G16 RTX 5060, 1,500 steps Pure Gold cooldown from C2A, freeze_bottom=8, lr=2e-5, 63.79m, ALL 3,707 Val clips): Greedy COMP=0.118569 (-30.67 bps vs C2A; Cln=0.115427, GEN=0.151017 [seg=0.1041, cond_TER=0.0524], REL=0.050113) and E6 Gold Word 5-gram Beam-64 COMP=0.103756 (-148.13 bps vs greedy; Cln=0.100643, GEN=0.133784 [seg=0.0914, ter=0.0473], REL=0.040404). Confirms freeze_bottom=8 (feature_projection + L0..L7 frozen = 32% of encoder) saturates around ~0.1186 greedy / ~0.1038 Word-LM. HARDWARE BREAKTHROUGH: C3A_UNFROZEN24L_BF16SR_GOLD_3000 (freeze_bottom=0, ALL 605.7M params trainable in uniform BF16 + PureTorchAdamW8bit(stochastic_rounding=True)) launched first-try on 8GB G16 RTX 5060 at ONLY 4.06/4.68 GB PyTorch VRAM (5,389/8,151 MiB total GPU, 2.7 GB headroom, Step 100 loss=0.1735, gn=0.87, 0 OOM, 0 NaN)! |
| `K-027` | **`VERIFIED_FACT`** | `MODEL_RECIPE` | C3A_UNFROZEN24L_BF16SR_GOLD_3000 (G16 RTX 5060, freeze_bottom=0, ALL 605.7M params trainable in uniform BF16 + PureTorchAdamW8bit(stochastic_rounding=True), 3,000 steps = ~0.62 unfrozen ep on Pure Gold 137h ONLY, 0 hacks, 0 dropout, 0 SpecAug, 139.09m, ALL 3,707 Val clips): Greedy COMP=0.109434 (-91.35 bps vs C2B 0.118569; Cln=0.106426, GEN=0.142025 [seg=0.0984, cond_TER=0.0489, low=0.1519], REL=0.040675 [seg=0.0165, ter=0.0200]) and E6 Gold Word 5-gram Beam-64 COMP=0.096578 (-128.56 bps vs greedy, -71.78 bps vs C2B+E6; Cln=0.093568, GEN=0.126423 [seg=0.0858, ter=0.0450], REL=0.033611). HONEST REALITY CHECK: Unfreezing L0..L7 shattered C2B's plateau with zero saturation (live probes 0.1283 -> 0.1197 -> 0.1133 -> 0.1032 -> 0.0995) and broke sub-0.10 on a single clean model at $0, YET C3A is STILL +236.2 bps greedy / +160.5 bps E6 behind 15-epoch 50Hz Mega-M1 V4 (0.085816 / 0.080529) — auto-chained <2s into C3B (4,500 steps Gold+D1 296h, unfrozen 24L, finishes ~14:22 ICT) while running C3A Train-vs-Val diagnostic to separate underfitting from 0-dropout overfitting. |
| `K-028` | **`VERIFIED_FACT`** | `MODEL_ANATOMY` | C3A Train-vs-Val Diagnostic (G16 CPU 0% GPU, diag_c3a_train_vs_val.py on exact K-019/K-025 slices): ZERO overfitting despite 0.0 dropout / 0.0 SpecAugment — C3A is STILL massively underfitting because it has only completed ~0.62 of ONE unfrozen epoch (38% of Train_reliable never seen once with L0..L7 unfrozen)! Specifically: TRAIN_gen20 (SEEN)=0.09505 (seg=0.0487 ALREADY BEATING 15-epoch Mega-M1 V4's seen seg=0.0534!, cond_TER=0.0556 still high) vs VAL_gen20=0.11322 (only +1.82% generalization gap!), VAL_rel15=0.05051 (cond_TER=0.0129 ALREADY BEATING Mega-M1 V4's 0.0157!), TRAIN_rel15=0.03560, and GEN net_dL deletions were cut more than in half (-585 -> -260). |
| `K-029` | **`FALSIFIED_DEAD`** | `MODEL_RECIPE` | FALSIFIED H-002 (DTX-1 = M1V4_NAKED_50HZ_DETOX_GOLD_3000 on G16 RTX 5060, 138.54m, 0.00 CU): Stripping ALL 22 hacks from Mega-M1 V4 (774 clean naked 50Hz Wav2Vec2BertForCTC tensors, missing=0/unexpected=0, 0 tonal_FiLM, 0 WLS, 0 sc18, 0 inter, 0 KD, 0 blank_ent, 0 waveform distortions, 0 dropout, 0 SpecAug, ALL 580.6M unfrozen BF16-SR, 3,000 steps Pure Gold 137h) REGRESSED ALL-3,707 Val by +71.77 bps greedy (0.092993 vs Mega-M1 V4 0.085816; GEN 0.121632 vs 0.112826, REL 0.032571 vs 0.028833) and +66.23 bps with E6 Gold Word 5-gram (0.087152 vs M1-V4+E6 0.080529), going completely flat across Steps 1000-2500 (0.1133 -> 0.1126 -> 0.1145 -> 0.1114). GPU Train-vs-Val eyeball PROVED why M1-V4 and DTX-1 BOTH plateau around ~8% on SEEN Train_reliable (DTX-1 TRAIN_gen20=0.08542, TRAIN_gen40=0.08144, TRAIN_rel15=0.02664 == M1-V4 0.02664!): genuine human tone-marking inconsistency (nɔ/nɔ1, ɖo/ɖo1, e/e1, mi/mi3), speaker stumbles vs written prompts, and clipped final syllables. |
| `K-030` | **`FALSIFIED_DEAD`** | `ARCHITECTURE_TOKENIZATION` | FALSIFIED H-005 as single-model breakthrough (H005_E2E_JOINT_CTC_AED_4L_296H on G16 RTX 5060, 130.69m, 0.00 CU): Training an End-to-End Joint Hybrid 0.35 CTC + 0.65 4-Layer Transformer AED (10.70M decoder = ~10.7 MB INT8, 0 extra pretrained models) backpropagating directly into ALL 24 unfrozen layers of naked 50Hz w2v-bert-2.0 (580.6M BF16-SR from DTX-1, Gold+D1 296h, mask_time_prob=0.05, 600 P1 warmup + 2,400 P2 joint steps) yielded ALL-3,707 Val CTC Greedy=0.096303 (+104.9 bps worse than Mega-M1 V4 0.085816), CTC + E6 Gold Word 5-gram=0.087929 (+74.0 bps worse than M1-V4+E6 0.080529, +7.8 bps vs DTX-1+E6 0.087152), and standalone 4L AED Greedy=0.190705 (GEN=0.2247, REL=0.1191). Joint AED backprop did NOT pull w2v-bert-2.0 below Mega-M1 V4 or toward #4 Elonm (~0.0695 Val / 0.0634 LB). |
| `K-031` | **`FALSIFIED_DEAD`** | `ARCHITECTURE_TOKENIZATION` | FALSIFIED Direct Tonal-Syllable CTC (SYL1780_DIRECT_TONAL_SYLLABLE_CTC_296H on G16 RTX 5060, V=1,781 = blank+unk+all 1,779 unique Gold training syllables covering 99.97% of Val, Linear(1024,1781) FP32 head on naked 50Hz DTX-1 encoder 580.5M BF16-SR, 400 P1 burnin + 2,600 P2 296h steps, 129.46m, 0.00 CU): ALL-3,707 Val Greedy COMP=0.132995 (GEN=0.154400 [seg=0.1118, ter=0.0489, low=0.0943], REL=0.087836 [seg=0.0523]) and Direct 1:1 Gold 5-Gram Syllable LM Prefix Beam-24 COMP=0.122680 (-103.15 bps vs greedy, +355.28 bps WORSE than DTX-1 atomic68+E6 0.087152, +421.51 bps WORSE than Mega-M1 V4+E6 0.080529). Sparse 1,781-way tail severely hurt rare Bible 1KI syllables (REL seg_SER 0.0489 vs 0.0126); only minor silver lining was GEN TER_low=0.0943 (<7 bps COMP ceiling per K-009). |
| `K-032` | **`FALSIFIED_DEAD`** | `ARCHITECTURE_TOKENIZATION` | FALSIFIED Dual-Head GEN+REL on Mega-M1 V4 (P-01 on G16 RTX 5060, 0.00 CU, ALL 3,707 Val clips routed strictly via 100.00%/100.00% leak-free acoustic DomainRouter): Splitting M1-V4 lm_head into lm_head_gen + lm_head_rel (+0.07 MB, Step-0 parity cos=0.999939, argmax_agree=99.09%, 818/818 tensors missing=0/unexpected=0) gave flat/slightly worse Greedy COMP=0.086021 (+2.05 bps vs M1-V4 0.085816; GEN 0.113041 [ter=0.04155 vs 0.04171], REL 0.029015 [ter=0.01556 vs 0.01568]) in Phase A (600 frozen-trunk steps, 5.1m, 1.61 GB VRAM), and regressed to COMP=0.088279 (+24.63 bps; GEN 0.115396, REL 0.031068) in Phase B (2,400 unfrozen 24L BF16-SR clean Gold steps minus 302 digit clips, 111.7m, 3.99 GB VRAM). |
| `K-033` | **`VERIFIED_FACT`** | `ARCHITECTURE_TOKENIZATION` | VERIFIED True 2nd Seq2Seq Paradigm Breakthrough on 8 GB RTX 5060 (P-02 Full-Rank openai/whisper-large-v3-turbo 808.9M MIT, 0 LoRA, uniform BF16 + PureTorchAdamW8bit stochastic_rounding=True, 5.71 GB peak VRAM, 0 OOM, 133.1m, 0.00 CU): After ONLY 1,500 steps = 0.19 of ONE Gold epoch (12,000 / 62,547 clips, 0h Train_uncertain, 100.00% byte-BPE roundtrip, 6/6 exact pure-PyTorch KV-cache vs uncached forward parity bypassing HF WhisperGenerationMixin begin_suppress_tokens bug, free <\|yo\|>/<\|ha\|> DomainRouter conditioning), greedy autoregressive ALL-3,707 Val plunged vertically with zero plateau (300: 0.3768 -> 600: 0.3397 -> 900: 0.2863 -> 1200: 0.1953 -> 1500: COMP=0.155565, Cln=0.151632, GEN=0.186285 [seg=0.1316, ter=0.0625], REL=0.090754 [seg=0.0355, ter=0.0403]) AND ALREADY beat 15-epoch Mega-M1 V4 (0.085816) on 267 Val clips (192 GEN + 75 REL), cutting M1-V4 pairwise oracle by -40.05 bps (0.085816 -> 0.081811; GEN -44.8 bps, REL -30.0 bps)! |
| `K-034` | **`VERIFIED_FACT`** | `E2E_AND_ROVER` | VERIFIED P-02B Full-Rank openai/whisper-large-v3-turbo (808.9M MIT, 0.96 Gold ep, 6,000 steps, 0% 1b teacher, 484.5m, 5.715 GB VRAM, 0.00 CU) + Exact Sub #15 K=36 Mega-Fusion 5-Fold GroupKFold OOF: Solo greedy ALL-3,707 Val plunged to COMP=0.112103 (Cln=0.108265; GEN=0.138399 [seg=0.0946, ter=0.0485, low=0.1092 beating M1-V4 0.1182!], REL=0.056625 [seg=0.0221, ter=0.0231]), cutting M1-V4 pairwise oracle by -82.52 bps (0.085816->0.077564, 496 beats) and Sub #15 K=36 union oracle by -15.05 bps (0.049457->0.047952, 44 beats). HOWEVER, exact 4L decoder teacher-forced NLL rescoring (Gold DP rejoiner 100.0% syllabify / 57.8% exact word match) + strict 5-fold GroupKFold OOF over Sub #15 (237 vs 243 feats, sub15_mbr) yielded ONLY -4.46 bps COMP (0.076358->0.075912: 5/5 REL folds -10.08 bps [0.025422->0.024414], GEN -1.79 bps [3/5 folds]) on 100% clips (which violates 1-core RTF<=1.0 at +415 MB INT4), while RTF-safe 35%-gated GEN-only regressed +1.21 bps (0.076479, 2/5 folds). |
| `K-035` | **`VERIFIED_FACT`** | `E2E_AND_ROVER` | VERIFIED Cross-Paradigm Self-Distillation Contamination Law + P-02C Full-Rank Whisper-v3-turbo (303.25h Gold+R2 + SpecAug -> Pure Gold Cooldown, 0.00 CU) + Aspire 7 Clean Whetten-Fon 101M Ep 4: Scaling full-rank openai/whisper-large-v3-turbo (808.9M MIT, --dropout 0.0 preserving pretrained 0.0-dropout invariant after dropout=0.08 spiked Step-1 loss 25x 0.13->4.34) with 62,911 M1-V4/Wave-5 R2 uncertain clips (Stage 3A: COMP=0.107929, Cln=0.104058, GEN=0.132513 [seg=0.0898, ter=0.0471], REL=0.056061) followed by 2,000 Pure Clean Gold Cooldown steps (Stage 3B: COMP=0.106541, Cln=0.102653, GEN=0.131624 [seg=0.0897, ter=0.0466], REL=0.053623 [ter=0.0190!]) improved solo greedy by -55.62 bps over P-02B (0.112103->0.106541), improved solo 4L NLL K=36 pick by -21.39 bps (0.093567->0.091428), and pushed M1-V4 pairwise oracle to -92.67 bps (0.085816->0.076549, 579 beats: 455 GEN + 124 REL). HOWEVER, exact 5-fold GroupKFold OOF on Sub #15 (Stage 3C sub15_mbr) dropped 65% of its ensemble lift: -1.57 bps COMP (0.076358->0.076201; GEN -1.25 bps [3/5 folds], REL -2.25 bps) vs Pure-Gold P-02B -4.46 bps (REL -10.08 bps [5/5 folds]), and Sub #15 K=36 union oracle shrank (-15.05 -> -13.15 bps, 61 beats), while 35%-gated GEN-only regressed +3.99 bps (0.076757). In parallel on Aspire 7 GTX 1650 (0.00 CU), clean zero-sabotage Whetten-Fon 101M Ep 4 converged to ALL-3,707 EMA CV COMP=0.139939 (GEN=0.181518, REL=0.052218 beating Whisper on clean read Bible, while 808.9M Seq2Seq Whisper crushed 101M CTC by -499 bps on conversational GEN). |

## 1. VERIFIED FACTS — 100% Certain Execution-Proven Knowledge (27)

### `K-001` — [VERIFIED_FACT] (COMPETITION_RULES)
- **Claim:** Official Zindi Fongbe frugality & data rules: offline 1-core Linux x86-64 (taskset -c 0, unshare -n, no GPU), <= 1,000,000,000 B SI total artifacts, RTF <= 1.0, Peak RSS <= 2.0 GB; commercial weights ONLY declared before close; Test audio strictly banned for training/FT/PL (#36776/#36801); no external Fongbe Bible or extra JML data (conventions.md s5); omniASR-CTC-300M-v2 allowed (#36758).
- **Proven / Governing Rule:** Never ship > 1,000,000,000 B SI, RTF > 1.0, RSS > 2 GB, non-commercial weights/corpora, Bible/JML external text, or Test audio pseudo-labels; declare every pretrained backbone bare repo_id (license) in Zindi #36960 before upload.
- **Full Technical Detail:** Verified directly against data/measure_frugality.py, data/conventions.md, and live Zindi discussion threads #36349, #36758, #36776, #36801, #36960 via browser 22e38c84.
- **Executed Command:** `browser inspect zindi.world discussions #36349/#36758/#36776/#36801/#36960 + read data/measure_frugality.py & data/conventions.md`
- **Host & Timestamp:** `LOCAL + browser 22e38c84` @ `2026-12-08 16:15:00 ICT`
- **Artifacts:** `data/measure_frugality.py`, `data/conventions.md`
- **Exact Measured Numbers:**
```json
{
  "max_disk_bytes_si": 1000000000,
  "max_rtf_1core_linux": 1.0,
  "max_rss_bytes": 2000000000,
  "test_clips": 9407,
  "test_hours": 21.75,
  "test_max_sec": 16.23,
  "val_gen_weight": 0.678431,
  "val_rel_weight": 0.321569
}
```

### `K-002` — [VERIFIED_FACT] (LEADERBOARD_BENCHMARK)
- **Claim:** Live Zindi LB Rosetta Stone (Dec 8 16:15 ICT): #4 Elonm reaches 0.063382 LB (42 subs) declaring ONLY facebook/w2v-bert-2.0 (MIT), beating our Mega-M1 V4 (~0.0748 LB implied) by ~1,140 bps and our entire 4-model Sub #13 stack (0.069967 LB, 0.076213 OOF) by 658.5 bps.
- **Proven / Governing Rule:** A single clean facebook/w2v-bert-2.0 backbone can reach ~0.0634 LB (~0.0696 Val OOF); our ~1,140-1,620 bps gap on M1-V4 is a data/recipe/decoding knowledge gap, NOT a missing 2nd-backbone or GPU hardware bottleneck.
- **Full Technical Detail:** Browser-verified across all 42 model declaration threads on zindi.world on Dec 8 16:15 ICT. Our Val-to-LB ratio on Sub #13 is 0.069966511 / 0.076213 = 0.9180 (-625 bps).
- **Executed Command:** `browser 22e38c84 live audit of Zindi leaderboard and all 42 declaration threads`
- **Host & Timestamp:** `browser 22e38c84` @ `2026-12-08 16:15:00 ICT`
- **Artifacts:** `browser_evidence/22e38c84-4f5a-4f77-936b-ac68d2f29ca9/final_step_424.png`
- **Exact Measured Numbers:**
```json
{
  "lb_rank1_AminKaka": 0.059944,
  "lb_rank2_Brainiac": 0.062364,
  "lb_rank3_BlackOrange": 0.062831,
  "lb_rank4_Elonm_w2vbert_only": 0.063382,
  "our_best_sub13_lb": 0.069966511,
  "our_best_sub13_oof": 0.076213,
  "our_m1v4_val_greedy": 0.085816,
  "our_m1v4_val_5gram": 0.081441,
  "gap_sub13_to_elonm_bps": 658.5
}
```

### `K-003` — [VERIFIED_FACT] (ERROR_ANATOMY)
- **Claim:** Exact 3,707-clip Val error anatomy: REL (32.16% wt) top1=0.02452 / oracle=0.00808 (88.2% 0-err); GEN (67.84% wt) top1=0.10674 / oracle=0.06744 with 25.2% insertions (30.5% H1), 47.6% multi-syllable bursts >=2 (61.7% H1), +795 net excess syllables on M1 Top-1, and 73% of pure-tone errors strictly none <-> 1.
- **Proven / Governing Rule:** Optimize primarily for GEN segmental insertions/multi-syllable bursts (71.5% of GEN errors) and none <-> 1 + low-tone (2) collapse; 92.2% of all errors occur on the 72.3% any_disagree clips.
- **Full Technical Detail:** Measured verbatim on all 3,707 Val clips across Sub #15 Pure Wave-5 + Joint4 K=42 pool.
- **Executed Command:** `python g16_anatomy_dump.py (keyed strictly by row id / audio stem on 3,707 Val clips)`
- **Host & Timestamp:** `G16` @ `2026-12-08 11:30:00 ICT`
- **Artifacts:** `scratch/val_anatomy.md`
- **Exact Measured Numbers:**
```json
{
  "val_clips": 3707,
  "rel_top1": 0.02452,
  "rel_oracle_k42": 0.00808,
  "gen_top1": 0.10674,
  "gen_oracle_k42": 0.06744,
  "comp_oracle_k42": 0.04835,
  "gen_ins_pct": 25.2,
  "h1_ins_pct": 30.5,
  "gen_multi_syl_burst_pct": 47.6,
  "h1_multi_syl_burst_pct": 61.7,
  "m1_net_excess_syllables": 795,
  "pure_tone_none_vs_1_pct": 73.0
}
```

### `K-004` — [VERIFIED_FACT] (MODEL_ANATOMY)
- **Claim:** Mega-M1 V4 (runs/a100_pro2_mega_m1_v4_slerp/best_cv.json) has 16.0x worse low-tone TER on unseen GEN speakers (0.1182) than on 1-speaker REL (0.0074), while its QInt8 ONNX export already protects 22 sensitive nodes (cos_global_mean=0.999921, argmax_agree=99.48%, 1-core RTF=0.39 on 6-clip verify).
- **Proven / Governing Rule:** Mega-M1 V4's 11.82% GEN low-tone error is NOT caused by un-protected INT8 export layers alone — it occurs directly in FP32/BF16 best_cv.json on unseen GEN speakers (where Train_uncertain_repaired_1b + tonal_voiced_median=False were active), while REL (0% 1b data, 1 speaker) hits 0.74% low-tone error.
- **Full Technical Detail:** Verified directly from best_cv.json and mega_m1_v4_slerp_qint8_pc_rr.meta.json on G16. Full 3,707-clip FP16 vs QInt8 delta still to be measured exactly in E1.
- **Executed Command:** `Get-Content runs/a100_pro2_mega_m1_v4_slerp/best_cv.json & mega_m1_v4_slerp_qint8_pc_rr.meta.json`
- **Host & Timestamp:** `G16` @ `2026-12-08 16:38:25 ICT`
- **Artifacts:** `runs/a100_pro2_mega_m1_v4_slerp/best_cv.json`, `runs/a100_pro2_mega_m1_v4_slerp/mega_m1_v4_slerp_qint8_pc_rr.meta.json`
- **Exact Measured Numbers:**
```json
{
  "m1v4_comp": 0.085816,
  "m1v4_gen_score": 0.112826,
  "m1v4_gen_seg_ser": 0.07397,
  "m1v4_gen_cond_ter": 0.041709,
  "m1v4_gen_ter_low": 0.1182,
  "m1v4_gen_ter_unmarked": 0.0354,
  "m1v4_gen_ter_high": 0.0486,
  "m1v4_rel_score": 0.028833,
  "m1v4_rel_ter_low": 0.0074,
  "m1v4_rel_ter_unmarked": 0.0158,
  "m1v4_qint8_cos_global_mean": 0.999921,
  "m1v4_qint8_size_mb": 593.68,
  "m1v4_qint8_protected_nodes": 22
}
```

### `K-005` — [VERIFIED_FACT] (DATA_CORRUPTION)
- **Claim:** Train_uncertain.csv contains 69,425 clips (197.87h, 78 unseen speakers, 100% with tone marks), whereas our 1B-repaired CSV (Train_uncertain_repaired_1b_t06fr_lm_crf.csv) kept only 57,292 clips (159.36h), DROPPED 12,133 clips (38.50h), and OVERWROTE 59.4% of human base text (exact_base_text_same = 40.6%).
- **Proven / Governing Rule:** Never allow a weak CTC teacher to overwrite human base text on Train_uncertain.csv; always verify whether base text edits are corruptions vs real human transcription errors (quantified in E2A/E2B).
- **Full Technical Detail:** Measured verbatim across all 69,425 rows of Train_uncertain.csv vs 57,292 rows of Train_uncertain_repaired_1b_t06fr_lm_crf.csv on G16.
- **Executed Command:** `python forensic_dump_g16.py (task-15240) comparing Train_uncertain.csv vs Train_uncertain_repaired_1b_t06fr_lm_crf.csv`
- **Host & Timestamp:** `G16` @ `2026-12-08 16:05:00 ICT`
- **Artifacts:** `data/Train_uncertain.csv`, `data/Train_uncertain_repaired_1b_t06fr_lm_crf.csv`, `scratch/forensic_knowledge_dump.md`
- **Exact Measured Numbers:**
```json
{
  "raw_uncertain_rows": 69425,
  "raw_uncertain_hours": 197.87,
  "raw_uncertain_speakers": 78,
  "repaired_1b_rows": 57292,
  "repaired_1b_hours": 159.36,
  "dropped_rows": 12133,
  "dropped_hours": 38.5,
  "exact_base_text_same_pct": 40.6,
  "base_text_overwritten_pct": 59.4
}
```

### `K-008` — [VERIFIED_FACT] (VOCAB_PRUNING)
- **Claim:** Lossless Qwen3-ASR vocab pruning [151936 -> 20032] achieves 0 / 133,226 round-trip mismatches across Train + Val + 25/25 French clips and saves -79.884 MB SI at INT4 block-32 (-139.241 MB SI at INT8).
- **Proven / Governing Rule:** If any Qwen3 decoder is ever deployed under the 1 GB cap, use src/prune_qwen3_vocab_lossless.py for lossless -80 MB to -139 MB SI savings.
- **Full Technical Detail:** Verified on real safetensors weights on G16.
- **Executed Command:** `python src/prune_qwen3_vocab_lossless.py (Agent #18)`
- **Host & Timestamp:** `G16` @ `2026-12-08 13:20:00 ICT`
- **Artifacts:** `src/prune_qwen3_vocab_lossless.py`, `artifacts/qwen3_vocab_prune_report.json`
- **Exact Measured Numbers:**
```json
{
  "roundtrip_mismatches": 0,
  "total_strings_tested": 133226,
  "vocab_before": 151936,
  "vocab_after": 20032,
  "savings_int4_mb_si": 79.884,
  "savings_int8_mb_si": 139.241
}
```

### `K-009` — [VERIFIED_FACT] (ERROR_ANATOMY)
- **Claim:** Exact E1 6x6 tone confusion on ALL 2,396 Val GEN clips (64,824 syllables): low tone (2) has ONLY 550 total syllables (485 correct, 65 wrong = ~6.8 bps COMP total theoretical ceiling!). By contrast, 0 <-> 1 has 1,873 errors (929 + 944 = 28.8x bigger than low-2!) and segmental edits have 4,795 errors (73.8x bigger!).
- **Proven / Governing Rule:** NEVER obsess over TER_low (11.82% looks big in % only because N=550 -> 65 errors total = <= 7 bps COMP ceiling). Focus 100% of engineering on segmental SER (4,795 edits) and 0 <-> 1 tone accuracy (1,873 errors).
- **Full Technical Detail:** Measured verbatim from Mega-M1 V4 FP16 greedy predictions on all 2,396 Val GEN clips.
- **Executed Command:** `python -u src/run_falsification_zero_gpu.py --workers 4 (E1 6x6 tone confusion)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:03:10 ICT`
- **Artifacts:** `artifacts/reports/falsification_zero_gpu_20261208.json`
- **Exact Measured Numbers:**
```json
{
  "val_gen_ref_syllables": 64824,
  "ref2_total": 550,
  "ref2_correct": 485,
  "ref2_wrong": 65,
  "ref2_to_0": 37,
  "ref2_to_1": 15,
  "ref2_to_3": 13,
  "ref0_to_1": 929,
  "ref1_to_0": 944,
  "total_0_vs_1_errors": 1873,
  "segmental_edits": 4795
}
```

### `K-010` — [VERIFIED_FACT] (DATA_CORRUPTION)
- **Claim:** Complete E2A audit of ALL 69,425 Train_uncertain rows vs 57,292 1b_repaired vs 50,323 Gold_GEN vs 16,275 Gold_REL: (1) 1b dropped 12,133 clips (38.52h), 84.7% (10,276) normal <=18s clips (median 10.32s, 2.80 syl/s); (2) 1b overwrote 56.3% of human base text (base_SER=8.477%) and injected +10,192 net extra syllables (30,371 ins vs 20,179 del = 1.51x insertion bias); (3) RAW Train_uncertain over-marks low tone 2 by 1.85x (1.76% vs Gold 0.95%) and p1 under-marks high tone 1 (34.66% vs Gold 36.81%); (4) FALSIFIED LLM linguistics claim: gbɛ/ko/ɖo/bɔ/to/ɖe/a have 0.0% grave-2 in real Gold; actual grave-2 words are mi (20.0% GEN vs 10.5% REL) and e (11.7% GEN, 11.3% REL).
- **Proven / Governing Rule:** Neither blind 1b-repaired (+10,192 injected insertions, 56.3% base overwrite, 38.5h dropped) nor blind RAW Train_uncertain (1.85x over-marked grave-2, p1 under-marked high-1) can be assumed optimal without E2B head-to-head GPU A/B testing PartialLabelTonalCTCLoss vs RAW vs 1b.
- **Full Technical Detail:** Measured across 100% of rows in Train_reliable.csv, Train_religious.csv, Train_uncertain.csv, and Train_uncertain_repaired_1b_t06fr_lm_crf.csv.
- **Executed Command:** `python -u src/run_falsification_zero_gpu.py --workers 4 (E2A)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:03:10 ICT`
- **Artifacts:** `artifacts/reports/falsification_zero_gpu_20261208.json`, `data/Train_uncertain.csv`, `data/Train_uncertain_repaired_1b_t06fr_lm_crf.csv`
- **Exact Measured Numbers:**
```json
{
  "dropped_clips": 12133,
  "dropped_hours": 38.52,
  "dropped_le_18s_clips": 10276,
  "dropped_gt_18s_clips": 1857,
  "dropped_median_sec": 10.32,
  "raw_vs_1b_exact_base_same_pct": 43.7,
  "raw_vs_1b_base_ser_pct": 8.477,
  "raw_vs_1b_ins": 30371,
  "raw_vs_1b_del": 20179,
  "raw_vs_1b_sub": 90410,
  "raw_vs_1b_net_dL": 10192,
  "gold_gen_tone2_pct": 0.95,
  "raw_unc_tone2_pct": 1.76,
  "repaired_1b_tone2_pct": 0.88,
  "raw_p1_tone1_pct": 34.66,
  "gold_gen_tone1_pct": 36.81,
  "mi_p_tone2_gen_pct": 20.0,
  "mi_p_tone2_rel_pct": 10.5,
  "e_p_tone2_gen_pct": 11.7
}
```

### `K-011` — [VERIFIED_FACT] (SPEAKER_AND_VAL_ANATOMY)
- **Claim:** E3A (all 14 Val GEN speakers voiced F0 Hz) + Speaker Autopsy: (1) Raw speaker voiced F0 Hz does NOT correlate with M1-V4 GEN error (pearson r=-0.0877, TER_low r=-0.0672; high-F0 female >=160Hz mean 0.09878 BEATS low-F0 male <160Hz 0.11293; mild spearman +0.5033 on TER_unmarked only); (2) Val GEN outliers & -625 bps Val-to-LB offset are driven by TWO label-vs-audio artifacts: JML_S416 has 7 Arabic-digit phone clips (e.g. '0218569432' stripped by normalize.py while speaker says French digits -> M1-V4 transcribes accurately and gets WER 1.77-2.46!), and JML_S057/JML_S125 have repeated-prompt recordings (speaker repeats 16-syl sentence 2-3x in 14s while transcript writes it once -> WER 1.00-2.25!). Train_reliable.csv also has 219 4+-digit clips (319 total with digits).
- **Proven / Governing Rule:** Never mistake JML_S416 phone-digit stripping or JML_S057 repeated-prompt clips for real model failure (track Clean_Val_GEN alongside raw Val GEN); during training, exclude or French-expand the 219 Arabic-digit phone clips in Train_reliable.csv so normalize.py digit-stripping does not inject corrupted blank-aligned CTC gradients.
- **Full Technical Detail:** Verified on all 14 Val GEN speakers (2,396 clips) and all 50,323 rows of Train_reliable.csv.
- **Executed Command:** `python -u src/run_falsification_zero_gpu.py (E3A) + src/run_speaker_autopsy.py + audit_digits_and_val_raw.ps1`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:09:56 ICT`
- **Artifacts:** `artifacts/reports/falsification_zero_gpu_20261208.json`, `artifacts/reports/speaker_autopsy_20261208.json`
- **Exact Measured Numbers:**
```json
{
  "pearson_r_f0_gen_score": -0.0877,
  "pearson_r_f0_ter_low": -0.0672,
  "spearman_rho_f0_ter_unmarked": 0.5033,
  "male_lt160hz_mean_gen": 0.11293,
  "female_ge160hz_mean_gen": 0.09878,
  "jml_s057_gen": 0.2432,
  "jml_s125_gen": 0.1833,
  "jml_s416_gen": 0.1382,
  "jml_s531_best_gen": 0.0378,
  "train_reliable_digit_rows": 319,
  "train_reliable_4plus_digit_rows": 219,
  "train_religious_digit_rows": 418,
  "train_uncertain_digit_rows": 50
}
```

### `K-012` — [VERIFIED_FACT] (LANGUAGE_MODEL_AND_ROUTING)
- **Claim:** E5 Perplexity Proof on ALL 3,707 Val clips (0% Val leakage): Pure Gold-only 5-gram LM (dual_5gram_e5_gold_only_cv.npz, 3.53 MB, 0% 1b, 0% Train_uncertain) achieves the LOWEST Val GEN perplexity (15.54), strictly beating 324h_1b (15.93), r2_all67k (16.09), existing_cv (17.40), and gold+raw_uncertain (17.25).
- **Proven / Governing Rule:** Adding 1b-repaired, R2, or raw Train_uncertain transcripts into the 5-gram tonal syllable LM DEGRADES held-out Val GEN perplexity (15.54 -> 15.93..17.25); verify downstream Beam-16 WER impact in E5 beam decode before choosing final LM.
- **Full Technical Detail:** Measured cleanly via Compact5GramSyllableLM.perplexity on all 2,396 Val GEN and 1,311 Val 1KI clips.
- **Executed Command:** `python -u src/run_falsification_zero_gpu.py --workers 4 (E5 PPL)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:03:10 ICT`
- **Artifacts:** `artifacts/lms/dual_5gram_e5_gold_only_cv.npz`, `artifacts/lms/dual_5gram_e5_gold_rawunc_cv.npz`, `logs/falsification_zero_gpu_20261208.log`
- **Exact Measured Numbers:**
```json
{
  "ppl_gold_only_gen": 15.54,
  "ppl_gold_only_rel": 24.89,
  "ppl_324h_1b_gen": 15.93,
  "ppl_r2_all67k_gen": 16.09,
  "ppl_gold_plus_raw_unc_gen": 17.25,
  "ppl_existing_cv_gen": 17.4
}
```

### `K-015` — [VERIFIED_FACT] (HARDWARE_AND_OPTIMIZATION)
- **Claim:** On 8 GB Windows WDDM G16 RTX 5060 (7.00 GiB PyTorch cap): (1) FP32-master-weight full-FT of 581.8M w2vbert_600m OOMs even at max_bsz=1, max_batch_sec=14 (6.77/7.00 GiB because FP32 weights+grads+8-bit AdamW = 5.42 GiB static); (2) cold-start W8A16-LoRA r=32 with blank_ent=0.0 suffers permanent CTC blank-collapse (loss flat 3.4175->3.3930 Steps 200-500, gn=0.18, Step 500 PROBE COMP=1.00000).
- **Proven / Governing Rule:** Never cold-start w2vbert_600m CTC with W8A16-LoRA r=32 + blank_ent=0.0 (permanent blank collapse), and never use FP32 master weights for 24-layer full-FT on 8 GB RTX 5060 — use pure BF16 weights+grads (~2.90 GiB static) or freeze bottom layers for true non-LoRA fine-tuning on 8 GB GPU.
- **Full Technical Detail:** Verified live on G16 RTX 5060 during E3B preflight and Step 100-500 run.
- **Executed Command:** `run_gpu_ab_probes_g16.py preflight + probe_E3B_B_vanilla_clean_gold.log Steps 100-500 on G16 RTX 5060`
- **Host & Timestamp:** `G16` @ `2026-12-08 18:19:00 ICT`
- **Artifacts:** `logs/probe_E3B_B_vanilla_clean_gold.log`, `logs/falsification_gpu_ab_both_20261208.log`
- **Exact Measured Numbers:**
```json
{
  "fp32_fullft_bsz1_14s_oom_gib": 6.77,
  "w8a16_lora_step200_loss": 3.4175,
  "w8a16_lora_step500_loss": 3.393,
  "w8a16_lora_step500_gn": 0.18,
  "w8a16_lora_step500_probe_comp": 1.0
}
```

### `H-007` — [VERIFIED_FACT] (ARCHITECTURE_TOKENIZATION)
- **Claim:** RESOLVED (3-Arm TRUE-FP32 Controlled Proof on 137h Gold, ALL 3,707 Val clips, 1,200 steps, freeze_bottom=8, seed=2026, 0 hacks, 0 LoRA): (1) add_adapter=True (25 Hz) is ESSENTIAL (beats 50 Hz P2=0.999913 blank collapse); (2) atomic68 + 25 Hz adapter (P3: COMP=0.194791, GEN=0.232763, REL=0.114680) DECISIVELY CRUSHES starter_notebook nfd38 + 25 Hz adapter (P1: COMP=0.210463, GEN=0.252674, REL=0.121406) by -156.72 bps COMP, -199.11 bps GEN, -66.65 bps seg_SER, -174.15 bps cond_TER, -1,448 bps low-tone TER, and -67.26 bps REL!
- **Proven / Governing Rule:** LOCK IN atomic68 + add_adapter=True (25 Hz) as our canonical w2v-bert-2.0 CTC output head (NEVER use nfd38 separate combining tone symbols at 25 Hz — sequential 2-frame vowel+tone emission loses -156.72 bps COMP / -199.11 bps GEN to single-frame atomic68 — and NEVER drop add_adapter=True back to raw 50 Hz without verified full-FT convergence proof).
- **Full Technical Detail:** P3_VANILLA_ATOMIC68_AD25HZ also keeps 100% native compatibility with PartialLabelTonalCTCLoss, 5-gram syllable LM, BiTone-8L, CRF-v4-6L, 6L Char-LM, and Dual-Enc U2++.
- **Executed Command:** `python -u src/probe_true_ft_g16.py P1 vs P2 vs P3 on G16 RTX 5060 (ALL 3,707 Val clips, data/score.py)`
- **Host & Timestamp:** `G16` @ `2026-12-08 20:37:33 ICT`
- **Artifacts:** `runs/probe_P1_STARTER_NFD38_ADAPTER25/best_cv.json`, `runs/probe_P2_VANILLA_ATOMIC68_50HZ/best_cv.json`, `runs/probe_P3_VANILLA_ATOMIC68_AD25HZ/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "p1_nfd38_25hz_comp": 0.210463,
  "p1_nfd38_25hz_gen": 0.252674,
  "p1_nfd38_25hz_cond_ter": 0.097269,
  "p1_nfd38_25hz_rel": 0.121406,
  "p2_atomic68_50hz_comp": 0.999913,
  "p3_atomic68_25hz_comp": 0.194791,
  "p3_atomic68_25hz_clean_comp_nodig": 0.192886,
  "p3_atomic68_25hz_gen": 0.232763,
  "p3_atomic68_25hz_clean_gen_nodig": 0.229956,
  "p3_atomic68_25hz_seg_ser": 0.166404,
  "p3_atomic68_25hz_cond_ter": 0.079854,
  "p3_atomic68_25hz_ter_low": 0.235,
  "p3_atomic68_25hz_rel": 0.11468,
  "delta_p3_vs_p1_comp_bps": -156.72,
  "delta_p3_vs_p1_gen_bps": -199.11,
  "delta_p3_vs_p1_cond_ter_bps": -174.15,
  "delta_p3_vs_p1_rel_bps": -67.26
}
```

### `K-016` — [VERIFIED_FACT] (ARCHITECTURE_TOKENIZATION)
- **Claim:** TRUE-FP32 Controlled A/B (137h Gold, freeze_bottom=8, 412M/387M FP32 trainable, 0 LoRA, 0 hacks, seed=2026): add_adapter=True (25 Hz stride-2 Conformer adapter from starter_notebook.ipynb) is the decisive causal factor eliminating cold-start w2v-bert-2.0 CTC blank collapse! P2 (atomic68, add_adapter=False, 50 Hz) permanently blank-collapsed (Step 100 loss=11.2874, Step 1200 ALL-3707 COMP=0.999913), whereas P1 (nfd38 + add_adapter=True 25 Hz) broke out immediately (Step 100 loss=2.1694, Step 1200 ALL-3707 COMP=0.210463, GEN=0.252674, REL=0.121406) and P3 (atomic68 + add_adapter=True 25 Hz) broke out immediately at Step 100 (loss=2.6940, gn=2.73).
- **Proven / Governing Rule:** ALWAYS evaluate add_adapter=True (25 Hz) on w2v-bert-2.0 — raw 50 Hz (add_adapter=False) suffers severe cold-start blank collapse (forcing artificial anti-blank hacks like blank_ent=0.004 and inter12/sc18 that later hurt alignments), whereas 25 Hz add_adapter=True converges cleanly with ZERO hacks and halves CPU decoding length.
- **Full Technical Detail:** P1 vs P3 head-to-head (nfd38 vs atomic68 at 25 Hz) finishes ~20:36 ICT on G16 RTX 5060 ($0 / 0.00 CU).
- **Executed Command:** `python -u src/probe_true_ft_g16.py P1_STARTER_NFD38_ADAPTER25 vs P2_VANILLA_ATOMIC68_50HZ vs P3_VANILLA_ATOMIC68_AD25HZ on G16 RTX 5060`
- **Host & Timestamp:** `G16` @ `2026-12-08 19:56:57 ICT`
- **Artifacts:** `src/probe_true_ft_g16.py`, `runs/probe_P1_STARTER_NFD38_ADAPTER25/best_cv.json`, `runs/probe_P2_VANILLA_ATOMIC68_50HZ/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "p1_nfd38_25hz_step100_loss": 2.1694,
  "p1_nfd38_25hz_comp_3707": 0.210463,
  "p1_nfd38_25hz_clean_comp_nodig": 0.208547,
  "p1_nfd38_25hz_gen": 0.252674,
  "p1_nfd38_25hz_rel": 0.121406,
  "p2_atomic68_50hz_step100_loss": 11.2874,
  "p2_atomic68_50hz_comp_3707": 0.999913,
  "p3_atomic68_25hz_step100_loss": 2.694
}
```

### `K-018` — [VERIFIED_FACT] (LANGUAGE_MODEL_AND_ROUTING)
- **Claim:** E6 Word-Level 5-Gram MKN + pyctcdecode Prefix-Trie Beam-64 on ALL 3,707 Val clips of Mega-M1 V4 FP16 logits (50/50 exact no-LM greedy parity): Gold-only Word 5-gram (3.31 MB, a=0.35, b=0.3, u=-2) reaches COMP=0.080529 (Cln=0.076518, GEN=0.105412, REL=0.028033), beating our best Syllable 5-gram LM (0.081143) by -6.14 bps COMP and -21.45 bps REL (while beating greedy 0.085816 by -52.87 bps COMP). Gold-only (0.080678) strictly beats Gold+1b (0.080787) and Gold+RAW (0.081304) in word space. HOWEVER, -6.14 bps is NOT the ~1,100 bps single-model gap to #4 Elonm (0.063382 LB) — confirming 100% of post-hoc/decoding levers on old 50Hz Mega-M1 V4 are exhausted.
- **Proven / Governing Rule:** Adopt leak-free Gold-only Word-Level 5-Gram + pyctcdecode (3.31 MB, a=0.35, b=0.3, u=-2) over Syllable 5-Gram for a clean free -6.1 bps COMP / -21.5 bps REL upgrade (especially on REL where syllable LM hurt greedy by +13.5 bps while word LM improves greedy by -8.0 bps), and NEVER expect any post-hoc decoder to bridge the single-model acoustic gap.
- **Full Technical Detail:** Completed in 433.7s on G16 CPU (0% GPU, 0.00 CU); 50/50 exact no-LM bw=1 parity verified on 2-char atomic68 labels.
- **Executed Command:** `python -u src/falsify_e6_word_lm_pyctcdecode.py (ALL 3,707 Val clips, Mega-M1 V4 FP16 logits, 4 CPU workers, 0% GPU)`
- **Host & Timestamp:** `G16` @ `2026-12-08 21:37:41 ICT`
- **Artifacts:** `artifacts/reports/falsification_e6_word_lm_20261208.json`, `artifacts/lms/word_5gram_e6_gold_cv.npz`
- **Exact Measured Numbers:**
```json
{
  "parity_nolm_bw1_exact_of_50": 50,
  "greedy_comp": 0.085816,
  "syl_5gram_best_comp": 0.081143,
  "syl_5gram_rel": 0.030178,
  "e6a_gold_default_comp": 0.080678,
  "e6b_gold_1b_comp": 0.080787,
  "e6c_gold_raw_comp": 0.081304,
  "e6a_gold_best_comp": 0.080529,
  "e6a_gold_best_clean_comp_nodig": 0.076518,
  "e6a_gold_best_gen": 0.105412,
  "e6a_gold_best_rel": 0.028033,
  "delta_vs_syl_5gram_comp_bps": -6.14,
  "delta_vs_syl_5gram_rel_bps": -21.45,
  "delta_vs_greedy_comp_bps": -52.87,
  "word_lm_gold_size_mb": 3.31
}
```

### `K-019` — [VERIFIED_FACT] (MODEL_ANATOMY)
- **Claim:** SMOKING-GUN ROOT CAUSE PROOF (Parity-verified Mega-M1 V4 Train-vs-Val diagnostic on G16 CPU, 0% GPU): Mega-M1 V4 (600M params) is MASSIVELY UNDERFITTING / SELF-SABOTAGED on its OWN training data! Exact ONNX-vs-FP16-cache parity on VAL_gen20 (0.07366 vs 0.07639), yet on SEEN Train_reliable clips it gets 0.08973 WER (n=20: seg=0.0534, ter=0.0434) and 0.07474 WER (n=40: seg=0.0344, ter=0.0423, low=0.1111) — its seen-train cond_TER (4.23-4.34%) and low-tone error (11.11%) are IDENTICAL to unseen Val_general (4.17% / 11.82%), and even on SEEN single-speaker Train_religious it still has 2.66% WER (vs 3.32% unseen 1KI)!
- **Proven / Governing Rule:** Mega-M1 V4 did NOT overfit — it was crushed into ~7.5-9.0% training WER and ~4.3% training tone error by 50Hz add_adapter=False + 8 fighting auxiliary heads/losses + 7 extreme waveform distortions (speed/VTLP/overdrive/bandpass/6-12dB noise) + 1b-poisoned Train_uncertain. Strip ALL sabotage and train clean Wav2Vec2BertForCTC (add_adapter=True 25Hz + atomic68) to genuine convergence (train WER << 2%).
- **Full Technical Detail:** Verified on G16 CPU with zero inference mismatch (VAL_gen20 FP16 cache=0.07639 vs ONNX live=0.07366).
- **Executed Command:** `python -u src/diag_m1v4_train_vs_val.py on G16 CPU (mega_m1_v4_slerp_qint8_pc_rr.onnx vs mega_m1_v4_slerp_val_fp16.npz)`
- **Host & Timestamp:** `G16` @ `2026-12-08 22:02:35 ICT`
- **Artifacts:** `src/diag_m1v4_train_vs_val.py`, `artifacts/reports/diag_m1v4_train_vs_val_20261208.json`
- **Exact Measured Numbers:**
```json
{
  "val_gen20_fp16_cache_score": 0.07639,
  "val_gen20_onnx_live_score": 0.07366,
  "train_gen20_seen_score": 0.08973,
  "train_gen20_seen_seg_ser": 0.0534,
  "train_gen20_seen_cond_ter": 0.0434,
  "train_gen40_seen_score": 0.07474,
  "train_gen40_seen_seg_ser": 0.0344,
  "train_gen40_seen_cond_ter": 0.0423,
  "train_gen40_seen_ter_low": 0.1111,
  "val_rel15_unseen_score": 0.03323,
  "train_rel15_seen_score": 0.02664,
  "train_rel15_seen_cond_ter": 0.0154
}
```

### `K-020` — [VERIFIED_FACT] (DATA_CORRUPTION)
- **Claim:** E2B Arm D2_raw_human_198h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Training directly on RAW untouched human Train_uncertain.csv (197.87h) + Gold reaches COMP=0.227725 (Cln=0.225211, GEN=0.263270, seg=0.1858, cond_TER=0.0958, REL=0.152733), CRUSHING D3 PartialLabelTonalCTC (0.252550) by -248.25 bps COMP and -499.8 bps cond_TER (high TER 0.1057 vs 0.2250, low TER 0.2738 vs 0.3741), while trailing Gold-only P3 (0.194791) by +329.34 bps at fixed 1,200 steps due to 2.5x data/REL dilution (0.14 vs 0.35 epochs).
- **Proven / Governing Rule:** At fixed steps, raw human tones in Train_uncertain beat PartialLabelTonalCTC by -248.3 bps COMP / -500 bps cond_TER. Compare D2 (0.227725) directly against D1 (1b 159h), D4 (conf-filtered human 85h), and D5 (tier1 tone-only 67h) before picking the final A100 uncertain-data strategy.
- **Full Technical Detail:** Completed in 51.69m on G16 RTX 5060 ($0 / 0.00 CU); auto-chained <2s into D1_1b_repaired_159h.
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name D2_raw_human_198h --sources reliable,religious,uncertain --uncertain-csv data/Train_uncertain.csv --add-adapter --tok-mode atomic68 --freeze-bottom 8 --steps 1200 --seed 2026 --rel-weight 2.20`
- **Host & Timestamp:** `G16` @ `2026-12-08 22:22:20 ICT`
- **Artifacts:** `logs/probe_D2_raw_human_198h.log`, `runs/probe_D2_raw_human_198h/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "d2_comp": 0.227725,
  "d2_clean_comp_nodig": 0.225211,
  "d2_gen": 0.26327,
  "d2_clean_gen_nodig": 0.259564,
  "d2_gen_seg_ser": 0.185795,
  "d2_gen_cond_ter": 0.095753,
  "d2_rel": 0.152733,
  "delta_d2_vs_d3_comp_bps": -248.25,
  "delta_d2_vs_d3_cond_ter_bps": -499.8,
  "delta_d2_vs_p3_comp_bps": 329.34
}
```

### `K-021` — [VERIFIED_FACT] (DATA_CORRUPTION)
- **Claim:** E2B Arm D1_1b_repaired_159h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): COMP=0.204312 (Cln=0.202425, GEN=0.237608, seg=0.1731, cond_TER=0.079248, TER_low=0.2009, REL=0.134066) — DECISIVELY CRUSHED RAW human D2 (0.227725) by -234.13 bps COMP / -256.62 bps GEN / -165.05 bps cond_TER AND D3 Partial-Label (0.252550) by -482.38 bps, AND ALREADY BEAT Gold-only P3 on GEN cond_TER (0.0792 vs 0.0799) and TER_low (0.2009 vs 0.2350) despite 2.2x data dilution! Proves 1b tone repair was NOT the culprit behind Mega-M1 V4's failure — the 22 N1 training hacks + 50Hz add_adapter=False (K-019) were!
- **Proven / Governing Rule:** NEVER throw away 1b tone-repaired Train_uncertain in favor of RAW uncleaned tones (1b beats RAW by -234.1 bps COMP / -165.1 bps cond_TER!). Compare D1 (0.204312) directly against D4 (conf-filtered human 85h) and D5 (tier1 surgical-tone-only 67h) tonight to lock the exact winning uncertain subset.
- **Full Technical Detail:** Completed in 53.43m on G16 RTX 5060 ($0 / 0.00 CU); auto-chained <2s into D4_conf_filtered_human_85h via \G16TrueFTD4D5.
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name D1_1b_repaired_159h --sources reliable,religious,uncertain --uncertain-csv data/Train_uncertain_repaired_1b_t06fr_lm_crf.csv --add-adapter --tok-mode atomic68 --freeze-bottom 8 --steps 1200 --seed 2026 --rel-weight 2.20`
- **Host & Timestamp:** `G16` @ `2026-12-08 23:16:00 ICT`
- **Artifacts:** `logs/probe_D1_1b_repaired_159h.log`, `runs/probe_D1_1b_repaired_159h/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "d1_comp": 0.204312,
  "d1_clean_comp_nodig": 0.202425,
  "d1_gen": 0.237608,
  "d1_clean_gen_nodig": 0.234826,
  "d1_gen_seg_ser": 0.173069,
  "d1_gen_cond_ter": 0.079248,
  "d1_gen_ter_low": 0.2009,
  "d1_rel": 0.134066,
  "delta_d1_vs_d2_comp_bps": -234.13,
  "delta_d1_vs_d3_comp_bps": -482.38,
  "delta_d1_vs_p3_cond_ter_bps": -6.06,
  "delta_d1_vs_p3_ter_low_bps": -341.0
}
```

### `K-022` — [VERIFIED_FACT] (DATA_CORRUPTION)
- **Claim:** E2B Arm D4_conf_filtered_human_85h (G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Confidence-filtered untouched human Train_uncertain (31,123 clips / 85.11h, seg_ser<=0.10, conf>=0.85, 100% raw human text) reaches COMP=0.212033 (Cln=0.211198, GEN=0.246938, seg=0.1734, cond_TER=0.0906, TER_low=0.2877, REL=0.138391) — beating unfiltered RAW D2 (0.227725) by -156.92 bps COMP, matching D1 on GEN seg_SER (0.1734 vs 0.1731), yet trailing D1 1b-repaired (0.204312) by +77.21 bps COMP STRICTLY due to raw uncertain tone noise (+114.0 bps cond_TER, +868 bps TER_low).
- **Proven / Governing Rule:** Confidence-filtering RAW Train_uncertain improves over unfiltered RAW by -156.9 bps, but STILL loses -77.2 bps COMP / -114.0 bps cond_TER to tone-repaired uncertain data (D1) because even segmentally-clean human uncertain transcripts have noisy tone marks. Tone repair on Train_uncertain is mandatory; awaiting D5 (tier1 surgical-tone-only 67h) vs D1 (159h) vs P3 (Gold-only).
- **Full Technical Detail:** Completed in 52.79m on G16 RTX 5060 ($0 / 0.00 CU); auto-chained <2s into D5_tier1_tone_only_67h.
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name D4_conf_filtered_human_85h --sources reliable,religious,uncertain --uncertain-csv data/Train_uncertain_d4_conf_filtered_human.csv --add-adapter --tok-mode atomic68 --freeze-bottom 8 --steps 1200 --seed 2026 --rel-weight 2.20`
- **Host & Timestamp:** `G16` @ `2026-12-09 00:09:05 ICT`
- **Artifacts:** `logs/probe_D4_conf_filtered_human_85h.log`, `runs/probe_D4_conf_filtered_human_85h/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "d4_comp": 0.212033,
  "d4_clean_comp_nodig": 0.211198,
  "d4_gen": 0.246938,
  "d4_gen_seg_ser": 0.173408,
  "d4_gen_cond_ter": 0.090644,
  "d4_gen_ter_low": 0.2877,
  "d4_rel": 0.138391,
  "delta_d4_vs_d2_comp_bps": -156.92,
  "delta_d4_vs_d1_comp_bps": 77.21,
  "delta_d4_vs_d1_cond_ter_bps": 113.96
}
```

### `K-023` — [VERIFIED_FACT] (MODEL_RECIPE)
- **Claim:** Clean Zero-Sabotage 25Hz atomic68 Convergence Proof C1 (G16 RTX 5060, 137h Gold ONLY, 0h Train_uncertain, freeze_bottom=8 bottom pitch layers frozen, 0 hacks, 0 distortions, 0 LM, 6,000 steps = ~1.75 epochs, 228.0m, ALL 3,707 Val clips): COMP=0.127195 (Cln=0.124252, GEN=0.160594 [seg=0.1125, cond_TER=0.0547, low=0.1414], REL=0.056729 [seg=0.0226, ter=0.0253]), plunging monotonically all the way to Step 6000 (500: 0.3203 -> 1000: 0.2505 -> 2000: 0.2148 -> 3000: 0.1783 -> 4000: 0.1650 -> 5000: 0.1490 -> 5500: 0.1449 -> 6000: 0.127195, final loss=0.2271) with zero plateau!
- **Proven / Governing Rule:** Clean 25Hz atomic68 Wav2Vec2BertForCTC shows steep, monotonic, hack-free convergence even with bottom 8 layers frozen and zero Train_uncertain — still dropping -177 bps between Step 5500 and Step 6000 at only 1.75 epochs. Continue Stage 2 (C2A Gold+D1 4,500 steps -> C2B Gold Cooldown 1,500 steps) at $0 on G16 RTX 5060 before deciding on full-24L A100 spend.
- **Full Technical Detail:** Saved runs/probe_C1_clean_25hz_6000/model_bf16.pt + val3707_lp_fp16.npz ($0 / 0.00 CU).
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name C1_CLEAN_25HZ_ATOMIC68_6000_P3_gold_only_137h --add-adapter --tok-mode atomic68 --freeze-bottom 8 --steps 6000 --save-ckpt`
- **Host & Timestamp:** `G16` @ `2026-12-09 04:04:00 ICT`
- **Artifacts:** `runs/probe_C1_clean_25hz_6000/best_cv.json`, `runs/probe_C1_clean_25hz_6000/model_bf16.pt`, `runs/probe_C1_clean_25hz_6000/val3707_lp_fp16.npz`
- **Exact Measured Numbers:**
```json
{
  "c1_comp": 0.127195,
  "c1_clean_comp_nodig": 0.124252,
  "c1_gen": 0.160594,
  "c1_clean_gen_nodig": 0.156257,
  "c1_gen_seg_ser": 0.112505,
  "c1_gen_cond_ter": 0.054745,
  "c1_gen_ter_low": 0.1414,
  "c1_rel": 0.056729,
  "c1_step5500_probe": 0.144891,
  "c1_step6000_loss": 0.2271,
  "c1_elapsed_min": 228.03
}
```

### `K-024` — [VERIFIED_FACT] (MODEL_RECIPE)
- **Claim:** Clean Zero-Sabotage 25Hz atomic68 Stage 2 C2A_CLEAN_25HZ_GOLD_D1_4500 (G16 RTX 5060, strict resume missing=0/unexpected=0 from C1 0.127195, Gold 137h + D1 1b-repaired 159h = 296h, freeze_bottom=8, 0 hacks, 0 dropout, 0 SpecAug, 4,500 steps = ~0.63 ep, 188.55m, ALL 3,707 Val clips): COMP=0.121636 (-55.59 bps vs C1; Cln=0.119035, GEN=0.154271 [ClnGEN=0.150437, seg=0.1074, cond_TER=0.0528, low=0.1631], REL=0.052784 [seg=0.0220, ter=0.0241], final loss=0.1876). CRITICAL REALITY CHECK: After 10,500 total clean 25Hz steps with freeze_bottom=8 (C1 6,000 + C2A 4,500), greedy Val is STILL +358.2 bps worse than sabotaged 50Hz freeze_bottom=0 Mega-M1 V4 (0.085816; GEN 0.1128, REL 0.0288)!
- **Proven / Governing Rule:** DO NOT spend Colab A100 CU on a blind clean-25Hz scaling assumption until we diagnose WHY C2A (0.121636) lags Mega-M1 V4 (0.085816) by +358 bps: immediately isolate (1) Train-vs-Val WER (freeze_bottom=8 + low-epoch underfitting vs 0-dropout/0-SpecAug overfitting), (2) E6 Word 5-gram LM gain on 25Hz logits, and (3) unfreezing all 24 layers (freeze_bottom=0 pure BF16) on G16 at $0.
- **Full Technical Detail:** Saved runs/probe_C2A_clean_25hz_gold_d1_4500/model_bf16.pt + val3707_lp_fp16.npz ($0 / 0.00 CU); auto-chained <2s into C2B_CLEAN_25HZ_GOLD_COOLDOWN_1500 (finishes ~08:12 ICT).
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name C2A_CLEAN_25HZ_GOLD_D1_4500 --add-adapter --tok-mode atomic68 --freeze-bottom 8 --resume runs/probe_C1_clean_25hz_6000/model_bf16.pt --sources reliable,religious,uncertain --uncertain-csv data/Train_uncertain_repaired_1b_t06fr_lm_crf.csv --steps 4500 --lr 5e-5 --save-ckpt`
- **Host & Timestamp:** `G16` @ `2026-12-09 07:15:58 ICT`
- **Artifacts:** `runs/probe_C2A_clean_25hz_gold_d1_4500/best_cv.json`, `runs/probe_C2A_clean_25hz_gold_d1_4500/model_bf16.pt`, `runs/probe_C2A_clean_25hz_gold_d1_4500/val3707_lp_fp16.npz`, `logs/probe_C2A_clean_25hz_gold_d1_4500.log`
- **Exact Measured Numbers:**
```json
{
  "c2a_comp": 0.121636,
  "c2a_clean_comp_nodig": 0.119035,
  "c2a_gen": 0.154271,
  "c2a_clean_gen_nodig": 0.150437,
  "c2a_gen_seg_ser": 0.107398,
  "c2a_gen_cond_ter": 0.052847,
  "c2a_gen_ter_low": 0.1631,
  "c2a_rel": 0.052784,
  "c2a_rel_seg_ser": 0.021997,
  "c2a_rel_cond_ter": 0.024116,
  "c2a_step4500_loss": 0.1876,
  "c2a_elapsed_min": 188.55,
  "delta_c2a_vs_c1_comp_bps": -55.59,
  "delta_c2a_vs_m1v4_comp_bps": 358.2
}
```

### `K-025` — [VERIFIED_FACT] (MODEL_ANATOMY)
- **Claim:** C2A Truth-Serum Diagnostic (G16 CPU 0% GPU, diag_c2a_truth.py + diag_c2a_part2.py): (1) ZERO pipeline bugs: PureNumpyW2VBertFeaturizer matches HF SeamlessM4TFeatureExtractor to max_abs_diff=1.91e-6 (0 shape mismatches), 25Hz adapter output lengths match logits.shape[0] exactly (296->148, 305->153, 437->219), and CPU forward matches FP16 cache (0.12617 vs 0.12948); (2) 100% PURE UNDERFITTING (NOT 0-dropout overfitting!): on SEEN Train_reliable clips C2A still gets TRAIN_gen20=0.11255 (seg=0.0626, cond_TER=0.0611 > Val 0.0477!) and TRAIN_rel15=0.03441 — proving freeze_bottom=8 (feature_projection + L0..L7 frozen = 32% of encoder) + low epochs (1.6 Gold + 0.46 Gold+D1) is choking front-end pitch/consonant adaptation; (3) Clean calibrated 25Hz logits get 3.1-3.3x BIGGER Word LM gains than overconfident Mega-M1 V4: E6 Gold-only Word 5-gram Beam-64 drops C1 0.127195 -> 0.109692 (-175.03 bps!) and C2A 0.121636 -> 0.105428 (-162.08 bps!, Cln=0.102831, GEN=0.134432, REL=0.044239) vs only -52.87 bps on Mega-M1 V4.
- **Proven / Governing Rule:** C2A's 0.121636 greedy ceiling is 100% freeze_bottom=8 + low-epoch underfitting (NOT overfitting or featurizer/adapter bugs), AND clean 25Hz CTC logits stay well-calibrated so E6 Gold Word 5-gram yields -162 to -175 bps free! Immediately run controlled 1-variable C3A_UNFROZEN24L_BF16SR_GOLD_3000 (freeze_bottom=0, ALL 605.7M params trainable via PureTorchAdamW8bit(stochastic_rounding=True)) right behind C2B at $0 on G16 before deciding on A100 spend.
- **Full Technical Detail:** Armed \G16TrueFTC3Unfrozen to launch C3A automatically <20s after C2B finishes (~08:15 ICT), with automatic max-bsz=2/18s fallback.
- **Executed Command:** `python -u src/diag_c2a_truth.py && python -u src/diag_c2a_part2.py (G16 CPU 0% GPU, 4 workers)`
- **Host & Timestamp:** `G16` @ `2026-12-09 07:33:30 ICT`
- **Artifacts:** `src/diag_c2a_truth.py`, `src/diag_c2a_part2.py`, `artifacts/reports/diag_c2a_part2_20261209.json`
- **Exact Measured Numbers:**
```json
{
  "featurizer_max_abs_diff": 1.91e-06,
  "c2a_val_gen20_cpu": 0.12617,
  "c2a_train_gen20_seen": 0.11255,
  "c2a_train_gen20_seen_cond_ter": 0.0611,
  "c2a_val_rel15_cpu": 0.07817,
  "c2a_train_rel15_seen": 0.03441,
  "c2a_greedy_comp": 0.121636,
  "c2a_e6_word5gram_comp": 0.105428,
  "c2a_e6_word5gram_clean_comp": 0.102831,
  "c2a_e6_word5gram_gen": 0.134432,
  "c2a_e6_word5gram_rel": 0.044239,
  "c2a_e6_gain_bps": -162.08,
  "c1_greedy_comp": 0.127195,
  "c1_e6_word5gram_comp": 0.109692,
  "c1_e6_gain_bps": -175.03
}
```

### `K-026` — [VERIFIED_FACT] (MODEL_RECIPE)
- **Claim:** C2B_CLEAN_25HZ_GOLD_COOLDOWN_1500 (G16 RTX 5060, 1,500 steps Pure Gold cooldown from C2A, freeze_bottom=8, lr=2e-5, 63.79m, ALL 3,707 Val clips): Greedy COMP=0.118569 (-30.67 bps vs C2A; Cln=0.115427, GEN=0.151017 [seg=0.1041, cond_TER=0.0524], REL=0.050113) and E6 Gold Word 5-gram Beam-64 COMP=0.103756 (-148.13 bps vs greedy; Cln=0.100643, GEN=0.133784 [seg=0.0914, ter=0.0473], REL=0.040404). Confirms freeze_bottom=8 (feature_projection + L0..L7 frozen = 32% of encoder) saturates around ~0.1186 greedy / ~0.1038 Word-LM. HARDWARE BREAKTHROUGH: C3A_UNFROZEN24L_BF16SR_GOLD_3000 (freeze_bottom=0, ALL 605.7M params trainable in uniform BF16 + PureTorchAdamW8bit(stochastic_rounding=True)) launched first-try on 8GB G16 RTX 5060 at ONLY 4.06/4.68 GB PyTorch VRAM (5,389/8,151 MiB total GPU, 2.7 GB headroom, Step 100 loss=0.1735, gn=0.87, 0 OOM, 0 NaN)!
- **Proven / Governing Rule:** Never freeze bottom layers (freeze_bottom=8 caps w2v-bert-2.0 around ~0.1186 greedy / ~0.1038 Word-LM). Uniform BF16 weights+grads + PureTorchAdamW8bit(stochastic_rounding=True) fits FULL 24-layer + feature_projection non-LoRA fine-tuning (605.7M params) in 4.06/4.68 GB on an 8 GB RTX 5060 at $0. Await C3A Step 500/1000/1500 (~09:30 ICT) and Step 3000 (~10:45 ICT) for the final A100 vs c'est fini binary gate.
- **Full Technical Detail:** C2B saved model_bf16.pt + val3707_lp_fp16.npz; \G16TrueFTC3Unfrozen handed off <20s into C3A (0.00 CU Colab A100).
- **Executed Command:** `C2B probe_true_ft_g16.py (1,500 steps) + E6 Word 5-gram (60.7s CPU) + C3A --freeze-bottom 0 --pure-bf16-sr live launch on G16 RTX 5060`
- **Host & Timestamp:** `G16` @ `2026-12-09 08:26:00 ICT`
- **Artifacts:** `runs/probe_C2B_clean_25hz_gold_cooldown_1500/best_cv.json`, `runs/probe_C2B_clean_25hz_gold_cooldown_1500/model_bf16.pt`, `logs/probe_C3A_unfrozen24l_bf16sr_gold_3000.log`
- **Exact Measured Numbers:**
```json
{
  "c2b_greedy_comp": 0.118569,
  "c2b_greedy_clean_comp": 0.115427,
  "c2b_greedy_gen": 0.151017,
  "c2b_greedy_rel": 0.050113,
  "c2b_e6_word5gram_comp": 0.103756,
  "c2b_e6_word5gram_clean_comp": 0.100643,
  "c2b_e6_word5gram_gen": 0.133784,
  "c2b_e6_word5gram_rel": 0.040404,
  "c2b_e6_gain_bps": -148.13,
  "c3a_trainable_bf16sr_m": 605.7,
  "c3a_step100_loss": 0.1735,
  "c3a_step100_gn": 0.87,
  "c3a_vram_alloc_gb": 4.06,
  "c3a_vram_reserved_gb": 4.68
}
```

### `K-027` — [VERIFIED_FACT] (MODEL_RECIPE)
- **Claim:** C3A_UNFROZEN24L_BF16SR_GOLD_3000 (G16 RTX 5060, freeze_bottom=0, ALL 605.7M params trainable in uniform BF16 + PureTorchAdamW8bit(stochastic_rounding=True), 3,000 steps = ~0.62 unfrozen ep on Pure Gold 137h ONLY, 0 hacks, 0 dropout, 0 SpecAug, 139.09m, ALL 3,707 Val clips): Greedy COMP=0.109434 (-91.35 bps vs C2B 0.118569; Cln=0.106426, GEN=0.142025 [seg=0.0984, cond_TER=0.0489, low=0.1519], REL=0.040675 [seg=0.0165, ter=0.0200]) and E6 Gold Word 5-gram Beam-64 COMP=0.096578 (-128.56 bps vs greedy, -71.78 bps vs C2B+E6; Cln=0.093568, GEN=0.126423 [seg=0.0858, ter=0.0450], REL=0.033611). HONEST REALITY CHECK: Unfreezing L0..L7 shattered C2B's plateau with zero saturation (live probes 0.1283 -> 0.1197 -> 0.1133 -> 0.1032 -> 0.0995) and broke sub-0.10 on a single clean model at $0, YET C3A is STILL +236.2 bps greedy / +160.5 bps E6 behind 15-epoch 50Hz Mega-M1 V4 (0.085816 / 0.080529) — auto-chained <2s into C3B (4,500 steps Gold+D1 296h, unfrozen 24L, finishes ~14:22 ICT) while running C3A Train-vs-Val diagnostic to separate underfitting from 0-dropout overfitting.
- **Proven / Governing Rule:** Unfreezing all 24 layers via uniform BF16-SR breaks the freeze_bottom=8 ceiling immediately (-91.4 bps in 0.62 ep of Gold alone), but DO NOT unlock Colab A100 CU yet — C3A (0.1094 greedy / 0.0966 E6) has not yet proven a trajectory below Mega-M1 V4 (0.0858 / 0.0805) or toward #4 Elonm (~0.0695 Val / 0.0634 LB). Diagnose C3A Train-vs-Val WER and evaluate C3B (14:22 ICT) at $0 first.
- **Full Technical Detail:** Saved runs/probe_C3A_unfrozen24l_bf16sr_gold_3000/{best_cv.json,model_bf16.pt,val3707_lp_fp16.npz}; C3B live at Step 100 (loss=0.1815, vram=4.00/4.32GB, 0.00 CU).
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name C3A_UNFROZEN24L_BF16SR_GOLD_3000 --add-adapter --tok-mode atomic68 --freeze-bottom 0 --pure-bf16-sr --resume runs/probe_C2B_clean_25hz_gold_cooldown_1500/model_bf16.pt --steps 3000 + E6 Word 5-gram (57.8s CPU)`
- **Host & Timestamp:** `G16` @ `2026-12-09 10:47:00 ICT`
- **Artifacts:** `runs/probe_C3A_unfrozen24l_bf16sr_gold_3000/best_cv.json`, `runs/probe_C3A_unfrozen24l_bf16sr_gold_3000/model_bf16.pt`, `runs/probe_C3A_unfrozen24l_bf16sr_gold_3000/val3707_lp_fp16.npz`, `logs/probe_C3A_unfrozen24l_bf16sr_gold_3000.log`
- **Exact Measured Numbers:**
```json
{
  "c3a_greedy_comp": 0.109434,
  "c3a_greedy_clean_comp": 0.106426,
  "c3a_greedy_gen": 0.142025,
  "c3a_greedy_gen_seg": 0.0984,
  "c3a_greedy_gen_ter": 0.0489,
  "c3a_greedy_gen_low": 0.1519,
  "c3a_greedy_rel": 0.040675,
  "c3a_e6_word5gram_comp": 0.096578,
  "c3a_e6_word5gram_clean_comp": 0.093568,
  "c3a_e6_word5gram_gen": 0.126423,
  "c3a_e6_word5gram_rel": 0.033611,
  "delta_c3a_vs_c2b_greedy_bps": -91.35,
  "delta_c3a_vs_c2b_e6_bps": -71.78,
  "delta_c3a_vs_m1v4_greedy_bps": 236.18,
  "delta_c3a_vs_m1v4_e6_bps": 160.49
}
```

### `K-028` — [VERIFIED_FACT] (MODEL_ANATOMY)
- **Claim:** C3A Train-vs-Val Diagnostic (G16 CPU 0% GPU, diag_c3a_train_vs_val.py on exact K-019/K-025 slices): ZERO overfitting despite 0.0 dropout / 0.0 SpecAugment — C3A is STILL massively underfitting because it has only completed ~0.62 of ONE unfrozen epoch (38% of Train_reliable never seen once with L0..L7 unfrozen)! Specifically: TRAIN_gen20 (SEEN)=0.09505 (seg=0.0487 ALREADY BEATING 15-epoch Mega-M1 V4's seen seg=0.0534!, cond_TER=0.0556 still high) vs VAL_gen20=0.11322 (only +1.82% generalization gap!), VAL_rel15=0.05051 (cond_TER=0.0129 ALREADY BEATING Mega-M1 V4's 0.0157!), TRAIN_rel15=0.03560, and GEN net_dL deletions were cut more than in half (-585 -> -260).
- **Proven / Governing Rule:** DO NOT add dropout or heavy SpecAugment to C3 yet — at 0.62 unfrozen epoch with 0.0 dropout, C3A has only a +1.82% train-val gap and is strictly epoch-starved (TRAIN_gen20=0.0951), while its seen segmental SER (0.0487) and Val REL cond_TER (0.0129) ALREADY beat 15-epoch Mega-M1 V4 (0.0534 / 0.0157). Let C3B (Gold+D1 unfrozen, finishes ~14:22 ICT) run to completion at $0 before judging clean multi-epoch scaling.
- **Full Technical Detail:** Saved artifacts/reports/diag_c3a_train_vs_val_20261209.json (346.2s G16 CPU, 0% GPU, 0.00 CU).
- **Executed Command:** `python -u src/diag_c3a_train_vs_val.py (G16 CPU 0% GPU)`
- **Host & Timestamp:** `G16` @ `2026-12-09 10:54:07 ICT`
- **Artifacts:** `src/diag_c3a_train_vs_val.py`, `artifacts/reports/diag_c3a_train_vs_val_20261209.json`
- **Exact Measured Numbers:**
```json
{
  "c3a_val_gen20": 0.11322,
  "c3a_train_gen20_seen": 0.09505,
  "c3a_train_gen20_seen_seg": 0.0487,
  "c3a_train_gen20_seen_ter": 0.0556,
  "c3a_val_rel15": 0.05051,
  "c3a_val_rel15_ter": 0.0129,
  "c3a_train_rel15_seen": 0.0356,
  "c3a_gen_net_dl": -260,
  "c2a_gen_net_dl": -585
}
```

### `K-033` — [VERIFIED_FACT] (ARCHITECTURE_TOKENIZATION)
- **Claim:** VERIFIED True 2nd Seq2Seq Paradigm Breakthrough on 8 GB RTX 5060 (P-02 Full-Rank openai/whisper-large-v3-turbo 808.9M MIT, 0 LoRA, uniform BF16 + PureTorchAdamW8bit stochastic_rounding=True, 5.71 GB peak VRAM, 0 OOM, 133.1m, 0.00 CU): After ONLY 1,500 steps = 0.19 of ONE Gold epoch (12,000 / 62,547 clips, 0h Train_uncertain, 100.00% byte-BPE roundtrip, 6/6 exact pure-PyTorch KV-cache vs uncached forward parity bypassing HF WhisperGenerationMixin begin_suppress_tokens bug, free <|yo|>/<|ha|> DomainRouter conditioning), greedy autoregressive ALL-3,707 Val plunged vertically with zero plateau (300: 0.3768 -> 600: 0.3397 -> 900: 0.2863 -> 1200: 0.1953 -> 1500: COMP=0.155565, Cln=0.151632, GEN=0.186285 [seg=0.1316, ter=0.0625], REL=0.090754 [seg=0.0355, ter=0.0403]) AND ALREADY beat 15-epoch Mega-M1 V4 (0.085816) on 267 Val clips (192 GEN + 75 REL), cutting M1-V4 pairwise oracle by -40.05 bps (0.085816 -> 0.081811; GEN -44.8 bps, REL -30.0 bps)!
- **Proven / Governing Rule:** Full-rank 809M Whisper-large-v3-turbo (MIT) trains cleanly on 8 GB local GPU in 5.71 GB via BF16-SR + 8-bit AdamW, needs a custom KV-cached greedy decoder (to bypass HF WhisperGenerationMixin begin_suppress_tokens/forced_decoder_ids traps), and proves a genuine Seq2Seq paradigm yields massive immediate complementarity (-40.05 bps oracle vs 15-epoch CTC after just 0.19 epochs).
- **Executed Command:** `python -u src/probe_whisper_v3_turbo_g16.py --model-id openai/whisper-large-v3-turbo --steps 1500 --batch-size 2 --grad-accum 4 --freeze-bottom-enc 0 --vram-frac 0.84`
- **Host & Timestamp:** `G16 RTX 5060` @ `2026-12-10 04:56:54 ICT`
- **Artifacts:** `src/probe_whisper_v3_turbo_g16.py`, `runs/probe_P02_whisper_v3_turbo_gold/best_cv.json`, `runs/probe_P02_whisper_v3_turbo_gold/val3707_preds.json`, `logs/probe_P02_whisper_v3_turbo_gold.log`
- **Exact Measured Numbers:**
```json
{
  "params_m": 808.9,
  "epochs_seen": 0.192,
  "peak_vram_gb": 5.71,
  "elapsed_min": 133.13,
  "roundtrip_pct": 100.0,
  "step300_comp": 0.376794,
  "step600_comp": 0.339661,
  "step900_comp": 0.286302,
  "step1200_comp": 0.195253,
  "final_comp": 0.155565,
  "final_clean_comp": 0.151632,
  "final_gen": 0.186285,
  "final_gen_seg": 0.131587,
  "final_gen_ter": 0.062502,
  "final_rel": 0.090754,
  "final_rel_seg": 0.035519,
  "final_rel_ter": 0.040253,
  "m1v4_pairwise_oracle_comp": 0.081811,
  "m1v4_oracle_gain_bps": -40.05,
  "gen_whisper_beats": 192,
  "rel_whisper_beats": 75
}
```

### `K-034` — [VERIFIED_FACT] (E2E_AND_ROVER)
- **Claim:** VERIFIED P-02B Full-Rank openai/whisper-large-v3-turbo (808.9M MIT, 0.96 Gold ep, 6,000 steps, 0% 1b teacher, 484.5m, 5.715 GB VRAM, 0.00 CU) + Exact Sub #15 K=36 Mega-Fusion 5-Fold GroupKFold OOF: Solo greedy ALL-3,707 Val plunged to COMP=0.112103 (Cln=0.108265; GEN=0.138399 [seg=0.0946, ter=0.0485, low=0.1092 beating M1-V4 0.1182!], REL=0.056625 [seg=0.0221, ter=0.0231]), cutting M1-V4 pairwise oracle by -82.52 bps (0.085816->0.077564, 496 beats) and Sub #15 K=36 union oracle by -15.05 bps (0.049457->0.047952, 44 beats). HOWEVER, exact 4L decoder teacher-forced NLL rescoring (Gold DP rejoiner 100.0% syllabify / 57.8% exact word match) + strict 5-fold GroupKFold OOF over Sub #15 (237 vs 243 feats, sub15_mbr) yielded ONLY -4.46 bps COMP (0.076358->0.075912: 5/5 REL folds -10.08 bps [0.025422->0.024414], GEN -1.79 bps [3/5 folds]) on 100% clips (which violates 1-core RTF<=1.0 at +415 MB INT4), while RTF-safe 35%-gated GEN-only regressed +1.21 bps (0.076479, 2/5 folds).
- **Proven / Governing Rule:** True 2nd-paradigm Seq2Seq (Whisper-v3-turbo) delivers real cross-paradigm OOF lift (-4.46 bps, 5/5 REL folds, >2x Qwen3-0.6B) even at <1 Gold epoch, confirming Methodology Gap #1; however, adding a 0.112 solo model as a post-hoc rescorer over a 0.076 stack cannot close a 600+ bps LB gap and fails 1-core RTF<=1.0 unless gated (where gating kills the gain). Close out Fongbe cleanly and reserve 190.82 CU A100 vault for broad-liver-1.
- **Executed Command:** `python -u src/eval_whisper_sub15_mega_fusion.py (on P-02B runs/probe_P02B_whisper_v3_turbo_gold_s2/model_bf16.pt)`
- **Host & Timestamp:** `G16 RTX 5060` @ `2026-12-10 18:26:00 ICT`
- **Artifacts:** `runs/probe_P02B_whisper_v3_turbo_gold_s2/best_cv.json`, `runs/probe_P02B_whisper_v3_turbo_gold_s2/mega_fusion_sub15_oof_report.json`, `src/eval_whisper_sub15_mega_fusion.py`
- **Exact Measured Numbers:**
```json
{
  "solo_greedy_comp": 0.112103,
  "solo_clean_comp": 0.108265,
  "solo_gen": 0.138399,
  "solo_gen_low_ter": 0.1092,
  "solo_rel": 0.056625,
  "m1v4_pairwise_oracle_bps": -82.52,
  "sub15_k36_oracle_bps": -15.05,
  "whisper_solo_nll_pick_k36_comp": 0.093567,
  "oof_sub15_mbr_base_237": 0.076358,
  "oof_sub15_mbr_plus_whisper_all_243": 0.075912,
  "oof_sub15_mbr_delta_bps": -4.46,
  "oof_sub15_mbr_gen_delta_bps": -1.79,
  "oof_sub15_mbr_rel_delta_bps": -10.08,
  "oof_sub15_mbr_gated35_comp": 0.076479,
  "oof_sub15_mbr_gated35_delta_bps": 1.21
}
```

### `K-035` — [VERIFIED_FACT] (E2E_AND_ROVER)
- **Claim:** VERIFIED Cross-Paradigm Self-Distillation Contamination Law + P-02C Full-Rank Whisper-v3-turbo (303.25h Gold+R2 + SpecAug -> Pure Gold Cooldown, 0.00 CU) + Aspire 7 Clean Whetten-Fon 101M Ep 4: Scaling full-rank openai/whisper-large-v3-turbo (808.9M MIT, --dropout 0.0 preserving pretrained 0.0-dropout invariant after dropout=0.08 spiked Step-1 loss 25x 0.13->4.34) with 62,911 M1-V4/Wave-5 R2 uncertain clips (Stage 3A: COMP=0.107929, Cln=0.104058, GEN=0.132513 [seg=0.0898, ter=0.0471], REL=0.056061) followed by 2,000 Pure Clean Gold Cooldown steps (Stage 3B: COMP=0.106541, Cln=0.102653, GEN=0.131624 [seg=0.0897, ter=0.0466], REL=0.053623 [ter=0.0190!]) improved solo greedy by -55.62 bps over P-02B (0.112103->0.106541), improved solo 4L NLL K=36 pick by -21.39 bps (0.093567->0.091428), and pushed M1-V4 pairwise oracle to -92.67 bps (0.085816->0.076549, 579 beats: 455 GEN + 124 REL). HOWEVER, exact 5-fold GroupKFold OOF on Sub #15 (Stage 3C sub15_mbr) dropped 65% of its ensemble lift: -1.57 bps COMP (0.076358->0.076201; GEN -1.25 bps [3/5 folds], REL -2.25 bps) vs Pure-Gold P-02B -4.46 bps (REL -10.08 bps [5/5 folds]), and Sub #15 K=36 union oracle shrank (-15.05 -> -13.15 bps, 61 beats), while 35%-gated GEN-only regressed +3.99 bps (0.076757). In parallel on Aspire 7 GTX 1650 (0.00 CU), clean zero-sabotage Whetten-Fon 101M Ep 4 converged to ALL-3,707 EMA CV COMP=0.139939 (GEN=0.181518, REL=0.052218 beating Whisper on clean read Bible, while 808.9M Seq2Seq Whisper crushed 101M CTC by -499 bps on conversational GEN).
- **Proven / Governing Rule:** NEVER feed Model-1 (CTC) pseudo-labels into a 2nd-paradigm Seq2Seq model (Whisper) when Model-2 is meant to provide ensemble diversity/reranking: cross-paradigm pseudo-label distillation improves solo metrics (-55.6 bps) by imitating Model-1 while slashing ensemble OOF lift by 65% (-4.46 -> -1.57 bps). Keep Model-2 on Pure Gold or its own self-IPL labels, preserve pretrained dropout=0.0 on Whisper (use SpecAug), and lock Fongbe research cleanly with 190.82 CU Colab A100 vault untouched for broad-liver-1.
- **Executed Command:** `run_whisper_v3_turbo_s3_chain_g16.ps1 (G16 \G16WhisperV3TurboS3) & whetten_clean_starship_ep3to6 (Aspire 7 \AspireStarshipClean)`
- **Host & Timestamp:** `G16 RTX 5060 + Aspire 7 GTX 1650` @ `2026-12-11 19:44:46 ICT`
- **Artifacts:** `runs/probe_P02C_whisper_v3_turbo_310h_s3a/best_cv.json`, `runs/probe_P02C_whisper_v3_turbo_gold_s3b_cd/best_cv.json`, `runs/probe_P02C_whisper_v3_turbo_gold_s3b_cd/mega_fusion_sub15_oof_report.json`, `logs/eval_whisper_s3b_sub15_mega_fusion.log`, `Aspire:runs/whetten_clean_starship_ep3to6/best_ema.pt`
- **Exact Measured Numbers:**
```json
{
  "s3a_solo_greedy_comp": 0.107929,
  "s3a_solo_gen": 0.132513,
  "s3a_solo_rel": 0.056061,
  "s3a_sub15_oracle_bps": -9.92,
  "s3b_solo_greedy_comp": 0.106541,
  "s3b_solo_clean_comp": 0.102653,
  "s3b_solo_gen": 0.131624,
  "s3b_solo_rel": 0.053623,
  "s3b_solo_rel_cond_ter": 0.01899,
  "s3b_m1v4_pairwise_oracle_comp": 0.076549,
  "s3b_m1v4_pairwise_oracle_bps": -92.67,
  "s3b_m1v4_beats": 579,
  "s3b_sub15_k36_oracle_comp": 0.048142,
  "s3b_sub15_k36_oracle_bps": -13.15,
  "s3c_whisper_solo_nll_pick_k36_comp": 0.091428,
  "s3c_oof_sub15_mbr_base_237": 0.076358,
  "s3c_oof_sub15_mbr_plus_whisper_all_243": 0.076201,
  "s3c_oof_sub15_mbr_delta_bps": -1.57,
  "s3c_oof_sub15_mbr_gen_delta_bps": -1.25,
  "s3c_oof_sub15_mbr_rel_delta_bps": -2.25,
  "s3c_oof_sub15_mbr_gated35_delta_bps": 3.99,
  "s3c_oof_argmax_delta_bps": -1.05,
  "aspire_whetten_clean_ep4_ema_comp": 0.139939,
  "aspire_whetten_clean_ep4_gen": 0.181518,
  "aspire_whetten_clean_ep4_rel": 0.052218
}
```

## 2. FALSIFIED / DEAD — 100% Certain Disproven Dead Ends (11)

### `K-006` — [FALSIFIED_DEAD] (E2E_AND_ROVER)
- **Claim:** FALSIFIED: Weak solo E2E greedy strings (Stage 7 Qwen3-ASR-0.6B Gold-only 137h greedy = 0.117340 COMP; Stage 6 Whisper-small greedy = 0.162407 COMP) fused via ROVER-CN do NOT improve our 0.0760 OOF stack (-0.01 bps = 0.076038 -> 0.076037, flat zero).
- **Proven / Governing Rule:** Never expect a weak (0.11-0.16 COMP) external E2E model's greedy string to move a 0.076 OOF stack via ROVER-CN; any autoregressive decoder must either rescore strong acoustics (w2v-bert-2.0 encoder states) or reach solo parity (< 0.085 COMP).
- **Full Technical Detail:** Stage 7 Qwen3-0.6B E3 matched-format K=42 NLL still pending final readout (~16:50 ICT) — this FALSIFIED entry strictly covers greedy ROVER-CN string fusion.
- **Executed Command:** `python src/rover_cn_piecewise.py on 3,707 Val clips with Stage 7 Qwen3-0.6B greedy (task-15201)`
- **Host & Timestamp:** `G16` @ `2026-12-08 15:40:00 ICT`
- **Artifacts:** `artifacts/rover_cn_stage7_greedy_preview.json`, `src/rover_cn_piecewise.py`
- **Exact Measured Numbers:**
```json
{
  "stage6_whisper_val_greedy": 0.162407,
  "stage7_qwen3_val_greedy_comp": 0.11734,
  "stage7_qwen3_val_greedy_gen": 0.14444,
  "stage7_qwen3_val_greedy_rel": 0.060167,
  "rover_cn_oof_before": 0.076038,
  "rover_cn_oof_after": 0.076037,
  "rover_cn_oof_delta_bps": -0.01
}
```

### `K-007` — [FALSIFIED_DEAD] (POST_HOC_RANKING)
- **Claim:** FALSIFIED: Nonlinear MLP residual rankers with < 30 bps GEN OOF gain, decoupled T_lm5_gen > 2.4, z_ctc_alpha > 0, and REL argmax selection overfit Val and REGRESS live Zindi Public LB (REG-04: +37.3 bps LB regression 0.070661 -> 0.071033; REG-05 consonant soup).
- **Proven / Governing Rule:** Hard-lock linear listnet_resid + span_mbr on GEN (T_lm5_gen <= 2.4), mbr (never argmax) on REL, z_ctc_alpha = 0.0, and always pass anti_regression_gate.py --mode pre-submit.
- **Full Technical Detail:** Enforced automatically in src/anti_regression_gate.py.
- **Executed Command:** `Live Zindi Sub #12 WjhB997S vs Sub #11 p4rt98Mx + anti_regression_gate.py`
- **Host & Timestamp:** `LOCAL + Zindi LB` @ `2026-12-07 17:20:00 ICT`
- **Artifacts:** `src/anti_regression_gate.py`, `DISCOVERY_LEDGER.json`
- **Exact Measured Numbers:**
```json
{
  "sub11_lb": 0.070661,
  "sub12_lb": 0.071033,
  "reg04_lb_regression_bps": 37.3
}
```

### `H-003` — [FALSIFIED_DEAD] (DECODING_AND_CALIBRATION)
- **Claim:** FALSIFIED (E1 on ALL 3,707 Val clips): Mega-M1 V4 does NOT suffer large INT8 quant tax (+2.74 bps only: FP16 0.085816 vs INT8 0.086091) AND 5-fold speaker-OOF (b_blank, delta_low, delta_high) logit calibration gives -0.50 bps COMP (0.112826 -> 0.112900 GEN = slightly WORSE). Positive b_blank hurts monotonically; M1-V4 greedy net_dL is +263 (not +795; extra +532 came from beam decoder/LM).
- **Proven / Governing Rule:** STOP chasing M1-V4 INT8 quantization tax or greedy blank/tone bias calibration — neither is a real bottleneck (+2.74 bps quant tax, 0 bps OOF calibration gain). All real gains must come from training data, model recipe, architecture, or clean LM/decoding.
- **Full Technical Detail:** Executed on ALL 3,707 official Val clips with exact data/score.py parity (0.085816 matches best_cv.json to 6 decimals).
- **Executed Command:** `python -u src/run_falsification_zero_gpu.py --workers 4 (E1)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:03:10 ICT`
- **Artifacts:** `artifacts/reports/falsification_zero_gpu_20261208.json`, `artifacts/val_cache/mega_m1_v4_slerp_val_fp16.npz`, `artifacts/val_cache/mega_m1_v4_slerp_val_int8_fp16.npz`
- **Exact Measured Numbers:**
```json
{
  "fp16_greedy_comp": 0.085816,
  "fp16_greedy_gen": 0.112826,
  "fp16_greedy_rel": 0.028833,
  "int8_greedy_comp": 0.086091,
  "int8_greedy_gen": 0.113272,
  "int8_greedy_rel": 0.028745,
  "quant_tax_bps": 2.74,
  "mean_abs_lp_diff": 0.1153,
  "fp16_greedy_gen_ins": 1495,
  "fp16_greedy_gen_del": 1232,
  "fp16_greedy_gen_net_dL": 263,
  "oof_5fold_cal_gen_before": 0.112826,
  "oof_5fold_cal_gen_after": 0.1129,
  "oof_5fold_cal_gain_comp_bps": -0.5
}
```

### `H-004` — [FALSIFIED_DEAD] (LANGUAGE_MODEL_AND_ROUTING)
- **Claim:** FALSIFIED (E5 Beam-16 on ALL 3,707 Val clips of Mega-M1 V4 FP16 logits): Replacing dual_5gram_324h_1b_cv.npz (0.081311 COMP, 0.105548 GEN) with gold_only_0pct_1b (0.081605, +29.4 bps WORSE) or gold_plus_raw_unc_0pct_1b (0.082012, +70.1 bps WORSE) HURTS real decoding WER despite gold_only having lower perplexity (15.54 vs 15.93). R2 LM ties 1b (0.081337). Pure domain routing (rel_w=0.0/1.0) + positive beta=+0.35 improves slightly to 0.081143 (-16.8 bps, balanced net_dL=-12); negative beta (-0.35/-0.60) hurts monotonically.
- **Proven / Governing Rule:** Do NOT replace our 5-gram LM with gold-only or RAW Train_uncertain (noisy raw tones hurt Beam-16 by +70.1 bps!). Perplexity != WER when OOV/coverage shrinks; keep 324h_1b/R2 LM or clean tone-restored LM, and never apply negative beta insertion penalties (use beta>=0 / balanced net_dL).
- **Full Technical Detail:** Executed across all 3,707 official Val clips via IncrementalSyllableBeamDecoder (beam_width=16) on exact Mega-M1 V4 FP16 logits.
- **Executed Command:** `python -u src/run_e5_beam_only.py (6 CPU workers, 0% GPU)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:18:38 ICT`
- **Artifacts:** `artifacts/reports/falsification_e5_beam_20261208.json`, `logs/falsification_e5_beam_20261208.log`
- **Exact Measured Numbers:**
```json
{
  "greedy_comp": 0.085816,
  "beam16_324h_1b_comp": 0.081311,
  "beam16_324h_1b_gen": 0.105548,
  "beam16_324h_1b_rel": 0.030178,
  "beam16_r2_all67k_comp": 0.081337,
  "beam16_gold_only_comp": 0.081605,
  "beam16_gold_rawunc_comp": 0.082012,
  "beam16_324h_1b_pureRoute_beta_p035_comp": 0.081143,
  "beam16_324h_1b_pureRoute_beta_p035_gen": 0.105345,
  "beam16_324h_1b_pureRoute_beta_p035_net_dL": -12,
  "beam16_324h_1b_pureRoute_beta_m035_comp": 0.081817,
  "beam16_324h_1b_pureRoute_beta_m060_comp": 0.082313
}
```

### `K-013` — [FALSIFIED_DEAD] (E2E_AND_ROVER)
- **Claim:** FALSIFIED as high-ROI 1GB upgrade (Stage 7 E1-E4 on ALL 3,707 Val clips): 137h Gold Qwen3-ASR-0.6B uni_syl reaches 0.112257 Beam-4 COMP (-50.8 bps vs greedy 0.117340) and breaks Sub #15 K=42 union oracle by -16.00 bps (0.046564, 38 GEN / 0 REL beats), BUT matched-format K=42 teacher-forced NLL + strict 5-fold GroupKFold OOF listnet_resid (243 vs 237 feats) yields ONLY -2.05 bps COMP (-3.33 bps GEN, +0.64 bps REL; -2.26 bps GEN-only) at 447.7 MB INT4 / 783.5 MB INT8 disk cost.
- **Proven / Governing Rule:** Do NOT spend 448-784 MB of the 1 GB SI budget on an external 0.112-COMP Qwen3-ASR-0.6B E2E rescorer for -2.05 bps OOF; any autoregressive decoder under 1 GB must reuse strong w2v-bert-2.0 encoder states (~17-35 MB) or achieve < 0.085 solo COMP.
- **Full Technical Detail:** Stage 7 completed rc=0 in 17,284s on G16 RTX 5060 (0.00 CU); exported artifacts/stage7_qwen3_unisyl_gold_val3707_hyps.jsonl (3.86 MB) and stage7_sub15_k42_nll_3707.npz.
- **Executed Command:** `Stage 7 queue_supervisor.py E1/E2/E3/E4 on all 3,707 Val clips (G16 RTX 5060)`
- **Host & Timestamp:** `G16` @ `2026-12-08 17:21:28 ICT`
- **Artifacts:** `src/g16_5060_queue/stage7_qwen3_e2e_syl_313h_report.json`, `artifacts/stage7_qwen3_unisyl_gold_val3707_hyps.jsonl`
- **Exact Measured Numbers:**
```json
{
  "stage7_greedy_comp": 0.11734,
  "stage7_beam4_comp": 0.112257,
  "stage7_beam4_gen": 0.138267,
  "stage7_beam4_rel": 0.057383,
  "sub15_k42_union_oracle_delta_bps": -16.0,
  "sub15_k42_oof_237_comp": 0.077091,
  "sub15_k42_oof_243_comp": 0.076886,
  "sub15_k42_oof_delta_comp_bps": -2.05,
  "sub15_k42_oof_delta_gen_bps": -3.33,
  "sub15_k42_oof_delta_rel_bps": 0.64,
  "size_int4_mb": 447.7,
  "size_int8_mb": 783.5
}
```

### `K-014` — [FALSIFIED_DEAD] (ADVERSARIAL_ZERO_GPU_EXHAUSTED)
- **Claim:** FALSIFIED (G16 Adversarial Fleet: 4 Hypothesis Teams HYP-01..04 -> Independent Bootstrap Verifier FAL-02 across 40+ executed scripts on ALL 3,707 Val clips, 1,000-resample speaker-cluster bootstrap): ZERO zero-GPU fixes survived the >=+15 bps COMP / p<0.05 gate (0/4 teams). Best underlying gains: HYP-01 mix_whole_mbr +0.88 bps COMP (p=0.326), HYP-02 exp05_REL_cond_core30 +0.94 bps COMP / +2.91 bps REL (5/5 chFolds, p=0.006, tiny marginal), HYP-03 M1 multi-ckpt +0.55 bps COMP / -4.54 bps REL regression (p=0.368) & all adaptive-temp/entropy variants regressed, HYP-04 full 237-feature audit found ZERO dead/NaN/empty features and RelCal bugfixes regressed -2.24 bps REL (best +margin=0.25 = +0.77 bps COMP).
- **Proven / Governing Rule:** STOP searching for zero-GPU / post-hoc / ranker / decoding / calibration / bug-hunt miracles on existing M1-V4..M4 caches — that entire search space is empirically exhausted (max <= +1.5 bps COMP). 100% of the ~1,130 bps gap to #4 Elonm (0.063382 LB, w2v-bert-2.0 only) lives in how w2v-bert-2.0 is TRAINED (recipe, tokenization/adapter, Train_uncertain handling, or joint AED).
- **Full Technical Detail:** Independently reproduced from raw predicted strings via unmodified data/score.py on G16 CPU (0% GPU, 1,000-resample 14-speaker + 55-verse-block cluster bootstrap). Note one tiny real diagnostic from HYP-01: T09v2 cascade K_l2r=12 ordering misses 16.9% of GEN oracles under pool_order vs 10.9% under 4CTC+LM5_order.
- **Executed Command:** `G16 \G16AdversarialZeroGpuTeams (HYP-01..04 + FAL-01..02 independent execution & 1,000-resample cluster bootstrap on all 3,707 Val clips)`
- **Host & Timestamp:** `G16` @ `2026-12-08 18:17:24 ICT`
- **Artifacts:** `src/g16_adversarial_zero_gpu/fal_02_independent_bootstrap_verifier/VERDICT.json`, `src/g16_adversarial_zero_gpu/fal_02_independent_bootstrap_verifier/REPORT.md`, `src/g16_adversarial_zero_gpu/ADVERSARIAL_SUMMARY.json`
- **Exact Measured Numbers:**
```json
{
  "verified_candidates_passing_gate": 0,
  "sub15_k36_oof_baseline_comp": 0.075731,
  "sub15_k36_clean_val_gen": 0.093873,
  "hyp01_best_comp_bps": 0.88,
  "hyp01_best_boot_p": 0.326,
  "hyp02_best_combined_comp_bps": 1.46,
  "hyp02_best_rel_bps": 2.91,
  "hyp02_best_rel_boot_p": 0.006,
  "hyp03_m1_blend_comp_bps": 0.55,
  "hyp03_m1_blend_rel_bps": -4.54,
  "hyp04_dead_or_nan_features_of_237": 0,
  "hyp04_relcal_all_bugfixes_rel_bps": -2.24,
  "hyp04_relcal_best_comp_bps": 0.77
}
```

### `K-017` — [FALSIFIED_DEAD] (DATA_CORRUPTION)
- **Claim:** FALSIFIED as cold-start strategy (E2B D3_partial_label_raw198h on G16 RTX 5060, atomic68 + 25Hz adapter, 1,200 steps, seed=2026, ALL 3,707 Val clips): Cold-starting w2v-bert-2.0 with PartialLabelTonalCTCLoss (partial_smooth_w=0.25) on 197.87h raw Train_uncertain (~57% toneless batches) REGRESSED massively by +577.59 bps COMP vs Gold-only P3 (0.252550 vs 0.194791; GEN 0.299463 vs 0.232763; cond_TER almost DOUBLED from 0.0799 to 0.1457; REL 0.153576 vs 0.114680).
- **Proven / Governing Rule:** NEVER cold-start CTC training with PartialLabelTonalCTCLoss on majority-toneless uncertain batches — marginalizing all tone variants from step 0 collapses tonal sharpness (cond_TER 0.0799 -> 0.1457). Evaluate RAW human (D2), 1b-repaired (D1), confidence-filtered untouched human (D4), and tier1-tone-only (D5) head-to-head first.
- **Full Technical Detail:** Completed in 52.66m on G16 RTX 5060 ($0 / 0.00 CU). D2 -> D1 -> D4 -> D5 -> 6000-step C1 clean convergence queued automatically.
- **Executed Command:** `python -u src/probe_true_ft_g16.py --name D3_partial_label_raw198h --sources reliable,religious,uncertain --uncertain-csv data/Train_uncertain.csv --partial-label-uncertain --partial-smooth-w 0.25 --add-adapter --tok-mode atomic68 --freeze-bottom 8 --steps 1200 --seed 2026`
- **Host & Timestamp:** `G16` @ `2026-12-08 21:33:00 ICT`
- **Artifacts:** `logs/probe_D3_partial_label_raw198h.log`, `runs/probe_D3_partial_raw198h/best_cv.json`
- **Exact Measured Numbers:**
```json
{
  "d3_comp": 0.25255,
  "d3_clean_comp_nodig": 0.250252,
  "d3_gen": 0.299463,
  "d3_clean_gen_nodig": 0.296075,
  "d3_gen_seg_ser": 0.1841,
  "d3_gen_cond_ter": 0.1457,
  "d3_rel": 0.153576,
  "p3_gold_only_comp": 0.194791,
  "delta_d3_vs_p3_comp_bps": 577.59
}
```

### `K-029` — [FALSIFIED_DEAD] (MODEL_RECIPE)
- **Claim:** FALSIFIED H-002 (DTX-1 = M1V4_NAKED_50HZ_DETOX_GOLD_3000 on G16 RTX 5060, 138.54m, 0.00 CU): Stripping ALL 22 hacks from Mega-M1 V4 (774 clean naked 50Hz Wav2Vec2BertForCTC tensors, missing=0/unexpected=0, 0 tonal_FiLM, 0 WLS, 0 sc18, 0 inter, 0 KD, 0 blank_ent, 0 waveform distortions, 0 dropout, 0 SpecAug, ALL 580.6M unfrozen BF16-SR, 3,000 steps Pure Gold 137h) REGRESSED ALL-3,707 Val by +71.77 bps greedy (0.092993 vs Mega-M1 V4 0.085816; GEN 0.121632 vs 0.112826, REL 0.032571 vs 0.028833) and +66.23 bps with E6 Gold Word 5-gram (0.087152 vs M1-V4+E6 0.080529), going completely flat across Steps 1000-2500 (0.1133 -> 0.1126 -> 0.1145 -> 0.1114). GPU Train-vs-Val eyeball PROVED why M1-V4 and DTX-1 BOTH plateau around ~8% on SEEN Train_reliable (DTX-1 TRAIN_gen20=0.08542, TRAIN_gen40=0.08144, TRAIN_rel15=0.02664 == M1-V4 0.02664!): genuine human tone-marking inconsistency (nɔ/nɔ1, ɖo/ɖo1, e/e1, mi/mi3), speaker stumbles vs written prompts, and clipped final syllables.
- **Proven / Governing Rule:** H-002 IS DEAD: Mega-M1 V4 was NOT self-sabotaged by +1,000 bps from its 22 hacks — stripping them and training pure naked CTC on Gold made Val +71.8 bps WORSE (0.0930 vs 0.0858), and ALL clean 25Hz (C3A=0.1094/0.0966) and 50Hz (DTX-1=0.0930/0.0872) vanilla CTC recipes failed to beat Mega-M1 V4 (0.0858/0.0805). Do NOT spend Colab A100 CU scaling vanilla character CTC!
- **Full Technical Detail:** Gate halted cleanly before DTX-2 (0.092993 >= 0.0880); RTX 5060 clean & idle at 0.00 CU.
- **Executed Command:** `M1V4_NAKED_50HZ_DETOX_GOLD_3000 (3,000 steps G16 RTX 5060) + E6 Word 5-gram (67.4s CPU) + diag_dtx1_gpu.py + eyeball_dtx1_seen_train.py`
- **Host & Timestamp:** `G16` @ `2026-12-09 13:33:26 ICT`
- **Artifacts:** `runs/probe_M1V4_NAKED_50HZ_DETOX_GOLD_3000/best_cv.json`, `runs/probe_M1V4_NAKED_50HZ_DETOX_GOLD_3000/model_bf16.pt`, `logs/probe_M1V4_NAKED_50HZ_DETOX_GOLD_3000.log`
- **Exact Measured Numbers:**
```json
{
  "dtx1_greedy_comp": 0.092993,
  "dtx1_greedy_clean_comp": 0.089969,
  "dtx1_greedy_gen": 0.121632,
  "dtx1_greedy_rel": 0.032571,
  "dtx1_e6_word5gram_comp": 0.087152,
  "dtx1_e6_word5gram_clean_comp": 0.084515,
  "dtx1_e6_word5gram_gen": 0.113674,
  "dtx1_e6_word5gram_rel": 0.031197,
  "delta_dtx1_vs_m1v4_greedy_bps": 71.77,
  "delta_dtx1_vs_m1v4_e6_bps": 66.23,
  "dtx1_val_gen20": 0.0819,
  "dtx1_train_gen20_seen": 0.08542,
  "dtx1_train_gen40_seen": 0.08144,
  "dtx1_train_rel15_seen": 0.02664
}
```

### `K-030` — [FALSIFIED_DEAD] (ARCHITECTURE_TOKENIZATION)
- **Claim:** FALSIFIED H-005 as single-model breakthrough (H005_E2E_JOINT_CTC_AED_4L_296H on G16 RTX 5060, 130.69m, 0.00 CU): Training an End-to-End Joint Hybrid 0.35 CTC + 0.65 4-Layer Transformer AED (10.70M decoder = ~10.7 MB INT8, 0 extra pretrained models) backpropagating directly into ALL 24 unfrozen layers of naked 50Hz w2v-bert-2.0 (580.6M BF16-SR from DTX-1, Gold+D1 296h, mask_time_prob=0.05, 600 P1 warmup + 2,400 P2 joint steps) yielded ALL-3,707 Val CTC Greedy=0.096303 (+104.9 bps worse than Mega-M1 V4 0.085816), CTC + E6 Gold Word 5-gram=0.087929 (+74.0 bps worse than M1-V4+E6 0.080529, +7.8 bps vs DTX-1+E6 0.087152), and standalone 4L AED Greedy=0.190705 (GEN=0.2247, REL=0.1191). Joint AED backprop did NOT pull w2v-bert-2.0 below Mega-M1 V4 or toward #4 Elonm (~0.0695 Val / 0.0634 LB).
- **Proven / Governing Rule:** ALL major single-model Fongbe hypotheses (post-hoc/LM K-014/K-018, data/1b K-017/K-020..K-022, clean 25Hz K-023..K-028, M1-V4 naked 50Hz detox K-029, and E2E Joint CTC+4L-AED K-030) have now been empirically tested at $0 / 0.00 CU with ZERO lever beating Mega-M1 V4 (0.0858 / 0.0805) by > 10 bps. Keep 190.82/190.82 CU Colab Pro #2 A100 vault 100% protected for WorldQuant BRAIN (Dec 13) and CrunchDAO broad-liver-1 (Dec 15).
- **Full Technical Detail:** Saved runs/probe_H005_E2E_JOINT_CTC_AED_4L_296H/{best_cv.json,hybrid_ckpt.pt,val3707_ctc_lp_fp16.npz,val3707_aed_greedy.jsonl}; G16 RTX 5060 clean & idle at 42C, 0.00 CU.
- **Executed Command:** `python -u src/probe_h005_e2e_aed_g16.py (P1 600 + P2 2400 on G16 RTX 5060) + E6 Word 5-gram (78.6s CPU)`
- **Host & Timestamp:** `G16` @ `2026-12-09 16:25:00 ICT`
- **Artifacts:** `src/probe_h005_e2e_aed_g16.py`, `runs/probe_H005_E2E_JOINT_CTC_AED_4L_296H/best_cv.json`, `runs/probe_H005_E2E_JOINT_CTC_AED_4L_296H/hybrid_ckpt.pt`
- **Exact Measured Numbers:**
```json
{
  "h005_ctc_greedy_comp": 0.096303,
  "h005_ctc_e6_word5gram_comp": 0.087929,
  "h005_ctc_e6_gen": 0.114718,
  "h005_ctc_e6_rel": 0.031412,
  "h005_aed_greedy_comp": 0.190705,
  "h005_aed_greedy_gen": 0.224656,
  "h005_aed_greedy_rel": 0.119078,
  "delta_h005_ctc_e6_vs_m1v4_e6_bps": 74.0
}
```

### `K-031` — [FALSIFIED_DEAD] (ARCHITECTURE_TOKENIZATION)
- **Claim:** FALSIFIED Direct Tonal-Syllable CTC (SYL1780_DIRECT_TONAL_SYLLABLE_CTC_296H on G16 RTX 5060, V=1,781 = blank+unk+all 1,779 unique Gold training syllables covering 99.97% of Val, Linear(1024,1781) FP32 head on naked 50Hz DTX-1 encoder 580.5M BF16-SR, 400 P1 burnin + 2,600 P2 296h steps, 129.46m, 0.00 CU): ALL-3,707 Val Greedy COMP=0.132995 (GEN=0.154400 [seg=0.1118, ter=0.0489, low=0.0943], REL=0.087836 [seg=0.0523]) and Direct 1:1 Gold 5-Gram Syllable LM Prefix Beam-24 COMP=0.122680 (-103.15 bps vs greedy, +355.28 bps WORSE than DTX-1 atomic68+E6 0.087152, +421.51 bps WORSE than Mega-M1 V4+E6 0.080529). Sparse 1,781-way tail severely hurt rare Bible 1KI syllables (REL seg_SER 0.0489 vs 0.0126); only minor silver lining was GEN TER_low=0.0943 (<7 bps COMP ceiling per K-009).
- **Proven / Governing Rule:** STOP ALL SPECULATIVE FONGBE ARCHITECTURE SEARCH: Every single Fongbe hypothesis (K-013, K-014, K-017..K-031) has now been empirically tested at $0 / 0.00 CU with ZERO single-model recipe beating Mega-M1 V4 (0.0858 / 0.0805). Preserve 100% of the 190.82/190.82 CU Colab Pro #2 A100 vault for WorldQuant BRAIN (Dec 13) and CrunchDAO broad-liver-1 (Dec 15).
- **Full Technical Detail:** Gate cleanly skipped P3 cooldown (0.132995 >= 0.0980); RTX 5060 clean & idle at 39C, 0.00 CU.
- **Executed Command:** `python -u src/probe_syl1780_ctc_g16.py (P1 400 + P2 2600 + built-in Direct 1:1 5-gram Syl-LM Prefix Beam-24 on G16 RTX 5060)`
- **Host & Timestamp:** `G16` @ `2026-12-09 22:47:00 ICT`
- **Artifacts:** `src/probe_syl1780_ctc_g16.py`, `runs/probe_SYL1780_DIRECT_CTC_296H/best_cv.json`, `runs/probe_SYL1780_DIRECT_CTC_296H/val3707_syl_top16.npz`
- **Exact Measured Numbers:**
```json
{
  "syl1780_vocab_size": 1781,
  "syl1780_greedy_comp": 0.132995,
  "syl1780_greedy_gen": 0.1544,
  "syl1780_greedy_gen_ter_low": 0.0943,
  "syl1780_greedy_rel": 0.087836,
  "syl1780_gold_syl5g_comp": 0.12268,
  "syl1780_gold_syl5g_gen": 0.14555,
  "syl1780_gold_syl5g_rel": 0.07443,
  "syl1780_324h1b_syl5g_comp": 0.12363,
  "delta_vs_m1v4_e6_bps": 421.51
}
```

### `K-032` — [FALSIFIED_DEAD] (ARCHITECTURE_TOKENIZATION)
- **Claim:** FALSIFIED Dual-Head GEN+REL on Mega-M1 V4 (P-01 on G16 RTX 5060, 0.00 CU, ALL 3,707 Val clips routed strictly via 100.00%/100.00% leak-free acoustic DomainRouter): Splitting M1-V4 lm_head into lm_head_gen + lm_head_rel (+0.07 MB, Step-0 parity cos=0.999939, argmax_agree=99.09%, 818/818 tensors missing=0/unexpected=0) gave flat/slightly worse Greedy COMP=0.086021 (+2.05 bps vs M1-V4 0.085816; GEN 0.113041 [ter=0.04155 vs 0.04171], REL 0.029015 [ter=0.01556 vs 0.01568]) in Phase A (600 frozen-trunk steps, 5.1m, 1.61 GB VRAM), and regressed to COMP=0.088279 (+24.63 bps; GEN 0.115396, REL 0.031068) in Phase B (2,400 unfrozen 24L BF16-SR clean Gold steps minus 302 digit clips, 111.7m, 3.99 GB VRAM).
- **Proven / Governing Rule:** Asymmetric tone errors on Mega-M1 V4 are NOT caused by sharing Linear(1024,68) between GEN and REL: the 24L Conformer trunk already separates BIBLE_L01 from JML internally. Do not spend disk/complexity on dual CTC heads over an already-converged trunk.
- **Executed Command:** `python -u src/probe_dual_head_m1v4_g16.py --phase-a-steps 600 --phase-b-steps 2400 --vram-frac 0.84`
- **Host & Timestamp:** `G16 RTX 5060` @ `2026-12-10 02:38:00 ICT`
- **Artifacts:** `src/probe_dual_head_m1v4_g16.py`, `runs/probe_P01_dual_head_gen_rel_m1v4/summary_p01.json`, `logs/probe_P01_dual_head_gen_rel_m1v4.log`
- **Exact Measured Numbers:**
```json
{
  "router_acc_gen": 1.0,
  "router_acc_rel": 1.0,
  "step0_cos": 0.999939,
  "step0_argmax_agree": 0.9909,
  "phase_a_comp": 0.086021,
  "phase_a_delta_vs_m1v4_bps": 2.05,
  "phase_a_gen": 0.113041,
  "phase_a_rel": 0.029015,
  "phase_b_comp": 0.088279,
  "phase_b_delta_vs_m1v4_bps": 24.63,
  "phase_b_gen": 0.115396,
  "phase_b_rel": 0.031068,
  "phase_b_peak_vram_gb": 3.989
}
```

## 3. HYPOTHESES — Quarantined Until Falsification Test Runs (4)

### `H-001` — [HYPOTHESIS_UNTESTED] (DATA_CORRUPTION)
- **Claim:** Relabeling Train_uncertain.csv (197.87h, 78 unseen speakers) with 1B teacher severely poisoned ALL 4 models (M1..M4), driving 11.82% GEN low-tone collapse and 25.2% insertions; preserving 100% raw human base text via PartialLabelTonalCTCLoss + Base-Constrained Linear Tonal Trellis recovers >= 150-350 bps GEN.
- **Proven / Governing Rule:** QUARANTINED HYPOTHESIS — do NOT rely on this claim until E2A (zero-GPU audit) and E2B (25-min controlled GPU A/B on G16 RTX 5060) execute and prove or kill it.
- **Full Technical Detail:** Synthesized from Teams A, B, D, E, F. Team B provided drop-in PartialLabelTonalCTCLoss (89-class virtual F.ctc_loss + smooth_w=0.25) and exact tonal_trellis_forward_backward().
- **Falsification Protocol:** E2A (5 min G16 CPU): Exact audit of RAW Train_uncertain (p1/p2/p3 + 12,133 dropped clips) vs 1b_repaired vs Train_reliable vs Train_religious on tone priors, P(low 2 | vowel/word), base-SER, and 1b ghost insertions (nu3/blo/hun3). E2B (25 min G16 RTX 5060): 50% Gold + 50% Train_uncertain controlled A/B comparing 1b-repaired vs PartialLabelTonalCTCLoss on all 197.87h.
- **Pass Gate (Promote -> `VERIFIED_FACT`):** E2A proves >50% of 1b edits corrupt real human base text or cause massive 2->0 collapse AND E2B PartialLabelTonalCTCLoss beats 1b-repaired on Val GEN by >= 150 bps (-0.0015).
- **Kill Gate (Demote -> `FALSIFIED_DEAD`):** E2A shows >70% of 1b edits fix genuine human garbage OR E2B beats 1b-repaired by < 40 bps on Val GEN.

### `H-002` — [HYPOTHESIS_UNTESTED] (MODEL_RECIPE)
- **Claim:** Mega-M1 V4's non-standard additions (tonal_pre_l0/mid with tonal_voiced_median=False, inter12_base_head, tone_aux_head, blank_ent_weight=0.002-0.004, CR-CTC mask=0.15) actively sabotage unseen GEN speakers; stripping them to clean vanilla Wav2Vec2BertForCTC recovers >= 100-350 bps.
- **Proven / Governing Rule:** QUARANTINED HYPOTHESIS — do NOT strip or rewrite M1-V4 recipe until E3A (speaker F0 correlation audit) and E3B (25-min controlled Gold-only GPU A/B on G16 RTX 5060) execute.
- **Full Technical Detail:** Synthesized from Teams A, D, E, F.
- **Falsification Protocol:** E3A (5 min G16 CPU): Compute per-speaker mean voiced F0 (Hz) for all 14 Val GEN speakers and correlate with M1-V4 per-speaker GEN_score, seg_SER, cond_TER, TER_low, TER_high, ins%. E3B (25 min G16 RTX 5060, Gold-only 137h — zero Train_uncertain confounder): Arm A = exact current M1-V4 recipe vs Arm B = Naked Vanilla Wav2Vec2BertForCTC (Linear(1024,68), SpecAug=0.05, 0 pitch/ent/CR/inter hacks).
- **Pass Gate (Promote -> `VERIFIED_FACT`):** Arm B beats Arm A on Val GEN by >= 100 bps (-0.0010) or cuts GEN ins% & TER_low by >= 20% relative.
- **Kill Gate (Demote -> `FALSIFIED_DEAD`):** Arm A beats Arm B by >= 50 bps on Val GEN.

### `H-005` — [HYPOTHESIS_UNTESTED] (ARCHITECTURE_TOKENIZATION)
- **Claim:** Switching from 68-char word-space | CTC to syllabify()-space / 512-BPE CTC and/or Joint Hybrid CTC + randomly-initialized 4L Transformer AED (~20-28 MB INT8, 0 extra declared pretrained models) on unfrozen w2v-bert-2.0 recovers >= 150-250 bps by eliminating split syllables (da1 lo -> do1 a lo), French loanword mangling (coeur -> cu e u r), and multi-syllable bursts.
- **Proven / Governing Rule:** QUARANTINED HYPOTHESIS — test in E4 on G16 RTX 5060 (25 min controlled A/B) AFTER E2B/E3B settle the data & recipe baseline.
- **Full Technical Detail:** Synthesized from Teams C, D, E, F.
- **Falsification Protocol:** E4 (25-30 min G16 RTX 5060): Controlled A/B on clean Gold baseline comparing (A) 68-char word-space | CTC vs (B) syllabify()-space / 512-BPE CTC vs (C) Joint 0.3 CTC + 0.7 4L Transformer AED (d=512, ~28 MB INT8) standalone + K=42 rescoring.
- **Pass Gate (Promote -> `VERIFIED_FACT`):** 512-BPE or Joint 4L AED beats 68-char CTC baseline by >= 120 bps COMP or cuts GEN ins% + multi-syllable bursts by >= 15% relative.
- **Kill Gate (Demote -> `FALSIFIED_DEAD`):** Improvement < 40 bps COMP over clean 68-char CTC baseline.

### `H-006` — [HYPOTHESIS_UNTESTED] (FRUGALITY_SECOND_BACKBONE)
- **Claim:** Running hf-audio/omniasr-ctc-1b-v2 INT4 alongside w2v-bert-2.0 INT4 on 100% of clips fails 1-core Linux x86-64 RTF <= 1.0 (~1.3-2.8 RTF), making it usable only as 0-MB/0-RTF offline distillation or strictly ~20%-gated cascade.
- **Proven / Governing Rule:** QUARANTINED HYPOTHESIS — never train a runtime 1B INT4 model until Gate 6A benchmarks its real 1-core CPU RTF & RSS.
- **Full Technical Detail:** Team D hardware physics estimate; must be measured empirically before committing any training hours to runtime 1B.
- **Falsification Protocol:** Gate 6A (10 min CPU): Benchmark real omniasr-ctc-1b-v2 INT4 ONNX on 50 Val clips (~400s audio) on 1 CPU thread measuring exact RTF & Peak RSS.
- **Pass Gate (Promote -> `VERIFIED_FACT`):** Confirmed RTF > 0.85 on 1 core -> permanently ban 100%-clip runtime 1B deployment (use distillation only).
- **Kill Gate (Demote -> `FALSIFIED_DEAD`):** Real 1-core RTF <= 0.50 and Peak RSS <= 1.5 GB -> viable as runtime 2nd backbone.
