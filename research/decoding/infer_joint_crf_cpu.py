#!/usr/bin/env python3
"""Zero-PyTorch Pure ONNXRuntime + NumPy JointConformerLite-CRF Tone Restorer.

Strict Runtime Guarantees:
  - ZERO PyTorch / Transformers imports (stdlib + numpy + onnxruntime + scipy only).
  - Single-thread deterministic ORT execution (`intra_op=1, inter_op=1, ORT_SEQUENTIAL`).
  - Exact 6x6 Linear-Chain CRF Viterbi & Forward-Backward in pure NumPy (<0.05 ms/utt).
  - 3-Zone Hard Acoustic Lock (Zone 1 mathematically locked -> 0 high-confidence overwrites).
  - E-01 Fongbe Hard Phonology Closure Mask (VLS never tone 3; non-{e,mi,FR} never tone 2;
    native never tones 4/5; BOS/prefix 'a' locked to 0; Bible EOS 'wɛ' locked to 0).
  - S47 French Legal-Accent Shield (P(FR) > 0.85, vetoed at p_religious >= 0.85 or by
    Fongbe-exclusive graphemes {ɖ,ɛ,ɔ,kp,gb,xw,hw}): folds illegal pitch-hallucinated tone
    mass strictly onto tone 0 while protecting legal {é,è,à,ù,â,ê,î,ô,û} and severing
    CRF High-Tone Spreading edges across French loanword spans.

Primary API for `infer_cpu_seq.py`:
    restorer = JointCRFToneRestorer("artifacts/crf/joint_crf_quint8.onnx",
                                    "artifacts/crf/joint_crf_meta.npz")
    restored_syls = restorer.restore(syllables, ctc_tone_probs, f0_feats, p_religious, bioes_tags)
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ONNXRUNTIME_NUM_THREADS", "1")

import numpy as np

# ---------------------------------------------------------------------------
# Official competition normalization & syllabification (data/syllabify.py)
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from syllabify import (  # noqa: E402
    ACUTE,
    CARON,
    CIRCUMFLEX,
    GRAVE,
    MACRON,
    TONES as SYLLABIFY_TONES,
    TONE_DIGIT,
    VOWELS as SYLLABIFY_VOWELS,
    _units,
    syllabify,
    tonal_target,
)

# ---------------------------------------------------------------------------
# Canonical Constants (shared across prep, train, and CPU inference)
# ---------------------------------------------------------------------------
NUM_TONES = 6  # 0=unmarked, 1=high(acute), 2=low(grave), 3=rising(caron), 4=falling(circ), 5=mid(macron)

MARK_TO_TONE: Dict[str, int] = {
    ACUTE: 1,
    GRAVE: 2,
    CARON: 3,
    CIRCUMFLEX: 4,
    MACRON: 5,
}
TONE_TO_MARK: Dict[int, str] = {0: "", 1: ACUTE, 2: GRAVE, 3: CARON, 4: CIRCUMFLEX, 5: MACRON}
DIGIT_TO_TONE: Dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

# BIOES Word-Boundary Tag IDs (exact convention: S=0, B=1, I=2, E=3)
BIOES_S = 0     # Standalone 1-syllable word
BIOES_B = 1     # First syllable of multi-syllable word
BIOES_I = 2     # Internal syllable of >=3-syllable word
BIOES_E = 3     # Final syllable of multi-syllable word
BIOES_PAD = 4   # Padding
BIOES_DROP = 5  # Boundary dropout / unknown boundary
BIOES_VOCAB_SIZE = 8

BASE_PAD_ID = 0
BASE_UNK_ID = 1

# Character vocabulary for multi-scale Char-CNN over base syllables (C <= 10)
CHAR_LIST = list("abcdefghijklmnopqrstuvwxyz\u0256\u025b\u0254\u0259")
CHAR_PAD_ID = 0
CHAR_UNK_ID = 1
CHAR_TO_ID: Dict[str, int] = {ch: i + 2 for i, ch in enumerate(CHAR_LIST)}
CHAR_VOCAB_SIZE = len(CHAR_LIST) + 2  # 32 -> padded cleanly to 40 in embedding if desired
MAX_SYL_CHARS = 10

# Phonological feature table (128 buckets)
PHON_PAD_ID = 0
PHON_UNK_ID = 1
PHON_VOCAB_SIZE = 128

CHAR_D_TAIL = "\u0256"   # ɖ
CHAR_EPSILON = "\u025b"  # ɛ
CHAR_OPEN_O = "\u0254"   # ɔ

FONGBE_VOWELS = frozenset({"a", "e", CHAR_EPSILON, "i", "o", CHAR_OPEN_O, "u", "\u0259"})
VOWEL_TO_CLASS: Dict[str, int] = {
    "a": 0,
    "e": 1,
    CHAR_EPSILON: 2,
    "i": 3,
    "o": 4,
    CHAR_OPEN_O: 5,
    "u": 6,
}

# E-01 Fongbe natural onset classes (explicitly keeping h/hw/hl and ɖl in DEP!)
DEPRESSOR_ONSETS = frozenset({
    "b", "d", CHAR_D_TAIL, "g", "gb", "v", "z", "j", "h",
    "bw", "dw", CHAR_D_TAIL + "w", "gw", "gbw", "vw", "zw", "jw", "hw",
    "bl", "dl", CHAR_D_TAIL + "l", "gl", "gbl", "vl", "zl", "jl", "hl",
    "by", CHAR_D_TAIL + "y", "hwl",
})
VOICELESS_ONSETS = frozenset({
    "p", "t", "k", "kp", "f", "s", "c", "x",
    "pw", "tw", "kw", "kpw", "fw", "sw", "cw", "xw",
    "pl", "tl", "kl", "kpl", "fl", "sl", "cl", "xl",
    "sy", "kwl", "xwl", "cy",
})
SONORANT_ONSETS = frozenset({
    "m", "n", "ny", "l", "r", "w", "y",
    "mw", "nw", "nyw", "lw", "rw",
    "wl", "yl", "ml", "my",
})
FRENCH_CLUSTERS = frozenset({
    "cr", "pr", "tr", "fr", "br", "dr", "gr", "vr", "kr",
    "st", "sp", "sc", "sk", "sm", "sn", "ch", "ph", "th", "qu", "gn",
})

# High-ambiguity Fongbe grammatical particles (from e10 / e01 corpus audit)
DEFAULT_PARTICLES = frozenset({
    "e", "nu", CHAR_D_TAIL + "o", CHAR_D_TAIL + "e", "mi", "n" + CHAR_OPEN_O,
    "na", "a", "yi", "w" + CHAR_EPSILON, "do", "bo", "ji", "vi", "sin",
    "wa", "m" + CHAR_OPEN_O, "l" + CHAR_OPEN_O, "ka", CHAR_OPEN_O,
    "t" + CHAR_OPEN_O + "n", "b" + CHAR_OPEN_O, "l" + CHAR_EPSILON,
})

# S47 French Legal-Accent Shield definitions
# Legal French accents in syllabify.py tone-digit space (1=acute, 2=grave, 3=caron, 4=circ, 5=macron)
LEGAL_FR_TONES: Dict[str, frozenset] = {
    "a": frozenset((0, 2, 4)),     # a, à, â
    "e": frozenset((0, 1, 2, 4)),  # e, é, è, ê
    "i": frozenset((0, 4)),        # i, î
    "o": frozenset((0, 4)),        # o, ô
    "u": frozenset((0, 2, 4)),     # u, ù, û
}
FON_EXCLUSIVE_CHARS = frozenset({CHAR_D_TAIL, CHAR_EPSILON, CHAR_OPEN_O})
FON_EXCLUSIVE_DIGRAPHS = ("kp", "gb", "xw", "hw")

# Protected native Fongbe stems that must NEVER trigger French shield
PROTECTED_NATIVE_STEMS = frozenset({
    "blo", "flin", "klo", "kplon", "kplo", "gblo", "hlon", "klunon", "aklunon",
    "mawu", "xwe", "hwe", "gbe", "kpo", "kple", "tlitli", "vla", "zle", "zlan",
    "dandan", "gbaza", "gbeto", "gbexi", "gbo", "kpe", "kpevi", "tonton",
    "blabu", "flan", "fligbe", "glin", "gligbo", "klan", "klon", "plon",
})

FR_SUFFIXES = (
    "tion", "sion", "ment", "eur", "euse", "ique", "aire", "able", "ible",
    "iste", "isme", "ence", "ance", "age", "ier", "iere", "oir", "oire",
    "ette", "elle", "esse", "aux", "eaux", "phone", "metre", "gramme",
    "docteur", "numero", "semaine", "mercredi", "vendredi", "samedi",
    "dimanche", "janvier", "fevrier", "avril", "juillet", "octobre",
    "novembre", "decembre", "prefet", "hopital", "ecole", "marche",
    "bureau", "journal", "ministere", "president", "gouvernement",
    "commune", "quartier", "village", "telephone", "voiture", "camion",
    "argent", "banque", "franc", "francs", "metre", "kilo", "litre",
    "heure", "minute", "seconde", "annee", "mois", "jour", "matin",
    "soir", "nuit", "famille", "enfant", "homme", "femme", "travail",
    "service", "projet", "programme", "probleme", "question", "reponse",
    "exemple", "moment", "temps", "place", "centre", "ville", "pays",
    "monde", "france", "benin", "cotonou", "canada", "paris", "afrique",
)

# Feature dimensions
CTC_FEAT_DIM = 16
F0_FEAT_DIM = 16
COND_FEAT_DIM = 6


# ---------------------------------------------------------------------------
# Pure NumPy math helpers
# ---------------------------------------------------------------------------
def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.clip(np.sum(ex, axis=axis, keepdims=True), 1e-12, None)


def log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.clip(np.sum(np.exp(shifted), axis=axis, keepdims=True), 1e-12, None))
    return shifted - lse


def _logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    if not math.isfinite(m):
        return -1e9
    return m + float(np.log(np.sum(np.exp(x - m))))


# ---------------------------------------------------------------------------
# Phonological analysis & E-01 Hard Closure Mask
# ---------------------------------------------------------------------------
def split_onset_nucleus_coda(base: str) -> Tuple[str, str, str]:
    """Split a normalized base syllable into (onset, nucleus_vowel_or_empty, coda)."""
    s = base.lower()
    v_idx = -1
    for i, ch in enumerate(s):
        if ch in FONGBE_VOWELS:
            v_idx = i
            break
    if v_idx == -1:
        return "", "", s
    return s[:v_idx], s[v_idx], s[v_idx + 1 :]


def is_voiceless_onset(onset: str) -> bool:
    """True iff onset is a Fongbe voiceless obstruent (explicitly EXCLUDING voiced h/hw/hl!)."""
    if not onset:
        return False
    if onset in VOICELESS_ONSETS:
        return True
    if onset in DEPRESSOR_ONSETS or onset in SONORANT_ONSETS:
        return False
    core = onset.rstrip("lrwy")
    if not core:
        return False
    # h/hw/hl is voiced breathy glottal /ɦ/ in Fongbe -> depressor, NOT voiceless!
    if core in ("ch", "ph", "th"):
        return True
    if core == "h" or core.endswith("h"):
        return False
    return core[-1] in "ptkcfxsq"


def compute_phon_features(base: str) -> Tuple[int, bool]:
    """Return (phon_id in [2, 127], is_syllable_french_like) for a base syllable."""
    if not base:
        return PHON_UNK_ID, False
    s = base.lower()
    onset, v_char, coda = split_onset_nucleus_coda(s)
    if not v_char:
        v_class = 7
        coda_class = 1 if s in ("n", "m") else 2
    else:
        v_class = VOWEL_TO_CLASS.get(v_char, 7)
        if coda == "":
            coda_class = 0
        elif coda == "n":
            coda_class = 1
        else:
            coda_class = 2

    has_fon_char = any(c in FON_EXCLUSIVE_CHARS for c in s)
    is_fr = False
    if not has_fon_char:
        if coda_class == 2:
            is_fr = True
        if "q" in s:
            is_fr = True
        if onset in FRENCH_CLUSTERS or (len(onset) >= 2 and onset.endswith("r")):
            is_fr = True

    if is_fr:
        onset_class = 4
    elif onset == "":
        onset_class = 3
    elif onset in DEPRESSOR_ONSETS or (len(onset) > 0 and onset[0] in ("b", "d", CHAR_D_TAIL, "g", "v", "z", "j", "h")):
        onset_class = 0
    elif is_voiceless_onset(onset):
        onset_class = 1
    else:
        onset_class = 2

    phon_id = 4 + (onset_class * 24 + v_class * 3 + coda_class)
    phon_id = min(max(phon_id, 4), PHON_VOCAB_SIZE - 1)
    return phon_id, is_fr


def estimate_word_p_french(
    word_base: str,
    word_syls: Sequence[str],
    p_religious: float = 0.0,
    fr_lexicon: Optional[Dict[str, float]] = None,
) -> float:
    """Zero-FPR Tier-1 word-level P(FR) detector for S47 French Legal-Accent Shield.

    Enforces 3 strict zero-FPR vetoes:
      1. p_religious >= 0.85 -> 0.0 (Bible/1KI has 0.000% French loans)
      2. Fongbe-exclusive graphemes/digraphs {ɖ, ɛ, ɔ, kp, gb, xw, hw} -> 0.0
      3. Protected native Fongbe stems -> 0.0
    """
    if p_religious >= 0.85 or not word_base:
        return 0.0
    w_nfd = unicodedata.normalize("NFD", word_base.lower())
    w = unicodedata.normalize("NFC", "".join(ch for ch in w_nfd if unicodedata.category(ch) != "Mn"))
    if not w:
        return 0.0
    # Veto 2: Fongbe-exclusive graphemes or digraphs
    if any(c in FON_EXCLUSIVE_CHARS for c in w):
        return 0.0
    if any(dg in w for dg in FON_EXCLUSIVE_DIGRAPHS):
        return 0.0
    # Veto 3: protected native Fongbe stems or short function words
    if w in PROTECTED_NATIVE_STEMS or len(w) <= 2:
        return 0.0

    # Direct train-mined French lexicon lookup if provided
    if fr_lexicon is not None and w in fr_lexicon:
        return float(fr_lexicon[w])

    # Accumulate strong phonotactic log-odds evidence
    score = 0.0
    if "q" in w:
        score += 3.5
    if w.startswith("r") and len(w) >= 3:
        score += 2.2
    # French consonant clusters (r-clusters, s+stop, ch/ph/th/qu/gn)
    for cl in FRENCH_CLUSTERS:
        if cl in w:
            score += 2.6
            break
    # Word-final non-Fongbe coda (Fongbe words only end in a vowel or -n!)
    if w[-1] not in ("a", "e", "i", "o", "u", "n"):
        score += 2.8
    # Internal non-n closed syllables (e.g. par-ti, doc-teur, mer-cre-di)
    n_non_n_coda = 0
    for b in word_syls:
        _on, vc, cd = split_onset_nucleus_coda(b)
        if vc and cd and cd != "n":
            n_non_n_coda += 1
        elif not vc and len(b) >= 1 and b not in ("n", "m"):
            n_non_n_coda += 1
    if n_non_n_coda >= 1:
        score += 2.4 * min(n_non_n_coda, 2)
    # High-precision French morphological suffixes / loanword stems
    for suf in FR_SUFFIXES:
        if len(w) >= len(suf) and w.endswith(suf):
            score += 3.2
            break
    # Double consonants (ss, ll, tt, rr, nn, mm, pp, cc, ff) — rare in Fongbe orthography
    if re.search(r"([bcdfgklmnpqrstvz])\1", w):
        score += 1.6

    if score <= 0.0:
        return 0.0
    # Map calibrated score -> probability in (0, 1): score >= 2.2 -> >0.85
    # With threshold 0.85 (logit = 1.735), a single strong French cue (score>=2.4) crosses 0.85!
    logit = score - 0.55
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))


def compute_e01_legal_mask(
    bases: Sequence[str],
    bioes: Sequence[int],
    p_religious: float = 0.0,
    fr_bypass: Optional[Sequence[bool]] = None,
    word_stems: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Compute exact (L, 6) bool legality mask combining E-01 Fongbe phonology + S47 French shield.

    Guarantees at least tone 0 is always legal for every syllable.
    """
    L = len(bases)
    legal = np.ones((L, NUM_TONES), dtype=bool)
    for i in range(L):
        b = bases[i].lower()
        bio = int(bioes[i]) if i < len(bioes) else BIOES_DROP
        is_fr = bool(fr_bypass[i]) if fr_bypass is not None else False
        onset, v_char, _coda = split_onset_nucleus_coda(b)

        # Macron (tone 5) is 0.00% across entire corpus
        legal[i, 5] = False

        if is_fr and p_religious < 0.85:
            # S47: Only legal French accents for this nucleus vowel!
            allowed = LEGAL_FR_TONES.get(v_char, frozenset((0,)))
            stem = (word_stems[i].lower() if word_stems is not None else b)
            for t in range(1, NUM_TONES):
                if t not in allowed:
                    legal[i, t] = False
                elif v_char == "u" and t == 2 and not stem.endswith("ou"):
                    legal[i, t] = False
            legal[i, 0] = True
            continue

        # Native Fongbe (or Bible where 0.000% French loans exist)
        # 1. Circumflex (tone 4) forbidden on native Fongbe (0% in Bible & native)
        if p_religious >= 0.85 or not compute_phon_features(b)[1]:
            legal[i, 4] = False

        # 2. E-01 Hard Non-Liquid Voiceless-Obstruent Zero-Rising Law (0/70k+ in Bible; Cl liquids flǐn/xlɛ̌/slǎ/klě allowed!)
        if is_voiceless_onset(onset) and not onset.endswith("l"):
            legal[i, 3] = False

        # 3. E-01 Grave (tone 2) closure: restricted to {e, mi} (and French loans handled above)
        if b not in ("e", "mi"):
            # Allow only if syllable itself looks French in general domain
            if p_religious >= 0.85 or not compute_phon_features(b)[1]:
                legal[i, 2] = False

        # 4. E-01 Positional closed-class closures
        # 'a' at BOS or word-initial prefix B is 99.9% unmarked 'a0'
        if b == "a" and (i == 0 or bio == BIOES_B):
            legal[i, 1:] = False
        # Standalone 'a' almost never takes acute '1' (<0.5%)
        elif b == "a" and bio == BIOES_S:
            legal[i, 1] = False
        # Standalone 'ɔ' never takes 2/3/4/5
        if b == CHAR_OPEN_O and bio == BIOES_S:
            legal[i, 2:] = False
        # Bible EOS standalone 'wɛ' is 100.0% unmarked 'wɛ0'
        if b == ("w" + CHAR_EPSILON) and i == L - 1 and bio == BIOES_S and p_religious >= 0.85:
            legal[i, 1:] = False

        # Consonant-only non-nasal fallback spans carry no tone
        if not v_char and b not in ("n", "m"):
            legal[i, 1:] = False

        legal[i, 0] = True
    return legal


def fold_fr_tone_probs(
    p_ac: np.ndarray,
    bases: Sequence[str],
    fr_bypass: np.ndarray,
    word_stems: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """S47 Probability Mass Folding (NOT renormalization!) for P(FR)>0.85 words.

    Folds illegal pitch-hallucinated tone mass strictly onto unmarked tone 0 so
    legal French accents {é,è,à,ù,â,ê,î,ô,û} are preserved without inflating rare accents.
    """
    p = np.asarray(p_ac, dtype=np.float64).copy()
    for i in np.flatnonzero(fr_bypass):
        b = bases[i].lower()
        _on, v_char, _cd = split_onset_nucleus_coda(b)
        allowed = LEGAL_FR_TONES.get(v_char, frozenset((0,)))
        stem = word_stems[i].lower() if word_stems is not None else b
        illegal = []
        for t in range(1, NUM_TONES):
            if t not in allowed or (v_char == "u" and t == 2 and not stem.endswith("ou")):
                illegal.append(t)
        if illegal:
            p[i, 0] += float(np.sum(p[i, illegal]))
            p[i, illegal] = 0.0
        s = float(np.sum(p[i]))
        if s > 1e-12:
            p[i] /= s
        else:
            p[i] = 0.0
            p[i, 0] = 1.0
    return p.astype(np.float32)


# ---------------------------------------------------------------------------
# Exact Lossless Syllabification + BIOES Extraction (100% data/syllabify.py parity)
# ---------------------------------------------------------------------------
@dataclass
class ParsedSyllableSequence:
    bases: List[str]
    tones: List[int]
    bioes: List[int]        # S=0, B=1, I=2, E=3
    word_ids: List[int]
    word_stems: List[str]   # per-syllable untoned host word string (for S47 word-level P(FR))


def parse_syllables_with_bioes(text: str) -> ParsedSyllableSequence:
    """Parse plain Fongbe text into exact data/syllabify.py syllables + lossless BIOES tags.

    100% identical syllable boundaries and tones to data/syllabify.py!
    """
    tt = tonal_target(text or "")
    if not tt:
        return ParsedSyllableSequence([], [], [], [], [])

    bases: List[str] = []
    tones: List[int] = []
    bioes: List[int] = []
    word_ids: List[int] = []
    word_stems: List[str] = []

    for w_idx, word in enumerate(tt.split()):
        u = _units(word)
        i = 0
        onset = ""
        w_syls: List[Tuple[str, int]] = []
        while i < len(u):
            b, m = u[i]
            t_marks = sorted(x for x in m if x in SYLLABIFY_TONES)
            other = "".join(x for x in m if x not in SYLLABIFY_TONES)
            t_id = MARK_TO_TONE[t_marks[0]] if t_marks else 0
            if b in SYLLABIFY_VOWELS:
                base = onset + b + other
                onset = ""
                if (
                    i + 1 < len(u)
                    and u[i + 1][0] == "n"
                    and not u[i + 1][1]
                    and (i + 2 >= len(u) or u[i + 2][0] not in SYLLABIFY_VOWELS)
                ):
                    base += "n"
                    i += 1
                w_syls.append((unicodedata.normalize("NFC", base), t_id))
                i += 1
            elif t_marks:
                w_syls.append((unicodedata.normalize("NFC", onset + b + other), t_id))
                onset = ""
                i += 1
            else:
                onset += b + other
                i += 1
        if onset:
            w_syls.append((unicodedata.normalize("NFC", onset), 0))

        K = len(w_syls)
        if K == 0:
            continue
        stem = "".join(bs for bs, _ in w_syls)
        for k, (bs, t_id) in enumerate(w_syls):
            bases.append(bs)
            tones.append(t_id)
            if K == 1:
                bioes.append(BIOES_S)
            elif k == 0:
                bioes.append(BIOES_B)
            elif k == K - 1:
                bioes.append(BIOES_E)
            else:
                bioes.append(BIOES_I)
            word_ids.append(w_idx)
            word_stems.append(stem)

    return ParsedSyllableSequence(
        bases=bases,
        tones=tones,
        bioes=bioes,
        word_ids=word_ids,
        word_stems=word_stems,
    )


def parse_syllable_token(tok: str) -> Tuple[str, int]:
    """Parse either a syllabified token ('nu3', 'nɔ1', 'un') or plain syllable ('nǔ') -> (base, tone)."""
    if not tok:
        return "", 0
    s = tok.strip()
    if not s:
        return "", 0
    # Trailing tone digit(s) as produced by syllabify()
    if s[-1] in DIGIT_TO_TONE:
        j = len(s) - 1
        while j > 0 and s[j - 1] in DIGIT_TO_TONE:
            j -= 1
        base = unicodedata.normalize("NFC", s[:j].lower())
        tone = DIGIT_TO_TONE[s[j]]
        return base, tone
    # Otherwise inspect NFD combining marks
    nfd = unicodedata.normalize("NFD", s.lower())
    base_chars: List[str] = []
    tone = 0
    for ch in nfd:
        if ch in MARK_TO_TONE:
            if tone == 0:
                tone = MARK_TO_TONE[ch]
        elif unicodedata.category(ch) != "Mn":
            base_chars.append(ch)
    return unicodedata.normalize("NFC", "".join(base_chars)), tone


def format_syllables_digit(bases: Sequence[str], tones: Sequence[int]) -> List[str]:
    """Format (bases, tones) into exact competition syllabify() tokens: e.g. ['un', 'nɔ1', 'ɖu', 'nu3']."""
    return [f"{b}{t}" if int(t) > 0 else b for b, t in zip(bases, tones)]


def reconstruct_plain_from_syllables(
    bases: Sequence[str],
    tones: Sequence[int],
    bioes: Optional[Sequence[int]] = None,
) -> str:
    """Reconstruct valid NFC plain Fongbe text whose `syllabify()` equals `format_syllables_digit()`."""
    if not bases:
        return ""
    words: List[str] = []
    cur: List[str] = []
    for i, (b, t_raw) in enumerate(zip(bases, tones)):
        t = int(t_raw)
        mark = TONE_TO_MARK.get(t, "")
        if mark:
            onset, v_char, coda = split_onset_nucleus_coda(b)
            if v_char:
                syl_nfc = unicodedata.normalize("NFC", onset + v_char + mark + coda)
            else:
                syl_nfc = unicodedata.normalize("NFC", b + mark)
        else:
            syl_nfc = unicodedata.normalize("NFC", b)

        bio = int(bioes[i]) if (bioes is not None and i < len(bioes)) else BIOES_S
        if bio in (BIOES_S, BIOES_B, BIOES_DROP) and cur:
            words.append("".join(cur))
            cur = []
        cur.append(syl_nfc)
        if bio in (BIOES_S, BIOES_E, BIOES_DROP):
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return " ".join(words)


def encode_char_ids(base: str, max_chars: int = MAX_SYL_CHARS) -> np.ndarray:
    """Encode a base syllable string into fixed-length (max_chars,) int64 char IDs for Char-CNN."""
    out = np.zeros(max_chars, dtype=np.int64)
    s = unicodedata.normalize("NFC", base.lower())
    for j, ch in enumerate(s[:max_chars]):
        out[j] = CHAR_TO_ID.get(ch, CHAR_UNK_ID)
    return out


# ---------------------------------------------------------------------------
# Span-Pooled 68-Token Atomic CTC -> (L, 6) Tone Posteriors + BIOES + F0 Bridge
# ---------------------------------------------------------------------------
def build_ctc_nuc_tone_map(
    id_to_tok: Sequence[str],
    blank_id: int = 0,
    space_token: str = "|",
) -> Tuple[Dict[str, Dict[int, int]], List[Tuple[str, int]]]:
    """Map each tone-bearing character (a,e,ɛ,i,o,ɔ,u,n,m,z,ɖ) -> {tone_id: vocab_idx}."""
    nuc_map: Dict[str, Dict[int, int]] = {}
    parsed: List[Tuple[str, int]] = []
    for idx, tok in enumerate(id_to_tok):
        if idx == blank_id or tok == space_token or tok in ("[PAD]", "[UNK]", "<pad>", "<unk>"):
            parsed.append((tok, 0))
            continue
        b_str, t_id = parse_syllable_token(tok)
        parsed.append((b_str, t_id))
        if len(b_str) == 1:
            nuc_map.setdefault(b_str, {})[t_id] = idx
    return nuc_map, parsed


def pool_f0_span_features(
    tonal_frames: Optional[np.ndarray],  # (T_f0, 12) from src/tonal_physics.py
    syl_spans: Sequence[Tuple[int, int]],
    ctc_len: int,
) -> np.ndarray:
    """Pool 12-dim Boersma F0 frames over each syllable's [t_start, t_end] -> (L, 16) float32."""
    L = len(syl_spans)
    out = np.zeros((L, F0_FEAT_DIM), dtype=np.float32)
    if tonal_frames is None or L == 0 or len(tonal_frames) == 0 or ctc_len <= 0:
        return out

    tf = np.asarray(tonal_frames, dtype=np.float32)
    if tf.ndim != 2 or tf.shape[1] < 12:
        return out
    T_f0 = tf.shape[0]
    scale = float(T_f0) / float(max(1, ctc_len))

    # Precompute span lengths in F0 frames for duration ratio
    f0_spans: List[Tuple[int, int]] = []
    durs = np.empty(L, dtype=np.float32)
    for i, (ts, te) in enumerate(syl_spans):
        a = max(0, min(T_f0 - 1, int(math.floor(ts * scale))))
        b = max(a + 1, min(T_f0, int(math.ceil((te + 1) * scale))))
        f0_spans.append((a, b))
        durs[i] = float(b - a)
    med_dur = max(1.0, float(np.median(durs)))

    for i, (a, b) in enumerate(f0_spans):
        seg = tf[a:b]  # (W, 12)
        w = seg.shape[0]
        semi_g = seg[:, 0]
        semi_l = seg[:, 1]
        d_semi = seg[:, 2]
        dd_semi = seg[:, 3]
        voic = seg[:, 4]
        hnr = seg[:, 5]
        log_e = seg[:, 6]
        tilt_lm = seg[:, 8]
        tilt_mh = seg[:, 9]

        half = max(1, w // 2)
        tail_st = max(0, int(w * 0.7))
        end_minus_start = float(np.mean(semi_l[tail_st:]) - np.mean(semi_l[:half]))

        gap = 0.0
        if i + 1 < L:
            gap = float(max(0, f0_spans[i + 1][0] - b))

        out[i, 0] = float(np.mean(semi_l))
        out[i, 1] = float(np.max(semi_l))
        out[i, 2] = float(np.min(semi_l))
        out[i, 3] = float(np.clip(end_minus_start, -3.0, 3.0))
        out[i, 4] = float(np.mean(d_semi))
        out[i, 5] = float(np.max(d_semi))
        out[i, 6] = float(np.mean(dd_semi))
        out[i, 7] = float(np.mean(semi_g))
        out[i, 8] = float(np.mean(voic))
        out[i, 9] = float(np.mean(hnr[:half]))
        out[i, 10] = float(np.mean(log_e))
        out[i, 11] = float(np.mean(tilt_lm))
        out[i, 12] = float(np.mean(tilt_mh))
        out[i, 13] = float(np.clip(durs[i] / med_dur, 0.2, 4.0) - 1.0)
        out[i, 14] = float(min(3.0, math.log1p(gap) / 4.0))
        out[i, 15] = 1.0  # f0_avail = 1.0
    return out


def extract_ctc_spans_and_posteriors(
    ctc_log_probs: np.ndarray,
    id_to_tok: Sequence[str],
    tonal_frames: Optional[np.ndarray] = None,
    blank_id: int = 0,
    space_token: str = "|",
) -> Dict[str, Any]:
    """Greedy-collapse 68-token atomic CTC log-probs -> exact syllables, BIOES, span-pooled
    6-class tone posteriors, blank ratios, and Boersma F0 syllable spans in <0.4 ms/utt!
    """
    lp = np.asarray(ctc_log_probs, dtype=np.float32)
    if lp.ndim != 2 or lp.shape[0] == 0:
        return {
            "plain_text": "",
            "bases": [],
            "decoded_tones": [],
            "bioes": [],
            "word_stems": [],
            "ctc_log_tone": np.zeros((0, NUM_TONES), dtype=np.float32),
            "ctc_tone_probs": np.zeros((0, NUM_TONES), dtype=np.float32),
            "span_blank_ratios": np.zeros((0,), dtype=np.float32),
            "f0_feats": np.zeros((0, F0_FEAT_DIM), dtype=np.float32),
            "syl_spans": [],
        }

    T, V = lp.shape
    nuc_map, parsed_vocab = build_ctc_nuc_tone_map(id_to_tok, blank_id=blank_id, space_token=space_token)
    space_id = id_to_tok.index(space_token) if space_token in id_to_tok else -1

    # 1. Greedy run-length collapse preserving exact [t_start, t_end] frame spans
    best_ids = np.argmax(lp, axis=-1)
    events: List[Tuple[int, int, int]] = []  # (tok_id, t_start, t_end)
    prev = -1
    run_s = 0
    for t in range(T):
        tid = int(best_ids[t])
        if tid != prev:
            if prev != -1 and prev != blank_id:
                events.append((prev, run_s, t - 1))
            prev = tid
            run_s = t
    if prev != -1 and prev != blank_id:
        events.append((prev, run_s, T - 1))

    # 2. Partition events cleanly into word chunks separated by '|' (space_id)
    words_ev: List[List[Tuple[int, int, int]]] = []
    cur_w: List[Tuple[int, int, int]] = []
    for ev in events:
        tid = ev[0]
        if tid == space_id or (0 <= tid < len(id_to_tok) and id_to_tok[tid] in ("[UNK]", "<unk>")):
            if tid == space_id and cur_w:
                words_ev.append(cur_w)
                cur_w = []
            continue
        cur_w.append(ev)
    if cur_w:
        words_ev.append(cur_w)

    # 3. Syllabify each word with exact data/syllabify.py rules while tracking event spans
    bases: List[str] = []
    decoded_tones: List[int] = []
    bioes: List[int] = []
    word_stems: List[str] = []
    nuc_events: List[Tuple[str, int, int, int]] = []  # (nuc_char, t_start, t_end, dec_tone)
    syl_spans: List[Tuple[int, int]] = []
    plain_words: List[str] = []

    for w_ev in words_ev:
        # Each atomic event is already a single base char (+ optional tone)
        u_chars: List[Tuple[str, int, int, int]] = []  # (base_ch, tone_id, ts, te)
        w_nfc_parts: List[str] = []
        for tid, ts, te in w_ev:
            b_ch, t_id = parsed_vocab[tid]
            if not b_ch:
                continue
            b_low = b_ch.lower()
            w_nfc_parts.append(unicodedata.normalize("NFC", b_low + TONE_TO_MARK.get(t_id, "")))
            u_chars.append((b_low, t_id, ts, te))
        if not u_chars:
            continue
        plain_words.append("".join(w_nfc_parts))

        # Apply exact syllabify.py rule over u_chars
        i = 0
        onset = ""
        onset_ts = -1
        w_syls: List[Tuple[str, int, str, int, int, int, int]] = []
        # tuple: (base, tone, nuc_ch, nuc_ts, nuc_te, syl_ts, syl_te)
        while i < len(u_chars):
            b, t_id, ts, te = u_chars[i]
            if b in SYLLABIFY_VOWELS:
                s_ts = onset_ts if onset_ts >= 0 else ts
                s_te = te
                base = onset + b
                onset = ""
                onset_ts = -1
                if (
                    i + 1 < len(u_chars)
                    and u_chars[i + 1][0] == "n"
                    and u_chars[i + 1][1] == 0
                    and (i + 2 >= len(u_chars) or u_chars[i + 2][0] not in SYLLABIFY_VOWELS)
                ):
                    base += "n"
                    s_te = u_chars[i + 1][3]
                    i += 1
                w_syls.append((unicodedata.normalize("NFC", base), t_id, b, ts, te, s_ts, s_te))
                i += 1
            elif t_id > 0:
                s_ts = onset_ts if onset_ts >= 0 else ts
                w_syls.append((unicodedata.normalize("NFC", onset + b), t_id, b, ts, te, s_ts, te))
                onset = ""
                onset_ts = -1
                i += 1
            else:
                if onset_ts < 0:
                    onset_ts = ts
                onset += b
                i += 1
        if onset:
            s_ts = onset_ts if onset_ts >= 0 else u_chars[-1][2]
            s_te = u_chars[-1][3]
            w_syls.append((unicodedata.normalize("NFC", onset), 0, onset[-1], s_ts, s_te, s_ts, s_te))

        K = len(w_syls)
        stem = "".join(x[0] for x in w_syls)
        for k, (bs, t_id, nuc_ch, nts, nte, sts, ste) in enumerate(w_syls):
            bases.append(bs)
            decoded_tones.append(t_id)
            if K == 1:
                bioes.append(BIOES_S)
            elif k == 0:
                bioes.append(BIOES_B)
            elif k == K - 1:
                bioes.append(BIOES_E)
            else:
                bioes.append(BIOES_I)
            word_stems.append(stem)
            nuc_events.append((nuc_ch, nts, nte, t_id))
            syl_spans.append((sts, ste))

    L = len(bases)
    ctc_log_tone = np.full((L, NUM_TONES), -18.0, dtype=np.float32)
    ctc_probs = np.zeros((L, NUM_TONES), dtype=np.float32)
    blank_ratios = np.zeros((L,), dtype=np.float32)

    # 4. Midpoint-clamped span logsumexp pooling for 6-class CTC tone posteriors (s34 / e10)
    for i in range(L):
        nuc_ch, nts, nte, dec_t = nuc_events[i]
        sts, ste = syl_spans[i]
        # Blank ratio across full syllable span
        if ste >= sts:
            blank_ratios[i] = float(np.mean(best_ids[sts : ste + 1] == blank_id))

        # Clamp +-1 boundary expansion strictly within neighbor-nucleus midpoints
        prev_lim = (nuc_events[i - 1][2] + nts) // 2 if i > 0 else 0
        next_lim = (nte + nuc_events[i + 1][1]) // 2 if i + 1 < L else (T - 1)
        lo = max(prev_lim, nts - 1) if nte == nts else nts
        hi = min(next_lim, nte + 1) if nte == nts else nte
        lo = max(0, min(T - 1, lo))
        hi = max(lo, min(T - 1, hi))

        tmap = nuc_map.get(nuc_ch, {})
        if tmap:
            cand_tones = sorted(tmap.keys())
            cand_ids = [tmap[k] for k in cand_tones]
            sub = lp[lo : hi + 1, :][:, cand_ids].astype(np.float64)  # (W, K)
            m = np.max(sub, axis=0, keepdims=True)
            pooled = (m + np.log(np.mean(np.exp(sub - m), axis=0, keepdims=True))).squeeze(0)
            raw_vec = np.full(NUM_TONES, -18.0, dtype=np.float64)
            for idx_k, tk in enumerate(cand_tones):
                if 0 <= tk < NUM_TONES:
                    raw_vec[tk] = float(pooled[idx_k])
            ctc_log_tone[i] = raw_vec.astype(np.float32)
            ctc_probs[i] = softmax_np(raw_vec).astype(np.float32)
        else:
            raw_vec = np.full(NUM_TONES, -6.0, dtype=np.float64)
            raw_vec[dec_t] = 0.0
            ctc_log_tone[i] = raw_vec.astype(np.float32)
            ctc_probs[i] = softmax_np(raw_vec).astype(np.float32)

    f0_feats = pool_f0_span_features(tonal_frames, syl_spans, ctc_len=T)
    return {
        "plain_text": " ".join(plain_words),
        "bases": bases,
        "decoded_tones": decoded_tones,
        "bioes": bioes,
        "word_stems": word_stems,
        "ctc_log_tone": ctc_log_tone,
        "ctc_tone_probs": ctc_probs,
        "span_blank_ratios": blank_ratios,
        "f0_feats": f0_feats,
        "syl_spans": syl_spans,
    }


# ---------------------------------------------------------------------------
# Feature Packing (100% shared between train and CPU inference!)
# ---------------------------------------------------------------------------
def build_ctc_feature_matrix(
    ctc_tone_probs: Optional[np.ndarray],
    L: int,
    span_blank_ratios: Optional[np.ndarray] = None,
    ctc_avail_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact (L, 16) `ctc_f` input tensor and (L, 6) clean probability matrix `p_ctc`.

    Layout of `ctc_f`:
      [0:6]   p_ctc (6-class tone prob, 1/6 if unavailable)
      [6:12]  clip(log(p_ctc + 1e-4), -9.21, 0.0) / 4.0 (0.0 if unavailable)
      [12]    normalized Shannon entropy in [0, 1] (1.0 if unavailable)
      [13]    top1 - top2 probability margin (0.0 if unavailable)
      [14]    span_blank_ratio in [0, 1] (0.0 if unavailable)
      [15]    ctc_avail flag {0.0, 1.0}
    """
    ctc_f = np.zeros((L, CTC_FEAT_DIM), dtype=np.float32)
    ctc_f[:, :6] = 1.0 / float(NUM_TONES)
    ctc_f[:, 12] = 1.0  # max entropy when unavailable

    if L == 0 or ctc_tone_probs is None:
        return ctc_f, np.full((L, NUM_TONES), 1.0 / float(NUM_TONES), dtype=np.float32)

    arr = np.asarray(ctc_tone_probs, dtype=np.float32)
    if arr.shape != (L, NUM_TONES):
        raise ValueError(f"Expected ctc_tone_probs shape ({L}, {NUM_TONES}), got {arr.shape}")

    # Auto-detect log-probs vs probabilities cleanly
    if float(np.min(arr)) < -1e-3 or float(np.max(arr)) > 1.05:
        p = softmax_np(arr.astype(np.float64), axis=-1).astype(np.float32)
    else:
        p = np.clip(arr, 0.0, 1.0)
        s = np.sum(p, axis=-1, keepdims=True)
        p = np.where(s > 1e-8, p / np.maximum(s, 1e-8), 1.0 / float(NUM_TONES)).astype(np.float32)

    avail = np.ones((L,), dtype=bool) if ctc_avail_mask is None else np.asarray(ctc_avail_mask, dtype=bool)
    log_p = np.clip(np.log(np.clip(p, 1e-4, 1.0)), -9.21034, 0.0)
    ent = -np.sum(p * np.log(np.clip(p, 1e-7, 1.0)), axis=-1) / math.log(NUM_TONES)
    sp = np.sort(p, axis=-1)
    margin = sp[:, -1] - sp[:, -2]

    br = np.zeros((L,), dtype=np.float32) if span_blank_ratios is None else np.asarray(span_blank_ratios, dtype=np.float32)

    for i in range(L):
        if avail[i]:
            ctc_f[i, 0:6] = p[i]
            ctc_f[i, 6:12] = log_p[i] / 4.0
            ctc_f[i, 12] = float(np.clip(ent[i], 0.0, 1.0))
            ctc_f[i, 13] = float(np.clip(margin[i], 0.0, 1.0))
            ctc_f[i, 14] = float(np.clip(br[i], 0.0, 1.0))
            ctc_f[i, 15] = 1.0
    return ctc_f, p


def normalize_f0_input(f0_feats: Optional[np.ndarray], L: int) -> np.ndarray:
    """Normalize optional syllable F0 features (None, (L, 12), or (L, 16)) -> exact (L, 16) float32."""
    out = np.zeros((L, F0_FEAT_DIM), dtype=np.float32)
    if L == 0 or f0_feats is None:
        return out
    arr = np.asarray(f0_feats, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != L:
        raise ValueError(f"Expected f0_feats with L={L} rows, got {arr.shape}")
    if arr.shape[1] == F0_FEAT_DIM:
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if arr.shape[1] == 12:
        # Map per-syllable 12-dim tonal_physics averages cleanly into the 16-dim layout
        clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        out[:, 0] = clean[:, 1]   # semi_local
        out[:, 1] = clean[:, 1]
        out[:, 2] = clean[:, 1]
        out[:, 3] = 0.0
        out[:, 4] = clean[:, 2]   # d_semi
        out[:, 5] = clean[:, 2]
        out[:, 6] = clean[:, 3]   # dd_semi
        out[:, 7] = clean[:, 0]   # semi_global
        out[:, 8] = clean[:, 4]   # voicing
        out[:, 9] = clean[:, 5]   # hnr
        out[:, 10] = clean[:, 6]  # log_e_z
        out[:, 11] = clean[:, 8]  # tilt_lm
        out[:, 12] = clean[:, 9]  # tilt_mh
        out[:, 13] = 0.0
        out[:, 14] = 0.0
        out[:, 15] = 1.0
        return out
    raise ValueError(f"Unsupported f0_feats width {arr.shape[1]} (expected 12 or 16)")


def build_cond_features(L: int, p_religious: float, has_audio: bool) -> np.ndarray:
    """Build exact (L, 6) global conditioning matrix `[p_rel, is_start, is_end, rel_pos, log1p(L)/6, has_audio]`."""
    cond = np.zeros((L, COND_FEAT_DIM), dtype=np.float32)
    if L == 0:
        return cond
    pr = float(np.clip(p_religious, 0.0, 1.0))
    log_l = math.log1p(float(L)) / 6.0
    ha = 1.0 if has_audio else 0.0
    cond[:, 0] = pr
    cond[0, 1] = 1.0
    cond[L - 1, 2] = 1.0
    cond[:, 3] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 0.0
    cond[:, 4] = log_l
    cond[:, 5] = ha
    return cond


# ---------------------------------------------------------------------------
# Pure-NumPy Exact 6x6 Linear-Chain CRF Viterbi & Forward-Backward (<0.05 ms/utt)
# ---------------------------------------------------------------------------
def viterbi_crf_6x6(
    emissions: np.ndarray,       # (L, 6) float64/float32
    crf_trans: np.ndarray,       # (6, 6) T[prev, curr]
    crf_start: np.ndarray,       # (6,)
    crf_end: np.ndarray,         # (6,)
    edge_sever: Optional[np.ndarray] = None,  # (L,) bool — sever transition into i (e.g. across FR span)
    lambda_crf: float = 1.0,
) -> np.ndarray:
    """Exact O(36 * L) linear-chain Viterbi decoding in pure NumPy."""
    L, K = emissions.shape
    if L == 0:
        return np.zeros((0,), dtype=np.int32)
    emit = np.asarray(emissions, dtype=np.float64)
    T_mat = float(lambda_crf) * np.asarray(crf_trans, dtype=np.float64)
    s_vec = float(lambda_crf) * np.asarray(crf_start, dtype=np.float64)
    e_vec = float(lambda_crf) * np.asarray(crf_end, dtype=np.float64)

    dp = np.empty((L, K), dtype=np.float64)
    bp = np.zeros((L, K), dtype=np.int32)
    dp[0] = (0.0 if (edge_sever is not None and edge_sever[0]) else s_vec) + emit[0]

    for i in range(1, L):
        if edge_sever is not None and (edge_sever[i] or edge_sever[i - 1]):
            # Sever CRF coupling across French loanword boundary (prevents fake HTS from French é!)
            best_prev = int(np.argmax(dp[i - 1]))
            bp[i, :] = best_prev
            dp[i] = dp[i - 1, best_prev] + emit[i]
        else:
            scores = dp[i - 1][:, None] + T_mat  # (K_prev, K_curr)
            bp[i] = np.argmax(scores, axis=0)
            dp[i] = scores[bp[i], np.arange(K)] + emit[i]

    path = np.empty(L, dtype=np.int32)
    end_term = 0.0 if (edge_sever is not None and edge_sever[L - 1]) else e_vec
    path[L - 1] = int(np.argmax(dp[L - 1] + end_term))
    for i in range(L - 2, -1, -1):
        path[i] = bp[i + 1, path[i + 1]]
    return path


def forward_backward_crf_6x6(
    emissions: np.ndarray,
    crf_trans: np.ndarray,
    crf_start: np.ndarray,
    crf_end: np.ndarray,
    edge_sever: Optional[np.ndarray] = None,
    lambda_crf: float = 1.0,
) -> np.ndarray:
    """Exact log-space Forward-Backward marginal posteriors P_fb (L, 6) in pure NumPy."""
    L, K = emissions.shape
    if L == 0:
        return np.zeros((0, K), dtype=np.float64)
    emit = np.asarray(emissions, dtype=np.float64)
    T_mat = float(lambda_crf) * np.asarray(crf_trans, dtype=np.float64)
    s_vec = float(lambda_crf) * np.asarray(crf_start, dtype=np.float64)
    e_vec = float(lambda_crf) * np.asarray(crf_end, dtype=np.float64)

    alpha = np.empty((L, K), dtype=np.float64)
    alpha[0] = (0.0 if (edge_sever is not None and edge_sever[0]) else s_vec) + emit[0]
    for i in range(1, L):
        if edge_sever is not None and (edge_sever[i] or edge_sever[i - 1]):
            lse_prev = _logsumexp_1d(alpha[i - 1])
            alpha[i] = lse_prev + emit[i]
        else:
            s = alpha[i - 1][:, None] + T_mat
            m = np.max(s, axis=0)
            alpha[i] = m + np.log(np.clip(np.sum(np.exp(s - m[None, :]), axis=0), 1e-300, None)) + emit[i]

    end_term = 0.0 if (edge_sever is not None and edge_sever[L - 1]) else e_vec
    logZ = _logsumexp_1d(alpha[L - 1] + end_term)

    beta = np.empty((L, K), dtype=np.float64)
    beta[L - 1] = end_term
    for i in range(L - 2, -1, -1):
        nxt = emit[i + 1] + beta[i + 1]
        if edge_sever is not None and (edge_sever[i] or edge_sever[i + 1]):
            beta[i] = _logsumexp_1d(nxt)
        else:
            s = T_mat + nxt[None, :]
            m = np.max(s, axis=1)
            beta[i] = m + np.log(np.clip(np.sum(np.exp(s - m[:, None]), axis=1), 1e-300, None))

    log_marg = alpha + beta - logZ
    return softmax_np(log_marg, axis=-1)


# ---------------------------------------------------------------------------
# 3-Zone Hard Acoustic Lock + E-01 Mask + S47 French Shield Decoder
# ---------------------------------------------------------------------------
def decode_3zone_crf(
    u_ctx: np.ndarray,                 # (L, 6) pure neural context+F0 emissions (FP32 tone_head)
    bases: Sequence[str],
    bioes: Sequence[int],
    p_religious: float,
    crf_trans: np.ndarray,
    crf_start: np.ndarray,
    crf_end: np.ndarray,
    ctc_tone_probs: Optional[np.ndarray] = None,  # (L, 6) raw probs or log-probs
    orig_tones: Optional[Sequence[int]] = None,
    word_stems: Optional[Sequence[str]] = None,
    particles: frozenset = DEFAULT_PARTICLES,
    rare_bases: Optional[set] = None,
    fr_lexicon: Optional[Dict[str, float]] = None,
    # Tunable hyperparameters (calibrated on OOF CV)
    T_ac: float = 1.50,
    T_ctx: float = 1.00,
    w_ctc: float = 0.42,
    lock_hi: float = 0.92,
    lock_hi_part: float = 0.965,
    lock_lo: float = 0.55,
    lambda_crf: float = 0.65,
    use_asymmetric_gate: bool = True,
    tau_fr: float = 0.85,
) -> Dict[str, Any]:
    """Full 3-Zone Hard Acoustic Lock + E-01 Phonology Mask + S47 French Shield + 6x6 CRF decode."""
    L = len(bases)
    if L == 0:
        return {
            "tones": [],
            "locked": np.zeros((0,), dtype=bool),
            "fr_bypass": np.zeros((0,), dtype=bool),
            "n_flips": 0,
            "p_fb": np.zeros((0, NUM_TONES), dtype=np.float32),
        }

    # 1. Reconstruct word groups from BIOES (or word_stems) for word-level S47 P(FR)
    stems = list(word_stems) if word_stems is not None else []
    fr_bypass = np.zeros((L,), dtype=bool)
    if not stems:
        # Group syllables into words using BIOES boundaries
        w_groups: List[List[int]] = []
        cur: List[int] = []
        for i in range(L):
            bio = int(bioes[i]) if i < len(bioes) else BIOES_S
            if bio in (BIOES_S, BIOES_B, BIOES_DROP) and cur:
                w_groups.append(cur)
                cur = []
            cur.append(i)
            if bio in (BIOES_S, BIOES_E, BIOES_DROP):
                w_groups.append(cur)
                cur = []
        if cur:
            w_groups.append(cur)
        stems = [""] * L
        for grp in w_groups:
            wb = "".join(bases[j].lower() for j in grp)
            wsyls = [bases[j].lower() for j in grp]
            p_fr = estimate_word_p_french(wb, wsyls, p_religious=p_religious, fr_lexicon=fr_lexicon)
            is_fr = (p_fr > tau_fr) and (p_religious < 0.85)
            for j in grp:
                stems[j] = wb
                fr_bypass[j] = is_fr
    else:
        # Group consecutive identical word spans (or per word boundary)
        i = 0
        while i < L:
            j = i + 1
            while j < L and int(bioes[j]) in (BIOES_I, BIOES_E):
                j += 1
            wb = stems[i].lower()
            wsyls = [bases[k].lower() for k in range(i, j)]
            p_fr = estimate_word_p_french(wb, wsyls, p_religious=p_religious, fr_lexicon=fr_lexicon)
            is_fr = (p_fr > tau_fr) and (p_religious < 0.85)
            fr_bypass[i:j] = is_fr
            i = j

    # 2. Compute E-01 hard Fongbe + S47 French legality mask
    legal = compute_e01_legal_mask(bases, bioes, p_religious=p_religious, fr_bypass=fr_bypass, word_stems=stems)

    # 3. Calibrate acoustic CTC stream + apply S47 Probability Mass Folding on FR words
    has_ctc = ctc_tone_probs is not None
    if has_ctc:
        raw_ac = np.asarray(ctc_tone_probs, dtype=np.float64)
        if float(np.min(raw_ac)) < -1e-3 or float(np.max(raw_ac)) > 1.05:
            log_ac_raw = raw_ac
        else:
            log_ac_raw = np.log(np.clip(raw_ac, 1e-7, 1.0))
        p_ac = softmax_np(log_ac_raw / max(0.25, float(T_ac)), axis=-1)
        if np.any(fr_bypass):
            p_ac = fold_fr_tone_probs(p_ac, bases, fr_bypass, word_stems=stems).astype(np.float64)
        log_p_ac = np.log(np.clip(p_ac, 1e-7, 1.0))
        ac_pred = np.argmax(p_ac, axis=-1).astype(np.int32)
        ac_conf = p_ac[np.arange(L), ac_pred]
        sp = np.sort(log_p_ac, axis=-1)
        ac_margin = sp[:, -1] - sp[:, -2]
    else:
        p_ac = np.full((L, NUM_TONES), 1.0 / float(NUM_TONES), dtype=np.float64)
        log_p_ac = np.log(p_ac)
        ac_pred = np.array(orig_tones, dtype=np.int32) if orig_tones is not None else np.zeros(L, dtype=np.int32)
        ac_conf = np.zeros((L,), dtype=np.float64)
        ac_margin = np.zeros((L,), dtype=np.float64)

    ref_tones = np.array(orig_tones, dtype=np.int32) if orig_tones is not None else ac_pred.copy()

    # 4. Calibrate neural context+F0 emissions (u_ctx)
    log_p_ctx = log_softmax_np(np.asarray(u_ctx, dtype=np.float64) / max(0.25, float(T_ctx)), axis=-1)
    p_ctx = np.exp(log_p_ctx)

    # 5. Partition syllables into 3 Zones BEFORE CRF decoding
    is_part = np.array([bases[i].lower() in particles for i in range(L)], dtype=bool)
    is_rare = np.array([bases[i].lower() in rare_bases for i in range(L)], dtype=bool) if rare_bases else np.zeros(L, dtype=bool)

    locked = np.zeros((L,), dtype=bool)
    emit = np.empty((L, NUM_TONES), dtype=np.float64)

    for i in range(L):
        # S47 French Legal-Accent Shield: hard-bypass neural CRF on P(FR) > 0.85 words!
        if fr_bypass[i]:
            locked[i] = True
            t_shield = int(ac_pred[i]) if has_ctc else (int(ref_tones[i]) if legal[i, int(ref_tones[i])] else 0)
            if not legal[i, t_shield]:
                t_shield = 0
            emit[i, :] = -1e9
            emit[i, t_shield] = 0.0
            continue

        if has_ctc:
            t_lock_thr = float(lock_hi_part) if is_part[i] else float(lock_hi)
            # Zone 1: Hard Acoustic Lock (NEVER overwrite confident legal acoustic peak!)
            if ac_conf[i] >= t_lock_thr and legal[i, ac_pred[i]]:
                locked[i] = True
                emit[i, :] = -1e9
                emit[i, ac_pred[i]] = 0.0
                continue
            # Zone 2 vs Zone 3 weighting
            if ac_conf[i] >= float(lock_lo):
                # Zone 2: full balanced acoustic + contextual fusion
                w_a = float(w_ctc)
            else:
                # Zone 3: uncertain acoustic -> downweight acoustic 4x so context+F0+CRF lead
                w_a = 0.25 * float(w_ctc)
            emit[i] = w_a * log_p_ac[i] + (1.0 - w_a) * log_p_ctx[i]
        else:
            # Text-only mode
            emit[i] = log_p_ctx[i]

        # Enforce E-01 hard phonology closure mask
        emit[i, ~legal[i]] = -1e9

    # 6. Exact 6x6 Viterbi + Forward-Backward (severing transitions across FR bypass spans!)
    vit_tones = viterbi_crf_6x6(
        emit, crf_trans, crf_start, crf_end, edge_sever=fr_bypass, lambda_crf=lambda_crf
    )
    p_fb = forward_backward_crf_6x6(
        emit, crf_trans, crf_start, crf_end, edge_sever=fr_bypass, lambda_crf=lambda_crf
    )

    # 7. Asymmetric MBR Flip Verification Gate (protects rare nouns & guards lexical tone deletion)
    out = ref_tones.copy()
    if not has_ctc or not use_asymmetric_gate:
        for i in range(L):
            if fr_bypass[i]:
                out[i] = int(vit_tones[i])
            elif not locked[i]:
                out[i] = int(vit_tones[i])
            else:
                out[i] = int(ac_pred[i])
    else:
        short_pen = 0.08 if L <= 3 else 0.0
        for i in range(L):
            a = int(ref_tones[i])
            b = int(vit_tones[i])
            if fr_bypass[i]:
                # Keep S47 shielded tone (protects legal FR accents, strips illegal pitch tones -> 0)
                out[i] = b
                continue
            if locked[i]:
                # Zone 1 mathematical guarantee: NEVER overwrite!
                out[i] = int(ac_pred[i])
                continue
            if a == b:
                out[i] = a
                continue
            # Always fix phonologically illegal original tones (e.g. VLS+3 or non-e/mi+2)
            if not legal[i, a]:
                out[i] = b
                continue
            # Rare OOV noun guard
            if is_rare[i] and ac_conf[i] >= 0.65:
                out[i] = a
                continue

            base_i = bases[i].lower()
            if base_i in ("e", "mi") and (b == 2 or a == 2):
                delta, pi_min = 0.14, 0.55
            elif is_part[i] and {a, b} == {0, 1}:
                delta, pi_min = 0.10, 0.55
            elif is_part[i]:
                delta, pi_min = 0.12, 0.58
            elif a > 0 and b == 0:
                # Deleting a heard lexical tone is highest over-correction risk!
                delta, pi_min = 0.30, 0.76
            elif a == 0 and b == 1:
                delta, pi_min = 0.18, 0.65
            else:
                delta, pi_min = 0.16, 0.62

            margin_fb = float(p_fb[i, b] - p_fb[i, a])
            if margin_fb >= (delta + short_pen) and float(p_ctx[i, b]) >= pi_min:
                out[i] = b
            else:
                out[i] = a

    n_flips = int(np.sum(out != ref_tones))
    return {
        "tones": [int(x) for x in out],
        "locked": locked,
        "fr_bypass": fr_bypass,
        "n_flips": n_flips,
        "p_fb": p_fb.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Pure ONNXRuntime Single-Thread CPU Restorer (ZERO PyTorch!)
# ---------------------------------------------------------------------------
class JointCRFToneRestorer:
    """Zero-PyTorch single-thread CPU ONNXRuntime + 6x6 NumPy CRF Tone Restorer."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        meta_path: Union[str, Path],
        num_threads: int = 1,
    ):
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.meta_path = str(meta_path)

        # Load metadata (.npz with allow_pickle=False for security & speed)
        meta = np.load(self.meta_path, allow_pickle=False)
        self.crf_trans = meta["crf_trans"].astype(np.float64)   # (6, 6)
        self.crf_start = meta["crf_start"].astype(np.float64)   # (6,)
        self.crf_end = meta["crf_end"].astype(np.float64)       # (6,)
        self.alpha_ctc = meta["alpha_ctc"].astype(np.float64) if "alpha_ctc" in meta else np.zeros(6, dtype=np.float64)

        vocab_json = bytes(meta["vocab_json_bytes"].tolist()).decode("utf-8")
        self.base_to_id: Dict[str, int] = {k: int(v) for k, v in json.loads(vocab_json).items()}

        cfg_json = bytes(meta["config_json_bytes"].tolist()).decode("utf-8")
        self.config: Dict[str, Any] = json.loads(cfg_json)

        self.particles = frozenset(self.config.get("particles", list(DEFAULT_PARTICLES)))
        self.rare_bases = set(self.config.get("rare_bases", []))
        self.fr_lexicon = self.config.get("fr_lexicon", None)

        # Calibrated decoding defaults
        self.T_ac = float(self.config.get("T_ac", 1.50))
        self.T_ctx = float(self.config.get("T_ctx", 1.00))
        self.w_ctc = float(self.config.get("w_ctc", 0.42))
        self.lock_hi = float(self.config.get("lock_hi", 0.92))
        self.lock_hi_part = float(self.config.get("lock_hi_part", 0.965))
        self.lock_lo = float(self.config.get("lock_lo", 0.55))
        self.lambda_crf = float(self.config.get("lambda_crf", 0.65))
        self.use_asymmetric_gate = bool(self.config.get("use_asymmetric_gate", True))
        self.tau_fr = float(self.config.get("tau_fr", 0.85))
        self.max_window = int(self.config.get("max_window", 256))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(num_threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _featurize_single(
        self,
        bases: Sequence[str],
        bioes: Sequence[int],
        ctc_tone_probs: Optional[np.ndarray],
        f0_feats: Optional[np.ndarray],
        p_religious: float,
        span_blank_ratios: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        L = len(bases)
        b_id = np.empty((1, L), dtype=np.int64)
        c_id = np.empty((1, L, MAX_SYL_CHARS), dtype=np.int64)
        p_id = np.empty((1, L), dtype=np.int64)
        bio_id = np.empty((1, L), dtype=np.int64)
        bmap = self.base_to_id

        for i, b in enumerate(bases):
            bl = b.lower()
            b_id[0, i] = bmap.get(bl, BASE_UNK_ID)
            c_id[0, i] = encode_char_ids(bl, MAX_SYL_CHARS)
            p_id[0, i] = compute_phon_features(bl)[0]
            bio_id[0, i] = int(bioes[i]) if i < len(bioes) else BIOES_DROP

        ctc_f, _ = build_ctc_feature_matrix(ctc_tone_probs, L, span_blank_ratios=span_blank_ratios)
        f0_f = normalize_f0_input(f0_feats, L)
        has_audio = (ctc_tone_probs is not None) or (f0_feats is not None and bool(np.any(f0_f[:, 15] > 0.5)))
        cond_f = build_cond_features(L, p_religious=p_religious, has_audio=has_audio)
        mask = np.ones((1, L), dtype=np.float32)

        return {
            "b_id": b_id,
            "c_id": c_id,
            "p_id": p_id,
            "bio_id": bio_id,
            "ctc_f": ctc_f[None, :, :].astype(np.float32),
            "f0_f": f0_f[None, :, :].astype(np.float32),
            "cond_f": cond_f[None, :, :].astype(np.float32),
            "mask": mask,
        }

    def predict_emissions(
        self,
        bases: Sequence[str],
        bioes: Sequence[int],
        ctc_tone_probs: Optional[np.ndarray] = None,
        f0_feats: Optional[np.ndarray] = None,
        p_religious: float = 0.0,
        span_blank_ratios: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run single-pass ONNXRuntime inference -> (L, 6) FP32 pure context+F0 emissions `u_ctx`."""
        L = len(bases)
        if L == 0:
            return np.zeros((0, NUM_TONES), dtype=np.float32)

        feed_full = self._featurize_single(
            bases, bioes, ctc_tone_probs, f0_feats, p_religious, span_blank_ratios
        )
        if L <= self.max_window:
            out = self.session.run(self.output_names, feed_full)[0]  # (1, L, 6)
            return out[0].astype(np.float32)

        # Sliding-window stitch for extreme >256-syllable Bible clips (preserving global cond_f!)
        stride = max(64, self.max_window - 48)
        acc = np.zeros((L, NUM_TONES), dtype=np.float64)
        cnt = np.zeros((L, 1), dtype=np.float64)
        st = 0
        while st < L:
            en = min(L, st + self.max_window)
            sub_feed = {k: v[:, st:en] for k, v in feed_full.items()}
            sub_out = self.session.run(self.output_names, sub_feed)[0][0]
            acc[st:en] += sub_out
            cnt[st:en] += 1.0
            if en >= L:
                break
            st += stride
        return (acc / np.maximum(cnt, 1.0)).astype(np.float32)

    def restore(
        self,
        syllables: Sequence[str],
        ctc_tone_probs: Optional[np.ndarray] = None,
        f0_feats: Optional[np.ndarray] = None,
        p_religious: float = 0.0,
        bioes_tags: Optional[Sequence[int]] = None,
        span_blank_ratios: Optional[np.ndarray] = None,
        word_stems: Optional[Sequence[str]] = None,
        lock_hi: Optional[float] = None,
        lock_lo: Optional[float] = None,
        w_ctc: Optional[float] = None,
        T_ac: Optional[float] = None,
        T_ctx: Optional[float] = None,
        lambda_crf: Optional[float] = None,
        use_asymmetric_gate: Optional[bool] = None,
        return_details: bool = False,
    ) -> Union[List[str], Dict[str, Any]]:
        """Restore tones on a syllable sequence using ONNX ConformerLite + 6x6 NumPy CRF.

        Args:
            syllables: list of syllables (base e.g. 'nɔ' OR toned e.g. 'nɔ1'/'nɔ́')
            ctc_tone_probs: optional (L, 6) acoustic tone posteriors or log-probs
            f0_feats: optional (L, 16) or (L, 12) syllable-aligned Boersma F0 features
            p_religious: continuous domain probability in [0.0, 1.0] from DomainRouter
            bioes_tags: optional list of length L with {0=S, 1=B, 2=I, 3=E}
            return_details: if False returns List[str] (syllabify format); if True returns dict.
        """
        L = len(syllables)
        if L == 0:
            if return_details:
                return {"syllables": [], "tones": [], "text": "", "n_flips": 0, "locked": np.zeros(0, bool), "fr_bypass": np.zeros(0, bool)}
            return []

        parsed = [parse_syllable_token(s) for s in syllables]
        bases = [b for b, _ in parsed]
        orig_tones = [t for _, t in parsed]
        bioes = [int(x) for x in bioes_tags] if bioes_tags is not None else [BIOES_DROP] * L

        u_ctx = self.predict_emissions(
            bases=bases,
            bioes=bioes,
            ctc_tone_probs=ctc_tone_probs,
            f0_feats=f0_feats,
            p_religious=p_religious,
            span_blank_ratios=span_blank_ratios,
        )

        dec = decode_3zone_crf(
            u_ctx=u_ctx,
            bases=bases,
            bioes=bioes,
            p_religious=p_religious,
            crf_trans=self.crf_trans,
            crf_start=self.crf_start,
            crf_end=self.crf_end,
            ctc_tone_probs=ctc_tone_probs,
            orig_tones=orig_tones,
            word_stems=word_stems,
            particles=self.particles,
            rare_bases=self.rare_bases,
            fr_lexicon=self.fr_lexicon,
            T_ac=self.T_ac if T_ac is None else float(T_ac),
            T_ctx=self.T_ctx if T_ctx is None else float(T_ctx),
            w_ctc=self.w_ctc if w_ctc is None else float(w_ctc),
            lock_hi=self.lock_hi if lock_hi is None else float(lock_hi),
            lock_hi_part=self.lock_hi_part,
            lock_lo=self.lock_lo if lock_lo is None else float(lock_lo),
            lambda_crf=self.lambda_crf if lambda_crf is None else float(lambda_crf),
            use_asymmetric_gate=self.use_asymmetric_gate if use_asymmetric_gate is None else bool(use_asymmetric_gate),
            tau_fr=self.tau_fr,
        )

        restored_syls = format_syllables_digit(bases, dec["tones"])
        if not return_details:
            return restored_syls

        dec["syllables"] = restored_syls
        dec["bases"] = bases
        dec["orig_tones"] = orig_tones
        dec["u_ctx"] = u_ctx
        dec["text"] = reconstruct_plain_from_syllables(bases, dec["tones"], bioes)
        return dec

    def restore_from_ctc_logits(
        self,
        ctc_log_probs: np.ndarray,
        id_to_tok: Sequence[str],
        tonal_frames: Optional[np.ndarray] = None,
        p_religious: float = 0.0,
        blank_id: int = 0,
        space_token: str = "|",
        return_details: bool = False,
        **decode_kwargs: Any,
    ) -> Union[str, Dict[str, Any]]:
        """End-to-end CTC (T, 68) log-probs -> span-pooled posteriors + BIOES + F0 -> CRF restored text."""
        ext = extract_ctc_spans_and_posteriors(
            ctc_log_probs,
            id_to_tok=id_to_tok,
            tonal_frames=tonal_frames,
            blank_id=blank_id,
            space_token=space_token,
        )
        if not ext["bases"]:
            if return_details:
                return {"syllables": [], "tones": [], "text": "", "syllabified": "", "n_flips": 0}
            return ""
        init_syls = format_syllables_digit(ext["bases"], ext["decoded_tones"])
        res = self.restore(
            syllables=init_syls,
            ctc_tone_probs=ext["ctc_log_tone"],
            f0_feats=ext["f0_feats"],
            p_religious=p_religious,
            bioes_tags=ext["bioes"],
            span_blank_ratios=ext["span_blank_ratios"],
            word_stems=ext["word_stems"],
            return_details=True,
            **decode_kwargs,
        )
        res["syllabified"] = " ".join(res["syllables"])
        res["greedy_plain"] = ext["plain_text"]
        res["greedy_syllabified"] = " ".join(init_syls)
        if not return_details:
            return res["text"]
        return res


# ---------------------------------------------------------------------------
# Built-in Unit Self-Test (Zero PyTorch)
# ---------------------------------------------------------------------------
def _self_test() -> None:
    assert "torch" not in sys.modules, "PyTorch MUST NOT be imported by infer_joint_crf_cpu.py!"

    # 1. Verify 100% parity with official data/syllabify.py + lossless BIOES
    samples = [
        "Un nɔ́ ɖu nǔ",
        "Kɔ́xojí, ɖ'é mɛ !",
        "Azɔ̌mɛ 2026",
        "Mǐ ná yi gbɛ̀ ń",
        '"Kèmi" ná yi azɔ̌mɛ ɖo "Canada" é ná yí ɖo "semaine" e jǎwe ɔ́ mɛ.',
    ]
    for s in samples:
        p = parse_syllables_with_bioes(s)
        got = " ".join(format_syllables_digit(p.bases, p.tones))
        ref = syllabify(s)
        assert got == ref, f"Syllabify mismatch on {s!r}: got={got!r} vs ref={ref!r}"
        rec = reconstruct_plain_from_syllables(p.bases, p.tones, p.bioes)
        assert syllabify(rec) == ref, f"Reconstruct mismatch on {s!r}: rec={rec!r} -> {syllabify(rec)!r} vs {ref!r}"

    # Verify BIOES tags on "Un nɔ́ ɖu azɔ̌mɛ"
    p = parse_syllables_with_bioes("Un nɔ́ ɖu azɔ̌mɛ")
    assert p.bases == ["un", "nɔ", "ɖu", "a", "zɔ", "mɛ"], p.bases
    assert p.bioes == [BIOES_S, BIOES_S, BIOES_S, BIOES_B, BIOES_I, BIOES_E], p.bioes

    # 2. Verify E-01 hard Fongbe phonology mask
    mask = compute_e01_legal_mask(["ta", "ha", "e", "mi", "ɖo", "a", "wɛ"], [0, 0, 0, 0, 0, 1, 0], p_religious=0.95)
    assert not mask[0, 3], "VLS 'ta' MUST forbid tone 3!"
    assert mask[1, 3], "Voiced breathy 'ha' MUST allow tone 3!"
    assert mask[2, 2] and mask[3, 2], "'e' and 'mi' MUST allow tone 2!"
    assert not mask[4, 2], "Native 'ɖo' MUST forbid tone 2!"
    assert not mask[5, 1] and not mask[5, 3], "Prefix 'a-' (B) MUST lock to tone 0!"
    assert not mask[6, 1], "Bible EOS 'wɛ' MUST lock to tone 0!"

    # 3. Verify S47 French Legal-Accent Shield
    assert estimate_word_p_french("téléphone", ["te", "le", "pho", "ne"], p_religious=0.05) > 0.85
    assert estimate_word_p_french("téléphone", ["te", "le", "pho", "ne"], p_religious=0.95) == 0.0  # Bible veto
    assert estimate_word_p_french("ɖɔkpɔ́", ["ɖɔ", "kpɔ"], p_religious=0.05) == 0.0  # Fongbe veto
    # Verify folding illegal FR tone mass onto tone 0 (NOT renormalizing onto grave à/â!)
    p_fr_in = np.array([[0.12, 0.70, 0.15, 0.01, 0.01, 0.01]], dtype=np.float32)  # a1=0.70 illegal on French 'a'
    p_folded = fold_fr_tone_probs(p_fr_in, ["a"], np.array([True]), ["canada"])
    assert p_folded[0, 1] == 0.0 and p_folded[0, 0] > 0.80 and p_folded[0, 2] < 0.20, p_folded

    # 4. Verify Zone-1 Hard Acoustic Lock + 6x6 Viterbi determinism
    rng = np.random.default_rng(7)
    u_ctx = rng.normal(size=(5, 6)).astype(np.float32)
    u_ctx[0, :] = [0.0, 10.0, 0.0, 0.0, 0.0, 0.0]  # neural screams tone 1
    p_ac = np.full((5, 6), 0.01, dtype=np.float32)
    p_ac[0] = [0.99, 0.002, 0.002, 0.002, 0.002, 0.002]  # Zone-1 acoustic lock on tone 0!
    p_ac[1:] = softmax_np(rng.normal(size=(4, 6)))
    T_crf = np.zeros((6, 6), dtype=np.float64)
    res = decode_3zone_crf(
        u_ctx, ["ɖu", "nɔ", "nu", "ɖo", "mɛ"], [0, 0, 0, 0, 0], 0.1,
        T_crf, np.zeros(6), np.zeros(6), ctc_tone_probs=p_ac, T_ac=1.0
    )
    assert res["locked"][0] and res["tones"][0] == 0, f"Zone 1 lock failed: {res}"
    assert "torch" not in sys.modules
    print("infer_joint_crf_cpu.py: ALL zero-PyTorch self-tests PASSED!")


if __name__ == "__main__":
    _self_test()
