"""Fon text normalization, atomic vowel+tone decoding, and syllabification (stdlib only).

Matches the canonical Fongbe tonal orthography:
  - Fon letters: a-z plus ɔ, ɖ, ɛ
  - Lexical/grammatical tones:
      1 = high (acute, á)
      2 = low (grave, à)
      3 = rising (caron, ǎ)
      4 = falling (circumflex, â)
      5 = mid (macron, ā)
      no digit = unmarked
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ACUTE = "\u0301"
CARON = "\u030c"
GRAVE = "\u0300"
CIRCUMFLEX = "\u0302"
MACRON = "\u0304"

TONES = frozenset({ACUTE, CARON, GRAVE, CIRCUMFLEX, MACRON})
TONE_DIGIT: Dict[str, str] = {
    ACUTE: "1",
    GRAVE: "2",
    CARON: "3",
    CIRCUMFLEX: "4",
    MACRON: "5",
}
DIGIT_TO_MARK: Dict[str, str] = {v: k for k, v in TONE_DIGIT.items()}

SPURIOUS = frozenset({"\u0327", "\u0308", "\u0323"})  # cedilla, diaeresis, dot below
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz") | {"ɔ", "ɖ", "ɛ"}
VOWELS = frozenset("aeiouɛɔə")
MARKUP = frozenset("<>+*")
LOOK_ALIKES = {
    "ε": "ɛ",
    "Ε": "ɛ",
    "ð": "ɖ",
    "đ": "ɖ",
    "ɗ": "ɖ",
    "‚": ",",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "œ": "oe",
}
_SPACES = re.compile(r" {2,}")


def normalize_fon(text: str) -> str:
    """Canonical NFD lowercase Fon text with look-alike characters repaired."""
    t = unicodedata.normalize("NFD", str(text or "")).lower()
    t = unicodedata.normalize("NFD", t)
    for wrong, right in LOOK_ALIKES.items():
        t = t.replace(wrong, right)
    return unicodedata.normalize("NFD", t)


def tonal_target(text: str) -> str:
    """Keep spoken Fon letters, spaces, and combining tone marks; drop punctuation and digits."""
    out: List[str] = []
    for c in normalize_fon(text):
        if c in TONES:
            if out and out[-1] != " ":
                out.append(c)
        elif c in LETTERS or c == " ":
            out.append(c)
        elif c.isdigit() or c in SPURIOUS or c in MARKUP or unicodedata.category(c).startswith("P"):
            continue
        elif c.isspace():
            out.append(" ")
    return _SPACES.sub(" ", "".join(out)).strip()


def _units(word: str) -> List[Tuple[str, List[str]]]:
    out: List[Tuple[str, List[str]]] = []
    for c in word:
        if unicodedata.category(c).startswith("M") and out:
            out[-1][1].append(c)
        elif not unicodedata.category(c).startswith("M"):
            out.append((c, []))
    return out


def syllables(text: str) -> List[Tuple[str, str]]:
    """Split Fon text into (base_syllable, combining_tones) tuples."""
    res: List[Tuple[str, str]] = []
    for word in tonal_target(text).split():
        u = _units(word)
        i = 0
        onset = ""
        while i < len(u):
            b, marks = u[i]
            tone = "".join(sorted(x for x in marks if x in TONES))
            other = "".join(x for x in marks if x not in TONES)
            if b in VOWELS:
                base = onset + b + other
                onset = ""
                if (
                    i + 1 < len(u)
                    and u[i + 1][0] == "n"
                    and not u[i + 1][1]
                    and (i + 2 >= len(u) or u[i + 2][0] not in VOWELS)
                ):
                    base += "n"
                    i += 1
                res.append((base, tone))
                i += 1
            elif tone:
                res.append((onset + b + other, tone))
                onset = ""
                i += 1
            else:
                onset += b + other
                i += 1
        if onset:
            res.append((onset, ""))
    return res


def syllabify(text: str) -> str:
    """Convert plain Fon text into space-separated tone-digit syllables.

    Example: 'Un nɔ́ ɖu nǔ' -> 'un nɔ1 ɖu nu3'
    """
    return " ".join(
        unicodedata.normalize("NFC", base) + "".join(TONE_DIGIT[t] for t in tone)
        for base, tone in syllables(text)
    )


def load_atomic_vocab(vocab_path: str | Path) -> Tuple[Dict[str, int], List[str]]:
    """Load the 68-symbol atomic vowel+tone CTC vocabulary."""
    vocab = {str(k): int(v) for k, v in json.loads(Path(vocab_path).read_text(encoding="utf-8")).items()}
    id_to_tok = [""] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[v] = k
    return vocab, id_to_tok


def atomic_tokens_to_plain(tokens: Sequence[str]) -> str:
    """Convert atomic CTC tokens (e.g. ['u', 'n', '|', 'n', 'ɔ1']) -> NFC plain Fon text."""
    out: List[str] = []
    for tok in tokens:
        if not tok or tok in ("[PAD]", "[UNK]", "<pad>", "<unk>", "<s>", "</s>"):
            continue
        if tok == "|":
            out.append(" ")
            continue
        base = tok[0]
        digits = tok[1:]
        if digits:
            marks = "".join(DIGIT_TO_MARK[d] for d in digits if d in DIGIT_TO_MARK)
            out.append(base + marks)
        else:
            out.append(base)
    return unicodedata.normalize("NFC", "".join(out)).strip()


def ctc_greedy_decode(id_seq: Sequence[int], id_to_tok: Sequence[str], blank_id: int = 0) -> str:
    """Collapse CTC frame IDs (dedup repeats + strip blank) into NFC plain Fon text."""
    toks: List[str] = []
    prev = -1
    for idx in id_seq:
        i = int(idx)
        if i != prev and i != blank_id and 0 <= i < len(id_to_tok):
            toks.append(id_to_tok[i])
        prev = i
    return atomic_tokens_to_plain(toks)
