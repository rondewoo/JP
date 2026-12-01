"""Target analysis with pyopenjtalk: morae, Tokyo pitch-accent pattern and
kana utilities.

Accent conventions (Tokyo standard):
  accent = 0           heiban     L H H H … (particle H)
  accent = 1           atamadaka  H L L L … (particle L)
  1 < accent < n       nakadaka   L H … H(accent) L … (particle L)
  accent = n           odaka      L H … H         (particle L)

Odaka and heiban words are identical in isolation, so for odaka words a
particle `が` is attached to make the drop audible and scorable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import pyopenjtalk

# --------------------------------------------------------------------------
# Kana helpers
# --------------------------------------------------------------------------

SMALL_KANA = set("ャュョァィゥェォヮャュョ")
SPECIAL_MORAE = {"ー": "long", "ッ": "sokuon", "ン": "nasal"}
_VOWELS = {"ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o"}

# Vowel of each katakana (by last character for digraphs).
_VOWEL_ROWS = {
    "a": "アカガサザタダナハバパマヤラワャァヮ",
    "i": "イキギシジチヂニヒビピミリィヰ",
    "u": "ウクグスズツヅヌフブプムユルュゥヴ",
    "e": "エケゲセゼテデネヘベペメレェヱ",
    "o": "オコゴソゾトドノホボポモヨロヲョォ",
}
KANA_VOWEL = {ch: v for v, chars in _VOWEL_ROWS.items() for ch in chars}


def hira_to_kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def only_kana(s: str) -> str:
    s = hira_to_kata(unicodedata.normalize("NFKC", s))
    return "".join(c for c in s if ("ァ" <= c <= "ヶ") or c in "ーヴ")


def split_morae(katakana: str) -> list[str]:
    """Split katakana into morae: small ャュョァィゥェォ attach to the
    preceding kana; ー, ッ and ン are morae of their own."""
    morae: list[str] = []
    for ch in only_kana(katakana):
        if ch in SMALL_KANA and morae and morae[-1] not in SPECIAL_MORAE:
            morae[-1] += ch
        else:
            morae.append(ch)
    return morae


def mora_vowel(mora: str) -> str | None:
    if not mora or mora in ("ッ", "ン"):
        return None
    return KANA_VOWEL.get(mora[-1])


def normalize_long_vowels(morae: list[str]) -> list[str]:
    """Canonical form for comparison: a bare vowel that lengthens the previous
    mora becomes ー (オバアサン → オバーサン, トウキョウ → トーキョー,
    センセイ → センセー)."""
    out: list[str] = []
    prev_v: str | None = None
    for m in morae:
        v = _VOWELS.get(m)
        if v and prev_v and (v == prev_v or (prev_v == "o" and v == "u") or (prev_v == "e" and v == "i")):
            out.append("ー")
            continue  # keep prev_v: ビーイ… stays consistent
        out.append(m)
        if m == "ー":
            continue
        prev_v = mora_vowel(m)
    return out


def kana_reading(text: str) -> str:
    """Katakana pronunciation of arbitrary Japanese text (kanji ok)."""
    text = unicodedata.normalize("NFKC", text).strip()
    if not text:
        return ""
    return only_kana(pyopenjtalk.g2p(text, kana=True))


# Copula forms are written as separate words in Hepburn (gakusei desu).
_COPULA = {"デス", "ダ", "デシタ", "ダッタ", "デショウ", "ダロウ", "デシ", "ダッ"}


def spelled_words(text: str) -> list[str]:
    """Kana *spelling* of `text` grouped into Hepburn-style words, for
    rōmaji/display: 東京に行きます → [トウキョウ, ニ, イキマス].

    Uses the dictionary reading (センセイ, not the pronunciation センセー);
    particles use their pronunciation (は → ワ, へ → エ). Auxiliaries,
    conjunctive particles and suffixes attach to the preceding word."""
    groups: list[str] = []
    for node in pyopenjtalk.run_frontend(unicodedata.normalize("NFKC", text)):
        pos, g1 = node.get("pos", ""), node.get("pos_group1", "")
        kana = only_kana(node["pron"] if pos == "助詞" else node["read"])
        if not kana:
            continue
        attach = bool(groups) and (
            (pos == "助動詞" and kana not in _COPULA)
            or (pos == "助詞" and g1 == "接続助詞")
            or (pos == "名詞" and g1 == "接尾")
        )
        if attach:
            groups[-1] += kana
        else:
            groups.append(kana)
    return groups


# --------------------------------------------------------------------------
# Accent patterns
# --------------------------------------------------------------------------

def hl_pattern(n: int, accent: int, particles: int = 0) -> list[str]:
    """H/L per mora for a word of `n` morae with Tokyo accent `accent`,
    followed by `particles` particle morae."""
    pat: list[str] = []
    for i in range(1, n + 1):
        if accent == 1:
            pat.append("H" if i == 1 else "L")
        elif i == 1:
            pat.append("L")
        elif accent == 0 or i <= accent:
            pat.append("H")
        else:
            pat.append("L")
    pat += ["H" if accent == 0 else "L"] * particles
    return pat


def accent_type(n: int, accent: int) -> str:
    if accent == 0:
        return "heiban"
    if accent == 1:
        return "atamadaka"
    if accent >= n:
        return "odaka"
    return "nakadaka"


# --------------------------------------------------------------------------
# Target construction
# --------------------------------------------------------------------------

@dataclass
class Mora:
    kana: str
    phonemes: list[str]
    kind: str = "normal"  # normal | long | sokuon | nasal
    devoiced: bool = False
    particle: bool = False
    pitch: str = "L"  # target H / L


@dataclass
class Target:
    text: str                 # what the learner should say (incl. particle)
    surface: str              # the word as given
    reading: str              # katakana of `text`
    accent: int               # accent of the (first) word/phrase
    accent_type: str
    word_morae: int           # morae in the word, excluding particle
    particle: str | None
    morae: list[Mora] = field(default_factory=list)
    phrases: list[dict] = field(default_factory=list)  # [{start, length, accent}]
    spelling: list[str] = field(default_factory=list)  # kana spelling by word (incl. particle), for rōmaji
    accent_source: str = "pyopenjtalk"  # or "override"

    @property
    def pattern(self) -> list[str]:
        return [m.pitch for m in self.morae]

    def candidate_patterns(self) -> dict[int, list[str]]:
        """All accent hypotheses for a single-phrase target (used to detect
        which accent the learner actually produced)."""
        if len(self.phrases) != 1:
            return {self.accent: self.pattern}
        n = self.word_morae
        p = len(self.morae) - n
        return {a: hl_pattern(n, a, p) for a in range(0, n + 1)}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pattern"] = self.pattern
        d["hiragana"] = kata_to_hira(self.reading)
        return d


_LABEL_RE = re.compile(
    r"-(?P<p>[^+]+)\+.*?/A:(?P<a1>-?\d+|xx)\+(?P<a2>\d+|xx)\+(?P<a3>\d+|xx)/"
    r".*?/F:(?P<f1>\d+|xx)_(?P<f2>\d+|xx)#[^@]*@[^|]*\|(?P<f7>\d+|xx)_"
)


def _label_morae(text: str) -> list[tuple[list[str], int, int, int]]:
    """Return [(phonemes, mora_pos_in_phrase, phrase_len, phrase_accent)]."""
    morae: list[tuple[list[str], int, int, int]] = []
    last_key = None
    for lab in pyopenjtalk.extract_fullcontext(text):
        m = _LABEL_RE.search(lab)
        if not m:
            continue
        ph = m.group("p")
        if ph in ("sil", "pau") or "xx" in (m.group("a2"), m.group("f7")):
            continue
        a2, f1, f2 = int(m.group("a2")), int(m.group("f1")), int(m.group("f2"))
        # f7 = position of the accent phrase's first mora in the utterance,
        # so (f7, a2) identifies a mora uniquely.
        key = (int(m.group("f7")), a2)
        if key != last_key:
            morae.append(([ph], a2, f1, f2))
            last_key = key
        else:
            morae[-1][0].append(ph)
    return morae


def _classify(phonemes: list[str], prev_vowel: str | None) -> tuple[str, bool]:
    devoiced = any(p in ("A", "I", "U", "E", "O") for p in phonemes)
    if phonemes == ["cl"]:
        return "sokuon", False
    if phonemes == ["N"]:
        return "nasal", False
    if len(phonemes) == 1 and phonemes[0].lower() in "aiueo" and prev_vowel == phonemes[0].lower():
        return "long", devoiced
    return "normal", devoiced


@lru_cache(maxsize=512)
def build_target(text: str, accent: int | None = None, reading: str | None = None,
                 particle: str | None = "auto") -> Target:
    """Analyse `text` (kanji/kana). `reading` (kana) disambiguates the
    pronunciation; `accent` overrides the dictionary accent (whole text is
    then treated as a single accent phrase).

    `particle`: "auto" attaches が to odaka single-phrase targets; a kana
    string (e.g. "が") is always attached to single-phrase targets (needed so
    heiban/odaka minimal pairs are distinguishable); None/"" never attaches."""
    surface = unicodedata.normalize("NFKC", text).strip()
    if not surface:
        raise ValueError("empty target text")
    src = hira_to_kata(reading.strip()) if reading else surface

    lab = _label_morae(src)
    if not lab:
        raise ValueError(f"could not analyse {text!r}")

    kana = split_morae(kana_reading(src))
    if len(kana) != len(lab):
        kana = ["".join(ph).replace("cl", "ッ").replace("N", "ン") for ph, *_ in lab]

    morae: list[Mora] = []
    prev_v = None
    for (ph, *_), k in zip(lab, kana):
        kind, dev = _classify(ph, prev_v)
        if kind == "long":
            k = "ー"
        morae.append(Mora(kana=k, phonemes=list(ph), kind=kind, devoiced=dev))
        vowels = [p.lower() for p in ph if p.lower() in "aiueo"]
        if kind not in ("sokuon", "nasal"):
            prev_v = vowels[-1] if vowels else prev_v

    # Phrase structure
    if accent is not None:
        n = len(morae)
        if not 0 <= accent <= n:
            raise ValueError(f"accent {accent} out of range for {n} morae")
        phrases = [{"start": 0, "length": n, "accent": int(accent)}]
        source = "override"
    else:
        phrases = []
        for i, (_, a2, f1, f2) in enumerate(lab):
            if a2 == 1:
                phrases.append({"start": i, "length": f1, "accent": f2})
        source = "pyopenjtalk"

    first = phrases[0]
    single = len(phrases) == 1
    if particle == "auto":
        particle = "が" if single and first["accent"] == first["length"] >= 1 else None
    elif particle and single:
        particle = kata_to_hira(only_kana(particle)) or None
    else:
        particle = None
    if particle:
        for k in split_morae(particle):
            morae.append(Mora(kana=k, phonemes=[], particle=True))

    for ph in phrases:
        n_part = len(morae) - (ph["start"] + ph["length"]) if (particle and ph is phrases[-1]) else 0
        pat = hl_pattern(ph["length"], ph["accent"], n_part)
        for j, p in enumerate(pat):
            morae[ph["start"] + j].pitch = p

    word_n = first["length"] if len(phrases) == 1 else len(morae) - (1 if particle else 0)
    return Target(
        text=surface + (particle or ""),
        surface=surface,
        reading="".join(m.kana for m in morae),
        accent=first["accent"],
        accent_type=accent_type(first["length"], first["accent"]),
        word_morae=word_n,
        particle=particle,
        spelling=spelled_words(src) + ([hira_to_kata(particle)] if particle else []),
        morae=morae,
        phrases=phrases,
        accent_source=source,
    )
