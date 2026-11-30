"""RTB 1942 surname lexicon: surname-column detection, surname extraction from a cell, and fuzzy
candidate ranking weighted by frequency, with a bonus for names attested in Styria / Pernegg.

Data (from Core AI Paper Implementations/lexicon_guided_htr/artifacts):
  lexicon.json            {"surnames": {name: count}, "given_names": ..., "occupations": ..., "town_state": ...}
  kg_town_surnames.json   {RTB town heading: {surname: count}}   (optional; enables the region bonus)
The scoring follows dict_guided_rerank.py (similarity + weighted log-frequency + geographic bonus),
but here it only proposes candidates; the decider picks, and the OCR reading is always an option.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process

TOP_K = 4                 # candidates offered besides the OCR reading
SIM_CUTOFF = 75.0         # rapidfuzz ratio (0-100) on lower-cased strings
W_FREQ = 1.5              # weight on log national RTB frequency
W_REGION = 2.0            # weight on log Styrian RTB frequency
PERNEGG_BONUS = 3.0       # surname listed under the parish town itself (Pernegg (Steiermark) etc.)
MAX_LEN_DELTA = 0.45
MIN_GIVEN_NAME_FREQ = 30

# header keywords for surname-like columns (folded: lower case, umlauts -> vowels, ß -> ss)
SURNAME_HEADER_RE = re.compile(
    r"name|nahme|zuname|familien|brautigam|braut|vater|mutter|taufling|verstorb|gestorbene|"
    r"eltern|kind|pathe|pate|ehegatt|gatte|gattin|witwe")
NOT_SURNAME_HEADER_RE = re.compile(
    r"^(wohn)?ort$|haus|religion|geschlecht|datum|tag$|monat|jahr$|vorname|taufname|^vor-? ?name")

STOP = {
    "geb", "geborene", "geborne", "verh", "ledig", "witwe", "witwer", "sohn", "tochter", "kind", "knabe",
    "mädchen", "madchen", "des", "der", "die", "und", "von", "pfr", "pfarrer", "kaplan", "provisor",
    "cooperator", "dto", "detto", "ehelich", "unehelich", "kath", "katholisch", "jänner", "januar",
    "februar", "feber", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober",
    "october", "november", "dezember", "december", "uhr", "früh", "abends", "mittags", "nachts",
    "nachmittags", "vormittags", "pernegg", "mixnitz", "herr", "frau", "maria", "anna",
}

PLACE_PREP = {"in", "aus", "zu", "von", "bei", "nach"}
_TOKEN_RE = re.compile(r"[A-ZÄÖÜ][a-zäöüß]{2,}(?:-[A-ZÄÖÜ][a-zäöüß]{2,})?")
_FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss", "\n": " "})


def fold(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", (s or "").lower()).translate(_FOLD)).strip()


def is_surname_header(header: str) -> bool:
    h = fold(header)
    return bool(SURNAME_HEADER_RE.search(h)) and not NOT_SURNAME_HEADER_RE.search(h)


def _load_json(p: Path):
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    gz = p.with_suffix(p.suffix + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _clean_name(s: str) -> bool:
    return len(s) >= 3 and s[0].isupper() and bool(re.fullmatch(r"[A-Za-zÄÖÜäöüß\-]+", s))


@dataclass
class Candidate:
    name: str
    sim: float
    count: int
    region_count: int
    pernegg: bool
    score: float

    def describe(self) -> str:
        bits = [f"RTB count {self.count}"]
        if self.region_count:
            bits.append(f"Styria {self.region_count}")
        if self.pernegg:
            bits.append("listed in the parish town")
        return f"{self.name} ({', '.join(bits)})"


class RTBLexicon:
    def __init__(self, lexicon_dir: Path, parish: str = "Pernegg"):
        lex = _load_json(Path(lexicon_dir) / "lexicon.json")
        if lex is None:
            raise FileNotFoundError(f"lexicon.json not found in {lexicon_dir}")
        self.surnames: dict[str, int] = {s: int(c) for s, c in lex["surnames"].items() if _clean_name(s)}
        self.given: set[str] = {g for g, c in lex.get("given_names", {}).items() if c >= MIN_GIVEN_NAME_FREQ}
        self.occupations: dict[str, int] = {o: int(c) for o, c in lex.get("occupations", {}).items()
                                            if _clean_name(o)}
        self.region: dict[str, int] = {}
        self.pernegg: set[str] = set()
        kg = _load_json(Path(lexicon_dir) / "kg_town_surnames.json")
        if kg:
            town_state = lex.get("town_state", {})
            for town, names in kg.items():
                st = fold(town_state.get(town, "")) + " " + fold(town)
                if "steierm" in st:
                    for s, c in names.items():
                        if s in self.surnames:
                            self.region[s] = self.region.get(s, 0) + int(c)
                if town_matches(town, st, parish):
                    self.pernegg.update(s for s in names if s in self.surnames)
        self._pools: dict[str, tuple[list[str], list[str]]] = {}

    @property
    def has_region(self) -> bool:
        return bool(self.region)

    def _pool(self, kind: str) -> tuple[list[str], list[str]]:
        if kind not in self._pools:
            src = self.surnames if kind == "surname" else self.occupations
            names = sorted(src)
            self._pools[kind] = (names, [n.lower() for n in names])
        return self._pools[kind]

    def count(self, name: str, kind: str = "surname") -> int:
        return (self.surnames if kind == "surname" else self.occupations).get(name, 0)

    def candidates(self, reading: str, k: int = TOP_K, kind: str = "surname") -> list[Candidate]:
        """Top-k lexicon entries for an OCR reading, excluding the reading itself."""
        r = (reading or "").strip()
        if len(r) < 3:
            return []
        names, lowered = self._pool(kind)
        hits = process.extract(r.lower(), lowered, scorer=fuzz.ratio, processor=None,
                               score_cutoff=SIM_CUTOFF, limit=40)
        out = []
        for _, sim, idx in hits:
            name = names[idx]
            if name.lower() == r.lower():
                continue
            if abs(len(name) - len(r)) > max(2, MAX_LEN_DELTA * len(r)):
                continue
            cnt = self.count(name, kind)
            reg = self.region.get(name, 0) if kind == "surname" else 0
            per = name in self.pernegg if kind == "surname" else False
            score = sim + W_FREQ * math.log1p(cnt) + W_REGION * math.log1p(reg) + (PERNEGG_BONUS if per else 0)
            out.append(Candidate(name, round(sim, 1), cnt, reg, per, round(score, 2)))
        out.sort(key=lambda c: -c.score)
        return out[:k]

    # ── surname extraction from a register cell ───────────────────────────────
    def extract_surname(self, cell: str, surname_first: bool = False) -> str | None:
        """Best guess at the surname written in a name cell, or None.

        "Frank, Maria" -> Frank; "Elisabeth\\nSommer\\nDienstmagd" -> Sommer;
        "Victoria geb. Eisenberger" -> Eisenberger; "Bartholo-\\nmaus Klein-\\nbauer" -> Kleinbauer.
        surname_first=True (index books: "Posch Johann") takes the first name-like token.
        """
        if not cell:
            return None
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", cell)
        text = text.replace("\n", " ")
        m = re.match(r"\s*([A-ZÄÖÜ][a-zäöüß]{2,}(?:-[A-ZÄÖÜ][a-zäöüß]{2,})?)\s*,", text)
        if m and m.group(1).lower() not in STOP:
            return m.group(1)
        toks = []
        prev = ""
        for m in re.finditer(r"\S+", text):
            w = m.group(0)
            tm = _TOKEN_RE.match(w)
            # a capitalised word right after in/aus/zu/von/bei is a place, not a surname
            if tm and tm.group(0).lower() not in STOP and prev not in PLACE_PREP:
                toks.append(tm.group(0))
            prev = w.lower().strip(".,")
        if not toks:
            return None
        if surname_first:
            return toks[0]
        if len(toks) >= 2 and toks[0] not in self.given and toks[1] in self.given:
            return toks[0]      # "Frank Gregor": surname first
        for t in toks[1:]:
            if t not in self.given:
                return t
        if toks[0] not in self.given:
            return toks[0]
        return toks[1] if len(toks) > 1 else None


def _townkey(s: str) -> str:
    s = fold(s).replace("oe", "o").replace("ae", "a").replace("ue", "u")
    return re.sub(r"[^a-z ]", " ", s)


def parish_key(parish: str) -> str:
    """Main word of a parish name for matching RTB town headings: 'Bruck an der Mur' -> 'bruck',
    'St. Dionysen-Oberaich' -> 'dionysen', 'Roethelstein' -> 'rothelstein'."""
    words = [w for w in _townkey(parish).split() if len(w) >= 4 and w not in {"sankt", "maria", "markt"}]
    return words[0] if words else _townkey(parish).strip()


def town_matches(heading: str, state_and_heading: str, parish: str) -> bool:
    """RTB heading belongs to the parish town (in Styria). 'Pernegg (Steiermark)' for Pernegg,
    'Bruck (Mur)[Steiermark]' for Bruck an der Mur."""
    key = parish_key(parish)
    return bool(key) and _townkey(heading).startswith(key) and "steierm" in state_and_heading


_LEXICON: RTBLexicon | None = None


def get_lexicon(lexicon_dir: Path, parish: str = "Pernegg") -> RTBLexicon:
    """Process-wide cached lexicon (loaded once per CPU worker)."""
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = RTBLexicon(lexicon_dir, parish)
    return _LEXICON
