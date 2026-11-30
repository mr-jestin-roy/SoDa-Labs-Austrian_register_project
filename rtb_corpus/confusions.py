"""Weighted edit distance that explains *how* a written surname could have been read as the OCR string.

Direction: candidate (what the scribe wrote) -> reading (what OCR produced). Each step of the cheapest
alignment is either a match, a known Kurrent-script / OCR confusion (cheap, with a label such as
"m read as rn"), a historical spelling variant (cheap), a dropped/doubled letter, or an unexplained edit
(cost 1). The labels of the non-match steps are the human-readable explanation of a candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

VOWELS = set("aeiouyäöü")

# (written, read, cost, label). Lower-case. Pairs are listed in both directions where both occur.
_RULES: list[tuple[str, str, float, str]] = []


def _r(w, r, cost, label, both=True, label_rev=None):
    _RULES.append((w, r, cost, label))
    if both:
        _RULES.append((r, w, cost, label_rev or label))


# Kurrent / handwriting minim and loop confusions
_r("m", "rn", 0.30, "m read as rn", label_rev="rn read as m")
_r("m", "in", 0.40, "m read as in", label_rev="in read as m")
_r("m", "ni", 0.40, "m read as ni", label_rev="ni read as m")
_r("n", "u", 0.30, "n/u (Kurrent minims)")
_r("n", "m", 0.40, "n/m (minim count)")
_r("ü", "ii", 0.30, "ü read as ii", label_rev="ii read as ü")
_r("e", "n", 0.40, "e/n (Kurrent e looks like n)")
_r("c", "e", 0.35, "c/e")
_r("i", "l", 0.35, "i/l")
_r("i", "j", 0.30, "i/j")
_r("h", "k", 0.40, "h/k (Kurrent)")
_r("h", "b", 0.45, "h/b")
_r("s", "f", 0.35, "long s read as f", label_rev="f read as long s")
_r("r", "n", 0.45, "r/n")
_r("r", "v", 0.50, "r/v (Kurrent)")
_r("t", "l", 0.45, "t/l")
_r("o", "a", 0.45, "o/a")
_r("e", "o", 0.45, "e/o")
_r("a", "e", 0.50, "a/e")
_r("cl", "d", 0.40, "d read as cl", label_rev="cl read as d")
_r("li", "h", 0.45, "h read as li", label_rev="li read as h")
_r("k", "r", 0.50, "K/R (Kurrent capitals)")
_r("n", "h", 0.50, "N/H (Kurrent capitals)")
_r("w", "m", 0.50, "w/m")
# umlaut / ligature / orthography (historical spellings)
_r("ä", "a", 0.30, "umlaut dots lost/added on a")
_r("ö", "o", 0.30, "umlaut dots lost/added on o")
_r("ü", "u", 0.30, "umlaut dots lost/added on u")
_r("ä", "ae", 0.20, "ä/ae spelling")
_r("ö", "oe", 0.20, "ö/oe spelling")
_r("ü", "ue", 0.20, "ü/ue spelling")
_r("ß", "ss", 0.20, "ß/ss")
_r("ß", "s", 0.35, "ß/s")
_r("ß", "sz", 0.25, "ß/sz")
_r("y", "i", 0.30, "y/i spelling")
_r("ey", "ei", 0.25, "ey/ei spelling")
_r("ay", "ai", 0.25, "ay/ai spelling")
_r("ai", "ei", 0.35, "ai/ei spelling")
_r("ie", "i", 0.40, "ie/i spelling")
_r("th", "t", 0.30, "th/t spelling")
_r("dt", "t", 0.30, "dt/t spelling")
_r("tz", "z", 0.30, "tz/z spelling")
_r("ck", "k", 0.30, "ck/k spelling")
_r("ph", "f", 0.30, "ph/f spelling")
_r("v", "f", 0.35, "v/f spelling")
_r("w", "v", 0.40, "w/v")
_r("c", "k", 0.35, "c/k spelling")
_r("c", "z", 0.40, "c/z spelling")
_r("d", "t", 0.45, "d/t")
_r("g", "k", 0.50, "g/k")
_r("b", "p", 0.50, "b/p")
_r("mm", "m", 0.30, "double m/single m")
_r("nn", "ng", 0.40, "nn/ng (Kurrent)")
_r("nn", "n", 0.30, "double n/single n")

_r("ei", "ie", 0.40, "ei/ie transposed")

# word-initial Kurrent capitals (only at position 0): the capital S is often read as F, L, R or G
INITIAL_RULES: list[tuple[str, str, float, str]] = []
for _o in "flrg":
    INITIAL_RULES.append(("s", _o, 0.35, f"Kurrent capital S read as {_o.upper()}"))
    INITIAL_RULES.append((_o, "s", 0.35, f"Kurrent capital {_o.upper()} read as S"))

_BY_FIRST: dict[str, list[tuple[str, str, float, str]]] = {}
for _w, _rd, _c, _l in _RULES:
    _BY_FIRST.setdefault(_w[:1], []).append((_w, _rd, _c, _l))

UNEXPLAINED = 1.0
E_INDEL = 0.6          # unstressed e dropped/added
DOUBLE_INDEL = 0.30    # doubled consonant written single or vice versa


@dataclass
class Alignment:
    cost: float
    ops: list[tuple[str, float]]      # (label, cost) for each non-match step

    @property
    def unexplained(self) -> int:
        return sum(1 for _, c in self.ops if c >= UNEXPLAINED)

    @property
    def labels(self) -> list[str]:
        return [lab for lab, _ in self.ops]


@lru_cache(maxsize=200_000)
def align(written: str, read: str) -> Alignment:
    """Cheapest explanation of `read` (OCR) as a misreading of `written` (candidate)."""
    a, b = (written or "").lower(), (read or "").lower()
    n, m = len(a), len(b)
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i][j]
            if cur == INF:
                continue
            # match
            if i < n and j < m and a[i] == b[j]:
                if cur < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1], back[i + 1][j + 1] = cur, (i, j, None, 0.0)
            # word-initial capital confusions
            if i == 0 and j == 0 and n and m:
                for w, rd, c, lab in INITIAL_RULES:
                    if a[0] == w and b[0] == rd and c < dp[1][1]:
                        dp[1][1], back[1][1] = c, (0, 0, lab, c)
            # rule-based confusions
            if i < n:
                for w, rd, c, lab in _BY_FIRST.get(a[i], ()):
                    if a.startswith(w, i) and b.startswith(rd, j):
                        ni, nj = i + len(w), j + len(rd)
                        if cur + c < dp[ni][nj]:
                            dp[ni][nj], back[ni][nj] = cur + c, (i, j, lab, c)
            # generic substitution
            if i < n and j < m and a[i] != b[j]:
                c = UNEXPLAINED
                if cur + c < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1], back[i + 1][j + 1] = cur + c, (i, j, f"{a[i]} read as {b[j]} (unexplained)", c)
            # letter dropped by OCR / scribe (written has it, reading not)
            if i < n:
                if i > 0 and a[i] == a[i - 1] and a[i] not in VOWELS:
                    c, lab = DOUBLE_INDEL, f"double {a[i]} read as single"
                elif a[i] == "e":
                    c, lab = E_INDEL, "e dropped"
                elif a[i] == "h":
                    c, lab = 0.5, "silent h dropped"
                elif a[i] in "nmui":
                    c, lab = 0.5, f"minim stroke {a[i]} lost"
                else:
                    c, lab = UNEXPLAINED, f"letter {a[i]} dropped (unexplained)"
                if cur + c < dp[i + 1][j]:
                    dp[i + 1][j], back[i + 1][j] = cur + c, (i, j, lab, c)
            # extra letter in the reading
            if j < m:
                if j > 0 and b[j] == b[j - 1] and b[j] not in VOWELS:
                    c, lab = DOUBLE_INDEL, f"single {b[j]} read as double"
                elif b[j] == "e":
                    c, lab = E_INDEL, "extra e"
                elif b[j] == "h":
                    c, lab = 0.5, "extra silent h"
                elif b[j] in "nmui":
                    c, lab = 0.5, f"extra minim stroke read as {b[j]}"
                else:
                    c, lab = UNEXPLAINED, f"extra letter {b[j]} (unexplained)"
                if cur + c < dp[i][j + 1]:
                    dp[i][j + 1], back[i][j + 1] = cur + c, (i, j, lab, c)
    ops = []
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj, lab, c = back[i][j]
        if lab:
            ops.append((lab, c))
        i, j = pi, pj
    ops.reverse()
    return Alignment(round(dp[n][m], 3), ops)


def explainable(al: Alignment, length: int) -> bool:
    """A candidate is 'explainable' when its difference from the reading is mostly known confusions:
    total cost within budget and at most one unexplained edit (none for short names)."""
    budget = 0.8 if length <= 5 else 1.3 if length <= 8 else 1.6
    max_unexpl = 0 if length <= 5 else 1
    return al.cost <= budget and al.unexplained <= max_unexpl
