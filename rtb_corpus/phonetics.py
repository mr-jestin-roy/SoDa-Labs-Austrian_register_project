"""Kölner Phonetik (Postel 1969): German phonetic code, so 'Meier', 'Mayer', 'Maier' -> '67'."""
from __future__ import annotations

_FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "s"})


def koelner_phonetik(word: str) -> str:
    w = "".join(ch for ch in (word or "").lower().translate(_FOLD) if "a" <= ch <= "z")
    if not w:
        return ""
    codes = []
    n = len(w)
    for i, ch in enumerate(w):
        prev = w[i - 1] if i > 0 else ""
        nxt = w[i + 1] if i + 1 < n else ""
        if ch in "aeijouy":
            c = "0"
        elif ch == "h":
            c = ""
        elif ch == "b":
            c = "1"
        elif ch == "p":
            c = "3" if nxt == "h" else "1"
        elif ch in "dt":
            c = "8" if nxt in ("c", "s", "z") and nxt else "2"
        elif ch in "fvw":
            c = "3"
        elif ch in "gkq":
            c = "4"
        elif ch == "c":
            if i == 0:
                c = "4" if nxt in tuple("ahkloqrux") and nxt else "8"
            elif prev in ("s", "z"):
                c = "8"
            else:
                c = "4" if nxt in tuple("ahkoqux") and nxt else "8"
        elif ch == "x":
            c = "8" if prev in ("c", "k", "q") else "48"
        elif ch == "l":
            c = "5"
        elif ch in "mn":
            c = "6"
        elif ch == "r":
            c = "7"
        elif ch in "sz":
            c = "8"
        else:
            c = ""
        codes.append(c)
    raw = "".join(codes)
    out = []
    for c in raw:
        if not out or out[-1] != c:
            out.append(c)
    s = "".join(out)
    return s[0] + s[1:].replace("0", "") if s else ""
