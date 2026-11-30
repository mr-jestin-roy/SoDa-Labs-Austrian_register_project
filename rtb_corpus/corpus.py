"""Read API over the RTB 1942 surname corpus (SQLite built by build.py).

    from rtb_corpus import RTBCorpus
    rtb = RTBCorpus()                         # newest data/rtb_surnames_v*.sqlite, or RTB_CORPUS env var
    rtb.lookup("Volkmer")                     # counts, canonical form, Kölner code
    rtb.freq("Volkmer", "Steiermark")         # count overall / in a region ('Steiermark', 'Austria', town name)
    rtb.provenance("Volkmer", 3)              # RTB records: volume, page, cell, town, text
    rtb.candidates("Wolkmer", k=5)            # handwriting-aware candidates with explanations
"""
from __future__ import annotations

import math
import os
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .confusions import Alignment, align, explainable
from .phonetics import koelner_phonetik

DATA = Path(__file__).resolve().parent / "data"

# ranking weights: similarity (confusion cost) dominates; frequency is a prior; Styria preferred
W_COST = 2.0
W_FREQ = 0.35
W_STYRIA = 0.8
W_KOELN = 0.4
PREFILTER_SCORE = 60      # rapidfuzz ratio cutoff for the candidate pool
PREFILTER_LIMIT = 250


@dataclass
class Candidate:
    name: str
    cost: float
    confusions: list[str]
    unexplained: int
    explainable: bool
    koeln_match: bool
    count: int
    styria_count: int
    austria_count: int
    score: float

    def reason(self) -> str:
        conf = ", ".join(self.confusions) or "identical"
        return (f"{conf} (cost {self.cost:.2f}); RTB 1942: {self.count} entries"
                f"{f', {self.styria_count} in Styria' if self.styria_count else ''}"
                f"{', same Kölner Phonetik code' if self.koeln_match else ''}")

    def to_dict(self) -> dict:
        return asdict(self)


def _default_path() -> Path:
    env = os.environ.get("RTB_CORPUS")
    if env:
        return Path(env)
    files = sorted(DATA.glob("rtb_surnames_v*.sqlite"))
    if not files:
        raise FileNotFoundError(f"no rtb_surnames_v*.sqlite in {DATA}; run rtb_corpus/build.py")
    return files[-1]


class RTBCorpus:
    def __init__(self, path: str | Path | None = None, min_count: int = 1):
        self.path = Path(path) if path else _default_path()
        self._local = threading.local()
        db = self._db()
        self.meta = {k: v for k, v in db.execute("SELECT key, value FROM meta")}
        rows = db.execute("SELECT name, count, styria_count, austria_count, koeln FROM surnames "
                          "WHERE is_canonical=1 AND count>=?", (min_count,)).fetchall()
        self._names = [r[0] for r in rows]
        self._lower = [n.lower() for n in self._names]
        self._stats = {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}
        self._koeln: dict[str, list[str]] = {}
        for n, (c, s, a, k) in self._stats.items():
            self._koeln.setdefault(k, []).append(n)
        for k in self._koeln:
            self._koeln[k].sort(key=lambda n: -self._stats[n][0])

    def _db(self) -> sqlite3.Connection:
        c = getattr(self._local, "db", None)
        if c is None:
            c = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            self._local.db = c
        return c

    # ── lookups ──────────────────────────────────────────────────────────────
    def lookup(self, name: str) -> dict | None:
        r = self._db().execute("SELECT name, canonical, raw_count, count, styria_count, austria_count, n_regions, "
                               "n_volumes, koeln FROM surnames WHERE name=?", (name,)).fetchone()
        if r is None:
            return None
        keys = ["name", "canonical", "raw_count", "count", "styria_count", "austria_count", "n_regions",
                "n_volumes", "koeln"]
        return dict(zip(keys, r))

    def freq(self, name: str, region: str | None = None) -> int:
        """Count of the (canonical) surname: overall, 'Steiermark'/'Styria', 'Austria', or one RTB town/region."""
        info = self.lookup(name)
        if not info:
            return 0
        if region is None:
            return info["count"]
        if region.lower() in ("steiermark", "styria"):
            return info["styria_count"]
        if region.lower() in ("austria", "ostmark"):
            return info["austria_count"]
        r = self._db().execute(
            "SELECT COALESCE(SUM(sr.count),0) FROM surname_regions sr JOIN regions g ON g.id=sr.region_id "
            "WHERE sr.name=? AND (g.region=? OR g.town=?)", (info["canonical"], region, region)).fetchone()
        return int(r[0])

    def provenance(self, name: str, n: int = 3, prefer_styria: bool = True) -> list[dict]:
        """Up to n RTB records for the surname (Styrian records first): enough to cite the entry."""
        info = self.lookup(name)
        canon = info["canonical"] if info else name
        rows = self._db().execute(
            "SELECT r.id, r.volume, r.page, r.block, r.cell, r.file_row, g.region, g.styria, r.surname, r.text "
            "FROM records r JOIN regions g ON g.id=r.region_id WHERE r.canonical=? "
            f"ORDER BY {'g.styria DESC, g.austria DESC,' if prefer_styria else ''} r.id LIMIT ?",
            (canon, n)).fetchall()
        keys = ["record_id", "volume", "page", "block", "cell", "file_row", "region", "styria", "surname", "text"]
        return [dict(zip(keys, r)) for r in rows]

    @staticmethod
    def cite(rec: dict) -> str:
        return (f"RTB 1942 vol {rec['volume']} p. {rec['page']} {rec['cell'] or ''} (row {rec['file_row']}, "
                f"record {rec['record_id']}): {rec['region']} – \"{rec['text'][:60]}\"")

    # ── candidates ───────────────────────────────────────────────────────────
    def candidates(self, reading: str, k: int = 5, only_explainable: bool = False) -> list[Candidate]:
        """RTB surnames that could have been written where OCR read `reading`, best first.
        Excludes the reading itself. Each candidate carries the confusions that explain it."""
        from rapidfuzz import fuzz, process
        r = (reading or "").strip()
        if len(r) < 2:
            return []
        rl = r.lower()
        pool = {self._names[i] for _, _, i in process.extract(
            rl, self._lower, scorer=fuzz.ratio, processor=None, score_cutoff=PREFILTER_SCORE,
            limit=PREFILTER_LIMIT)}
        kc = koelner_phonetik(r)
        pool.update(self._koeln.get(kc, [])[:150])
        out = []
        for name in pool:
            if name.lower() == rl:
                continue
            al: Alignment = align(name, r)
            if al.cost > 3.0:
                continue
            cnt, sty, aut, kcode = self._stats[name]
            ok = explainable(al, len(r))
            score = (-W_COST * al.cost + W_FREQ * math.log1p(cnt) + W_STYRIA * math.log1p(sty)
                     + (W_KOELN if kcode == kc else 0))
            out.append(Candidate(name, al.cost, al.labels, al.unexplained, ok, kcode == kc, cnt, sty, aut,
                                 round(score, 3)))
        if only_explainable:
            out = [c for c in out if c.explainable]
        out.sort(key=lambda c: (-c.explainable, -c.score))
        return out[:k]
