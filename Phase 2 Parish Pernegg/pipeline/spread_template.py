"""Fixed column template per register type, and the mapping of each half's Chandra columns onto it.

The templates follow the printed form headers of the Graz-Seckau registers (cf. the January per-page
transcriptions in "Pernegg Parish yearbook xlsx/"). Chandra's header row is often shifted against
the data under it, so the mapping uses, per half:
  1. header anchors   (the "Ort" column, the "Namen" column)
  2. content anchors  (the priest column, the age column)
  3. plain position   within the anchored block
A source column that cannot be placed goes to the side's "unmapped" column, with its header.
Nothing is edited: cells are only moved into template columns.
"""
from __future__ import annotations

import re
from collections import Counter

UNMAPPED = "unmapped"

_SEX = [f"{live} geboren – {leg} {sex}" for live in ("lebend", "tot")
        for leg in ("ehelich", "unehelich") for sex in ("männlich", "weiblich")]
_REL = ["katholisch", "protestantisch", "griechisch", "jüdisch"]

BAP_L = ["Post-Nr.", "Geburt (Monat u. Tag)", "Taufe (Monat u. Tag)", "Ort", "Haus-Nr.",
         "Namen des Kindes"] + _SEX + [f"Religion – {r}" for r in _REL]
BAP_R = ["Vater", "Mutter", "Pathen (Namen u. Stand)", "Täufer", "Hebamme"]
MAR_L = ["Post-Nr.", "Datum (Jahr, Monat u. Tag)", "Bräutigam – Ort", "Bräutigam – Haus-Nr.",
         "Bräutigam – Namen", "Bräutigam – katholisch", "Bräutigam – protestantisch",
         "Bräutigam – griechisch", "Bräutigam – Altersjahre", "Bräutigam – unverheiratet",
         "Bräutigam – Witwer"]
MAR_R = ["Braut – Namen", "Braut – katholisch", "Braut – protestantisch", "Braut – griechisch",
         "Braut – Altersjahre", "Braut – unverheiratet", "Braut – Witwe", "Beistände", "Priester"]
DEATH = ["Post-Nr.", "gestorben", "begraben", "Ort", "Haus-Nr.", "Name des Gestorbenen",
         "katholisch", "Geschlecht – männlich", "Geschlecht – weiblich", "Lebensjahre", "Versehen",
         "Krankheit und Todesart", "Von wem eingesegnet"]
# Older death form (e.g. Roethelstein 1808-1900): no Post-Nr., no officiant column.
DEATH_OLD = ["Zeit des Sterbens", "Ort", "Hausnummer", "Name des Gestorbenen", "Religion – katholisch",
             "Religion – protestantisch", "Geschlecht – männlich", "Geschlecht – weiblich", "Lebensjahre",
             "Krankheit und Todesart"]
# Older marriage form (e.g. St. Dionysen 1857-1917): no Post-Nr., no Greek-religion column, two
# witness columns.
MAR_OLD_L = ["Datum (Jahr, Monat u. Tag)", "Bräutigam – Ort", "Bräutigam – Haus-Nr.", "Bräutigam – Namen",
             "Bräutigam – katholisch", "Bräutigam – protestantisch", "Bräutigam – Altersjahre",
             "Bräutigam – unverheiratet", "Bräutigam – Witwer"]
MAR_OLD_R = ["Braut – Namen", "Braut – katholisch", "Braut – protestantisch", "Braut – Altersjahre",
             "Braut – unverheiratet", "Braut – Witwe", "Beistände – Namen und Stand", "Beistände 2. Spalte (oft Priester)",
             "Priester"]
# Intermediate death form (e.g. Breitenau 1847-1911): burial date and officiant, no Post-Nr.
DEATH_MID = ["Zeit des Sterbens", "Zeit des Begräbnisses", "Ort", "Haus-Nr.", "Name des Gestorbenen",
             "Religion – katholisch", "Religion – protestantisch", "Geschlecht – männlich",
             "Geschlecht – weiblich", "Lebensjahre", "Krankheit und Todesart", "Fungierender Priester"]
INDEX = ["Register", "Name", "Datum", "Seite"]

TEMPLATES = {
    "baptism": {"L": BAP_L, "R": BAP_R},
    "marriage": {"L": MAR_L, "R": MAR_R},
    "death": {"L": DEATH, "R": DEATH},
    "death_old": {"L": DEATH_OLD, "R": DEATH_OLD},
    "marriage_old": {"L": MAR_OLD_L, "R": MAR_OLD_R},
    "death_mid": {"L": DEATH_MID, "R": DEATH_MID},
    "index": {"L": INDEX, "R": INDEX},
    "other": {"L": [], "R": []},
}
SURNAME_COLUMNS = {
    "baptism": ["Namen des Kindes", "Vater", "Mutter", "Pathen (Namen u. Stand)", "Täufer", "Hebamme"],
    "marriage": ["Bräutigam – Namen", "Braut – Namen", "Beistände", "Priester"],
    "death": ["Name des Gestorbenen"],
    "death_old": ["Name des Gestorbenen"],
    "marriage_old": ["Bräutigam – Namen", "Braut – Namen", "Beistände – Namen und Stand",
                     "Beistände 2. Spalte (oft Priester)", "Priester"],
    "death_mid": ["Name des Gestorbenen", "Fungierender Priester"],
    "index": ["Name"],
    "other": [],
}
DATE_COLUMNS = {"baptism": ["Geburt (Monat u. Tag)", "Taufe (Monat u. Tag)"],
                "marriage": ["Datum (Jahr, Monat u. Tag)"],
                "death": ["gestorben", "begraben"],
                "death_old": ["Zeit des Sterbens"],
                "death_mid": ["Zeit des Sterbens", "Zeit des Begräbnisses"],
                "marriage_old": ["Datum (Jahr, Monat u. Tag)"]}

PRIEST_RE = re.compile(r"Pfarr|Pfr|Pfar|Kaplan|Caplan|Cooper|Coop|Koop|Propst|Vikar|Priester|Kropf|Krops")
CAUSE_RE = re.compile(r"entz|schw|tubercul|Lung|Herz|Schlag|krebs|Fraisen|catar|krampf|sucht", re.I)
DATEISH_RE = re.compile(r"^\W*\d{1,2}\s*[./]\s*([IVX]+|\d{1,2})(?!\d)")
AGE_RE = re.compile(r"^\s*\d{2,3}(?!\d)(?!\.\s*\d)")


def segs(h: str) -> list[str]:
    """Header segments, lower case, with Chandra's letter spacing ("B r a u t") removed."""
    out = []
    for part in str(h).split("/"):
        p = part.strip()
        if re.fullmatch(r"(?:\S ){2,}\S", p):
            p = p.replace(" ", "")
        out.append(p.lower())
    return out


def _find(header, pred):
    return next((j for j, h in enumerate(header) if pred(segs(h))), None)


def _anchor(rows, n, rx, first):
    """Column (>= first) holding most cells that match rx, if at least one does."""
    c = Counter()
    for r in rows:
        for j in range(first, min(n, len(r))):
            if r[j] is not None and rx.search(str(r[j])):
                c[j] += 1
    return c.most_common(1)[0][0] if c else None


def _age_column(rows, lo, hi):
    c, filled = Counter(), Counter()
    for r in rows:
        for j in range(lo, min(hi, len(r))):
            v = str(r[j]).strip() if r[j] is not None else ""
            if v:
                filled[j] += 1
                c[j] += bool(AGE_RE.match(v))
    good = [j for j in c if c[j] and c[j] >= 0.4 * filled[j]]
    return max(good, key=lambda j: c[j]) if good else None


def _put(m, j, template, i):
    if 0 <= j < len(m) and 0 <= i < len(template) and m[j] is None:
        m[j] = template[i]


def _person_block(m, tpl, rows, name_j, first_rel, end, header):
    """Namen | religion... | age | unverheiratet | Witwe(r) starting at template index first_rel."""
    n = len(m)
    _put(m, name_j, tpl, first_rel - 1)
    a = _age_column(rows, name_j + 1, min(end, name_j + 7))
    if a is None:
        a = next((j for j in range(name_j + 1, min(end, n)) if re.search(r"alter|jahre", segs(header[j])[-1])),
                 None)
    age_i = first_rel + 3
    if a is None:
        for k in range(1, 7):
            if name_j + k < end:
                _put(m, name_j + k, tpl, first_rel - 1 + k)
        return
    _put(m, a, tpl, age_i)
    rel = list(range(name_j + 1, a))
    for k, j in enumerate(rel[:3]):
        _put(m, j, tpl, first_rel + k)
    for k, j in enumerate(range(a + 1, min(end, a + 3))):
        _put(m, j, tpl, age_i + 1 + k)


def _map_baptism_l(header, rows, notes):
    n = len(header)
    m = [None] * n
    ort = _find(header, lambda s: s[0] == "ort")
    if ort is None:
        ort = 3 if n >= 18 else None
        if ort is None:
            notes.append("no Ort column found")
            return m
    _put(m, 0, BAP_L, 0)
    if ort >= 3:
        _put(m, ort - 2, BAP_L, 1)
        _put(m, ort - 1, BAP_L, 2)
    elif ort == 2:
        _put(m, 1, BAP_L, 1)
    _put(m, ort, BAP_L, 3)
    _put(m, ort + 1, BAP_L, 4)
    _put(m, ort + 2, BAP_L, 5)
    rest = list(range(ort + 3, n))
    if ort == 3 and n in (18, 19):  # the full printed form: 8 sex flags + 4 religion
        for k, j in enumerate(rest[:12]):
            _put(m, j, BAP_L, 6 + k)
        return m
    for j in rest:  # other widths: only unambiguous header words
        s = segs(header[j])
        txt = " ".join(s)
        rel = next((i for i, w in enumerate(("kath", "protest", "griech", "disch")) if w in s[-1]), None)
        if rel is not None:
            _put(m, j, BAP_L, 14 + rel)
            continue
        live = 0 if "lebend" in txt else 1 if re.search(r"tod|tot", txt) else None
        leg = 1 if re.search(r"uneh|unehl", txt) else 0 if re.search(r"ehl|ehel", txt) else None
        sex = 0 if "männlich" in s[-1] else 1 if "weiblich" in s[-1] else None
        if None not in (live, leg, sex):
            _put(m, j, BAP_L, 6 + live * 4 + leg * 2 + sex)
    return m


def _map_baptism_r(header, rows, notes):
    n = len(header)
    m = [None] * n
    p = _anchor(rows, n, PRIEST_RE, 3)
    fill = [sum(1 for r in rows if j < len(r) and r[j] not in (None, "")) for j in range(n)]
    split = p is None and n == 6 and re.match(r"t[äa]u", segs(header[4])[-1]) is not None \
        and fill[3] < 0.5 * fill[4]
    if (p == 4 or split) and n >= 6:  # Chandra split "Namen und Stand" into two columns
        for j, i in zip(range(6), (0, 1, 2, 2, 3, 4)):
            if j < n:
                m[j] = BAP_R[i]
        notes.append("Pathen split over two source columns")
        return m
    if p is None:
        t = _find(header, lambda s: re.match(r"t[äa]u", s[-1]) is not None)
        if t == 4:
            notes.append("no priest found in cells; header position used")
    for j in range(min(n, 5)):
        m[j] = BAP_R[j]
    return m


def _map_marriage_l(header, rows, notes):
    n = len(header)
    m = [None] * n
    name = _find(header, lambda s: re.fullmatch(r"n ?a ?m ?e ?n?\.?|nahmen", s[-1]) is not None)
    if name is None:
        name = 4 if n >= 11 else None
        if name is None:
            notes.append("no Namen column found")
            return m
    _put(m, 0, MAR_L, 0)
    ort = _find(header, lambda s: re.sub(r"\s", "", s[-1]) == "ort")
    ort = name - 2 if ort is None else ort
    if ort >= 2:
        _put(m, ort - 1, MAR_L, 1)
    elif ort == 1:
        m[0] = MAR_L[1]
    _put(m, ort, MAR_L, 2)
    if ort + 1 < name:
        _put(m, ort + 1, MAR_L, 3)
    _person_block(m, MAR_L, rows, name, 5, n, header)
    return m


def _map_marriage_r(header, rows, notes):
    n = len(header)
    m = [None] * n
    p = _anchor(rows, n, PRIEST_RE, max(1, n - 4))
    if p is None:
        p = _find(header, lambda s: s[-1].replace(" ", "").startswith("priester"))
    end = n if p is None else p - 1
    if p is not None:
        _put(m, p, MAR_R, 8)
        _put(m, p - 1, MAR_R, 7)
        if p != 8:
            notes.append(f"Priester found in source column {p + 1} of {n}")
    _person_block(m, MAR_R, rows, 0, 1, end, header)
    return m


def _map_death(header, rows, notes):
    n = len(header)
    m = [None] * n
    ort = _find(header, lambda s: s[0] == "ort")
    ort = 3 if ort is None else ort
    off = ort - 3  # columns before Ort: Post-Nr., gestorben, begraben
    if off == 0:
        for j in range(min(n, 13)):
            m[j] = DEATH[j]
    else:
        _put(m, 0, DEATH, 0)
        for j in range(1, ort):
            _put(m, j, DEATH, j)
        for i in range(3, 13):
            _put(m, i + off, DEATH, i)
        notes.append("columns before Ort differ from the printed form")
    p = _anchor(rows, n, PRIEST_RE, max(0, n - 3))
    c = _anchor(rows, n, CAUSE_RE, max(0, n - 4))
    tail_empty = sum(1 for r in rows if len(r) == n and r[-1] not in (None, "")) < 0.35 * max(1, len(rows))
    if n == 13 + off and tail_empty and p != 12 + off and (p == 11 + off or c == 10 + off):
        # one flag column missing in Chandra's grid: the tail sits one column left of its header
        for j in range(8 + off, n):
            m[j] = None
        for j, i in zip(range(8 + off, 12 + off), (9, 10, 11, 12)):
            m[j] = DEATH[i]
        notes.append("tail shifted one column left (priest / cause-of-death anchor); sex column may be male or female")
    return m


_DEATH_OLD_WORDS = (r"zeit", r"^d ?o?r ?t|^ort", r"nummer", r"n ?a ?h? ?m ?e", r"katholisch", r"protest",
                    r"männlich", r"weiblich", r"lebens", r"krankheit")


def is_death_old(header: list[str]) -> bool:
    return any("zeit des sterbens" in segs(h)[0] for h in header[:3])


def _map_death_old(header, notes):
    """This form's headers are stable: map by header word; sex / religion words are the last segment."""
    m = [None] * len(header)
    for j, h in enumerate(header):
        last = segs(h)[-1]
        for i, rx in enumerate(_DEATH_OLD_WORDS):
            if DEATH_OLD[i] not in m and re.search(rx, last):
                m[j] = DEATH_OLD[i]
                break
    if len(header) == 10:  # full grid: position is as reliable as the header word
        m = [t or DEATH_OLD[j] if DEATH_OLD[j] not in m else t for j, t in enumerate(m)]
    return m


def is_marriage_old(header: list[str]) -> bool | None:
    """True / False for a left-page marriage header, None when it says nothing (right pages)."""
    s = [segs(h) for h in header]
    if not any(x[-1].replace(" ", "") in ("ort", "drt") for x in s):
        return None
    flat = " ".join(" ".join(x) for x in s)
    return s[0][0].replace(" ", "") == "jahr" and "post" not in flat and "griech" not in flat


def _map_marriage_old(side, header, rows, notes):
    """Anchored on the name column (left) / on the last three columns (right)."""
    n = len(header)
    m = [None] * n
    tpl = MAR_OLD_L if side == "L" else MAR_OLD_R
    if n == 9:
        return list(tpl)
    words = [segs(h)[-1].replace(" ", "") for h in header]
    pats = ((r"jahr|datum", r"^(ort|drt)", r"haus|nr", r"^na[mh]", r"kath", r"protest", r"alter|jahre",
             r"unver", r"witw|wittw") if side == "L" else
            (r"na[mh]en?$", r"kath", r"protest", r"alter|jahre", r"unver", r"witw|wittw", r"undstand", r"^beist|undstand",
             r"priest"))
    for j, w in enumerate(words):
        for i, rx in enumerate(pats):
            if rx and tpl[i] not in m and re.search(rx, w):
                m[j] = tpl[i]
                break
    notes.append(f"{n} columns instead of 9; mapped by header words only")
    return m


def is_death_mid(header: list[str]) -> bool:
    flat = " ".join(" ".join(segs(h)) for h in header)
    return "zeit des" in flat and ("begräb" in flat or "fung" in flat)


_DEATH_MID_WORDS = (r"sterb", r"begr", r"^o ?r ?t\b|^d ?r ?t\b", r"nr|nummer", r"name|nahme", r"kathol",
                    r"protest", r"männl", r"weibl", r"lebens", r"krankheit", r"fung|priest|pfarre")


def _map_death_mid(header, notes):
    n = len(header)
    if n == len(DEATH_MID):
        return list(DEATH_MID)
    m = [None] * n
    for j, h in enumerate(header):
        s = segs(h)
        for i, rx in enumerate(_DEATH_MID_WORDS):
            text = s[0] if i in (2, 3, 4) else s[-1]
            if DEATH_MID[i] not in m and re.search(rx, text):
                m[j] = DEATH_MID[i]
                break
    notes.append(f"{n} columns instead of {len(DEATH_MID)}; mapped by header words only")
    return m


def map_half(rtype: str, side: str, header: list[str], rows: list[list]):
    """(target column or None per source column, notes). rows = list of cell lists."""
    notes: list[str] = []
    if header[:2] == ["block", "text"]:
        return [None] * len(header), ["no table (text blocks)"]
    if rtype == "baptism":
        m = (_map_baptism_l if side == "L" else _map_baptism_r)(header, rows, notes)
    elif rtype == "marriage":
        m = (_map_marriage_l if side == "L" else _map_marriage_r)(header, rows, notes)
    elif rtype == "death":
        m = _map_death(header, rows, notes)
    elif rtype == "marriage_old":
        m = _map_marriage_old(side, header, rows, notes)
    elif rtype == "death_mid":
        m = _map_death_mid(header, notes)
    elif rtype == "death_old":
        m = _map_death_old(header, notes)
    else:
        m = [None] * len(header)
    return m, notes


def index_pairs(header: list[str], rows: list[list]):
    """For an index half: [(name col, date col or None, page col or None, register)], unused cols."""
    n = len(header)

    def kind(j):
        v = [str(r[j]).strip() for r in rows if j < len(r) and r[j] is not None and str(r[j]).strip()]
        h = segs(header[j])[-1]
        hdr_page = re.match(r"(pag|pax|p\b|p\.|seite|f\.|fol|j\.|tsk|\S{0,2}ag\b)", h) is not None
        hdr_date = re.match(r"(dat|zeit|tag)", h) is not None
        if not v:
            return "date" if hdr_date else "page" if hdr_page else "name"
        date = sum(DATEISH_RE.match(x) is not None for x in v) / len(v)
        num = sum(re.fullmatch(r"[\d\s./,-]{1,10}", x) is not None for x in v) / len(v)
        if date >= 0.5:
            return "date"
        if num >= 0.6 or ((hdr_page or hdr_date) and num >= 0.3):
            return "date" if hdr_date else "page"
        return "name"

    kinds = [kind(k) for k in range(n)]
    pairs, j = [], 0
    while j < n:
        if kinds[j] != "name":
            j += 1
            continue
        tail = []
        k = j + 1
        while k < n and kinds[k] != "name" and len(tail) < 2:
            tail.append(k)
            k += 1
        date = page = None
        if len(tail) == 2:
            date, page = tail
        elif tail:
            date, page = (tail[0], None) if kinds[tail[0]] == "date" else (None, tail[0])
        reg = re.sub(r"\s*\(\d+\)$", "", str(header[j])).rstrip(":")
        pairs.append((j, date, page, None if re.fullmatch(r"col\d+", reg) else reg))
        j = k
    used = {c for p in pairs for c in p[:3] if c is not None}
    return pairs, [k for k in range(n) if k not in used]
