"""Paths, book list and serving/request settings for the Pernegg OCR + decision pipeline.

Settings follow the Pernegg Run Poster (Chandra OCR 2 on vLLM, 16 in flight, max_tokens 4096,
temperature 0.1, one retry with repetition_penalty 1.05 and a forced table tag) and the
Pipeline Poster (8 CPU parse workers, 8 decider requests in flight).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent

# ── roots on the VM (override with --root or PERNEGG_ROOT) ──────────────────────
DEFAULT_ROOT = Path(os.environ.get("PERNEGG_ROOT", "/mnt/pernegg"))
RAW_PREFIX = "oesterreich_graz-seckau_Pernegg_"

# ── books, in run order: the 6 non-index books first, the 3 index books after (separate run) ──
NON_INDEX_BOOKS = ["8708", "12276", "6346-TB-09", "11197", "12287", "8758"]
INDEX_BOOKS = ["8762", "8766", "8769"]
ALL_BOOKS = NON_INDEX_BOOKS + INDEX_BOOKS


PAGE_TYPE_CATEGORIES = {"baptism", "marriage", "death", "index"}


@dataclass(frozen=True)
class BookInfo:
    sig: str
    kind: str          # Taufbuch / Trauungsbuch / Sterbebuch / Taufindex / ... (or CSV register_type)
    volume: str
    start: int
    end: int
    parish: str = "Pernegg an der Mur"     # used in decider prompts and for the RTB town bonus
    name: str = ""                          # book_name from books_1900_1938.csv
    category: str = ""                      # CSV category: baptism/marriage/death/index/combined/other
    index: bool = False

    @property
    def expected_type(self) -> str:
        if self.category:
            return self.category if self.category in PAGE_TYPE_CATEGORIES else "other"
        k = self.kind.lower()
        if "index" in k:
            return "index"
        if k.startswith("tauf"):
            return "baptism"
        if k.startswith("trau"):
            return "marriage"
        if k.startswith("sterb"):
            return "death"
        return "other"

    @property
    def is_index(self) -> bool:
        return self.index or self.expected_type == "index"

    @property
    def title(self) -> str:
        if self.name:
            return f"{self.sig} {self.name}"
        vol = f" {int(self.volume)}" if self.volume.isdigit() else ""
        return f"{self.sig} {self.kind}{vol} ({self.start}–{self.end})"


# Fallback when the raw manifest is not readable (values from the manifests' Matricula URLs).
BOOK_FALLBACK = {
    "8708": BookInfo("8708", "Taufbuch", "07", 1882, 1900),
    "12276": BookInfo("12276", "Taufbuch", "08", 1901, 1924),
    "6346-TB-09": BookInfo("6346-TB-09", "Taufbuch", "09", 1925, 1938),
    "11197": BookInfo("11197", "Trauungsbuch", "06", 1886, 1921),
    "12287": BookInfo("12287", "Trauungsbuch", "07", 1921, 1938),
    "8758": BookInfo("8758", "Sterbebuch", "06", 1894, 1938),
    "8762": BookInfo("8762", "Taufindex", "", 1892, 1938),
    "8766": BookInfo("8766", "Trauungsindex", "", 1892, 1938),
    "8769": BookInfo("8769", "Sterbeindex", "", 1892, 1938),
}

_URL_RE = re.compile(r"/\d+/(?P<kind>[A-Za-zäöü]+)/(?:(?P<vol>\d+)/)?(?P<y0>\d{4})-(?P<y1>\d{4})/")


def book_info_from_url(sig: str, url: str) -> BookInfo | None:
    m = _URL_RE.search(url or "")
    if not m:
        return None
    return BookInfo(sig, m["kind"], m["vol"] or "", int(m["y0"]), int(m["y1"]))


# ── servers ───────────────────────────────────────────────────────────────────
CHANDRA_URL = os.environ.get("CHANDRA_URL", "http://127.0.0.1:8010/v1")
CHANDRA_MODEL = os.environ.get("CHANDRA_MODEL", "chandra")
DECIDER_URL = os.environ.get("DECIDER_URL", "http://127.0.0.1:8020")

OCR_CONCURRENCY = 12          # client limit (--concurrency); the server allows 16 (--max-num-seqs)
OCR_MAX_TOKENS = 4096
OCR_TEMPERATURE = 0.1
RETRY_REPETITION_PENALTY = 1.05
RETRY_PREFIX = "<table"       # forced start of the retry answer (continue_final_message)
OCR_TIMEOUT_S = 900
OCR_HTTP_ATTEMPTS = 3         # connection/5xx errors only; bad outputs get exactly one retry

CPU_WORKERS = 8
DECIDER_CONCURRENCY = 8
DECIDER_MAX_ITEMS = 64        # decider_server.py MAX_ITEMS
DECIDER_TIMEOUT_S = 600

FILLER_THRESHOLD = 0.5        # p_filler > 0.5 -> review

# ── Chandra prompt ────────────────────────────────────────────────────────────
# Chandra's own "ocr_layout" prompt (chandra-ocr 0.3.0, chandra/prompts.py). Taken from the installed
# package if present, else from the vendored copy chandra_prompts.py. The Phase 1 prompt
# (fast_chandra_ocr.py) is kept as an alternative: --prompt phase1.
PHASE1_PROMPT = (
    "Transcribe this table from the Austrian Parish Records (Pfarramt Pernegg a.d Mur). "
    "Use layout detection to identify the grid. "
    "Output ONLY valid HTML code with <table> tags. Do not wrap in markdown."
)


def chandra_prompt(choice: str = "ocr_layout") -> tuple[str, str]:
    """Return (prompt, source). choice: ocr_layout | ocr | phase1 | path to a text file."""
    if choice == "phase1":
        return PHASE1_PROMPT, "fast_chandra_ocr.py CUSTOM_PROMPT"
    if choice in ("ocr_layout", "ocr"):
        try:  # pragma: no cover - only when the chandra package is installed
            from chandra.prompts import PROMPT_MAPPING  # type: ignore
            return PROMPT_MAPPING[choice], f"chandra.prompts PROMPT_MAPPING[{choice!r}]"
        except Exception:
            import chandra_prompts
            return chandra_prompts.PROMPT_MAPPING[choice], f"chandra_prompts.py (chandra-ocr 0.3.0) {choice}"
    return Path(choice).read_text(encoding="utf-8").strip(), f"file:{choice}"


# ── RTB lexicon ───────────────────────────────────────────────────────────────
_REPO_ARTIFACTS = PIPELINE_DIR.parent.parent / "Core AI Paper Implementations" / "lexicon_guided_htr" / "artifacts"


def lexicon_dir(override: str | None = None) -> Path:
    for cand in filter(None, [override, os.environ.get("PERNEGG_LEXICON_DIR"),
                              str(PIPELINE_DIR / "data"), str(_REPO_ARTIFACTS)]):
        p = Path(cand)
        if (p / "lexicon.json").exists() or (p / "lexicon.json.gz").exists():
            return p
    raise FileNotFoundError("lexicon.json not found: copy it to pipeline/data/ or pass --lexicon-dir")


REGION_STATE = "Steiermark"     # all Graz-Seckau parishes are in Styria

# ── Graz-Seckau parish mode (--parish <slug>) ─────────────────────────────────
MATRICULA_ROOT = Path(os.environ.get("MATRICULA_ROOT", "/mnt/matricula"))
DIOCESE = "graz-seckau"
BOOKS_CSV_CANDIDATES = [PIPELINE_DIR / "data" / "books_1900_1938.csv",
                        PIPELINE_DIR.parent.parent / "Parish Graph Dashboard" / "books_1900_1938.csv"]


def books_csv(override: str | None = None) -> Path:
    for p in filter(None, [override, *BOOKS_CSV_CANDIDATES]):
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError("books_1900_1938.csv not found: copy it to pipeline/data/ or pass --books-csv")


def load_parish_books(csv_path: Path, parish_slug: str, collection: str = DIOCESE) -> dict[str, BookInfo]:
    """{archival_id: BookInfo} for one parish, non-index books first, each group in CSV order.
    Archival IDs are only unique within a parish, so always filter by parish first."""
    import csv
    rows = [r for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8"))
            if r["parish_slug"] == parish_slug and r["collection_slug"] == collection]
    out: dict[str, BookInfo] = {}
    for r in sorted(rows, key=lambda r: r["index_flag"] == "index"):
        def year(v, default):
            m = re.match(r"(\d{4})", v or "")
            return int(m.group(1)) if m else default
        vol = re.search(r"\b(\d+)\b", re.sub(r"\d{4}", "", r["book_name"]))
        out[r["archival_id"]] = BookInfo(
            sig=r["archival_id"], kind=r["register_type"], volume=vol.group(1) if vol else "",
            start=year(r["date_start"], 1800), end=year(r["date_end"], 1938), parish=r["parish_name"],
            name=r["book_name"], category=r["category"], index=r["index_flag"] == "index")
    return out


def read_download_status(path: Path | None = None) -> dict[tuple[str, str], dict]:
    """{(parish_slug, archival_id): row} from /mnt/matricula/graz-seckau/download_status.csv."""
    import csv
    path = path or MATRICULA_ROOT / DIOCESE / "download_status.csv"
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["parish_slug"], r["archival_id"]): r for r in csv.DictReader(fh)}


@dataclass
class Paths:
    root: Path
    raw_root: Path | None = None       # parish mode: /mnt/matricula/graz-seckau/raw/<slug>
    raw_prefix: str = RAW_PREFIX       # Pernegg mode: raw/oesterreich_graz-seckau_Pernegg_<sig>

    def raw_book(self, sig: str) -> Path:
        if self.raw_root is not None:
            return self.raw_root / sig
        return self.raw / f"{self.raw_prefix}{sig}"

    @classmethod
    def for_parish(cls, slug: str, root: Path | None = None) -> "Paths":
        base = MATRICULA_ROOT / DIOCESE
        return cls(root=root or base / slug, raw_root=base / "raw" / slug)

    @property
    def raw(self) -> Path: return self.root / "raw"
    @property
    def halves(self) -> Path: return self.root / "halves"
    @property
    def work(self) -> Path: return self.root / "work"
    @property
    def out(self) -> Path: return self.root / "out"
    @property
    def db(self) -> Path: return self.work / "state.sqlite"
    @property
    def html(self) -> Path: return self.out / "html"
    @property
    def xlsx(self) -> Path: return self.out / "xlsx"
    @property
    def review(self) -> Path: return self.out / "review"

    def stage_dir(self, stage: str) -> Path:   # ocr / parsed / decided JSON sidecars
        return self.work / stage
