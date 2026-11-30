"""Polite, cached fetching and parsing for data.matricula-online.eu (Austria).

Every fetched page is cached under cache/ keyed by its URL, so reruns never
refetch. Requests go through one shared rate limiter (min gap between any two
requests across threads) with retries and backoff on errors.
"""
import hashlib
import re
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

BASE = "https://data.matricula-online.eu"
COUNTRY = "/de/oesterreich/"
HEADERS = {"User-Agent": "Mozilla/5.0 (research census of parish register metadata; SoDa Labs)"}
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"

_lock = threading.Lock()
_last = [0.0]
MIN_GAP = 0.5  # seconds between any two live requests (all threads together)
_session = threading.local()


def _sess():
    if not hasattr(_session, "s"):
        _session.s = requests.Session()
        _session.s.headers.update(HEADERS)
    return _session.s


def cache_path(url):
    p = urlsplit(url)
    key = (p.path.strip("/").replace("/", "__") or "root")
    if p.query:
        key += "__" + hashlib.sha1(p.query.encode()).hexdigest()[:10]
    return CACHE / f"{key}.html"


def fetch(url, retries=5):
    cp = cache_path(url)
    if cp.exists() and cp.stat().st_size > 0:
        return cp.read_text(encoding="utf-8")
    err = None
    for attempt in range(retries):
        with _lock:
            wait = _last[0] + MIN_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = _sess().get(url, timeout=60)
            if r.status_code == 404:
                raise FileNotFoundError(f"404 {url}")
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code} {url}")
            r.raise_for_status()
            CACHE.mkdir(exist_ok=True)
            tmp = cp.with_suffix(".part")
            tmp.write_text(r.text, encoding="utf-8")
            tmp.rename(cp)
            return r.text
        except FileNotFoundError:
            raise
        except Exception as e:  # network error, 5xx, 429
            err = e
            time.sleep(min(60, 5 * 2 ** attempt))
    raise err


def with_query(url, **params):
    p = urlsplit(url)
    q = dict(parse_qsl(p.query))
    q.update({k: str(v) for k, v in params.items() if v is not None})
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), ""))


# ---------- level 1: dioceses / archives ----------
def parse_country(html):
    s = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for a in s.select("a.list-group-item, a[href]"):
        href = a.get("href", "")
        m = re.match(r"^/de/oesterreich/([^/?#]+)/$", href)
        if not m or m.group(1) in seen:
            continue
        badge = a.find("span", class_="badge")
        name = a.get_text(" ", strip=True)
        count = None
        if badge:
            bt = badge.get_text(strip=True)
            name = name.replace(bt, "", 1).strip()
            count = int(bt) if bt.isdigit() else None
        if not name:
            continue
        seen.add(m.group(1))
        out.append({"slug": m.group(1), "name": name, "listed_parish_count": count, "url": BASE + href})
    return out


# ---------- level 2: parishes ----------
def parse_region(html, slug):
    s = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for a in s.select("a[href]"):
        href = a.get("href", "")
        m = re.match(rf"^/de/oesterreich/{re.escape(slug)}/([^/?#]+)/$", href)
        if not m or m.group(1) in seen:
            continue
        badge = a.find("span", class_="badge")
        name = a.get_text(" ", strip=True)
        if badge:
            name = name.replace(badge.get_text(strip=True), "", 1).strip()
        if not name:
            continue
        seen.add(m.group(1))
        out.append({"slug": m.group(1), "name": name, "url": BASE + href})
    return out


def page_links(html, url):
    s = BeautifulSoup(html, "html.parser")
    pages = set()
    for a in s.select(".pagination a[href]"):
        m = re.search(r"[?&]page=(\d+)", a["href"])
        if m:
            pages.add(int(m.group(1)))
    return max(pages) if pages else 1


# ---------- level 3: books of a parish ----------
_MONTHS = {m: i for i, m in enumerate(
    ["januar", "februar", "märz", "april", "mai", "juni", "juli", "august",
     "september", "oktober", "november", "dezember"], 1)}


def parse_de_date(t):
    t = (t or "").strip()
    m = re.match(r"(\d{1,2})\.\s*([A-Za-zÄÖÜäöü]+)\s+(\d{3,4})", t)
    if m and m.group(2).lower() in _MONTHS:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"(\d{4})", t)
    return m.group(1) if m else ""


def parse_books(html, parish_path, include_no_images=False):
    """Rows of the parish register table. parish_path like /de/oesterreich/graz-seckau/pernegg/.
    Books without images on Matricula have no viewer link; they are skipped unless include_no_images."""
    s = BeautifulSoup(html, "html.parser")
    table = s.find("table")
    if table is None:
        return []
    details = {tr.get("id"): tr for tr in table.select("tr.collapse[id]")}
    books = []
    for tr in table.select("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 4:
            continue
        link = tds[0].find("a", href=re.compile(r"^/de/oesterreich/"))
        tog = tds[0].find("a", attrs={"data-toggle": "collapse"})
        if not link and not (include_no_images and tog):
            continue
        href = link["href"] if link else ""
        b = {
            "book_path": href,
            "book_url": BASE + href if href else "",
            "has_images": bool(link),
            "detail_id": (tog.get("href") or "").lstrip("#") if tog else "",
            "signature": tds[1].get_text(" ", strip=True),
            "name": re.sub(r"\s+", " ", tds[2].get_text(" ", strip=True)),
            "date_label": tds[3].get_text(" ", strip=True),
            "register_type": "", "date_start": "", "date_end": "", "description": "",
        }
        det = details.get(tog["href"].lstrip("#")) if tog and tog.get("href") else None
        if det is not None:
            for dt in det.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                k, v = dt.get_text(strip=True), dd.get_text(" ", strip=True) if dd else ""
                if k == "Matrikeltyp":
                    b["register_type"] = v
                elif k == "Beginn Datumsbereich":
                    b["date_start"] = parse_de_date(v)
                elif k == "Ende Datumsbereich":
                    b["date_end"] = parse_de_date(v)
                elif k == "Inhalt":
                    b["description"] = re.sub(r"\s+", " ", v)[:500]
        books.append(b)
    return books


def year_of(d):
    m = re.match(r"(\d{4})", d or "")
    return int(m.group(1)) if m else None


def label_years(label):
    ys = [int(y) for y in re.findall(r"\d{4}", label or "")]
    return (min(ys), max(ys)) if ys else (None, None)
