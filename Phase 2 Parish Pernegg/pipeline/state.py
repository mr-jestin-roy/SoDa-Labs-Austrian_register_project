"""Status markers per half in SQLite (/mnt/pernegg/work/state.sqlite).

status: split -> ocr_done -> parsed -> decided -> written
        missing        (image or half not on disk; logged, re-checked on the next start)
        skipped        (single page _F when --skip-single)
        ocr_error / decide_error (gave up for this run; retried on the next start)
Only the asyncio main thread writes, so one connection is enough.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

ORDER = ["split", "ocr_done", "parsed", "decided", "written"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS halves (
  sig TEXT, label TEXT, side TEXT, seq INTEGER, image TEXT,
  status TEXT, flags_first TEXT, flags_final TEXT, retried INTEGER DEFAULT 0, retry_mode TEXT,
  finish_reason TEXT, completion_tokens INTEGER DEFAULT 0, ocr_s REAL,
  ocr_start REAL, ocr_end REAL, n_rows INTEGER, n_review INTEGER,
  page_type TEXT, page_type_p REAL, error TEXT, updated REAL,
  PRIMARY KEY (sig, label, side)
);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, ended REAL, args TEXT);
"""


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def register(self, sig: str, label: str, side: str, seq: int, image: str, status: str):
        """Insert a half if new; refresh image/seq; a 'missing'/'skipped' half whose file is now present
        goes back to 'split'."""
        row = self.get(sig, label, side)
        now = time.time()
        if row is None:
            self.db.execute("INSERT INTO halves (sig,label,side,seq,image,status,updated) VALUES (?,?,?,?,?,?,?)",
                            (sig, label, side, seq, image, status, now))
        else:
            new = row["status"]
            if status in ("missing", "skipped") and row["status"] in ("split", "missing", "skipped", "ocr_error"):
                new = status
            elif status == "split" and row["status"] in ("missing", "skipped"):
                new = "split"
            self.db.execute("UPDATE halves SET seq=?, image=?, status=?, updated=? WHERE sig=? AND label=? AND side=?",
                            (seq, image, new, now, sig, label, side))
        self.db.commit()

    def get(self, sig, label, side):
        return self.db.execute("SELECT * FROM halves WHERE sig=? AND label=? AND side=?", (sig, label, side)).fetchone()

    def update(self, sig, label, side, **kw):
        kw["updated"] = time.time()
        for k in ("flags_first", "flags_final"):
            if isinstance(kw.get(k), list):
                kw[k] = json.dumps(kw[k])
        cols = ", ".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE halves SET {cols} WHERE sig=? AND label=? AND side=?",
                        (*kw.values(), sig, label, side))
        self.db.commit()

    def rows(self, books: list[str] | None = None):
        q = "SELECT * FROM halves"
        if books:
            q += " WHERE sig IN (%s)" % ",".join("?" * len(books))
        return self.db.execute(q + " ORDER BY seq", books or []).fetchall()

    def start_run(self, args: dict) -> int:
        cur = self.db.execute("INSERT INTO runs (started, args) VALUES (?, ?)", (time.time(), json.dumps(args)))
        self.db.commit()
        return cur.lastrowid

    def end_run(self, run_id: int):
        self.db.execute("UPDATE runs SET ended=? WHERE id=?", (time.time(), run_id))
        self.db.commit()
