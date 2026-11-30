#!/usr/bin/env python3
"""Split one downloaded Matricula book into left/right halves for OCR.

Same method as Phase 2 Parish Pernegg/split_halves.py (and Phase 1 smart_split_lossless.py): cut at the
horizontal midline, no resizing, JPEG quality 100 with 4:4:4 chroma. Images that are not spreads
(width < height, e.g. covers) are copied unchanged as <label>_F.jpg. Writes <out>/split_manifest.csv
(label, side, width, height, file) after all halves are on disk; re-running skips halves already there
(each half is written to a .part file and renamed, so a kill never leaves a partial half).

    python split_book.py --raw-book-dir /mnt/matricula/graz-seckau/raw/frohnleiten/12119 \
                         --out /mnt/matricula/graz-seckau/frohnleiten/halves/12119 --workers 16
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def split_one(args):
    src, dst_dir = args
    label = src.stem
    try:
        with Image.open(src) as im:
            w, h = im.size
            if w < h:
                dst = dst_dir / f"{label}_F.jpg"
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dst)
                return [(label, "F", w, h, dst.name)]
            img = im.convert("RGB")
            mid = w // 2
            rows = []
            for side, box in (("L", (0, 0, mid, h)), ("R", (mid, 0, w, h))):
                dst = dst_dir / f"{label}_{side}.jpg"
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    img.crop(box).save(tmp, "JPEG", quality=100, subsampling=0)
                    os.replace(tmp, dst)
                rows.append((label, side, box[2] - box[0], h, dst.name))
            return rows
    except Exception as e:  # unreadable/truncated image: logged by the caller, never guessed
        return [(label, "ERR", 0, 0, f"{type(e).__name__}: {e}")]


def split_book(raw_dir: Path, out_dir: Path, workers: int = 8) -> dict:
    """Split every <label>.jpg in raw_dir. Returns counts; errors are listed, not written to the manifest."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(p, out_dir) for p in sorted(raw_dir.glob("*.jpg"))]
    with ProcessPoolExecutor(max(1, workers)) as ex:
        results = [r for rows in ex.map(split_one, jobs, chunksize=4) for r in rows]
    good = [r for r in results if r[1] != "ERR"]
    errors = [r for r in results if r[1] == "ERR"]
    tmp = out_dir / "split_manifest.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "side", "width", "height", "file"])
        w.writerows(good)
    os.replace(tmp, out_dir / "split_manifest.csv")
    return {"images": len(jobs), "spreads": sum(r[1] == "L" for r in good),
            "single": sum(r[1] == "F" for r in good), "errors": [(r[0], r[4]) for r in errors]}


def needs_split(raw_dir: Path, out_dir: Path) -> bool:
    """True when the book has images on disk but no (or an outdated) split manifest."""
    man = Path(out_dir) / "split_manifest.csv"
    imgs = list(Path(raw_dir).glob("*.jpg"))
    if not imgs:
        return False
    if not man.exists():
        return True
    with open(man, newline="", encoding="utf-8") as fh:
        labels = {r["label"] for r in csv.DictReader(fh)}
    return any(p.stem not in labels for p in imgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-book-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    r = split_book(Path(a.raw_book_dir), Path(a.out), a.workers)
    print(f"{a.raw_book_dir}: {r['images']} images -> {r['spreads']} spreads ({2 * r['spreads']} halves), "
          f"{r['single']} single pages, {len(r['errors'])} unreadable", flush=True)
    for label, err in r["errors"]:
        print(f"  unreadable: {label}: {err}", flush=True)


if __name__ == "__main__":
    main()
