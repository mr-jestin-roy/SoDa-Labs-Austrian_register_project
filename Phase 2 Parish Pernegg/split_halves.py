#!/usr/bin/env python3
"""Split Matricula spread images into left/right halves for OCR.

Same method as Phase 1 smart_split_lossless.py: cut at the horizontal midline,
no resizing, saved as JPEG quality 100 with 4:4:4 chroma. Images that are not
spreads (width < height, e.g. covers) are copied unchanged as <label>_F.jpg.

    python3 split_halves.py --raw /mnt/pernegg/raw --out /mnt/pernegg/halves --workers 16
Writes <out>/<sig>/split_manifest.csv. Re-running skips halves already on disk.
"""
import argparse
import csv
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

PREFIX = "oesterreich_graz-seckau_Pernegg_"


def split_one(args):
    src, dst_dir = args
    label = src.stem
    with Image.open(src) as im:
        w, h = im.size
        if w < h:
            dst = dst_dir / f"{label}_F.jpg"
            if not dst.exists():
                shutil.copyfile(src, dst)
            return [(label, "F", w, h, dst.name)]
        img = im.convert("RGB")
        mid = w // 2
        rows = []
        for side, box in (("L", (0, 0, mid, h)), ("R", (mid, 0, w, h))):
            dst = dst_dir / f"{label}_{side}.jpg"
            if not dst.exists():
                tmp = dst.with_suffix(".part")
                img.crop(box).save(tmp, "JPEG", quality=100, subsampling=0)
                tmp.rename(dst)
            rows.append((label, side, box[2] - box[0], h, dst.name))
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    for book in sorted(p for p in raw.iterdir() if p.is_dir() and p.name.startswith(PREFIX)):
        sig = book.name[len(PREFIX):]
        dst_dir = out / sig
        dst_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(p, dst_dir) for p in sorted(book.glob("*.jpg"))]
        with ProcessPoolExecutor(a.workers) as ex:
            results = [r for rows in ex.map(split_one, jobs, chunksize=4) for r in rows]
        with open(dst_dir / "split_manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "side", "width", "height", "file"])
            w.writerows(results)
        n_sp = sum(1 for r in results if r[1] == "L")
        n_f = sum(1 for r in results if r[1] == "F")
        print(f"[{sig}] {len(jobs)} images -> {n_sp} spreads ({2 * n_sp} halves), {n_f} single pages", flush=True)


if __name__ == "__main__":
    main()
