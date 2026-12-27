"""Score any method's outputs with one metric implementation, so every row in a
table is comparable. Use it on your own outputs AND on the released outputs or
re-run outputs of baselines.

  python eval_folder.py --pred results/uieb_full_s0/J --ref data/UIEB/reference-890 \
      --split splits/uieb_test.txt --size 256 --method PGR-Net --csv tables/uieb_t90.csv
Omit --ref for no-reference sets (C60, U45): only UIQM and UCIQE are computed.
Predictions are matched by file stem, so .png outputs match .jpg references.
"""
import argparse
import csv
import os

import cv2
import numpy as np

from pgrnet.data import list_names, read_rgb, read_split
from pgrnet.metrics import all_metrics


def by_stem(folder):
    return {os.path.splitext(f)[0]: f for f in list_names(folder)}


p = argparse.ArgumentParser()
p.add_argument("--pred", required=True); p.add_argument("--ref", default=None)
p.add_argument("--split", default=None); p.add_argument("--size", type=int, default=256)
p.add_argument("--method", required=True); p.add_argument("--csv", required=True)
p.add_argument("--overwrite", action="store_true", help="start a fresh CSV instead of updating by method")
a = p.parse_args()

preds = by_stem(a.pred)
refs = by_stem(a.ref) if a.ref else {}
stems = [os.path.splitext(n)[0] for n in read_split(a.split)] if a.split else sorted(preds)
missing = [s for s in stems if s not in preds]
if missing:
    raise SystemExit(f"{len(missing)} predictions missing, e.g. {missing[:3]}")

rows = []
for s in stems:
    x = read_rgb(os.path.join(a.pred, preds[s]))
    y = read_rgb(os.path.join(a.ref, refs[s])) if a.ref else None
    if a.size:
        x = cv2.resize(x, (a.size, a.size), interpolation=cv2.INTER_AREA)
        if y is not None:
            y = cv2.resize(y, (a.size, a.size), interpolation=cv2.INTER_AREA)
    elif y is not None and y.shape != x.shape:
        y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
    rows.append({"method": a.method, "image": s, **all_metrics(x, y)})

os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
fieldnames = list(rows[0])
kept = []
if not a.overwrite and os.path.exists(a.csv):
    with open(a.csv, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("method") != a.method:
                kept.append(r)
with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(kept)
    w.writerows(rows)
keys = [k for k in rows[0] if k not in ("method", "image")]
print(a.method, {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}, f"n={len(rows)}")
