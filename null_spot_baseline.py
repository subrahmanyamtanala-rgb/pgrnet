"""AUROC of model-free predictors (input luminance, saturation, local brightness
excess) against the synthetic out-of-model light masks. Needs no trained model
and no GPU, so run it first: if luminance alone matches the gate's spot AUROC,
the synthetic gate test does not show what the paper claims.

  python null_spot_baseline.py --data data/SYN --split splits/syn_test.txt --json tables/syn_null_spot.json
"""
import argparse
import json
import os

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from pgrnet.data import read_rgb, read_split

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--split", required=True); p.add_argument("--json", required=True)
a = p.parse_args()


def predictors(x8):
    xf = x8.astype(np.float32) / 255.0
    lum = 0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]
    mx, mn = xf.max(2), xf.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    # brightness above a heavily blurred version of itself: a crude spot detector
    excess = lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=x8.shape[1] / 8)
    redexcess = xf[..., 0] - xf[..., 2]  # the injected light is warm (red > blue)
    return {"luminance": lum, "saturation": sat, "local_brightness_excess": excess, "red_minus_blue": redexcess}


rows = []
for n in read_split(a.split):
    msk = read_rgb(os.path.join(a.data, "mask", n))[..., 0] > 127
    if not (0 < msk.mean() < 1):
        continue
    x = read_rgb(os.path.join(a.data, "raw", n))
    rows.append({"image": n, **{k: float(roc_auc_score(msk.ravel(), v.ravel())) for k, v in predictors(x).items()}})
summary = {"n_spot_images": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "image"}}
os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
json.dump({"summary": summary, "per_image": rows}, open(a.json, "w"), indent=1)
print(summary)
