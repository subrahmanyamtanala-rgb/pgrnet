"""Training-free baselines run under the same protocol: gray-world white balance,
CLAHE on L*, and UDCP (Drews et al., 2016). They are simple re-implementations
for reference rows, not the authors' code; say so in the paper.

  python baselines_classical.py --raw data/UIEB/raw-890 --split splits/uieb_test.txt --out results
"""
import argparse
import os

import cv2
import numpy as np

from pgrnet.data import list_names, read_rgb, read_split


def gray_world(im):
    f = im.astype(np.float64)
    gain = f.reshape(-1, 3).mean(0).mean() / np.maximum(f.reshape(-1, 3).mean(0), 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def clahe_lab(im, clip=2.0, tiles=8):
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _guided(I, p, r=30, eps=1e-3):
    mI, mp = cv2.boxFilter(I, -1, (r, r)), cv2.boxFilter(p, -1, (r, r))
    cov = cv2.boxFilter(I * p, -1, (r, r)) - mI * mp
    var = cv2.boxFilter(I * I, -1, (r, r)) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return cv2.boxFilter(a, -1, (r, r)) * I + cv2.boxFilter(b, -1, (r, r))


def udcp(im, patch=15, omega=0.95, t0=0.1):
    """Underwater dark channel prior: dark channel over G and B only."""
    f = im.astype(np.float64) / 255.0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(f[..., 1:].min(2), k)
    n = max(1, int(dark.size * 0.001))
    flat_dark = dark.ravel()
    idx = np.argpartition(flat_dark, -n)[-n:]
    A = f.reshape(-1, 3)[idx].mean(0)
    t = 1 - omega * cv2.erode((f[..., 1:] / np.maximum(A[1:], 1e-6)).min(2), k)
    t = np.clip(_guided(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0, t), t0, 1)
    J = (f - A) / t[..., None] + A
    return np.clip(J * 255, 0, 255).astype(np.uint8)


METHODS = {"GrayWorld": gray_world, "CLAHE": clahe_lab, "UDCP": udcp}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True); p.add_argument("--split", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = read_split(a.split) if a.split else list_names(a.raw)
    for name, fn in METHODS.items():
        d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
        for n in names:
            y = fn(read_rgb(os.path.join(a.raw, n)))
            cv2.imwrite(os.path.join(d, os.path.splitext(n)[0] + ".png"), cv2.cvtColor(y, cv2.COLOR_RGB2BGR))
        print(name, len(names))
