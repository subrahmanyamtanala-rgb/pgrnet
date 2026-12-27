"""Synthetic pairs with KNOWN water parameters, made with the revised IFM.

Clean images: any folder (e.g. UIEB references, or in-air images), or procedural
scenes with --procedural N (used only for smoke tests).
Range: a smooth random field in [0, 1] (low-frequency noise plus a vertical ramp,
since the far field is usually at the top of an underwater frame).
Coefficients: bD_c, bB_c drawn per image around Jerlov-like orderings
(red attenuates fastest in oceanic water, but not always in coastal water),
Binf_c drawn blue/green-dominant.
Saves raw/, clean/, T/, B/ and params.json, so recovery of T and B can be scored.

  python synth.py --clean data/UIEB/reference-890 --out data/SYN --n 2000 --seed 0
"""
import argparse
import json
import os

import cv2
import numpy as np

from pgrnet.data import list_names, read_rgb, read_split


def smooth_field(h, w, rng):
    f = np.zeros((h, w))
    for s in (4, 8, 16):
        f += cv2.resize(rng.random((s, s)), (w, h), interpolation=cv2.INTER_CUBIC) / s
    ramp = np.linspace(1, 0, h)[:, None] * rng.uniform(0, 1.0)
    f = f + ramp
    f = (f - f.min()) / (f.max() - f.min() + 1e-8)
    lo, hi = sorted(rng.uniform(0, 1, 2))
    return lo * 0.3 + f * (0.3 + 0.7 * hi)


def procedural(h, w, rng):
    im = np.zeros((h, w, 3), np.uint8)
    im[:] = rng.integers(60, 200, 3)
    for _ in range(rng.integers(8, 20)):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            cv2.circle(im, tuple(int(v) for v in rng.integers(0, (w, h))), int(rng.integers(5, 60)), c, -1)
        else:
            p1 = tuple(int(v) for v in rng.integers(0, (w, h))); p2 = tuple(int(v) for v in rng.integers(0, (w, h)))
            cv2.rectangle(im, p1, p2, c, -1)
    return cv2.GaussianBlur(im, (3, 3), 0)


def sample_params(rng):
    oceanic = rng.random() < 0.7
    if oceanic:
        bD = np.array([rng.uniform(1.5, 4.5), rng.uniform(0.4, 1.5), rng.uniform(0.2, 1.2)])
    else:  # coastal / turbid: blue can attenuate more than green
        bD = np.array([rng.uniform(1.0, 3.5), rng.uniform(0.3, 1.2), rng.uniform(0.8, 2.5)])
    bB = bD * rng.uniform(0.4, 1.2, 3)
    Binf = np.array([rng.uniform(0.0, 0.25), rng.uniform(0.25, 0.7), rng.uniform(0.3, 0.8)])
    return bD, bB, Binf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", default=None); p.add_argument("--procedural", type=int, default=0)
    p.add_argument("--split", default=None, help="optional split file of clean image names (avoids scene leakage)")
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=0)
    p.add_argument("--start-idx", type=int, default=0, help="starting filename index for appending a disjoint split")
    p.add_argument("--split-out", default=None, help="optional path to write generated filenames")
    p.add_argument("--size", type=int, default=256); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p-spot", type=float, default=0.0, help="fraction of images with an out-of-model light spot")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    for d in ("raw", "clean", "T", "B", "mask"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    names = (read_split(a.split) if a.split else list_names(a.clean)) if a.clean else []
    n = a.procedural or a.n or len(names)
    params_path = os.path.join(a.out, "params.json")
    params = json.load(open(params_path)) if a.start_idx > 0 and os.path.exists(params_path) else {}
    written = []
    for k in range(n):
        i = a.start_idx + k
        J = (procedural(a.size, a.size, rng) if a.procedural else
             cv2.resize(read_rgb(os.path.join(a.clean, names[k % len(names)])), (a.size, a.size),
                        interpolation=cv2.INTER_AREA)).astype(np.float64) / 255.0
        z = smooth_field(a.size, a.size, rng)[..., None]
        bD, bB, Binf = sample_params(rng)
        T, B = np.exp(-bD * z), Binf * (1 - np.exp(-bB * z))
        I = J * T + B
        mask = np.zeros(z.shape)
        if rng.random() < a.p_spot:
            # artificial light: an additive warm blob the revised IFM cannot produce
            cy, cx = rng.integers(0, a.size, 2); r = rng.uniform(0.08, 0.2) * a.size
            yy, xx = np.mgrid[:a.size, :a.size]
            blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))[..., None]
            I = I + rng.uniform(0.25, 0.5) * blob * np.array([1.0, 0.85, 0.6])
            mask = (blob > 0.2).astype(np.float64)
        I = np.clip(I + rng.normal(0, 0.005, J.shape), 0, 1)
        nm = f"syn_{i:05d}.png"
        cv2.imwrite(os.path.join(a.out, "mask", nm), (mask[..., 0] * 255).astype(np.uint8))
        for d, im in (("raw", I), ("clean", J), ("T", T), ("B", B)):
            cv2.imwrite(os.path.join(a.out, d, nm), cv2.cvtColor((im * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        params[nm] = {"bD": bD.tolist(), "bB": bB.tolist(), "Binf": Binf.tolist(),
                      "clean_source": None if a.procedural else names[k % len(names)]}
        written.append(nm)
    json.dump(params, open(params_path, "w"), indent=1)
    if a.split_out:
        os.makedirs(os.path.dirname(a.split_out) or ".", exist_ok=True)
        open(a.split_out, "w").write("\n".join(written) + "\n")
    print(f"{n} synthetic pairs in {a.out} (start_idx={a.start_idx})")


if __name__ == "__main__":
    main()
