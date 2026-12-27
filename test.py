"""Run a trained model on a folder and save the enhanced images plus the
physics outputs (J_phys, gate map, range map and the nine per-image coefficients).

  python test.py --ckpt runs/uieb_full_s0/best.pt --mode full --raw data/UIEB/raw-890 \
      --split splits/uieb_test.txt --out results/uieb_full_s0 --size 256
Use --size 0 to process each image at its own resolution (padded to a multiple of 16).
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pgrnet.data import list_names, read_rgb, read_split, to_tensor
from pgrnet.model import PGRNet


def save(path, t):
    im = (t.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    if im.shape[2] == 1:
        im = im[..., 0]
    else:
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, im)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--mode", default="full")
    p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
    p.add_argument("--raw", required=True); p.add_argument("--split", default=None)
    p.add_argument("--size", type=int, default=256); p.add_argument("--out", required=True)
    p.add_argument("--save-maps", action="store_true")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PGRNet(a.base, a.depth, a.mode).to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
    names = read_split(a.split) if a.split else list_names(a.raw)
    for sub in ("J", "J_phys", "gate", "z"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    coeffs = {}
    m = 2 ** a.depth
    with torch.no_grad():
        for n in names:
            im = read_rgb(os.path.join(a.raw, n))
            if a.size:
                im = cv2.resize(im, (a.size, a.size), interpolation=cv2.INTER_AREA)
            x = to_tensor(im)[None].to(dev)
            H, W = x.shape[-2:]
            ph, pw = (m - H % m) % m, (m - W % m) % m
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect")
            out = model(xp)
            stem = os.path.splitext(n)[0] + ".png"
            save(os.path.join(a.out, "J", stem), out["J"][..., :H, :W])
            if a.save_maps and "T" in out:
                save(os.path.join(a.out, "J_phys", stem), out["J_phys"][..., :H, :W])
                save(os.path.join(a.out, "gate", stem), out["gate"][..., :H, :W])
                if "z" in out:
                    save(os.path.join(a.out, "z", stem), out["z"][..., :H, :W])
            if "bD" in out:
                coeffs[n] = {k: out[k][0].tolist() for k in ("bD", "bB", "Binf")} | {
                    "gate_mean": float(out["gate"][..., :H, :W].mean())}
    json.dump(coeffs, open(os.path.join(a.out, "coefficients.json"), "w"), indent=1)
    print(f"wrote {len(names)} images to {a.out}")


if __name__ == "__main__":
    main()
