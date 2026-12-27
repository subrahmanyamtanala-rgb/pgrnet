"""Test the claim that the gate g(x) marks where the physics model fails.

The gate never sees the reference. If it is a real validity map, pixels with a
high gate should be the ones where the physics-only estimate J_phys is far from
the reference Y. Reported per image and pooled:
  * Spearman rho between g(x) and e(x) = mean_c |Y - J_phys|
  * AUROC of g(x) for the event e(x) > tau  (tau = 0.10 by default)
A gate that ignored physics error would give rho ~ 0 and AUROC ~ 0.5.

The gate is trained against the references, so some agreement is expected by
construction. The same statistics are therefore also computed for null
predictors that involve no learned gate: |R| (residual magnitude), |I - J_phys|
(size of the physics correction), input luminance and input saturation.
AUROC is reported for every threshold in --taus as well as for --tau.

  python gate_diagnostic.py --ckpt runs/uieb_full_s0/best.pt --raw data/UIEB/raw-890 \
      --ref data/UIEB/reference-890 --split splits/uieb_test.txt --json tables/gate_uieb_s0.json
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from pgrnet.data import read_rgb, read_split, to_tensor
from pgrnet.model import PGRNet

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--raw", required=True); p.add_argument("--ref", required=True)
p.add_argument("--split", required=True); p.add_argument("--size", type=int, default=256)
p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
p.add_argument("--mode", default="full")
p.add_argument("--tau", type=float, default=0.10); p.add_argument("--json", required=True)
p.add_argument("--taus", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
p.add_argument("--max-pixels", type=int, default=2_000_000, help="subsample for the pooled AUROC")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = PGRNet(a.base, a.depth, a.mode).to(dev).eval()
model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
rng = np.random.default_rng(0)
NULLS = ("absR", "phys_corr", "luminance", "saturation")


def null_maps(x_u8, out):
    xf = x_u8.astype(np.float32) / 255.0
    mx, mn = xf.max(2), xf.min(2)
    return {"absR": out["R"][0].abs().mean(0).cpu().numpy().ravel(),
            "phys_corr": (to_tensor(x_u8) - out["J_phys"][0].cpu()).abs().mean(0).numpy().ravel(),
            "luminance": (0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]).ravel(),
            "saturation": np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0).ravel()}


def auc_fn(lab, s):
    return float(roc_auc_score(lab, s)) if 0 < lab.mean() < 1 else float("nan")


per, G, E = [], [], []
with torch.no_grad():
    for n in read_split(a.split):
        x = cv2.resize(read_rgb(os.path.join(a.raw, n)), (a.size, a.size), interpolation=cv2.INTER_AREA)
        y = cv2.resize(read_rgb(os.path.join(a.ref, n)), (a.size, a.size), interpolation=cv2.INTER_AREA)
        out = model(to_tensor(x)[None].to(dev))
        g = out["gate"][0, 0].cpu().numpy().ravel()
        e = np.abs(to_tensor(y).numpy() - out["J_phys"][0].cpu().numpy()).mean(0).ravel()
        rho = spearmanr(g, e).correlation
        lab = e > a.tau
        auc = auc_fn(lab, g)
        rec = {"image": n, "rho": float(rho), "auroc": float(auc), "frac_fail": float(lab.mean()),
               "gate_mean": float(g.mean())}
        rec["auroc_by_tau"] = {str(tt): auc_fn(e > tt, g) for tt in a.taus}
        nm = null_maps(x, out)
        rec["null"] = {k: {"rho": float(spearmanr(v, e).correlation), "auroc": auc_fn(lab, v),
                           "auroc_by_tau": {str(tt): auc_fn(e > tt, v) for tt in a.taus}} for k, v in nm.items()}
        per.append(rec)
        G.append(g); E.append(e)
G, E = np.concatenate(G), np.concatenate(E)
if G.size > a.max_pixels:
    idx = rng.choice(G.size, a.max_pixels, replace=False); G, E = G[idx], E[idx]
lab = E > a.tau
summary = {
    "n_images": len(per), "tau": a.tau,
    "rho_median": float(np.nanmedian([r["rho"] for r in per])),
    "rho_iqr": [float(np.nanpercentile([r["rho"] for r in per], q)) for q in (25, 75)],
    "auroc_median": float(np.nanmedian([r["auroc"] for r in per])),
    "pooled_rho": float(spearmanr(G, E).correlation),
    "pooled_auroc": float(roc_auc_score(lab, G)) if 0 < lab.mean() < 1 else None,
    "pooled_frac_fail": float(lab.mean()),
    "auroc_median_by_tau": {str(tt): float(np.nanmedian([r["auroc_by_tau"][str(tt)] for r in per])) for tt in a.taus},
    "null": {k: {"rho_median": float(np.nanmedian([r["null"][k]["rho"] for r in per])),
                 "auroc_median": float(np.nanmedian([r["null"][k]["auroc"] for r in per])),
                 "auroc_median_by_tau": {str(tt): float(np.nanmedian([r["null"][k]["auroc_by_tau"][str(tt)] for r in per]))
                                         for tt in a.taus}} for k in NULLS},
}
os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
json.dump({"summary": summary, "per_image": per}, open(a.json, "w"), indent=1)
print(summary)
