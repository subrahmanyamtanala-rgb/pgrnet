"""Score recovery of the identifiable physical quantities on synthetic data:
direct transmission T_c(x) and backscatter B_c(x). (bD, bB and z separately are
only defined up to a common scale, so they are not scored on their own.)

  python synth_recovery.py --ckpt runs/syn_full_s0/best.pt --mode full --data data/SYN \
      --split splits/syn_test.txt --json tables/syn_recovery_full_s0.json
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pgrnet.data import read_rgb, read_split, to_tensor
from pgrnet.model import PGRNet

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--mode", default="full")
p.add_argument("--data", required=True); p.add_argument("--split", required=True)
p.add_argument("--json", required=True)
p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = PGRNet(a.base, a.depth, a.mode).to(dev).eval(); m.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
rows = []
with torch.no_grad():
    for n in read_split(a.split):
        out = m(to_tensor(read_rgb(os.path.join(a.data, "raw", n)))[None].to(dev))
        T = to_tensor(read_rgb(os.path.join(a.data, "T", n))).numpy()
        B = to_tensor(read_rgb(os.path.join(a.data, "B", n))).numpy()
        J = to_tensor(read_rgb(os.path.join(a.data, "clean", n))).numpy()
        rows.append({"image": n,
                     "T_mae": float(np.abs(out["T"][0].cpu().numpy() - T).mean()),
                     "B_mae": float(np.abs(out["B"][0].cpu().numpy() - B).mean()),
                     "Jphys_mae": float(np.abs(out["J_phys"][0].cpu().numpy() - J).mean()),
                     "J_mae": float(np.abs(out["J"][0].cpu().numpy() - J).mean()),
                     "gate_mean": float(out["gate"].mean())})
        mk = os.path.join(a.data, "mask", n)
        if os.path.exists(mk):
            msk = read_rgb(mk)[..., 0].ravel() > 127
            g = out["gate"][0, 0].cpu().numpy().ravel()
            rows[-1]["has_spot"] = bool(msk.any())
            rows[-1]["gate_in_spot"] = float(g[msk].mean()) if msk.any() else float("nan")
            rows[-1]["gate_outside"] = float(g[~msk].mean())
            rows[-1]["spot_auroc"] = float(roc_auc_score(msk, g)) if 0 < msk.mean() < 1 else float("nan")
            # null predictors with no learned gate: a gate that does no better than brightness does not pass
            x8 = read_rgb(os.path.join(a.data, "raw", n)); xf = x8.astype(np.float32) / 255.0
            mx, mn = xf.max(2), xf.min(2)
            nulls = {"absR": out["R"][0].abs().mean(0).cpu().numpy().ravel(),
                     "phys_corr": (to_tensor(x8) - out["J_phys"][0].cpu()).abs().mean(0).numpy().ravel(),
                     "luminance": (0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]).ravel(),
                     "saturation": np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0).ravel()}
            for k, v in nulls.items():
                rows[-1][f"null_{k}_spot_auroc"] = float(roc_auc_score(msk, v)) if 0 < msk.mean() < 1 else float("nan")
keys = sorted({k for r in rows for k in r} - {"image", "has_spot"})
s = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in keys}
if any(r.get("has_spot") for r in rows):
    s["n_spot_images"] = sum(bool(r.get("has_spot")) for r in rows)
    for k in ["gate_in_spot", "spot_auroc"] + [c for c in keys if c.startswith("null_")]:
        s[k] = float(np.nanmean([r[k] for r in rows if r.get("has_spot")]))
os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
json.dump({"summary": s, "per_image": rows}, open(a.json, "w"), indent=1)
print(s)
