"""Turn per-image metric CSVs into the paper's tables.

* mean +- std across seeds (seed rows are named "<method>_s<k>")
* paired Wilcoxon signed-rank test, PGR-Net vs each baseline, on per-image PSNR
  averaged over seeds, with Holm correction across baselines
* LaTeX rows ready to paste into the manuscript

  python stats_tables.py --csv tables/uieb_t90.csv --ours PGR-Net --tex tables/uieb_t90.tex
"""
import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True); p.add_argument("--ours", default="PGR-Net")
p.add_argument("--metric", default="PSNR"); p.add_argument("--tex", required=True)
a = p.parse_args()

df = pd.read_csv(a.csv)
df["family"] = df["method"].map(lambda m: re.sub(r"_s\d+$", "", m))
df["seed"] = df["method"].map(lambda m: int(re.search(r"_s(\d+)$", m).group(1)) if re.search(r"_s\d+$", m) else 0)
metrics = [c for c in ("PSNR", "SSIM", "UIQM", "UCIQE") if c in df]

seed_means = df.groupby(["family", "seed"])[metrics].mean()
agg = seed_means.groupby("family").agg(["mean", "std"])
per_img = df.groupby(["family", "image"])[metrics].mean()

tests = {}
if a.metric in metrics and a.ours in per_img.index.get_level_values(0):
    ours = per_img.loc[a.ours][a.metric]
    raw = {}
    for fam in per_img.index.get_level_values(0).unique():
        if fam == a.ours:
            continue
        other = per_img.loc[fam][a.metric].reindex(ours.index)
        ok = other.notna()
        if ok.sum() >= 10:
            diff = ours[ok] - other[ok]
            pval = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
            raw[fam] = (pval, float(diff.median()))
    order = sorted(raw, key=lambda k: raw[k][0]); m = len(order)
    for i, fam in enumerate(order):  # Holm step-down
        tests[fam] = (min(1.0, max(raw[f][0] * (m - j) for j, f in enumerate(order[: i + 1]))), raw[fam][1])

lines = []
for fam, row in agg.iterrows():
    cells = []
    for mt in metrics:
        mu, sd = row[(mt, "mean")], row[(mt, "std")]
        cells.append(f"{mu:.3f}" if np.isnan(sd) else f"{mu:.3f} $\\pm$ {sd:.3f}")
    t = tests.get(fam)
    cells.append("--" if t is None else f"{t[0]:.1e} ({t[1]:+.2f})")
    lines.append(f"{fam} & " + " & ".join(cells) + r" \\")
open(a.tex, "w").write("% method & " + " & ".join(metrics) + f" & Holm p, median d{a.metric} vs {a.ours}\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
