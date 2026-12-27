"""Draw Fig. 1 (architecture) and Fig. 2 (synthetic protocol).  python figures/make_figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import synth  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "axes.titlesize": 9,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
PH, RS, NE = "#3A6EA5", "#C1662F", "#6B6B6B"


def fig1(path):
    fig, ax = plt.subplots(figsize=(7.2, 2.8)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, t, c, fill="white", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fill, ec=c, lw=1.1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arr(x0, y0, x1, y1, c=NE):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=c, lw=1.0, shrinkA=1, shrinkB=1))

    box(0.5, 17, 9, 8, "Input\n$I$", NE)
    box(13, 15, 12.5, 12, "Shared\nU-Net trunk", NE, fill="#F2F2F2"); arr(10, 21, 12.6, 21)
    box(30, 30, 17, 8, "Range head\n$z(x)\\in[0,1]$", PH)
    box(30, 18, 17, 8, "Global head\n$\\beta^D_c,\\ \\beta^B_c,\\ B^\\infty_c$", PH)
    box(30, 3, 17, 9, "Residual head\n$R(x)$, gate $g(x)$", RS)
    arr(26, 24, 29.6, 33, PH); arr(26, 21, 29.6, 22, PH); arr(26, 18, 29.6, 8, RS)
    box(51.5, 22.5, 24, 15, "Revised IFM inversion\n$T_c=e^{-\\beta^D_c z}$\n$B_c=B^\\infty_c(1-e^{-\\beta^B_c z})$\n$J_{\\mathrm{phys}}=(I-B)/T$", PH)
    arr(47.5, 34, 51.1, 32, PH); arr(47.5, 22, 51.1, 26, PH); arr(62, 22.1, 41, 12.4, PH)
    ax.text(55.5, 15.5, "$J_{\\mathrm{phys}}$", fontsize=8, color=PH)
    box(80, 14, 18.5, 11, "Output\n$J=J_{\\mathrm{phys}}+g\\odot R$", NE)
    arr(76, 29, 85, 25.4, PH); arr(47.5, 8, 85, 13.6, RS)
    box(80, 0.5, 18.5, 8, "Validity map\n$g(x)$", RS); arr(47.5, 5.5, 79.6, 4.5, RS)
    fig.savefig(path); plt.close(fig)


def fig2(path):
    rng = np.random.default_rng(7); S = 192
    J = synth.procedural(S, S, rng).astype(float) / 255
    z = synth.smooth_field(S, S, rng)[..., None]
    bD, bB, Binf = np.array([3.0, 0.9, 0.5]), np.array([2.2, 0.7, 0.45]), np.array([0.08, 0.45, 0.6])
    T, B = np.exp(-bD * z), Binf * (1 - np.exp(-bB * z))
    yy, xx = np.mgrid[:S, :S]
    blob = np.exp(-((yy - 130) ** 2 + (xx - 60) ** 2) / (2 * 22 ** 2))[..., None]
    I = np.clip(J * T + B + 0.4 * blob * np.array([1.0, 0.85, 0.6]), 0, 1)
    panels = [J, z[..., 0], T, B / B.max(), I, blob[..., 0] > 0.2]
    titles = ["(a) Clean $J$", "(b) Range $z$", "(c) $T$", "(d) $B$ (scaled)", "(e) Input $I$", "(f) Light mask"]
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.5), gridspec_kw=dict(wspace=0.08))
    for k, (ax, im) in enumerate(zip(axs, panels)):
        ax.imshow(im, cmap="viridis" if k == 1 else "gray" if np.ndim(im) == 2 else None, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(titles[k], fontsize=8)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    fig1(HERE / "fig1_architecture.pdf"); fig2(HERE / "fig2_synthetic_protocol.pdf"); print("figures written to", HERE)
