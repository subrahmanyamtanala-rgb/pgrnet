"""Image quality metrics. Inputs are uint8 RGB numpy arrays (H, W, 3).

PSNR / SSIM use scikit-image. UIQM follows Panetta et al. (2016) and UCIQE follows
Yang & Sowmya (2015). Public implementations of UIQM and UCIQE differ in colour space
conversion, block size and normalisation, so absolute values are only comparable
when every method is scored with THIS code. Do not mix them with numbers copied
from papers.
"""
from __future__ import annotations

import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(x, y):
    return float(peak_signal_noise_ratio(y, x, data_range=255))


def ssim(x, y):
    return float(structural_similarity(y, x, channel_axis=2, data_range=255))


# ---------------- UIQM ----------------
def _alpha_trimmed(v, a_l=0.1, a_r=0.1):
    v = np.sort(v.ravel())
    n = v.size
    lo, hi = int(np.ceil(a_l * n)), int(np.floor(a_r * n))
    v = v[lo:n - hi]
    return v.mean(), ((v - v.mean()) ** 2).mean()


def _uicm(img):
    R, G, B = [img[..., i].astype(np.float64) for i in range(3)]
    rg, yb = R - G, (R + G) / 2 - B
    mrg, vrg = _alpha_trimmed(rg)
    myb, vyb = _alpha_trimmed(yb)
    return -0.0268 * np.sqrt(mrg ** 2 + myb ** 2) + 0.1586 * np.sqrt(vrg + vyb)


def _eme(ch, bs=8):
    h, w = ch.shape
    h, w = h - h % bs, w - w % bs
    blk = ch[:h, :w].reshape(h // bs, bs, w // bs, bs).swapaxes(1, 2)
    mx, mn = blk.max(axis=(2, 3)), blk.min(axis=(2, 3))
    ok = (mn > 0) & (mx > 0)
    val = np.zeros_like(mx)
    val[ok] = np.log(mx[ok] / mn[ok])
    return 2.0 / (blk.shape[0] * blk.shape[1]) * val.sum()


def _uism(img):
    out = 0.0
    lam = (0.299, 0.587, 0.114)
    for i in range(3):
        ch = img[..., i].astype(np.float64)
        sx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.hypot(sx, sy)
        out += lam[i] * _eme(edge * ch)  # edge map weighted by the channel itself
    return out


def _plip_amee(ch, bs=8):
    h, w = ch.shape
    h, w = h - h % bs, w - w % bs
    blk = ch[:h, :w].reshape(h // bs, bs, w // bs, bs).swapaxes(1, 2)
    mx, mn = blk.max(axis=(2, 3)), blk.min(axis=(2, 3))
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    r = np.zeros_like(mx)
    r[ok] = top[ok] / bot[ok]
    t = np.zeros_like(r)
    t[ok] = r[ok] * np.log(r[ok])
    return -1.0 / (blk.shape[0] * blk.shape[1]) * t.sum()


def _uiconm(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return _plip_amee(g)


def uiqm(img, c=(0.0282, 0.2953, 3.5753)):
    return float(c[0] * _uicm(img) + c[1] * _uism(img) + c[2] * _uiconm(img))


# ---------------- UCIQE ----------------
def uciqe(img, c=(0.4680, 0.2745, 0.2576)):
    # normalised CIELab: L in [0, 1], a and b in about [-1, 1]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64)
    L = lab[..., 0] / 255.0
    a, b = (lab[..., 1] - 128.0) / 128.0, (lab[..., 2] - 128.0) / 128.0
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    Ls = np.sort(L.ravel())
    n = Ls.size
    con_l = Ls[int(0.99 * (n - 1))] - Ls[int(0.01 * (n - 1))]
    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + L ** 2), 1e-8)
    return float(c[0] * sigma_c + c[1] * con_l + c[2] * sat.mean())


def all_metrics(pred, ref=None):
    m = {"UIQM": uiqm(pred), "UCIQE": uciqe(pred)}
    if ref is not None:
        m["PSNR"], m["SSIM"] = psnr(pred, ref), ssim(pred, ref)
    return m
