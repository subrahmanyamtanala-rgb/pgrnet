"""Training losses for PGR-Net."""
from __future__ import annotations

import torch
import torch.nn.functional as F


_GAUSS_CACHE: dict[tuple, torch.Tensor] = {}


def _gauss(win: int = 11, sigma: float = 1.5, ch: int = 3, device="cpu", dtype=torch.float32):
    key = (win, sigma, ch, str(device), dtype)
    w = _GAUSS_CACHE.get(key)
    if w is None:
        ax = torch.arange(win, dtype=dtype, device=device) - win // 2
        g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
        w = g.expand(ch, 1, win, win).contiguous()
        _GAUSS_CACHE[key] = w
    return w


def ssim_torch(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    w = _gauss(ch=x.shape[1], device=x.device, dtype=x.dtype)
    p = w.shape[-1] // 2
    mx = F.conv2d(x, w, padding=p, groups=x.shape[1])
    my = F.conv2d(y, w, padding=p, groups=x.shape[1])
    sxx = F.conv2d(x * x, w, padding=p, groups=x.shape[1]) - mx ** 2
    syy = F.conv2d(y * y, w, padding=p, groups=x.shape[1]) - my ** 2
    sxy = F.conv2d(x * y, w, padding=p, groups=x.shape[1]) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return s.mean()


def edge_aware_tv(z, I):
    """Smooth range, but allow jumps at image edges."""
    dzx = (z[..., :, 1:] - z[..., :, :-1]).abs()
    dzy = (z[..., 1:, :] - z[..., :-1, :]).abs()
    dix = (I[..., :, 1:] - I[..., :, :-1]).abs().mean(1, keepdim=True)
    diy = (I[..., 1:, :] - I[..., :-1, :]).abs().mean(1, keepdim=True)
    return (dzx * torch.exp(-10 * dix)).mean() + (dzy * torch.exp(-10 * diy)).mean()


class PGRLoss:
    """L = L1 + w_ssim (1-SSIM)                      (supervised, paired)
         + w_phys |I - (J T + B)|                   (re-degradation of output, any image)
         + w_gate mean(g)                           (physics should explain as much as possible)
         + w_tv edge-aware TV(z)

    The re-degradation term is what ties the learned output to the physical model.
    Without the gate penalty the network can route everything through R."""

    def __init__(self, w_ssim=0.2, w_phys=0.1, w_gate=0.01, w_tv=0.01):
        self.w = dict(ssim=w_ssim, phys=w_phys, gate=w_gate, tv=w_tv)

    def __call__(self, out, I, Y=None):
        terms = {}
        J = out["J"]
        if Y is not None:
            terms["l1"] = F.l1_loss(J, Y)
            terms["ssim"] = self.w["ssim"] * (1 - ssim_torch(J, Y))
        if "T" in out and self.w["phys"] > 0:
            terms["phys"] = self.w["phys"] * F.l1_loss(J * out["T"] + out["B"], I)
        if "T" in out and self.w["gate"] > 0:
            terms["gate"] = self.w["gate"] * out["gate"].mean()
        if "z" in out and self.w["tv"] > 0:
            terms["tv"] = self.w["tv"] * edge_aware_tv(out["z"], I)
        total = sum(terms.values())
        return total, {k: float(v.detach()) for k, v in terms.items()}
