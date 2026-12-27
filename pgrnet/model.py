"""PGR-Net: Physics-Gated Residual network for underwater image enhancement.

The network splits enhancement into two parts.
1. An explicit revised underwater image formation model (Akkaynak & Treibitz, 2018/2019):
       I_c(x) = J_c(x) * exp(-bD_c * z(x)) + Binf_c * (1 - exp(-bB_c * z(x)))
   with ONE relative range map z(x) shared by all channels and by both terms, and
   nine per-image scalars (bD_c, bB_c, Binf_c). Inverting it gives J_phys.
2. A learned residual R(x) that is added only where a gate g(x) in [0, 1] opens:
       J(x) = clip(J_phys(x) + g(x) * R(x), 0, 1)
   The gate is pushed towards zero during training, so g(x) marks the pixels the
   physics model cannot explain (artificial light, forward scatter, saturation).

Only the products bD*z and bB*z can be identified from one image, so z is
normalised to [0, 1] and the coefficients carry the absolute scale.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
    )


class UNetTrunk(nn.Module):
    """Small U-Net trunk shared by the physics and residual heads."""

    def __init__(self, cin: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList()
        c = cin
        for ch in chs:
            self.enc.append(conv_block(c, ch))
            c = ch
        self.bottleneck = conv_block(chs[-1], chs[-1] * 2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(conv_block(ch * 2, ch))
            c = ch
        self.out_ch = chs[0]
        self.bottleneck_ch = chs[-1] * 2

    def forward(self, x):
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        b = self.bottleneck(x)
        x = b
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != s.shape[-2:]:
                x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return x, b


class PGRNet(nn.Module):
    """Physics-gated residual network.

    mode:
      'full'          physics + gated residual (proposed)
      'physics_only'  g = 0: J = J_phys
      'residual_only' no physics: J = I + R (plain U-Net baseline)
      'ungated'       g = 1: J = J_phys + R
      'free_maps'     physics with per-pixel, per-channel transmission maps instead of
                      shared range + scalars (unconstrained decomposition), gated residual
    """

    BETA_MAX = 6.0  # upper bound on beta * z for z in [0, 1]
    T_MIN = 0.05    # floor on direct transmission when inverting

    def __init__(self, base: int = 32, depth: int = 4, mode: str = "full"):
        super().__init__()
        assert mode in {"full", "physics_only", "residual_only", "ungated", "free_maps"}
        self.mode = mode
        self.trunk = UNetTrunk(3, base, depth)
        c = self.trunk.out_ch
        cb = self.trunk.bottleneck_ch
        # range head: one channel shared by both IFM terms and all colour channels
        self.range_head = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, 1, 1))
        # global head: bD(3), bB(3), Binf(3) per image
        self.global_head = nn.Sequential(nn.Linear(cb, cb // 2), nn.GELU(), nn.Linear(cb // 2, 9))
        # free-map head (ablation only): per-pixel tD(3), tB(3)
        self.free_head = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, 6, 1))
        # residual branch sees trunk features, the input and the physics estimate
        self.res_head = nn.Sequential(
            nn.Conv2d(c + 6, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, 4, 1),  # 3 residual channels + 1 gate
        )
        # start the gate mostly closed so physics is learned first
        nn.init.constant_(self.res_head[-1].bias[3:], -2.0)

    def physics_params(self, feat, bott, compute_range: bool = True):
        z = torch.sigmoid(self.range_head(feat)) if compute_range else None  # B,1,H,W in [0,1]
        g = self.global_head(bott.mean(dim=(2, 3)))                        # B,9
        bD = self.BETA_MAX * torch.sigmoid(g[:, 0:3])[..., None, None]
        bB = self.BETA_MAX * torch.sigmoid(g[:, 3:6])[..., None, None]
        Binf = torch.sigmoid(g[:, 6:9])[..., None, None]
        return z, bD, bB, Binf

    def forward(self, I):
        feat, bott = self.trunk(I)
        out = {}
        if self.mode == "residual_only":
            r = self.res_head(torch.cat([feat, I, I], 1))
            R = torch.tanh(r[:, :3])
            J = (I + R).clamp(0, 1)
            out.update(J=J, J_phys=I, R=R, gate=torch.ones_like(I[:, :1]))
            return out

        z, bD, bB, Binf = self.physics_params(feat, bott, compute_range=(self.mode != "free_maps"))
        if self.mode == "free_maps":
            m = torch.sigmoid(self.free_head(feat))
            T, TB = m[:, :3].float(), m[:, 3:].float()
            Binf_f = Binf.float()
        else:
            with torch.amp.autocast(device_type=I.device.type, enabled=False):
                zf, bDf, bBf, Binf_f = z.float(), bD.float(), bB.float(), Binf.float()
                T = torch.exp(-bDf * zf)       # direct transmission, B,3,H,W
                TB = torch.exp(-bBf * zf)      # backscatter transmission
        with torch.amp.autocast(device_type=I.device.type, enabled=False):
            Bs = Binf_f * (1.0 - TB)           # backscatter
            J_phys = ((I.float() - Bs) / T.clamp(min=self.T_MIN)).clamp(0, 1)

        r = self.res_head(torch.cat([feat, I, J_phys.to(feat.dtype)], 1))
        R = torch.tanh(r[:, :3].float())
        gate = torch.sigmoid(r[:, 3:4].float())
        if self.mode == "physics_only":
            gate = torch.zeros_like(gate)
        elif self.mode == "ungated":
            gate = torch.ones_like(gate)
        J = (J_phys + gate * R).clamp(0, 1)
        out.update(J=J, J_phys=J_phys, R=R, gate=gate, T=T, B=Bs,
                   bD=bD.float().flatten(1), bB=bB.float().flatten(1), Binf=Binf_f.flatten(1))
        if z is not None:
            out["z"] = z.float()
        return out

    @staticmethod
    def redegrade(J, T, B):
        """Forward IFM: put the water back on an image."""
        return J * T + B


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
