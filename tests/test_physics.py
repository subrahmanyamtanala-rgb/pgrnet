"""Checks that do not need a dataset or a GPU:  pytest -q tests"""
import torch

from pgrnet.losses import PGRLoss
from pgrnet.metrics import psnr, ssim, uciqe, uiqm
from pgrnet.model import PGRNet


def test_ifm_round_trip():
    torch.manual_seed(0)
    J = torch.rand(2, 3, 32, 32)
    z = torch.rand(2, 1, 32, 32)
    bD = torch.tensor([[2.5, 0.8, 0.5], [1.5, 1.0, 1.8]])[..., None, None]
    bB = 0.7 * bD
    Binf = torch.tensor([[0.1, 0.5, 0.6], [0.2, 0.4, 0.5]])[..., None, None]
    T, B = torch.exp(-bD * z), Binf * (1 - torch.exp(-bB * z))
    I = PGRNet.redegrade(J, T, B)
    J_rec = (I - B) / T
    assert torch.allclose(J_rec, J, atol=1e-5)


def test_modes_shapes_and_gate():
    x = torch.rand(1, 3, 64, 64)
    for mode in ("full", "physics_only", "residual_only", "ungated", "free_maps"):
        out = PGRNet(base=16, depth=3, mode=mode)(x)
        assert out["J"].shape == x.shape and 0 <= out["J"].min() and out["J"].max() <= 1
        if mode == "physics_only":
            assert torch.equal(out["J"], out["J_phys"])
        if mode in ("ungated", "residual_only"):
            assert torch.all(out["gate"] == 1)


def test_gate_starts_mostly_closed():
    out = PGRNet(base=16, depth=3)(torch.rand(1, 3, 64, 64))
    assert out["gate"].mean() < 0.3


def test_loss_backward():
    m = PGRNet(base=16, depth=3)
    x, y = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64)
    loss, terms = PGRLoss()(m(x), x, y)
    loss.backward()
    assert set(terms) == {"l1", "ssim", "phys", "gate", "tv"}


def test_metrics_identity():
    import numpy as np
    rng = np.random.default_rng(0)
    im = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    assert psnr(im, im) == float("inf") or psnr(im, im) > 90
    assert abs(ssim(im, im) - 1) < 1e-9
    assert 0 < uciqe(im) < 2 and np.isfinite(uiqm(im))
