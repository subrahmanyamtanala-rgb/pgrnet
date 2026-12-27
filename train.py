"""Train PGR-Net or one of its ablations.

Example:
  python train.py --raw data/UIEB/raw-890 --ref data/UIEB/reference-890 \
      --train-split splits/uieb_train.txt --val-split splits/uieb_val.txt \
      --mode full --seed 0 --out runs/uieb_full_s0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from pgrnet.data import PairedDataset, read_split
from pgrnet.losses import PGRLoss
from pgrnet.model import PGRNet, count_params


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def psnr_t(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True); p.add_argument("--ref", required=True)
    p.add_argument("--train-split", required=True); p.add_argument("--val-split", required=True)
    p.add_argument("--mode", default="full")
    p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
    p.add_argument("--size", type=int, default=256); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--w-ssim", type=float, default=0.2); p.add_argument("--w-phys", type=float, default=0.1)
    p.add_argument("--w-gate", type=float, default=0.01); p.add_argument("--w-tv", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="use fp16 mixed precision for convs (IFM/loss stay fp32)")
    p.add_argument("--cache-ram", action="store_true", help="preload decoded images in RAM")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke tests)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = bool(a.amp and dev == "cuda")
    tr = PairedDataset(a.raw, a.ref, read_split(a.train_split), a.size, train=True, cache_ram=a.cache_ram)
    va = PairedDataset(a.raw, a.ref, read_split(a.val_split), a.size, train=False, cache_ram=a.cache_ram)
    assert not set(tr.names) & set(va.names), "train and validation splits overlap"
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=dev == "cuda")
    dv = DataLoader(va, 1, shuffle=False, num_workers=a.workers)

    model = PGRNet(a.base, a.depth, a.mode).to(dev)
    crit = PGRLoss(a.w_ssim, a.w_phys, a.w_gate, a.w_tv)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cfg = vars(a) | {"params": count_params(model), "device": dev, "torch": torch.__version__, "amp_active": use_amp}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    best, step = -1.0, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        for x, y, _ in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            with torch.amp.autocast("cuda", enabled=False):
                loss, terms = crit({k: v.float() if torch.is_tensor(v) else v for k, v in out.items()}, x.float(), y.float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        model.eval(); ps, gates = [], []
        with torch.no_grad():
            for x, y, _ in dv:
                out = model(x.to(dev))
                ps.append(psnr_t(out["J"], y.to(dev))); gates.append(out["gate"].mean().item())
        rec = dict(epoch=ep, step=step, loss=float(loss), **terms, val_psnr=float(np.mean(ps)),
                   val_gate=float(np.mean(gates)), sec=time.time() - t0)
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec)
        torch.save(model.state_dict(), os.path.join(a.out, "last.pt"))
        # model selection on the validation split; report test numbers on a SEPARATE split
        if rec["val_psnr"] > best:
            best = rec["val_psnr"]; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        if a.max_steps and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
