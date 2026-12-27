"""Fast GPU-resident training/validation loop helper for Kaggle T4 runs.

Preloads all split images into GPU VRAM once as uint8 tensors (~0.2 GB for UIEB,
~0.7 GB for SYN), performs random rescale [1.0, 1.25], random 256x256 crop, and
random horizontal flip on GPU, keeping exact hyperparameters (bs=8, lr=2e-4,
AdamW wd=1e-4, cosine schedule, fp16 convs / fp32 IFM & loss).
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pgrnet.data import read_rgb, read_split
from pgrnet.losses import PGRLoss
from pgrnet.model import PGRNet, count_params


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def psnr_t(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def preload_to_gpu(raw_dir, ref_dir, names, size, dev, is_train):
    """Store resized uint8 CHW tensors on GPU."""
    xs, ys = [], []
    cap = int(round(size * 1.25)) if is_train else size
    for n in names:
        x = read_rgb(os.path.join(raw_dir, n))
        y = read_rgb(os.path.join(ref_dir, n))
        if y.shape[:2] != x.shape[:2]:
            y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
        if not is_train:
            x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, (size, size), interpolation=cv2.INTER_AREA)
        else:
            # match short side to cap=int(size*1.25) so per-batch GPU crop only downscales
            s = cap / min(x.shape[:2])
            hw = (max(cap, round(x.shape[1] * s)), max(cap, round(x.shape[0] * s)))
            if (x.shape[1], x.shape[0]) != hw:
                x = cv2.resize(x, hw, interpolation=cv2.INTER_AREA)
                y = cv2.resize(y, hw, interpolation=cv2.INTER_AREA)
        xs.append(torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).to(dev, non_blocking=True))
        ys.append(torch.from_numpy(np.ascontiguousarray(y)).permute(2, 0, 1).to(dev, non_blocking=True))
    if not is_train:
        return torch.stack(xs), torch.stack(ys)
    return xs, ys


def make_batch(xs, ys, idxs, size):
    bx, by = [], []
    for i in idxs:
        x = xs[i].float() * (1.0 / 255.0)
        y = ys[i].float() * (1.0 / 255.0)
        _, h, w = x.shape
        # random rescale factor in [1.0, 1.25] relative to short side == size
        scale = (size / min(h, w)) * random.uniform(1.0, 1.25)
        nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
        if nh != h or nw != w:
            x = F.interpolate(x[None], size=(nh, nw), mode="area")[0]
            y = F.interpolate(y[None], size=(nh, nw), mode="area")[0]
        top = random.randint(0, nh - size)
        left = random.randint(0, nw - size)
        x = x[:, top:top + size, left:left + size]
        y = y[:, top:top + size, left:left + size]
        if random.random() < 0.5:
            x = x.flip(-1)
            y = y.flip(-1)
        bx.append(x)
        by.append(y)
    return torch.stack(bx), torch.stack(by)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True); p.add_argument("--ref", required=True)
    p.add_argument("--train-split", required=True); p.add_argument("--val-split", required=True)
    p.add_argument("--mode", default="full")
    p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
    p.add_argument("--size", type=int, default=256); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--val-bs", type=int, default=16)
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--w-ssim", type=float, default=0.2); p.add_argument("--w-phys", type=float, default=0.1)
    p.add_argument("--w-gate", type=float, default=0.01); p.add_argument("--w-tv", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = bool(a.amp and dev == "cuda")

    tr_names = read_split(a.train_split)
    va_names = read_split(a.val_split)
    assert not (set(tr_names) & set(va_names)), "train and validation splits overlap"

    t_load = time.time()
    tr_x, tr_y = preload_to_gpu(a.raw, a.ref, tr_names, a.size, dev, is_train=True)
    va_x, va_y = preload_to_gpu(a.raw, a.ref, va_names, a.size, dev, is_train=False)
    print(f"Preloaded {len(tr_names)} train + {len(va_names)} val to {dev} in {time.time()-t_load:.1f}s", flush=True)

    model = PGRNet(a.base, a.depth, a.mode).to(dev)
    crit = PGRLoss(a.w_ssim, a.w_phys, a.w_gate, a.w_tv)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    n_steps = len(tr_names) // a.bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * n_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cfg = vars(a) | {"params": count_params(model), "device": dev, "torch": torch.__version__,
                     "amp_active": use_amp, "gpu_resident": True}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    log = open(os.path.join(a.out, "log.jsonl"), "w")
    best, step = -1.0, 0
    order = list(range(len(tr_names)))

    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        random.shuffle(order)
        for bi in range(n_steps):
            idxs = order[bi * a.bs:(bi + 1) * a.bs]
            x, y = make_batch(tr_x, tr_y, idxs, a.size)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            with torch.amp.autocast("cuda", enabled=False):
                loss, terms = crit({k: v.float() if torch.is_tensor(v) else v for k, v in out.items()}, x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

        model.eval()
        ps, gates = [], []
        with torch.no_grad():
            for vi in range(0, len(va_names), a.val_bs):
                vx = va_x[vi:vi + a.val_bs].float() * (1.0 / 255.0)
                vy = va_y[vi:vi + a.val_bs].float() * (1.0 / 255.0)
                vo = model(vx)
                vj = vo["J"].float()
                mse = ((vj - vy) ** 2).flatten(1).mean(1).clamp(min=1e-10)
                ps.extend((10 * torch.log10(1.0 / mse)).tolist())
                gates.extend(vo["gate"].float().flatten(1).mean(1).tolist())

        rec = dict(epoch=ep, step=step, loss=float(loss), **terms,
                   val_psnr=float(np.mean(ps)), val_gate=float(np.mean(gates)),
                   sec=time.time() - t0)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if ep in (0, 1, 9, 49, 99, 149, a.epochs - 1):
            print(rec, flush=True)
        if rec["val_psnr"] > best:
            best = rec["val_psnr"]
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    torch.save(model.state_dict(), os.path.join(a.out, "last.pt"))


if __name__ == "__main__":
    main()
