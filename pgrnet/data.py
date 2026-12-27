"""Datasets. A paired dataset is two folders with matching file names
(raw/ and reference/), plus a split file listing the names to use."""
from __future__ import annotations

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXT = (".png", ".jpg", ".jpeg", ".bmp")


def read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def list_names(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))


def read_split(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def to_tensor(im):
    return torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1)


class PairedDataset(Dataset):
    def __init__(self, raw_dir, ref_dir, names, size=256, train=True, cache_ram=False):
        self.raw_dir, self.ref_dir, self.names = raw_dir, ref_dir, names
        self.size, self.train = size, train
        self.cache_ram = cache_ram
        self._cache = {}
        if cache_ram:
            for n in names:
                x = read_rgb(os.path.join(raw_dir, n))
                y = read_rgb(os.path.join(ref_dir, n))
                if y.shape[:2] != x.shape[:2]:
                    y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
                if not train:
                    x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
                    y = cv2.resize(y, (size, size), interpolation=cv2.INTER_AREA)
                else:
                    # pre-scale short side to int(size * 1.25) so per-epoch crops stay fast in RAM
                    cap = int(round(size * 1.25))
                    if min(x.shape[:2]) > cap:
                        s = cap / min(x.shape[:2])
                        hw = (max(size, round(x.shape[1] * s)), max(size, round(x.shape[0] * s)))
                        x = cv2.resize(x, hw, interpolation=cv2.INTER_AREA)
                        y = cv2.resize(y, hw, interpolation=cv2.INTER_AREA)
                self._cache[n] = (x, y)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        if self.cache_ram:
            x, y = self._cache[n]
            if not self.train:
                return to_tensor(np.ascontiguousarray(x)), to_tensor(np.ascontiguousarray(y)), n
        else:
            x, y = read_rgb(os.path.join(self.raw_dir, n)), read_rgb(os.path.join(self.ref_dir, n))
            if y.shape[:2] != x.shape[:2]:
                y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
        if self.train:
            # resize short side, random crop, random flip
            s = self.size / min(x.shape[:2]) * random.uniform(1.0, 1.25)
            hw = (max(self.size, round(x.shape[1] * s)), max(self.size, round(x.shape[0] * s)))
            x, y = cv2.resize(x, hw, interpolation=cv2.INTER_AREA), cv2.resize(y, hw, interpolation=cv2.INTER_AREA)
            t, l = random.randint(0, x.shape[0] - self.size), random.randint(0, x.shape[1] - self.size)
            x, y = x[t:t + self.size, l:l + self.size], y[t:t + self.size, l:l + self.size]
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
        else:
            x = cv2.resize(x, (self.size, self.size), interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(np.ascontiguousarray(x)), to_tensor(np.ascontiguousarray(y)), n


class UnpairedDataset(Dataset):
    def __init__(self, raw_dir, names=None, size=256):
        self.raw_dir, self.size = raw_dir, size
        self.names = names or list_names(raw_dir)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        x = cv2.resize(read_rgb(os.path.join(self.raw_dir, n)), (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(x), n
