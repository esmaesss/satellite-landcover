"""PyTorch datasets.

TrainCrops : random 256x256 crops drawn on the fly from training pixels (memmaps), target centred per crop.
FixedPatches: the stored val / test patches (data/patches/<split>).
Both return (x, t, m): x float32 (4,H,W) in MODEL_ORDER (R,G,B,NIR), t float32 (1,H,W) relative height in metres
(0 where unusable), m bool (1,H,W) usable mask.
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C
from .splits import reflectance, usable


def load_stats():
    return json.loads((C.PROC / "stats.json").read_text())


class TrainCrops(Dataset):
    def __init__(self, n_per_epoch, stats, augment="photometric", scenes=None, seed=0):
        self.n = n_per_epoch
        self.mean = np.array(stats["mean"], np.float32)[:, None, None]
        self.std = np.array(stats["std"], np.float32)[:, None, None]
        cand = np.load(C.PROC / "train_candidates.npy")
        if scenes is not None:
            keep = [i for i, s in enumerate(C.SCENES) if s.id in scenes]
            cand = cand[np.isin(cand[:, 0], keep)]
        self.cand = cand
        self.augment = augment
        self.seed = seed
        self.epoch = 0          # set by the training loop before each epoch -> new, reproducible crops
        self._mm = {}

    def __len__(self):
        return self.n

    def _arrays(self, si):
        if si not in self._mm:   # opened lazily inside each worker
            s = C.SCENES[si]
            d = C.PROC / "scenes" / s.id
            t = C.PROC / "tiles" / s.tile
            self._mm[si] = (np.load(d / "img.npy", mmap_mode="r"), np.load(d / "flags.npy", mmap_mode="r"),
                            np.load(t / "dem.npy", mmap_mode="r"))
        return self._mm[si]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        si, r, c = self.cand[rng.integers(len(self.cand))]
        r += rng.integers(0, 16)   # candidates are on a 16-px lattice; jitter inside the lattice cell
        c += rng.integers(0, 16)
        r, c = min(r, C.TILE_PX - C.PATCH), min(c, C.TILE_PX - C.PATCH)
        img, fl, dem = self._arrays(si)
        P = C.PATCH
        x = (reflectance(np.asarray(img[:, r:r + P, c:c + P])) - self.mean) / self.std
        m = usable(np.asarray(fl[r:r + P, c:c + P]))
        z = np.asarray(dem[r:r + P, c:c + P], np.float64)
        if self.augment in ("photometric", "photometric+rot"):
            x = x * rng.uniform(0.9, 1.1, (4, 1, 1)).astype(np.float32) + rng.normal(0, 0.1, (4, 1, 1)).astype(np.float32)
        if self.augment == "photometric+rot":     # ablation only: breaks the fixed sun direction
            k = int(rng.integers(4))
            x, m, z = np.rot90(x, k, (1, 2)), np.rot90(m, k), np.rot90(z, k)
            if rng.random() < 0.5:
                x, m, z = x[:, :, ::-1], m[:, ::-1], z[:, ::-1]
        x = np.where(m[None], x, 0).astype(np.float32)
        t = np.where(m, z - z[m].mean(), 0).astype(np.float32)
        x = x[list(C.MODEL_ORDER)]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(t))[None], \
            torch.from_numpy(np.ascontiguousarray(m))[None]


class FixedPatches(Dataset):
    def __init__(self, split, idx=None):
        d = C.PATCHES / split
        self.g = np.load(d / "girdi.npy", mmap_mode="r")
        self.h = np.load(d / "hedef.npy", mmap_mode="r")
        self.m = np.load(d / "maske.npy", mmap_mode="r")
        self.idx = np.arange(len(self.g)) if idx is None else np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = np.asarray(self.g[j], np.float32)[list(C.MODEL_ORDER)]
        m = np.asarray(self.m[j]).astype(bool)
        t = np.nan_to_num(np.asarray(self.h[j], np.float32))
        return torch.from_numpy(x), torch.from_numpy(t)[None], torch.from_numpy(m)[None]
