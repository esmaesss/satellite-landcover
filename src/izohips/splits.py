"""Spatial train / val / test split, normalisation statistics, training-crop candidates and fixed patches.

Leakage rules (all distances in world UTM metres, so overlapping tiles get the same answer):
  * test  = tile 36SUG west of (min x of every training tile) - 2560 m. Sentinel-2 tiles overlap by ~9.8 km, so the
            overlap strip with 36SVG plus a 256-px buffer is excluded from the test set.
  * val   = 20.48 km x 20.48 km cells on a global grid over the training tiles, stratified by relief.
  * train = everything else in the training tiles, minus a 2560 m (256 px) buffer around every val cell.
  * A training crop must lie completely inside train-labelled pixels.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import config as C

CELL = 2048 * C.PIX           # 20480 m
BUF = C.PATCH                 # 256 px gap
VAL_FRAC = 0.15
PRIMARY = ("svg_0912", "swg_0911", "swf_0911")   # one acquisition per training tile (val / stats use these)


def load_meta(sid):
    return json.loads((C.PROC / "scenes" / sid / "meta.json").read_text())


def world_xy(meta, rows, cols):
    a, b, c, d, e, f = meta["transform"]
    return c + (cols + 0.5) * a, f + (rows + 0.5) * e


def grid_origin():
    ms = [load_meta(s) for s in PRIMARY]
    x0 = min(m["transform"][2] for m in ms)
    y0 = max(m["transform"][5] for m in ms)
    return x0, y0


def train_min_x():
    return min(load_meta(s.id)["transform"][2] for s in C.SCENES if s.role == "train")


def usable(flags):
    good = (flags & (C.F_S2 | C.F_DEM)) == (C.F_S2 | C.F_DEM)
    return good & ((flags & (C.F_BAD | C.F_WATER)) == 0)


def choose_val_cells(seed=0):
    x0, y0 = grid_origin()
    stats = {}  # (cy, cx) -> [usable count, sum, sumsq, count]
    for sid in PRIMARY:
        m = load_meta(sid)
        dem = np.load(C.PROC / "tiles" / m["tile"] / "dem.npy", mmap_mode="r")[::3, ::3]
        fl = np.load(C.PROC / "scenes" / sid / "flags.npy", mmap_mode="r")[::3, ::3]
        rows = np.arange(0, C.TILE_PX, 3)
        x, _ = world_xy(m, np.zeros(1), rows)
        _, y = world_xy(m, rows, np.zeros(1))
        cx = np.floor((x - x0) / CELL).astype(int)
        cy = np.floor((y0 - y) / CELL).astype(int)
        u = usable(np.asarray(fl))
        dem = np.asarray(dem, np.float64)
        for j in np.unique(cy):
            rsel = cy == j
            for i in np.unique(cx):
                csel = cx == i
                uu = u[np.ix_(rsel, csel)]
                dd = dem[np.ix_(rsel, csel)][uu]
                s = stats.setdefault((int(j), int(i)), [0, 0.0, 0.0, 0, 0])
                s[0] += uu.sum(); s[1] += dd.sum(); s[2] += (dd ** 2).sum(); s[3] += dd.size; s[4] += uu.size
    cells = []
    for k, (nu, sm, sq, n, ntot) in stats.items():
        if n == 0:
            continue
        std = np.sqrt(max(sq / n - (sm / n) ** 2, 0))
        cells.append((k, nu / max(ntot, 1), std))
    # only cells that are fully inside a scene footprint and mostly usable may become validation
    full = (2048 // 3 + 1) ** 2 * 0.95
    elig = [c for c in cells if c[1] >= 0.7 and stats[c[0]][4] >= full]
    rng = np.random.default_rng(seed)
    relief = np.array([c[2] for c in elig])
    q = np.quantile(relief, [1 / 3, 2 / 3])
    chosen = []
    for lo, hi in ((-np.inf, q[0]), (q[0], q[1]), (q[1], np.inf)):
        grp = [c for c in elig if lo < c[2] <= hi]
        k = max(1, int(round(VAL_FRAC * len(grp))))
        idx = rng.choice(len(grp), size=k, replace=False)
        chosen += [grp[i][0] for i in sorted(idx)]
    return sorted(chosen), {"n_cells": len(cells), "n_eligible": len(elig), "relief_q": q.tolist()}


def label_scene(sid, val_cells, x0, y0, xmin_train):
    m = load_meta(sid)
    role = C.SCENE_BY_ID[sid].role
    H = W = C.TILE_PX
    if role == "test":
        cols = np.arange(W)
        x, _ = world_xy(m, np.zeros(1), cols)
        lab = np.zeros((H, W), np.uint8)
        lab[:, x < xmin_train - BUF * C.PIX] = C.S_TEST
        return lab
    rows = np.arange(-BUF, H + BUF)
    cols = np.arange(-BUF, W + BUF)
    x, _ = world_xy(m, np.zeros(1), cols)
    _, y = world_xy(m, rows, np.zeros(1))
    cx = np.floor((x - x0) / CELL).astype(int)
    cy = np.floor((y0 - y) / CELL).astype(int)
    vs = set(map(tuple, val_cells))
    vr = np.array([[ (j, i) in vs for i in np.unique(cx)] for j in np.unique(cy)])
    ui, ix = np.unique(cx, return_inverse=True)
    uj, iy = np.unique(cy, return_inverse=True)
    val = vr[np.ix_(iy, ix)].astype(np.uint8)
    dil = maximum_filter1d(maximum_filter1d(val, 2 * BUF + 1, axis=0), 2 * BUF + 1, axis=1)
    val = val[BUF:-BUF, BUF:-BUF].astype(bool)
    near = dil[BUF:-BUF, BUF:-BUF].astype(bool) & ~val
    lab = np.full((H, W), C.S_TRAIN, np.uint8)
    lab[val] = C.S_VAL
    lab[near] = C.S_IGNORE
    return lab


def block_sum(a, b):
    h, w = a.shape[0] // b, a.shape[1] // b
    return a[:h * b, :w * b].reshape(h, b, w, b).sum((1, 3))


def window_sum(bs, k):
    """sum of k x k blocks for every top-left block position"""
    ii = np.pad(bs.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]


def reflectance(img_u16):
    return (img_u16.astype(np.float32) - C.BOA_OFFSET) / C.BOA_SCALE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    x0, y0 = grid_origin()
    xmin = train_min_x()
    val_cells, info = choose_val_cells(a.seed)
    print("val cells", len(val_cells), info)
    for s in C.SCENES:
        lab = label_scene(s.id, val_cells, x0, y0, xmin)
        np.save(C.PROC / "scenes" / s.id / "split.npy", lab)
        print(s.id, {k: float((lab == v).mean()) for k, v in (("train", 1), ("val", 2), ("test", 3), ("ignore", 0))})

    # ---- normalisation statistics from training pixels of training scenes only
    rng = np.random.default_rng(a.seed)
    samples, cand = [], []
    hs, gs = [], []
    B, K = 16, C.PATCH // 16
    for si, s in enumerate(C.SCENES):
        if s.role != "train":
            continue
        d = C.PROC / "scenes" / s.id
        fl = np.load(d / "flags.npy")
        lab = np.load(d / "split.npy")
        ok = usable(fl)
        tr = lab == C.S_TRAIN
        img = np.load(d / "img.npy", mmap_mode="r")
        r, c = np.nonzero((ok & tr)[::7, ::7])
        if r.size:
            pick = rng.choice(r.size, size=min(r.size, 200_000), replace=False)
            samples.append(reflectance(img[:, r[pick] * 7, c[pick] * 7]).T)
        # crop candidates on a 16-px lattice: fully train-labelled and >= 90 % usable
        ntr = window_sum(block_sum(tr.astype(np.int32), B), K)
        nok = window_sum(block_sum((ok & tr).astype(np.int32), B), K)
        rr, cc = np.nonzero((ntr == C.PATCH ** 2) & (nok >= 0.9 * C.PATCH ** 2))
        cand.append(np.stack([np.full(rr.size, si), rr * B, cc * B], 1))
        # target statistics from non-overlapping train patches
        dem = np.load(C.PROC / "tiles" / s.tile / "dem.npy", mmap_mode="r")
        # (memory-safe: 600 random crops per scene, 4096 random pixels each)
        for k in rng.choice(rr.size, size=min(600, rr.size), replace=False):
            r0, c0 = rr[k] * B, cc[k] * B
            m = ok[r0:r0 + C.PATCH, c0:c0 + C.PATCH]
            z = np.asarray(dem[r0:r0 + C.PATCH, c0:c0 + C.PATCH], np.float64)
            t = (z - z[m].mean())[m]
            gx = np.diff(z, axis=1)[m[:, 1:] & m[:, :-1]]
            gy = np.diff(z, axis=0)[m[1:] & m[:-1]]
            for arr, dst in ((t, hs), (gx, gs), (gy, gs)):
                dst.append(rng.choice(arr, size=min(4096, arr.size), replace=False).astype(np.float32))
        del fl, lab, ok, tr, ntr, nok
    X = np.concatenate(samples)
    cand = np.concatenate(cand)
    stats = {"band_order": list(C.BANDS), "mean": X.mean(0).tolist(), "std": X.std(0).tolist(),
             "sigma_h": float(np.concatenate(hs).std()), "sigma_g": float(np.concatenate(gs).std()),
             "n_pixels": int(X.shape[0]), "n_candidates": int(cand.shape[0]),
             "val_cells": val_cells, "grid_origin": [x0, y0], "cell_m": CELL, "buffer_px": BUF,
             "test_x_max": xmin - BUF * C.PIX, "seed": a.seed, **info}
    np.save(C.PROC / "train_candidates.npy", cand.astype(np.int32))
    (C.PROC / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "val_cells"}, indent=2))


if __name__ == "__main__":
    main()
