"""Fixed, non-overlapping 256x256 validation and test patches in the team contract format.

data/patches/<split>/
  girdi.npy   float16 (N, 4, 256, 256)  normalised reflectance, order B02,B03,B04,B08, 0 where unusable
  hedef.npy   float32 (N, 256, 256)     DEM minus patch mean over usable pixels [m], NaN where unusable
  mutlak.npy  float32 (N, 256, 256)     absolute GLO-30 height [m], NaN where unusable
  maske.npy   uint8   (N, 256, 256)     1 = usable pixel
  wc.npy      uint8   (N, 256, 256)     ESA WorldCover class
  konum.csv   one row per patch: scene, tile, row, col, UTM x/y of the upper-left corner, relief, terrain class
Patches sit on a world-aligned 2.56 km lattice, so a location covered by two overlapping tiles is stored once.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from .splits import PRIMARY, load_meta, reflectance, usable

MIN_USABLE = 0.9
TERRAIN = ("düz", "tepelik", "dağlık")


def terrain_thresholds(stats, n=4000, seed=1):
    """33 / 67 % quantiles of per-patch relief (std of the relative target) over training crops."""
    cand = np.load(C.PROC / "train_candidates.npy")
    rng = np.random.default_rng(seed)
    rel = []
    for si, r, c in cand[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]:
        s = C.SCENES[si]
        dem = np.load(C.PROC / "tiles" / s.tile / "dem.npy", mmap_mode="r")
        fl = np.load(C.PROC / "scenes" / s.id / "flags.npy", mmap_mode="r")
        z = np.asarray(dem[r:r + C.PATCH, c:c + C.PATCH], np.float64)
        m = usable(np.asarray(fl[r:r + C.PATCH, c:c + C.PATCH]))
        rel.append(z[m].std())
    return np.quantile(rel, [1 / 3, 2 / 3]).tolist()


def terrain_class(relief, q):
    return int(np.searchsorted(q, relief, side="right"))


def collect(split, scenes, x0, y0):
    seen, rows = set(), []
    P = C.PATCH
    for sid in scenes:
        m = load_meta(sid)
        a, _, c, _, e, f = m["transform"]
        lab = np.load(C.PROC / "scenes" / sid / "split.npy", mmap_mode="r")
        fl = np.load(C.PROC / "scenes" / sid / "flags.npy", mmap_mode="r")
        # first lattice row/col inside this tile (lattice anchored at the global grid origin)
        c_off = int(round(((x0 - c) / a) % P))
        r_off = int(round(((f - y0) / -e) % P))
        for r0 in range(r_off, C.TILE_PX - P + 1, P):
            for c0 in range(c_off, C.TILE_PX - P + 1, P):
                xu, yu = c + c0 * a, f + r0 * e
                if (xu, yu) in seen:
                    continue
                lb = lab[r0:r0 + P, c0:c0 + P]
                if not (lb == split).all():
                    continue
                u = usable(np.asarray(fl[r0:r0 + P, c0:c0 + P]))
                if u.mean() < MIN_USABLE:
                    continue
                seen.add((xu, yu))
                rows.append((sid, m["tile"], r0, c0, xu, yu))
    return rows


def write(split_name, split_code, scenes, stats, q):
    x0, y0 = stats["grid_origin"]
    rows = collect(split_code, scenes, x0, y0)
    N, P = len(rows), C.PATCH
    out = C.PATCHES / split_name
    out.mkdir(parents=True, exist_ok=True)
    mk = lambda n, dt, sh: np.lib.format.open_memmap(out / n, mode="w+", dtype=dt, shape=sh)
    G, H, A = mk("girdi.npy", np.float16, (N, 4, P, P)), mk("hedef.npy", np.float32, (N, P, P)), mk("mutlak.npy", np.float32, (N, P, P))
    M, W = mk("maske.npy", np.uint8, (N, P, P)), mk("wc.npy", np.uint8, (N, P, P))
    mean = np.array(stats["mean"], np.float32)[:, None, None]
    std = np.array(stats["std"], np.float32)[:, None, None]
    recs = []
    for i, (sid, tile, r0, c0, xu, yu) in enumerate(rows):
        d = C.PROC / "scenes" / sid
        img = np.load(d / "img.npy", mmap_mode="r")[:, r0:r0 + P, c0:c0 + P]
        u = usable(np.asarray(np.load(d / "flags.npy", mmap_mode="r")[r0:r0 + P, c0:c0 + P]))
        fl = np.asarray(np.load(d / "flags.npy", mmap_mode="r")[r0:r0 + P, c0:c0 + P])
        z = np.asarray(np.load(C.PROC / "tiles" / tile / "dem.npy", mmap_mode="r")[r0:r0 + P, c0:c0 + P], np.float32)
        wc = np.asarray(np.load(C.PROC / "tiles" / tile / "wc.npy", mmap_mode="r")[r0:r0 + P, c0:c0 + P])
        x = (reflectance(np.asarray(img)) - mean) / std
        x[:, ~u] = 0
        G[i] = x.astype(np.float16)
        zz = np.where(u, z, np.nan).astype(np.float32)
        A[i] = zz
        H[i] = zz - np.nanmean(zz.astype(np.float64))
        M[i] = u
        W[i] = wc
        rel = float(np.nanstd(zz.astype(np.float64)))
        recs.append({"idx": i, "scene": sid, "tile": tile, "row": r0, "col": c0, "x_ul": xu, "y_ul": yu,
                     "relief_m": rel, "terrain": TERRAIN[terrain_class(rel, q)],
                     "frac_usable": float(u.mean()), "frac_tree": float(((fl & C.F_TREE) > 0)[u].mean()),
                     "frac_built": float(((fl & C.F_BUILT) > 0)[u].mean())})
    for arr in (G, H, A, M, W):
        arr.flush()
    df = pd.DataFrame(recs)
    df.to_csv(out / "konum.csv", index=False)
    print(split_name, N, "patches;", df.terrain.value_counts().to_dict() if N else {})


def main():
    stats = json.loads((C.PROC / "stats.json").read_text())
    q = terrain_thresholds(stats)
    stats["terrain_q"] = q
    (C.PROC / "stats.json").write_text(json.dumps(stats, indent=2))
    print("terrain thresholds (relief std, m):", q)
    write("val", C.S_VAL, PRIMARY, stats, q)
    write("test", C.S_TEST, [s.id for s in C.SCENES if s.role == "test"], stats, q)


if __name__ == "__main__":
    main()
