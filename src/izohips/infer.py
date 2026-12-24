"""Large-area inference with seamless stitching -> GeoTIFF (input for contour generation, Kişi C).

The model predicts height relative to each window's own mean, so every window has an unknown offset. Windows are
predicted with 50 % overlap; the offsets o_i are solved jointly by least squares so that overlapping windows agree
(min sum_{i~j} (mean_overlap(p_i - p_j) + o_i - o_j)^2, with sum o_i = 0), then windows are blended with a smooth
(Hann) weight. Without this step contour lines would show straight seams at window borders.

  PYTHONPATH=src python -m izohips.infer --run unet_r34 --scene sug_0912 --row 2000 --col 1000 --size 2048 --out x.tif
Optionally --anchor_dem sets the absolute level from the mean of GLO-30 over the area (demo only, stated in report).
"""
import argparse
import json

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

from . import config as C
from .evaluate import load_run
from .splits import reflectance, usable


def hann2d(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w).astype(np.float32) + 1e-3


@torch.no_grad()
def predict_area(model, a, img, valid, stats, win=256, stride=128, dev="cuda", bs=16, inmask=None):
    """img: (4,H,W) uint16 DN; valid: (H,W) bool, where an output is written; inmask: (H,W) bool, pixels whose input
    is used (default = valid). As in training, inputs outside inmask (cloud, shadow, water) are set to 0 and window
    means / overlap offsets are computed on inmask only; the network still predicts a continuous surface there.
    Returns relative height [m] (H,W), uncertainty b [m] or None, info."""
    inmask = valid if inmask is None else (inmask & valid)
    H, W = valid.shape
    assert H >= win and W >= win
    mean = np.array(stats["mean"], np.float32)[:, None, None]
    std = np.array(stats["std"], np.float32)[:, None, None]
    rs = list(range(0, H - win + 1, stride)) + ([H - win] if (H - win) % stride else [])
    cs = list(range(0, W - win + 1, stride)) + ([W - win] if (W - win) % stride else [])
    pos = [(r, c) for r in rs for c in cs]
    preds, scales = [], []
    sh = stats["sigma_h"]
    for k in range(0, len(pos), bs):
        xs, ms = [], []
        for r, c in pos[k:k + bs]:
            x = (reflectance(np.asarray(img[:, r:r + win, c:c + win])) - mean) / std
            m = inmask[r:r + win, c:c + win]
            x[:, ~m] = 0
            xs.append(x[list(C.MODEL_ORDER)])
            ms.append(m)
        x = torch.from_numpy(np.stack(xs)).to(dev)
        if a.get("bands") == "rgb":
            x[:, 3] = 0
        out = model(x).float()          # fp32 inference
        p = out[:, 0].cpu().numpy() * sh
        for j, m in enumerate(ms):
            p[j] -= p[j][m].mean() if m.any() else p[j].mean()
        preds += list(p)
        if out.shape[1] == 2:
            scales += list((torch.exp(out[:, 1].clamp(-7, 7)) * sh).cpu().numpy())
    # ---- joint offsets
    n = len(pos)
    eqs = []
    for i in range(n):
        ri, ci = pos[i]
        for j in range(i + 1, n):
            rj, cj = pos[j]
            r0, r1 = max(ri, rj), min(ri, rj) + win
            c0, c1 = max(ci, cj), min(ci, cj) + win
            if r1 - r0 < 32 or c1 - c0 < 32:
                continue
            ov = inmask[r0:r1, c0:c1]
            if ov.mean() < 0.3:
                continue
            a_ = preds[i][r0 - ri:r1 - ri, c0 - ci:c1 - ci][ov].mean()
            b_ = preds[j][r0 - rj:r1 - rj, c0 - cj:c1 - cj][ov].mean()
            eqs.append((i, j, b_ - a_))      # o_i - o_j = mean(p_j) - mean(p_i)
    A = lil_matrix((len(eqs) + 1, n))
    rhs = np.zeros(len(eqs) + 1)
    for e, (i, j, d) in enumerate(eqs):
        A[e, i], A[e, j], rhs[e] = 1.0, -1.0, d
    A[len(eqs), :] = 1.0                      # gauge: offsets sum to zero
    off = lsqr(A.tocsr(), rhs, atol=1e-10, btol=1e-10)[0] if eqs else np.zeros(n)
    # ---- blend
    acc = np.zeros((H, W), np.float64)
    wsum = np.zeros((H, W), np.float64)
    sacc = np.zeros((H, W), np.float64) if scales else None
    w = hann2d(win)
    for k, (r, c) in enumerate(pos):
        acc[r:r + win, c:c + win] += w * (preds[k] + off[k])
        wsum[r:r + win, c:c + win] += w
        if scales:
            sacc[r:r + win, c:c + win] += w * scales[k]
    rel = (acc / np.maximum(wsum, 1e-9)).astype(np.float32)
    rel -= rel[inmask].mean() if inmask.any() else rel[valid].mean()
    rel[~valid] = np.nan
    unc = None
    if scales:
        unc = (sacc / np.maximum(wsum, 1e-9)).astype(np.float32)
        unc[~valid] = np.nan
    seam = float(np.sqrt(np.mean([(off[i] - off[j] - d) ** 2 for i, j, d in eqs]))) if eqs else 0.0
    return rel, unc, {"n_windows": n, "n_overlaps": len(eqs), "residual_offset_rms_m": seam}


def write_geotiff(path, arr, transform, nodata=np.nan, desc="relative height [m]"):
    prof = {"driver": "GTiff", "height": arr.shape[0], "width": arr.shape[1], "count": 1, "dtype": "float32",
            "crs": f"EPSG:{C.EPSG}", "transform": transform, "nodata": nodata, "compress": "deflate",
            "tiled": True, "blockxsize": 256, "blockysize": 256}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.set_band_description(1, desc)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", default="sug_0912")
    ap.add_argument("--row", type=int, required=True)
    ap.add_argument("--col", type=int, required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor_dem", action="store_true")
    a = ap.parse_args(argv)
    stats = json.loads((C.PROC / "stats.json").read_text())
    model, args, _ = load_run(a.run)
    s = C.SCENE_BY_ID[a.scene]
    d = C.PROC / "scenes" / s.id
    sl = np.s_[a.row:a.row + a.size, a.col:a.col + a.size]
    img = np.load(d / "img.npy", mmap_mode="r")[(slice(None),) + sl]
    fl = np.asarray(np.load(d / "flags.npy", mmap_mode="r")[sl])
    valid = (fl & C.F_S2) > 0           # output everywhere the image exists (continuous surface for contouring)
    clear = valid & ((fl & (C.F_BAD | C.F_WATER)) == 0)   # inputs used, exactly as in training (no DEM needed)
    rel, unc, info = predict_area(model, args, img, valid, stats, inmask=clear)
    meta = json.loads((d / "meta.json").read_text())
    t = Affine(*meta["transform"]) * Affine.translation(a.col, a.row)
    if a.anchor_dem:
        dem = np.asarray(np.load(C.PROC / "tiles" / s.tile / "dem.npy", mmap_mode="r")[sl])
        rel = rel + np.nanmean(dem[clear])
        info["anchored_to_glo30_mean"] = True
    write_geotiff(a.out, rel, t, desc="height [m]" if a.anchor_dem else "relative height [m]")
    if unc is not None:
        kf = C.RUNS / a.run / "uncertainty_factor.json"          # val-fitted recalibration (evaluate.py --split val)
        k = json.loads(kf.read_text())["k"] if kf.exists() else 1.0
        write_geotiff(a.out.replace(".tif", "_uncertainty.tif"), unc * k, t,
                      desc=f"Laplace scale b [m], recalibrated x{k:.3f} on validation")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
