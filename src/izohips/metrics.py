"""Evaluation metrics, all in metres / degrees on usable pixels. Inputs per patch: p, t (H,W) metres, m (H,W) bool.

Level 1 (relative shape):  direction accuracy, Spearman rank correlation, slope / aspect error
Level 2 (metric height):   MAE, RMSE after removing each patch's mean
Metrics are reported at 10 m and at 30 m (3x3 mean), the true resolution of the GLO-30 label.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr


def center(p, m):
    return p - p[m].mean()


def down3(z, m):
    """3x3 block mean -> 30 m grid; a block is valid only if all 9 pixels are usable"""
    H, W = (z.shape[0] // 3) * 3, (z.shape[1] // 3) * 3
    zz = np.where(m, z, 0.0)[:H, :W].reshape(H // 3, 3, W // 3, 3)
    mm = m[:H, :W].reshape(H // 3, 3, W // 3, 3)
    return zz.sum((1, 3)) / 9.0, mm.all((1, 3))


def slope_aspect(z, pix):
    gy, gx = np.gradient(z, pix)          # gy along rows (southwards), gx along columns (eastwards)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360   # downslope direction, 0 = north, clockwise
    return slope, aspect


def direction_accuracy(p, t, m, offsets=(3, 10), min_dh=1.0):
    """share of pixel pairs (horizontal and vertical, `offsets` px apart) whose up/down order is right;
    pairs whose true height difference is below min_dh metres are ambiguous in the label and skipped"""
    hit = tot = 0
    for k in offsets:
        for sa, sb in ((np.s_[:, k:], np.s_[:, :-k]), (np.s_[k:, :], np.s_[:-k, :])):
            sel = m[sa] & m[sb]
            dt, dp = t[sa] - t[sb], p[sa] - p[sb]
            sel &= np.abs(dt) >= min_dh
            hit += int((np.sign(dp[sel]) == np.sign(dt[sel])).sum())
            tot += int(sel.sum())
    return hit / tot if tot else np.nan, tot


def patch_metrics(p, t, m, pix=10.0, rng=None):
    p = center(p.astype(np.float64), m)
    t = t.astype(np.float64)
    e = p[m] - t[m]
    out = {"mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()), "bias_free_std": e.std(),
           "relief": t[m].std()}
    rng = rng or np.random.default_rng(0)
    idx = np.flatnonzero(m)
    sub = rng.choice(idx, size=min(5000, idx.size), replace=False)
    out["spearman"] = spearmanr(p.ravel()[sub], t.ravel()[sub]).statistic if t.ravel()[sub].std() > 0 else np.nan
    out["pearson"] = np.corrcoef(p.ravel()[sub], t.ravel()[sub])[0, 1] if t.ravel()[sub].std() > 0 else np.nan
    out["dir_acc"], out["dir_pairs"] = direction_accuracy(p, t, m)
    # 30 m
    p3, m3 = down3(p, m)
    t3, _ = down3(t, m)
    e3 = p3[m3] - t3[m3]
    e3 = e3 - e3.mean()
    out["mae30"] = np.abs(e3).mean() if e3.size else np.nan
    out["rmse30"] = np.sqrt((e3 ** 2).mean()) if e3.size else np.nan
    sp, ap = slope_aspect(p3, pix * 3)
    st, at = slope_aspect(t3, pix * 3)
    # np.gradient uses the 4 neighbours (central differences): a block counts only if it and its 4 neighbours are
    # valid, otherwise masked neighbours (filled with 0) would corrupt its slope; borders are one-sided -> excluded
    inner = binary_erosion(m3, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), border_value=False)
    out["slope_mae"] = np.abs(sp - st)[inner].mean() if inner.any() else np.nan
    steep = inner & (st > 2.0)    # aspect is undefined on flat ground
    d = np.abs(ap - at) % 360
    d = np.minimum(d, 360 - d)
    out["aspect_mae"] = d[steep].mean() if steep.any() else np.nan
    out["aspect_n"] = int(steep.sum())
    return out


def aggregate(rows, weight_key=None):
    """mean over patches (each patch counts once)"""
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float, np.floating, np.integer))]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
