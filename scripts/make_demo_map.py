"""Contour-line (izohips) demo on the held-out test area: true vs predicted relief, with error and uncertainty.

  PYTHONPATH=src python scripts/make_demo_map.py --run unet_r34 [--unc_run unet_r34_unc]
Reads outputs/<run>_sug_demo.tif written by izohips.infer (sug_0912, row 5888, col 384, 3072 px = 30.72 km).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from izohips import config as C

ROW, COL, SIZE = 5888, 384, 3072
STEP = 3                                  # display at 30 m (label resolution)
INK, MUTED, SERIES = "#1f1f1f", "#8c8c8c", "#257de0"


def hillshade(z, az=315.0, alt=45.0, px=30.0):
    gy, gx = np.gradient(z, px)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(az), np.radians(alt)
    return np.clip(np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--unc_run", default="unet_r34_unc")
    ap.add_argument("--interval", type=float, default=50.0)
    a = ap.parse_args()
    sl = np.s_[ROW:ROW + SIZE:STEP, COL:COL + SIZE:STEP]
    d = C.PROC / "scenes" / "sug_0912"
    img = np.load(d / "img.npy", mmap_mode="r")
    rgb = np.stack([img[i][sl] for i in (2, 1, 0)], -1).astype(np.float32)
    rgb = np.clip((rgb - C.BOA_OFFSET) / C.BOA_SCALE / 0.3, 0, 1) ** 0.8
    dem = np.asarray(np.load(C.PROC / "tiles" / "36SUG" / "dem.npy", mmap_mode="r")[sl], np.float64)
    fl = np.asarray(np.load(d / "flags.npy", mmap_mode="r")[sl])
    usable = ((fl & C.F_DEM) > 0) & ((fl & (C.F_BAD | C.F_WATER)) == 0)
    with rasterio.open(C.ROOT / "outputs" / f"{a.run}_sug_demo.tif") as f:
        pred = f.read(1)[::STEP, ::STEP].astype(np.float64)
    ok = usable & np.isfinite(pred) & np.isfinite(dem)
    true_rel = dem - dem[ok].mean()
    pred_rel = pred - pred[ok].mean()
    err = np.where(ok, np.abs(pred_rel - true_rel), np.nan)
    stats = {"area_km": SIZE * C.PIX / 1000, "mae_m": float(np.nanmean(err)), "relief_std_m": float(true_rel[ok].std()),
             "pearson": float(np.corrcoef(pred_rel[ok], true_rel[ok])[0, 1]), "interval_m": a.interval}
    unc = None
    up = C.ROOT / "outputs" / f"{a.unc_run}_sug_demo_uncertainty.tif"
    if up.exists():
        with rasterio.open(up) as f:
            unc = f.read(1)[::STEP, ::STEP]
    # Long-wavelength part: the model only knows relief inside ~2.56 km windows. Split every field into a trend
    # (moving mean over 2.56 km) and local detail; "anchored" = trend from a coarse DEM + detail from the model.
    from scipy.ndimage import uniform_filter
    win = int(round(C.PATCH * C.PIX / (C.PIX * STEP)))                    # 2.56 km in display pixels

    def trend(z):
        w = ok.astype(np.float64)
        return uniform_filter(np.where(ok, z, 0.0), win) / np.maximum(uniform_filter(w, win), 1e-6)

    anchored = pred_rel - trend(pred_rel) + trend(true_rel)
    local_err = np.where(ok, np.abs(anchored - true_rel), np.nan)
    stats["mae_anchored_coarse_dem_m"] = float(np.nanmean(local_err))
    stats["mae_trend_only_m"] = float(np.nanmean(np.where(ok, np.abs(trend(true_rel) - true_rel), np.nan)))
    stats["pearson_local_detail"] = float(np.corrcoef((pred_rel - trend(pred_rel))[ok], (true_rel - trend(true_rel))[ok])[0, 1])

    ext = [0, SIZE * C.PIX / 1000, 0, SIZE * C.PIX / 1000]
    fig, ax = plt.subplots(2, 3, figsize=(15, 10.4), constrained_layout=True)
    ax = ax.ravel()
    # zoom window: 7.68 km around the most rugged 7.68 km block
    zs = 256 * 3 // STEP
    rs = [(r, c) for r in range(0, ok.shape[0] - zs, zs // 2) for c in range(0, ok.shape[1] - zs, zs // 2)
          if ok[r:r + zs, c:c + zs].mean() > 0.98]
    r0, c0 = max(rs, key=lambda rc: true_rel[rc[0]:rc[0] + zs, rc[1]:rc[1] + zs].std())
    km = lambda px: px * STEP * C.PIX / 1000
    ax[0].imshow(rgb, extent=ext)
    ax[0].add_patch(plt.Rectangle((km(c0), ext[3] - km(r0 + zs)), km(zs), km(zs), fill=False, ec="white", lw=1.5))
    ax[0].set_title("Sentinel-2 RGB (model input); box = zoom", color=INK)
    for i, (z, title) in enumerate([(true_rel, "GLO-30 truth"), (pred_rel, f"Prediction ({a.run})")], start=1):
        ax[i].imshow(hillshade(np.where(ok, z, np.nanmean(z[ok]))), cmap="gray", extent=ext, vmin=0, vmax=1)
        ax[i].set_title(f"{title}: hillshade", color=INK)
    zt, zp = true_rel[r0:r0 + zs, c0:c0 + zs], anchored[r0:r0 + zs, c0:c0 + zs]
    zext = [0, km(zs), 0, km(zs)]
    lv = np.arange(np.floor(min(zt.min(), zp.min()) / a.interval) * a.interval, max(zt.max(), zp.max()) + a.interval, a.interval)
    ax[3].imshow(hillshade(zt), cmap="gray", extent=zext, vmin=0, vmax=1, alpha=0.6)
    ax[3].contour(zt, levels=lv, colors=INK, linewidths=0.8, extent=zext, origin="upper", negative_linestyles="solid")
    ax[3].contour(zp, levels=lv, colors=SERIES, linewidths=0.8, extent=zext, origin="upper", negative_linestyles="solid")
    ax[3].plot([], [], color=INK, label="GLO-30 truth")
    ax[3].plot([], [], color=SERIES, label="prediction (coarse-anchored)")
    ax[3].legend(loc="lower left", fontsize=8, framealpha=0.85)
    ax[3].set_title(f"Zoom 7.7 km: contours every {a.interval:.0f} m", color=INK)
    im = ax[4].imshow(err, cmap="Oranges", extent=ext, vmin=0, vmax=np.nanpercentile(err, 98))
    ax[4].set_title(f"|error|, relative to 30 km mean (MAE {stats['mae_m']:.0f} m)", color=INK)
    fig.colorbar(im, ax=ax[4], shrink=0.75, label="m")
    im = ax[5].imshow(local_err, cmap="Oranges", extent=ext, vmin=0, vmax=np.nanpercentile(local_err, 98))
    ax[5].set_title(f"|error| with 2.56 km trend from coarse DEM (MAE {stats['mae_anchored_coarse_dem_m']:.0f} m)", color=INK)
    fig.colorbar(im, ax=ax[5], shrink=0.75, label="m")
    for x in ax:
        x.set_xlabel("km", color=MUTED)
        x.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle(f"Held-out test area, Beyşehir (36SUG), 30.7 × 30.7 km, relief std {stats['relief_std_m']:.0f} m. "
                 f"Local-detail correlation r = {stats['pearson_local_detail']:.3f}", color=INK)
    if unc is not None:                                  # separate uncertainty figure
        f2, x2 = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
        im = x2[0].imshow(np.where(ok, unc, np.nan), cmap="Purples", extent=ext, vmin=0, vmax=np.nanpercentile(unc, 98))
        f2.colorbar(im, ax=x2[0], shrink=0.8, label="m")
        x2[0].set_title(f"Predicted uncertainty b ({a.unc_run}, val-calibrated)", color=INK)
        x2[1].imshow(rgb, extent=ext)
        x2[1].set_title("Sentinel-2 RGB", color=INK)
        f2.savefig(C.REPORTS / "figures" / "fig8_uncertainty_demo.png", dpi=120)
    out = C.REPORTS / "figures" / "fig7_izohips_demo.png"
    fig.savefig(out, dpi=130)
    (C.REPORTS / "figures" / "fig7_izohips_demo.json").write_text(json.dumps(stats, indent=2))
    print(out, stats)


if __name__ == "__main__":
    main()
