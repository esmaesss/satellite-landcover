"""Image <-> DEM co-registration check (the GLO-30 half-pixel warning in the data guide).

For rugged windows of every primary scene, a hillshade is computed from the resampled DEM with the scene's own sun
azimuth / elevation, then shifted by sub-pixel offsets (-3..3 px, 0.25 px step) and correlated with the image
brightness (high-pass filtered). If the DEM is correctly registered the correlation peaks at (0, 0).
Writes reports/qa/alignment.json and reports/qa/alignment.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from izohips import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = 512
OFFS = np.arange(-3, 3.001, 0.25)


def hillshade(z, az, el, pix=10.0):
    gy, gx = np.gradient(z, pix)
    # rows grow southwards: north component of the gradient is -gy
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)                          # azimuth of downslope direction measured from north
    azr, zen = np.radians(az), np.radians(90 - el)
    return np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(azr - aspect)   # max when the slope faces the sun


def hp(a):
    return a - gaussian_filter(a, 8)


def main():
    res = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, sid in zip(axes, ("svg_0912", "swg_0911", "swf_0911")):
        s = C.SCENE_BY_ID[sid]
        img = np.load(C.PROC / "scenes" / sid / "img.npy", mmap_mode="r")
        dem = np.load(C.PROC / "tiles" / s.tile / "dem.npy", mmap_mode="r")
        fl = np.load(C.PROC / "scenes" / sid / "flags.npy", mmap_mode="r")
        # rugged windows: highest DEM relief on a coarse grid
        cands = []
        for r in range(W, C.TILE_PX - 2 * W, W):
            for c in range(W, C.TILE_PX - 2 * W, W):
                z = dem[r:r + W:8, c:c + W:8]
                f = fl[r:r + W:8, c:c + W:8]
                if np.isfinite(z).all() and ((f & (C.F_BAD | C.F_WATER)) == 0).mean() > 0.98 and (f & C.F_S2).all():
                    cands.append((float(np.std(z)), r, c))
        cands.sort(reverse=True)
        surf = np.zeros((len(OFFS), len(OFFS)))
        for _, r, c in cands[:12]:
            z = np.asarray(dem[r - 8:r + W + 8, c - 8:c + W + 8], np.float64)
            hs = hillshade(z, s.sun_az, s.sun_el)
            b = np.asarray(img[:3, r:r + W, c:c + W], np.float64).mean(0)
            hb = hp(b)
            for i, dy in enumerate(OFFS):
                for j, dx in enumerate(OFFS):
                    hsh = shift(hs, (dy, dx), order=1, mode="nearest")[8:-8, 8:-8]
                    surf[i, j] += np.corrcoef(hp(hsh).ravel(), hb.ravel())[0, 1]
        surf /= min(12, len(cands))
        i, j = np.unravel_index(surf.argmax(), surf.shape)
        res[sid] = {"best_dy_px": float(OFFS[i]), "best_dx_px": float(OFFS[j]), "corr_at_best": float(surf[i, j]),
                    "corr_at_zero": float(surf[len(OFFS) // 2, len(OFFS) // 2]), "n_windows": min(12, len(cands)),
                    "sun_az": s.sun_az, "sun_el": s.sun_el}
        im = ax.imshow(surf, extent=[OFFS[0], OFFS[-1], OFFS[-1], OFFS[0]], cmap="viridis")
        ax.plot(OFFS[j], OFFS[i], "r+", ms=14, mew=2)
        ax.set_title(f"{sid}: tepe (dy={OFFS[i]:+.2f}, dx={OFFS[j]:+.2f}) px\nr={surf[i, j]:.3f}  (0,0'da r={res[sid]['corr_at_zero']:.3f})", fontsize=9)
        ax.set_xlabel("DEM kaydırma x [piksel, 10 m]")
        ax.set_ylabel("DEM kaydırma y [piksel]")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Görüntü–DEM hizalama kontrolü: gölgelendirilmiş kabartma ile parlaklık korelasyonu", fontsize=11)
    fig.tight_layout()
    out = C.REPORTS / "qa"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "alignment.png", dpi=110)
    (out / "alignment.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
