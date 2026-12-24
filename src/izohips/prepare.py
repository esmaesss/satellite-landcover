"""Align every source onto the Sentinel-2 10 m grid of its tile and write memory-mapped arrays.

Output (data/processed):
  tiles/<TILE>/dem.npy    float32 (H, W)  GLO-30 bilinearly resampled to the tile grid, NaN outside coverage
  tiles/<TILE>/wc.npy     uint8   (H, W)  ESA WorldCover class (nearest), 0 outside coverage
  tiles/<TILE>/meta.json  transform, crs, shape
  scenes/<ID>/img.npy     uint16  (4, H, W) raw DN in B02,B03,B04,B08 order (offset kept; see config.BOA_OFFSET)
  scenes/<ID>/flags.npy   uint8   (H, W)  bit flags, see config.F_*
Raw files are only read, never written.
"""
import argparse
import json

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.warp import reproject, transform_bounds

from . import config as C


def _tile_grid(scene):
    with rasterio.open(scene.bands["B02"]) as r:
        assert r.crs.to_epsg() == C.EPSG, (scene.id, r.crs)
        assert r.res == (C.PIX, C.PIX) and r.shape == (C.TILE_PX, C.TILE_PX), (scene.id, r.res, r.shape)
        return r.transform, r.crs, r.shape, r.bounds


def _mosaic_to_grid(files, transform, crs, shape, bounds, resampling, dtype, fill):
    srcs = [rasterio.open(f) for f in files]
    try:
        b = transform_bounds(crs, srcs[0].crs, *bounds, densify_pts=51)
        m = 0.02  # degrees margin so bilinear has neighbours at the edges
        keep = [s for s in srcs if not (s.bounds.right < b[0] - m or s.bounds.left > b[2] + m or
                                        s.bounds.top < b[1] - m or s.bounds.bottom > b[3] + m)]
        assert keep, "no source tile overlaps the grid"
        arr, tr = merge(keep, bounds=(b[0] - m, b[1] - m, b[2] + m, b[3] + m), nodata=fill,
                        dtype=dtype, resampling=Resampling.nearest)
        out = np.full(shape, fill, dtype=dtype)
        reproject(arr[0], out, src_transform=tr, src_crs=keep[0].crs, src_nodata=fill,
                  dst_transform=transform, dst_crs=crs, dst_nodata=fill, resampling=resampling)
        return out
    finally:
        for s in srcs:
            s.close()


def prepare_tile(scene, force=False):
    d = C.PROC / "tiles" / scene.tile
    if (d / "meta.json").exists() and not force:
        return
    d.mkdir(parents=True, exist_ok=True)
    transform, crs, shape, bounds = _tile_grid(scene)
    dem = _mosaic_to_grid(C.dem_files(), transform, crs, shape, bounds, Resampling.bilinear, "float32", np.nan)
    np.save(d / "dem.npy", dem)
    wc = _mosaic_to_grid(C.worldcover_files(), transform, crs, shape, bounds, Resampling.nearest, "uint8", 0)
    np.save(d / "wc.npy", wc)
    meta = {"tile": scene.tile, "transform": list(transform)[:6], "epsg": C.EPSG, "shape": list(shape),
            "dem_valid_frac": float(np.isfinite(dem).mean()), "wc_valid_frac": float((wc > 0).mean())}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print("tile", scene.tile, meta)


def prepare_scene(scene, force=False):
    d = C.PROC / "scenes" / scene.id
    if (d / "meta.json").exists() and not force:
        return
    d.mkdir(parents=True, exist_ok=True)
    transform, crs, shape, _ = _tile_grid(scene)
    img = np.lib.format.open_memmap(d / "img.npy", mode="w+", dtype=np.uint16, shape=(4,) + tuple(shape))
    s2ok = np.ones(shape, bool)
    for i, b in enumerate(C.BANDS):
        with rasterio.open(scene.bands[b]) as r:
            assert r.transform == transform and r.crs == crs and r.shape == tuple(shape), (scene.id, b)
            a = r.read(1)
        img[i] = a
        s2ok &= a > 0
        del a
    img.flush()
    del img
    with rasterio.open(scene.scl) as r:
        assert r.crs == crs and np.allclose(r.bounds, rasterio.transform.array_bounds(*shape, transform)), scene.id
        scl = r.read(1, out_shape=tuple(shape), resampling=Resampling.nearest)
    t = C.PROC / "tiles" / scene.tile
    dem = np.load(t / "dem.npy", mmap_mode="r")
    wc = np.load(t / "wc.npy", mmap_mode="r")
    flags = np.zeros(shape, np.uint8)
    for cond, bit in ((s2ok, C.F_S2), (np.isfinite(dem), C.F_DEM), (np.isin(scl, C.SCL_BAD), C.F_BAD),
                      ((scl == C.SCL_WATER) | (wc == C.WC_WATER), C.F_WATER), (wc == C.WC_TREE, C.F_TREE),
                      (wc == C.WC_BUILT, C.F_BUILT)):
        flags |= cond.astype(np.uint8) * np.uint8(bit)   # stays uint8 (no int64 temporaries on a 7 GB machine)
    np.save(d / "flags.npy", flags)
    usable = (flags & (C.F_S2 | C.F_DEM)) == (C.F_S2 | C.F_DEM)
    usable &= (flags & (C.F_BAD | C.F_WATER)) == 0
    meta = {"scene": scene.id, "tile": scene.tile, "date": scene.date, "sun_az": scene.sun_az, "sun_el": scene.sun_el,
            "transform": list(transform)[:6], "frac_s2": float(s2ok.mean()), "frac_bad": float((flags & C.F_BAD > 0).mean()),
            "frac_water": float((flags & C.F_WATER > 0).mean()), "frac_tree": float((flags & C.F_TREE > 0).mean()),
            "frac_usable": float(usable.mean())}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print("scene", meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for s in C.SCENES:
        prepare_tile(s, a.force)
    for s in C.SCENES:
        prepare_scene(s, a.force)


if __name__ == "__main__":
    main()
