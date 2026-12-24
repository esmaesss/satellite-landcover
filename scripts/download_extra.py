"""Download the data missing from the team's raw archive (ham.zip).

Why this exists (see reports/DATA_QA.md):
  * ham/s2/36SVG/B03.tif is truncated: every full-resolution tile is unreadable.
  * ham/s2/36SWG and 36SWF (2025-09-17, orbit R064) cover only 15.6 % / 6.1 % of the tile.
  * The planned test tile 36SUG is missing.
  * GLO-30 DEM tiles only cover 32-34 E, 36-38 N; parts of 36SVG/36SWG/36SWF and all of 36SUG fall outside.

All sources are public and need no account:
  Sentinel-2 L2A: Microsoft Planetary Computer STAC (same source/convention as ham.zip, offset NOT removed).
  Copernicus GLO-30: AWS open data bucket copernicus-dem-30m.
  ESA WorldCover 2021: AWS open data bucket esa-worldcover.

Usage:  python scripts/download_extra.py --out data/extra
Files already present with the right size are skipped, so the script can be re-run.
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

import planetary_computer as pc
from pystac_client import Client

# scene ids chosen: cloud < 0.02 %, nodata 0 %, mid-September 2025 (same season / sun geometry as ham.zip)
SCENES = {
    "36SVG_B03_fix": ("S2C_MSIL2A_20250912T083611_R064_T36SVG_20250912T142415", ["B03"]),
    "36SWG": ("S2A_MSIL2A_20250911T082751_R021_T36SWG_20250911T120915", ["B02", "B03", "B04", "B08", "SCL"]),
    "36SWF": ("S2A_MSIL2A_20250911T082751_R021_T36SWF_20250911T120915", ["B02", "B03", "B04", "B08", "SCL"]),
    "36SUG": ("S2C_MSIL2A_20250912T083611_R064_T36SUG_20250912T142415", ["B02", "B03", "B04", "B08", "SCL"]),
    "36SVG": ("S2C_MSIL2A_20250912T083611_R064_T36SVG_20250912T142415", ["SCL"]),
    # SCL (cloud/water classes) for the team's partial 2025-09-17 scenes, kept as a 2nd date
    "36SWG_0917": ("S2B_MSIL2A_20250917T083559_R064_T36SWG_20250917T124612", ["SCL"]),
    "36SWF_0917": ("S2B_MSIL2A_20250917T083559_R064_T36SWF_20250917T130217", ["SCL"]),
}
DEM_TILES = [(36, 30), (36, 31), (37, 30), (37, 31), (36, 34), (37, 34)]
# ESA WorldCover 2021 v200 (10 m land cover, CC BY 4.0): forest / water / built-up masks and per-class error analysis
WORLDCOVER = ["N36E030", "N36E033"]
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif")


def fetch(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        size = int(r.headers.get("Content-Length", -1))
    if dst.exists() and dst.stat().st_size == size:
        print("skip", dst)
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if size > 0 and tmp.stat().st_size != size:
        raise IOError(f"size mismatch for {dst}: {tmp.stat().st_size} != {size}")
    tmp.rename(dst)
    print("ok  ", dst, f"{size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/extra")
    ap.add_argument("--only", choices=["all", "worldcover"], default="all")
    a = ap.parse_args()
    out = Path(a.out)
    for t in WORLDCOVER:
        url = WC_URL.format(t=t)
        fetch(url, out / "worldcover" / Path(url).name)
    if a.only == "worldcover":
        return
    cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    coll = cat.get_collection("sentinel-2-l2a")
    for key, (item_id, bands) in SCENES.items():
        item = coll.get_item(item_id)
        tile = key.split("_")[0]
        for b in bands:
            fetch(item.assets[b].href, out / "s2" / f"{tile}_{item_id[11:19]}" / f"{b}.tif")
    for lat, lon in DEM_TILES:
        url = DEM_URL.format(lat=lat, lon=lon)
        fetch(url, out / "dem" / Path(url).name)


if __name__ == "__main__":
    main()
