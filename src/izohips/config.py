"""Single source of truth for paths, scenes and fixed constants."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw_zip" / "ham"          # team archive, never modified
EXTRA = ROOT / "data" / "extra"                  # scripts/download_extra.py
PROC = ROOT / "data" / "processed"               # memmaps written by prepare.py
PATCHES = ROOT / "data" / "patches"              # fixed val/test patches (team contract format)
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"

EPSG = 32636                     # UTM 36N, common grid of all Sentinel-2 tiles used
PIX = 10.0                       # metres per pixel
TILE_PX = 10980
PATCH = 256

# Sentinel-2 L2A, processing baseline >= 04.00 (all scenes here are 05.11): reflectance = (DN - 1000) / 10000
BOA_OFFSET = 1000.0
BOA_SCALE = 10000.0
BANDS = ("B02", "B03", "B04", "B08")             # storage / team-contract order (blue, green, red, nir)
MODEL_ORDER = (2, 1, 0, 3)                       # fed to networks as (red, green, blue, nir) to match ImageNet RGB

# SCL classes treated as unusable: 0 no data, 1 saturated/defective, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
SCL_BAD = (0, 1, 3, 8, 9, 10, 11)
SCL_WATER = 6
WC_TREE, WC_BUILT, WC_WATER = 10, 50, 80
WC_NAMES = {10: "Ağaç örtüsü", 20: "Çalılık", 30: "Çayır", 40: "Tarım", 50: "Yapılaşma", 60: "Çıplak/seyrek",
            70: "Kar/buz", 80: "Su", 90: "Sulak alan", 95: "Mangrov", 100: "Yosun/liken"}

# flag bits in flags.npy
F_S2 = 1 << 0        # all four bands > 0
F_DEM = 1 << 1       # DEM finite
F_BAD = 1 << 2       # cloud / shadow / snow / saturated (SCL)
F_WATER = 1 << 3     # SCL water or WorldCover water
F_TREE = 1 << 4      # WorldCover tree cover
F_BUILT = 1 << 5     # WorldCover built-up

# split labels in split.npy
S_IGNORE, S_TRAIN, S_VAL, S_TEST = 0, 1, 2, 3


@dataclass(frozen=True)
class Scene:
    id: str
    tile: str
    date: str
    bands: dict = field(hash=False)        # band -> path
    scl: Path = None
    sun_az: float = 0.0
    sun_el: float = 0.0
    role: str = "train"                    # train | test


def _ham(tile, b):
    return RAW / "s2" / tile / f"{b}.tif"


def _ex(folder, b):
    return EXTRA / "s2" / folder / f"{b}.tif"


SCENES = [
    # 36SVG: team archive, except B03 which is truncated in ham.zip and re-downloaded (identical scene)
    Scene("svg_0912", "36SVG", "2025-09-12",
          {"B02": _ham("36SVG", "B02"), "B03": _ex("36SVG_20250912", "B03"),
           "B04": _ham("36SVG", "B04"), "B08": _ham("36SVG", "B08")},
          _ex("36SVG_20250912", "SCL"), 155.6, 54.2),
    Scene("swg_0911", "36SWG", "2025-09-11", {b: _ex("36SWG_20250911", b) for b in BANDS},
          _ex("36SWG_20250911", "SCL"), 153.0, 54.0),
    Scene("swf_0911", "36SWF", "2025-09-11", {b: _ex("36SWF_20250911", b) for b in BANDS},
          _ex("36SWF_20250911", "SCL"), 152.5, 54.8),
    # team archive scenes (orbit edge, 15.6 % / 6.1 % coverage): kept as a second acquisition date of the same ground
    Scene("swg_0917", "36SWG", "2025-09-17", {b: _ham("36SWG", b) for b in BANDS},
          _ex("36SWG_20250917", "SCL"), 158.9, 52.8),
    Scene("swf_0917", "36SWF", "2025-09-17", {b: _ham("36SWF", b) for b in BANDS},
          _ex("36SWF_20250917", "SCL"), 158.6, 53.7),
    # held-out test tile (Beyşehir); only the part >= 2.56 km away from every training tile is used
    Scene("sug_0912", "36SUG", "2025-09-12", {b: _ex("36SUG_20250912", b) for b in BANDS},
          _ex("36SUG_20250912", "SCL"), 153.8, 53.8, role="test"),
]
SCENE_BY_ID = {s.id: s for s in SCENES}
TILES = sorted({s.tile for s in SCENES})


def dem_files():
    return sorted(list((RAW / "dem").glob("*.tif")) + list((EXTRA / "dem").glob("*.tif")))


def worldcover_files():
    return sorted((EXTRA / "worldcover").glob("*.tif"))
