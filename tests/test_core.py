"""Correctness tests. Run: PYTHONPATH=src .venv/bin/python -m pytest -q tests"""
import json

import numpy as np
import pytest
import torch

from izohips import config as C
from izohips.losses import HeightLoss, grad_l1, masked_center
from izohips.metrics import direction_accuracy, patch_metrics
from izohips.models import build_model

HAVE_DATA = (C.PROC / "stats.json").exists()


# ---------------------------------------------------------------- losses
def test_loss_zero_for_perfect_prediction_up_to_offset():
    torch.manual_seed(0)
    t = torch.randn(2, 1, 32, 32) * 50
    m = torch.rand(2, 1, 32, 32) > 0.2
    t = masked_center(t, m) * m          # centred target, like the datasets produce
    sh, sg = 80.0, 1.7
    pred = (t + 123.0) / sh               # arbitrary constant offset must not matter
    for kind in ("l1",):
        loss, parts = HeightLoss(sh, sg, lam=1.0, kind=kind)(pred, t, m)
        assert loss.item() < 1e-5, parts


def test_gradient_loss_value():
    p = torch.zeros(1, 1, 4, 4)
    t = torch.arange(4.).repeat(4, 1)[None, None]      # +1 per column
    m = torch.ones_like(t, dtype=torch.bool)
    assert grad_l1(p, t, m).item() == pytest.approx(0.5)  # x-term 1, y-term 0


def test_mask_excludes_pixels():
    t = torch.zeros(1, 1, 8, 8)
    m = torch.ones_like(t, dtype=torch.bool)
    m[..., :4, :] = False
    pred = torch.zeros(1, 1, 8, 8)
    pred[..., :4, :] = 1e6                               # garbage where masked
    loss, _ = HeightLoss(1.0, 1.0, lam=0.0)(pred, t, m)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_laplace_loss_finite_and_uncertainty_used():
    t = torch.randn(1, 1, 16, 16)
    m = torch.ones_like(t, dtype=torch.bool)
    out = torch.zeros(1, 2, 16, 16)
    l0, _ = HeightLoss(1.0, 1.0, 0.0, "laplace")(out, t, m)
    out[:, 1] = 2.0
    l1, _ = HeightLoss(1.0, 1.0, 0.0, "laplace")(out, t, m)
    assert torch.isfinite(l0) and l0 != l1


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("name", ["zero", "mlp", "cnn", "unet"])
def test_models_shape(name):
    m = build_model(name, out_ch=2, pretrained=False)
    y = m(torch.randn(2, 4, 64, 64))
    assert y.shape == (2, 2, 64, 64)


def test_first_conv_matches_imagenet_rgb():
    import segmentation_models_pytorch as smp
    ref = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).encoder.conv1.weight
    m = build_model("unet", out_ch=1, pretrained=True)
    w = m.encoder.conv1.weight
    assert torch.allclose(w[:, :3] * 4 / 3, ref, atol=1e-6)            # exact RGB filters, same channel order
    assert torch.allclose(w[:, 3] * 4 / 3, ref.mean(1), atol=1e-6)      # NIR = mean of RGB filters


# ---------------------------------------------------------------- metrics
def test_metrics_perfect_and_inverted():
    yy, xx = np.mgrid[0:96, 0:96]
    t = 3.0 * xx + 0.5 * yy + 10 * np.sin(yy / 7.0)
    t = t - t.mean()
    m = np.ones_like(t, bool)
    good = patch_metrics(t + 55.0, t, m)
    assert good["mae"] < 1e-9 and good["dir_acc"] == 1.0 and good["spearman"] > 0.999
    assert good["slope_mae"] < 1e-6 and good["aspect_mae"] < 1e-6
    bad = patch_metrics(-t, t, m)
    assert bad["dir_acc"] == 0.0 and bad["spearman"] < -0.999


def test_direction_accuracy_skips_flat_pairs():
    t = np.zeros((20, 20))
    p = np.random.default_rng(0).normal(size=(20, 20))
    acc, n = direction_accuracy(p, t, np.ones_like(t, bool))
    assert n == 0 and np.isnan(acc)


# ---------------------------------------------------------------- data / leakage
@pytest.mark.skipif(not HAVE_DATA, reason="prepared data missing")
def test_no_train_pixel_near_val_or_test_in_world_coordinates():
    from izohips.splits import load_meta
    stats = json.loads((C.PROC / "stats.json").read_text())
    step = 8
    pts = {C.S_TRAIN: [], C.S_VAL: [], C.S_TEST: []}
    for s in C.SCENES:
        meta = load_meta(s.id)
        a, _, c, _, e, f = meta["transform"]
        lab = np.load(C.PROC / "scenes" / s.id / "split.npy", mmap_mode="r")[::step, ::step]
        rr, cc = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
        x, y = c + (cc * step + 0.5) * a, f + (rr * step + 0.5) * e
        for k in pts:
            sel = lab == k
            pts[k].append(np.stack([x[sel], y[sel]], 1))
    tr, va, te = (np.concatenate(pts[k]) for k in (C.S_TRAIN, C.S_VAL, C.S_TEST))
    from scipy.spatial import cKDTree
    d_val, _ = cKDTree(va).query(tr, k=1)
    d_test, _ = cKDTree(te).query(tr, k=1)
    # 2560 m buffer minus the sampling step diagonal
    assert d_val.min() >= 2560 - step * 10 * 1.5, d_val.min()
    assert d_test.min() >= 2560 - step * 10 * 1.5, d_test.min()
    assert te[:, 0].max() < stats["test_x_max"]


@pytest.mark.skipif(not HAVE_DATA, reason="prepared data missing")
def test_training_crops_never_touch_val_or_test():
    from izohips.dataset import TrainCrops, load_stats
    ds = TrainCrops(300, load_stats(), seed=3)
    rng = np.random.default_rng(0)
    for i in rng.integers(0, 300, 60):
        r_ = np.random.default_rng((ds.seed, ds.epoch, int(i)))
        si, r, c = ds.cand[r_.integers(len(ds.cand))]
        r, c = min(r + r_.integers(0, 16), C.TILE_PX - 256), min(c + r_.integers(0, 16), C.TILE_PX - 256)
        lab = np.load(C.PROC / "scenes" / C.SCENES[si].id / "split.npy", mmap_mode="r")[r:r + 256, c:c + 256]
        assert not np.isin(lab, (C.S_VAL, C.S_TEST)).any()
        x, t, m = ds[int(i)]
        assert x.shape == (4, 256, 256) and torch.isfinite(x).all() and torch.isfinite(t).all()
        assert abs(float(t[m].mean())) < 1e-3


@pytest.mark.skipif(not HAVE_DATA, reason="prepared data missing")
def test_fixed_patches_targets_centred():
    h = np.load(C.PATCHES / "test" / "hedef.npy", mmap_mode="r")
    for i in range(0, len(h), max(1, len(h) // 25)):
        assert abs(np.nanmean(h[i].astype(np.float64))) < 1e-3


def test_l1_scale_recovers_amplitude():
    from izohips.evaluate import l1_scale
    rng = np.random.default_rng(0)
    p = rng.normal(size=(3, 32, 32)).astype(np.float32)
    t = 2.0 * p
    t[0, :4] += 100.0                                     # outliers must not move an L1 estimate much
    m = np.ones_like(p, bool)
    assert abs(l1_scale(p, t, m) - 2.0) < 0.02


def test_multiscale_grad_k1_equals_single_scale_and_detects_coarse_error():
    from izohips.losses import multiscale_grad
    torch.manual_seed(0)
    p, t = torch.randn(2, 1, 64, 64), torch.randn(2, 1, 64, 64)
    m = torch.rand(2, 1, 64, 64) > 0.1
    assert torch.allclose(multiscale_grad(p, t, m, 1.7, 1), grad_l1(p, t, m) / 1.7)
    yy, xx = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing="ij")
    ramp = (xx * 0.5)[None, None]                     # large-scale tilt error
    full = torch.ones_like(ramp, dtype=torch.bool)
    assert multiscale_grad(ramp, torch.zeros_like(ramp), full, 1.0, 4) > 0
    assert multiscale_grad(t, t, full, 1.0, 4) == 0


def test_sliding_window_stitching_recovers_global_surface():
    """Each window prediction only knows heights relative to its own mean; the least-squares offset solve must
    reassemble a seamless global surface (no seams at window borders), also with a masked hole and odd sizes."""
    from izohips.infer import predict_area

    class EchoRed(torch.nn.Module):          # returns the (normalised) red channel as height
        def forward(self, x):
            return x[:, :1].float()

    H, W = 600, 700
    yy, xx = np.mgrid[0:H, 0:W]
    surf = 0.004 * xx + 0.002 * yy + 0.5 * np.sin(xx / 90.0)          # smooth terrain, values within [0, ~4.5]
    img = np.full((4, H, W), 2000, np.uint16)
    img[2] = np.round(1000 + 10000 * surf).astype(np.uint16)           # B04 -> model channel 0 (red)
    valid = np.ones((H, W), bool)
    valid[200:260, 300:380] = False
    stats = {"mean": [0, 0, 0, 0], "std": [1, 1, 1, 1], "sigma_h": 1.0}
    rel, unc, info = predict_area(EchoRed(), {}, img, valid, stats, dev="cpu", bs=8)
    truth = (np.round(1000 + 10000 * surf) - 1000) / 10000
    truth = truth - truth[valid].mean()
    err = np.abs(rel - truth)[valid]
    assert err.max() < 1e-3, err.max()
    assert info["residual_offset_rms_m"] < 1e-4
    assert np.isnan(rel[~valid]).all() and unc is None
    # inputs outside inmask must be ignored exactly as in training (zeroed), output still written there
    inm = valid.copy(); inm[400:450, 100:200] = False
    img2 = img.copy(); img2[:, 400:450, 100:200] = 60000                                # garbage (e.g. lake glint)
    rel2, _, _ = predict_area(EchoRed(), {}, img2, valid, stats, dev="cpu", bs=8, inmask=inm)
    assert np.isfinite(rel2[valid]).all()
    assert np.abs(rel2 - truth)[inm].max() < 0.05                                       # garbage never leaks in


def test_uncertainty_factor_restores_nominal_coverage():
    from izohips.evaluate import uncertainty_factor, calibration
    rng = np.random.default_rng(0)
    b_true = rng.uniform(2, 30, (8, 64, 64)).astype(np.float32)
    t = rng.laplace(0, b_true).astype(np.float32)          # residual ~ Laplace(0, b_true)
    pred, M = np.zeros_like(t), np.ones(t.shape, bool)
    b_pred = b_true / 2.0                                     # over-confident model
    k = uncertainty_factor(pred, b_pred, t, M)
    assert abs(k - 2.0) < 0.1, k
    assert abs(calibration(pred, b_pred * k, t, M)["coverage_90"] - 0.9) < 0.01


def test_experiment_table_stays_rectangular_when_settings_are_added(tmp_path):
    import csv
    from izohips.train import append_experiment
    t = tmp_path / "experiments.csv"
    append_experiment(t, {"name": "a", "lr": 1e-3, "mae": 30.0})
    append_experiment(t, {"name": "b", "lr": 3e-4, "grad_scales": 4, "mae": 25.0})   # new column, different order
    rows = list(csv.DictReader(open(t)))
    assert [r["name"] for r in rows] == ["a", "b"]
    assert rows[0]["grad_scales"] == "" and rows[1]["grad_scales"] == "4" and rows[1]["mae"] == "25.0"
    assert len({len(r) for r in csv.reader(open(t))}) == 1


def test_slope_error_ignores_blocks_next_to_masked_pixels():
    """masked pixels must not leak into the slope of neighbouring valid blocks: for two planes the true slope
    error is the same constant everywhere, also next to a masked lake that cuts through 3x3 blocks"""
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float64)
    m = np.ones((96, 96), bool)
    m[40:50, 41:52] = False                                   # lake, not aligned with the 3x3 blocks
    t, p = 2.0 * xx, 1.0 * xx                                 # 11.31 deg vs 5.71 deg at 10 m pixels
    t, p = t - t[m].mean(), p - p[m].mean()
    want = np.degrees(np.arctan(0.2)) - np.degrees(np.arctan(0.1))
    r = patch_metrics(p, t, m)
    assert abs(r["slope_mae"] - want) < 1e-9, (r["slope_mae"], want)
    assert r["aspect_mae"] < 1e-9
