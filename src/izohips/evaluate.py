"""Evaluate a trained run on the fixed val / test patches.

  PYTHONPATH=src python -m izohips.evaluate --run unet_r34 --split test
Writes runs/<run>/eval_<split>/ : metrics.json (overall, per terrain, forest excluded, per land-cover class,
uncertainty calibration), per_patch.csv, and figures.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config as C
from .dataset import FixedPatches, load_stats
from .losses import masked_center
from .metrics import aggregate, patch_metrics
from .models import build_model

FOREST_FREE = 0.10   # a patch counts as "forest-free" if < 10 % of its usable pixels are WorldCover tree cover


def load_run(run, dev="cuda"):
    ck = torch.load(C.RUNS / run / "best.pt", map_location=dev, weights_only=False)
    a = ck["args"]
    model = build_model(a["model"], out_ch=2 if a["uncertainty"] else 1, encoder=a["encoder"],
                        pretrained=False, dropout=a["dropout"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, a, ck


@torch.no_grad()
def predict_patches(model, a, split, sh, dev="cuda", bs=32):
    ds = FixedPatches(split)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    preds, scales = [], []
    for x, t, m in dl:
        x, m = x.to(dev), m.to(dev)
        if a.get("bands") == "rgb":
            x[:, 3] = 0
        out = model(x).float()          # full fp32 for reported metrics (training uses bf16 autocast)
        p = masked_center(out[:, :1] * sh, m)[:, 0]
        preds.append(p.cpu().numpy().astype(np.float32))
        if out.shape[1] == 2:
            scales.append((torch.exp(out[:, 1].clamp(-7, 7)) * sh).cpu().numpy().astype(np.float32))  # Laplace b [m]
    return np.concatenate(preds), (np.concatenate(scales) if scales else None)


def l1_scale(pred, H, M, n=2_000_000, seed=0):
    """L1-optimal global amplitude factor s = argmin sum |s*p - t| = weighted median of t/p with weights |p|.
    Fitted on the validation split only and then applied unchanged to the test split."""
    p = pred[M].astype(np.float64)
    t = np.nan_to_num(np.asarray(H))[M].astype(np.float64)
    keep = np.abs(p) > 1e-3
    p, t = p[keep], t[keep]
    if p.size > n:
        idx = np.random.default_rng(seed).choice(p.size, n, replace=False)
        p, t = p[idx], t[idx]
    r, w = t / p, np.abs(p)
    o = np.argsort(r)
    cw = np.cumsum(w[o])
    return float(r[o][np.searchsorted(cw, cw[-1] / 2)])


def uncertainty_factor(pred, scale, H, M, q=0.9, n=3_000_000, seed=0):
    """Post-hoc recalibration of the Laplace scale (one global factor k, b -> k*b), fitted on the validation split:
    k = q-quantile of |r| / (b ln(1/(1-q))), so that the central q interval |r| <= k b ln(1/(1-q)) covers q of the
    validation pixels. Training-set NLL makes b too small on unseen data; this is the regression analogue of
    temperature scaling. Applied unchanged to the test split."""
    r = np.abs(pred - np.nan_to_num(np.asarray(H)))[M]
    b = np.asarray(scale, np.float32)[M]
    if r.size > n:
        idx = np.random.default_rng(seed).choice(r.size, n, replace=False)
        r, b = r[idx], b[idx]
    return float(np.quantile(r / (b * np.log(1 / (1 - q))), q))


def calibration(pred, scale, H, M, nbins=10):
    """Laplace: E|r| = b. Bins by predicted b; also coverage of the central 90 % interval (|r| <= b ln 10)."""
    r = np.abs(pred - np.nan_to_num(H))[M]
    b = scale[M]
    sub = np.random.default_rng(0).choice(r.size, size=min(r.size, 2_000_000), replace=False)
    r, b = r[sub], b[sub]
    edges = np.quantile(b, np.linspace(0, 1, nbins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (b >= lo) & (b <= hi)
        rows.append({"b_mean": float(b[s].mean()), "abs_err_mean": float(r[s].mean()), "n": int(s.sum())})
    cov90 = float((r <= b * np.log(10)).mean())
    cov50 = float((r <= b * np.log(2)).mean())
    corr = float(np.corrcoef(b, r)[0, 1])
    return {"bins": rows, "coverage_90": cov90, "coverage_50": cov50, "corr_b_abs_err": corr}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="recompute metrics from saved pred.npy/scale.npy (no GPU)")
    a = ap.parse_args(argv)
    stats = load_stats()
    sh = stats["sigma_h"]
    out = C.RUNS / a.run / f"eval_{a.split}"
    if a.reuse and (out / "pred.npy").exists():
        ck = torch.load(C.RUNS / a.run / "best.pt", map_location="cpu", weights_only=False)
        args = ck["args"]
        pred = np.load(out / "pred.npy")
        scale = np.load(out / "scale.npy").astype(np.float32) if (out / "scale.npy").exists() else None
    else:
        model, args, ck = load_run(a.run)
        pred, scale = predict_patches(model, args, a.split, sh)
    d = C.PATCHES / a.split
    H = np.load(d / "hedef.npy", mmap_mode="r")
    M = np.load(d / "maske.npy", mmap_mode="r").astype(bool)
    WC = np.load(d / "wc.npy", mmap_mode="r")
    info = pd.read_csv(d / "konum.csv")
    rng = np.random.default_rng(0)
    rows = []
    wc_err = {}
    for i in range(len(info)):
        t = np.nan_to_num(np.asarray(H[i], np.float64))
        m = np.asarray(M[i])
        r = patch_metrics(pred[i], t, m, rng=rng)
        r.update({"idx": i, "terrain": info.terrain[i], "frac_tree": info.frac_tree[i], "scene": info.scene[i]})
        rows.append(r)
        e = np.abs((pred[i] - pred[i][m].mean()) - t)
        wc = np.asarray(WC[i])
        for k in np.unique(wc[m]):
            s = m & (wc == k)
            acc = wc_err.setdefault(int(k), [0.0, 0])
            acc[0] += float(e[s].sum()); acc[1] += int(s.sum())
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_patch.csv", index=False)
    num = [c for c in df.columns if c not in ("terrain", "scene")]
    res = {"run": a.run, "split": a.split, "n_patches": len(df), "best_epoch": ck["epoch"],
           "overall": aggregate(df[num].to_dict("records")),
           "forest_free": aggregate(df[df.frac_tree < FOREST_FREE][num].to_dict("records")),
           "n_forest_free": int((df.frac_tree < FOREST_FREE).sum()),
           "by_terrain": {k: {**aggregate(g[num].to_dict("records")), "n": len(g)} for k, g in df.groupby("terrain")},
           "mae_by_landcover_pixel": {C.WC_NAMES.get(k, str(k)): {"mae_m": v[0] / v[1], "n_pixels": v[1]}
                                      for k, v in sorted(wc_err.items()) if v[1] > 10000}}
    # ---- amplitude calibration fitted on val (never on test)
    vp = C.RUNS / a.run / "eval_val" / "pred.npy"
    if a.split == "test" and vp.exists() and args["model"] != "zero":
        dv = C.PATCHES / "val"
        s_amp = l1_scale(np.load(vp), np.load(dv / "hedef.npy", mmap_mode="r"),
                         np.load(dv / "maske.npy", mmap_mode="r").astype(bool))
        rows_c = []
        for i in range(len(info)):
            t = np.nan_to_num(np.asarray(H[i], np.float64))
            r = patch_metrics(pred[i] * s_amp, t, np.asarray(M[i]), rng=np.random.default_rng(i))
            r.update({"terrain": info.terrain[i], "frac_tree": info.frac_tree[i]})
            rows_c.append(r)
        dc = pd.DataFrame(rows_c)
        numc = [c for c in dc.columns if c != "terrain"]
        res["amplitude_calibrated"] = {
            "scale_from_val": s_amp, "overall": aggregate(dc[numc].to_dict("records")),
            "forest_free": aggregate(dc[dc.frac_tree < FOREST_FREE][numc].to_dict("records")),
            "by_terrain": {k: aggregate(g[numc].to_dict("records")) for k, g in dc.groupby("terrain")}}
    if scale is not None:
        res["uncertainty"] = calibration(pred, scale, np.asarray(H), np.asarray(M))
        np.save(out / "scale.npy", scale.astype(np.float16))
        if a.split == "val":                       # fit the recalibration factor on val only
            k = uncertainty_factor(pred, scale, np.asarray(H), np.asarray(M))
            (C.RUNS / a.run / "uncertainty_factor.json").write_text(json.dumps({"k": k, "fitted_on": "val", "q": 0.9}))
        kf = C.RUNS / a.run / "uncertainty_factor.json"
        if kf.exists():
            k = json.loads(kf.read_text())["k"]
            res["uncertainty_recalibrated"] = {"k_from_val": k, **calibration(pred, scale * k, np.asarray(H), np.asarray(M))}
    np.save(out / "pred.npy", pred.astype(np.float32))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    o = res["overall"]
    print(f"{a.run} [{a.split}] n={len(df)}  MAE {o['mae']:.2f} m  RMSE {o['rmse']:.2f} m  MAE30 {o['mae30']:.2f}  "
          f"spearman {o['spearman']:.3f}  dir_acc {o['dir_acc']:.3f}  slope {o['slope_mae']:.2f}°  aspect {o['aspect_mae']:.1f}°")
    for k, v in res["by_terrain"].items():
        print(f"   {k:8s} n={v['n']:4d} MAE {v['mae']:.2f}  spearman {v['spearman']:.3f}  dir {v['dir_acc']:.3f}  relief {v['relief']:.1f}")
    if "amplitude_calibrated" in res:
        c = res["amplitude_calibrated"]
        print(f"   val-fitted amplitude x{c['scale_from_val']:.3f}: MAE {c['overall']['mae']:.2f} m  RMSE {c['overall']['rmse']:.2f} m  "
              f"slope {c['overall']['slope_mae']:.2f}°")
    if "uncertainty" in res:
        print("   uncertainty: coverage90 %.3f  corr(b,|e|) %.3f" % (res["uncertainty"]["coverage_90"], res["uncertainty"]["corr_b_abs_err"]))
    if "uncertainty_recalibrated" in res:
        u = res["uncertainty_recalibrated"]
        print("   recalibrated (k=%.3f from val): coverage90 %.3f  coverage50 %.3f" % (u["k_from_val"], u["coverage_90"], u["coverage_50"]))
    return res


if __name__ == "__main__":
    main()
