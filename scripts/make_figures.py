"""Builds every report figure and reports/RESULTS.md from runs/*. Missing runs are skipped.

  PYTHONPATH=src python scripts/make_figures.py [--best unet_r34]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from izohips import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = C.REPORTS / "figures"
# reference categorical palette (validated, fixed order) + neutral for the baseline
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
NEUTRAL, INK, MUTED, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
MAIN = [("mlp", "MLP (15×15)"), ("cnn", "Basit CNN"), ("unet_r34", "U-Net ResNet34"),
        ("unet_r34_unc", "U-Net ResNet34 + belirsizlik")]
TERR = ["düz", "tepelik", "dağlık"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


def metrics(run, split):
    p = C.RUNS / run / f"eval_{split}" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def hillshade(z, az=153.8, el=53.8, pix=10.0):
    gy, gx = np.gradient(z, pix)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, zen = np.radians(az), np.radians(90 - el)
    return np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(azr - aspect)


def rgb_from_girdi(g, stats):
    mean = np.array(stats["mean"])[:, None, None]
    std = np.array(stats["std"])[:, None, None]
    refl = g.astype(np.float32) * std + mean          # B02,B03,B04,B08
    rgb = np.stack([refl[2], refl[1], refl[0]], -1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


def fill_nearest(z):
    """fill NaN (masked water / cloud pixels) with the nearest valid value, only for drawing the hillshade"""
    from scipy.ndimage import distance_transform_edt
    bad = ~np.isfinite(z)
    if not bad.any():
        return z
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return z[tuple(idx)]


def nice_interval(mae):
    """contour interval >= 2 x MAE (data guide), rounded up to 5 / 10 / 20 / 25 / 50 m"""
    for v in (5, 10, 20, 25, 50, 100):
        if v >= 2 * mae:
            return v
    return 200


# ------------------------------------------------------------------ figures
def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    zero = metrics("zero", "val")
    any_ = False
    for k, (run, label) in enumerate(MAIN):
        h = C.RUNS / run / "history.csv"
        if not h.exists():
            continue
        any_ = True
        d = pd.read_csv(h)
        axes[0].plot(d.epoch, d.train_loss, color=SERIES[k], lw=2, label=label)
        axes[1].plot(d.epoch, d.val_mae_m, color=SERIES[k], lw=2, label=label)
        axes[1].annotate(f"{d.val_mae_m.min():.1f} m", (d.epoch.iloc[d.val_mae_m.idxmin()], d.val_mae_m.min()),
                         textcoords="offset points", xytext=(0, -12), ha="center", color=INK, fontsize=8)
    if not any_:
        plt.close(fig)
        return
    if zero:
        axes[1].axhline(zero["overall"]["mae"], color=NEUTRAL, lw=1.2, ls="--")
        axes[1].text(0.5, zero["overall"]["mae"] + 0.6, f"sıfır tahmin: {zero['overall']['mae']:.1f} m", color=MUTED, fontsize=8)
    axes[0].set(title="Eğitim kaybı (boyutsuz)", xlabel="epoch", ylabel="kayıp")
    axes[1].set(title="Doğrulama MAE (metre, parça ortalaması çıkarılmış)", xlabel="epoch", ylabel="MAE [m]")
    axes[0].set_yscale("log")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_ogrenme_egrileri.png", dpi=150)
    plt.close(fig)


def fig_terrain_bars():
    rows = [(r, l, metrics(r, "test")) for r, l in [("zero", "Sıfır tahmin")] + MAIN]
    rows = [x for x in rows if x[2]]
    if len(rows) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    w = 0.8 / len(rows)
    for ax, (key, title, unit) in zip(axes, [("mae", "Test MAE (düşük iyi)", "m"),
                                             ("spearman", "Spearman sıra korelasyonu (yüksek iyi)", ""),
                                             ("dir_acc", "Yükselti yön doğruluğu (yüksek iyi)", "")]):
        for k, (run, label, m) in enumerate(rows):
            vals = [m["by_terrain"].get(t, {}).get(key, np.nan) for t in TERR] + [m["forest_free"].get(key, np.nan),
                                                                                 m["overall"][key]]
            if run == "zero" and key != "mae":
                vals = [np.nan] * 5      # undefined for a constant prediction
            color = NEUTRAL if run == "zero" else SERIES[[r for r, _ in MAIN].index(run)]
            x = np.arange(5) + (k - (len(rows) - 1) / 2) * w
            ax.bar(x, vals, width=w * 0.92, color=color, label=label)
        ax.set_xticks(np.arange(5), TERR + ["orman hariç", "tümü"])
        ax.set_title(title, fontsize=9)
        if unit:
            ax.set_ylabel(unit)
        if key == "dir_acc":
            ax.axhline(0.5, color=NEUTRAL, lw=1, ls="--")
            ax.set_ylim(0.4, 1)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("36SUG test karosu (eğitimde hiç görülmedi), arazi tipine göre", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_test_arazi_tipi.png", dpi=150)
    plt.close(fig)


def fig_ablation():
    ref = metrics("ab_ref", "val")
    if not ref:
        return
    names = {"ab_sgd": "SGD+momentum (lr 1e-2)", "ab_lr1e-4": "lr 1e-4", "ab_lr1e-3": "lr 1e-3", "ab_bs8": "batch 8",
             "ab_bs32": "batch 32", "ab_lam0": "eğim kaybı yok (λ=0)", "ab_lam3": "λ=3", "ab_rgb": "NIR yok (RGB)",
             "ab_scratch": "ImageNet ön eğitimi yok", "ab_reg": "güçlü düzenlileştirme (wd 1e-2, dropout 0.2)",
             "ab_rot": "döndürme/çevirme artırma", "ab_scaleinv": "ölçekten bağımsız kayıp",
             "ab_primary": "ikinci tarih sahneleri yok", "ab_msgrad": "çok ölçekli eğim kaybı (K=4, MiDaS)"}
    rows = []
    for r, lab in names.items():
        for split in ("val", "test"):
            m = metrics(r, split)
            mr = metrics("ab_ref", split)
            if m and mr:
                rows.append({"run": r, "label": lab, "split": split,
                             "d_mae": m["overall"]["mae"] - mr["overall"]["mae"],
                             "d_slope": m["overall"]["slope_mae"] - mr["overall"]["slope_mae"],
                             "d_spear": m["overall"]["spearman"] - mr["overall"]["spearman"]})
    if not rows:
        return
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * d.run.nunique() + 1.4), sharey=True)
    for ax, split, title in zip(axes, ("val", "test"), ("Doğrulama", "Test (36SUG)")):
        s = d[d.split == split].set_index("label").reindex([names[r] for r in names if r in set(d.run)])
        y = np.arange(len(s))
        ax.barh(y, s.d_mae, color=[SERIES[0] if v < 0 else SERIES[1] for v in s.d_mae], height=0.6)
        for yi, v in zip(y, s.d_mae):
            if np.isfinite(v):
                ax.text(v, yi, f" {v:+.2f} m ", va="center", ha="left" if v >= 0 else "right", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(y, s.index)
        ax.set_title(f"{title}: MAE farkı (referansa göre, negatif = daha iyi)", fontsize=9)
        ax.set_xlabel("Δ MAE [m]")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "fig3_ablasyon.png", dpi=150)
    plt.close(fig)


def fig_examples(best, unc_run="unet_r34_unc"):
    ev = C.RUNS / best / "eval_test"
    if not (ev / "pred.npy").exists():
        return
    stats = json.loads((C.PROC / "stats.json").read_text())
    pred = np.load(ev / "pred.npy", mmap_mode="r")
    scale, k_unc = None, 1.0                      # uncertainty column from the uncertainty model, val-recalibrated
    for r in (best, unc_run):
        sp = C.RUNS / r / "eval_test" / "scale.npy"
        if sp.exists():
            scale = np.load(sp, mmap_mode="r")
            kf = C.RUNS / r / "uncertainty_factor.json"
            k_unc = json.loads(kf.read_text())["k"] if kf.exists() else 1.0
            break
    pp = pd.read_csv(ev / "per_patch.csv")
    d = C.PATCHES / "test"
    G, H, M = (np.load(d / f, mmap_mode="r") for f in ("girdi.npy", "hedef.npy", "maske.npy"))
    picks = []
    for t in TERR:
        g = pp[pp.terrain == t].sort_values("mae")
        if len(g):
            picks.append((t, "medyan", int(g.iloc[len(g) // 2].idx)))
    g = pp[pp.frac_tree < 0.1].sort_values("spearman")
    if len(g):
        picks.append(("orman yok", "iyi", int(g.iloc[int(len(g) * 0.9)].idx)))
    picks.append(("tümü", "en kötü %5", int(pp.sort_values("mae").iloc[int(len(pp) * 0.95)].idx)))
    ncol = 5 if scale is not None else 4
    fig, axes = plt.subplots(len(picks), ncol, figsize=(2.6 * ncol, 2.6 * len(picks)))
    for i, (t, kind, j) in enumerate(picks):
        m = np.asarray(M[j]).astype(bool)
        tt = np.where(m, np.asarray(H[j]), np.nan)
        p = np.where(m, np.asarray(pred[j]), np.nan)
        r = pp[pp.idx == j].iloc[0]
        iv = nice_interval(r.mae)
        lv = np.arange(np.floor(np.nanmin(tt) / iv) * iv, np.nanmax(tt) + iv, iv)
        axes[i, 0].imshow(rgb_from_girdi(np.asarray(G[j]), stats))
        axes[i, 0].set_ylabel(f"{t}\n({kind})", fontsize=8)
        for col, (z, title) in enumerate(((tt, "Gerçek DEM (GLO-30)"), (p, "Tahmin"))):
            ax = axes[i, col + 1]
            ax.imshow(hillshade(fill_nearest(z)), cmap="gray", vmin=0, vmax=1)
            ax.contour(z, levels=lv, colors=SERIES[0], linewidths=0.8)
            if i == 0:
                ax.set_title(f"{title}\nkabartma + izohips", fontsize=8)
        ax = axes[i, 1]
        ax.text(3, 250, f"aralık {iv} m", color="white", fontsize=7, va="bottom")
        e = np.abs(p - tt)
        im = axes[i, 3].imshow(e, cmap="Oranges", vmin=0, vmax=np.nanpercentile(e, 98))
        axes[i, 3].set_xlabel(f"MAE {r.mae:.1f} m · ρ {r.spearman:.2f} · yön %{100 * r.dir_acc:.0f}", fontsize=7.5)
        plt.colorbar(im, ax=axes[i, 3], fraction=0.046)
        if i == 0:
            axes[i, 0].set_title("Sentinel-2 RGB", fontsize=8)
            axes[i, 3].set_title("|hata| [m]", fontsize=8)
        if scale is not None:
            im = axes[i, 4].imshow(np.where(m, scale[j].astype(np.float32) * k_unc, np.nan), cmap="Purples")
            plt.colorbar(im, ax=axes[i, 4], fraction=0.046)
            if i == 0:
                axes[i, 4].set_title(f"belirsizlik b [m]\n({unc_run}, kalibre)", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"Test örnekleri ({best}); 2,56 km × 2,56 km parçalar, izohips aralığı ≥ 2 × MAE", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_ornekler.png", dpi=130)
    plt.close(fig)


def fig_calibration(run):
    m = metrics(run, "test")
    if not m or "uncertainty" not in m:
        return
    u = m["uncertainty"]
    b = [x["b_mean"] for x in u["bins"]]
    e = [x["abs_err_mean"] for x in u["bins"]]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = max(max(b), max(e)) * 1.1
    ax.plot([0, lim], [0, lim], color=NEUTRAL, lw=1.2, ls="--")
    ax.plot(b, e, "-o", color=SERIES[1], lw=2, ms=6, mec="white", mew=1.5,
            label=f"ham b: %90 kapsama {100 * u['coverage_90']:.1f}%")
    title = f"Belirsizlik kalibrasyonu (test, {run})"
    if "uncertainty_recalibrated" in m:
        uc = m["uncertainty_recalibrated"]
        b2 = [x["b_mean"] for x in uc["bins"]]
        e2 = [x["abs_err_mean"] for x in uc["bins"]]
        lim = max(lim, max(b2) * 1.1)
        ax.plot(b2, e2, "-o", color=SERIES[0], lw=2, ms=6, mec="white", mew=1.5,
                label=f"doğrulamada kalibre (×{uc['k_from_val']:.2f}): %90 kapsama {100 * uc['coverage_90']:.1f}%")
        ax.plot([0, lim], [0, lim], color=NEUTRAL, lw=1.2, ls="--")
    ax.text(lim * 0.72, lim * 0.62, "ideal: E|hata| = b", color=MUTED, fontsize=8, rotation=40, ha="center")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="tahmin edilen belirsizlik b [m]", ylabel="gerçek ortalama |hata| [m]",
           title=title + f"\nr(b, |hata|) = {u['corr_b_abs_err']:.2f}")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_kalibrasyon.png", dpi=150)
    plt.close(fig)


def fig_landcover(best):
    m = metrics(best, "test")
    if not m:
        return
    d = m["mae_by_landcover_pixel"]
    items = sorted(d.items(), key=lambda kv: kv[1]["mae_m"])
    fig, ax = plt.subplots(figsize=(6.4, 0.38 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.barh(y, [v["mae_m"] for _, v in items], color=SERIES[0], height=0.6)
    for yi, (_, v) in zip(y, items):
        ax.text(v["mae_m"], yi, f" {v['mae_m']:.1f} m  ({v['n_pixels'] / 1e3:,.0f} bin piksel)".replace(",", "."), va="center", fontsize=7.5)
    ax.set_yticks(y, [k for k, _ in items])
    ax.set_xlabel("MAE [m]")
    ax.set_title(f"Arazi örtüsüne göre hata (ESA WorldCover, test, {best})", fontsize=9)
    ax.set_xlim(0, max(v["mae_m"] for _, v in items) * 1.45)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_arazi_ortusu.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def f3(v, nd=3, zero=False):
    """table cell; '—' where a metric is undefined (constant prediction has no ranking or direction)"""
    return "—" if zero or v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def results_md(best):
    lines = ["# Sonuçlar (otomatik üretildi: scripts/make_figures.py)", ""]
    lines += ["## Model karşılaştırması: 36SUG test karosu", "",
              "| Model | Param. | MAE [m] | RMSE [m] | MAE 30 m | Spearman | Yön doğr. | Eğim hatası [°] | Bakı hatası [°] | MAE orman hariç |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    exp = pd.read_csv(C.RUNS / "experiments.csv").drop_duplicates("name", keep="last").set_index("name") \
        if (C.RUNS / "experiments.csv").exists() else pd.DataFrame()
    for run, label in [("zero", "Sıfır tahmin (taban)")] + MAIN:
        m = metrics(run, "test")
        if not m:
            continue
        o, f = m["overall"], m["forest_free"]
        pm = exp.loc[run, "params_M"] if run in exp.index else float("nan")
        z = run == "zero"
        lines.append(f"| {label} | {pm:.2f} M | {o['mae']:.2f} | {o['rmse']:.2f} | {o['mae30']:.2f} | {f3(o['spearman'], zero=z)} | "
                     f"{f3(o['dir_acc'], zero=z)} | {o['slope_mae']:.2f} | {f3(o['aspect_mae'], 1, z)} | {f['mae']:.2f} |")
    lines += ["", "Yön doğruluğu: gerçek yükseklik farkı ≥ 1 m olan, 30 m ve 100 m aralıklı piksel çiftlerinde "
              "hangisinin yüksek olduğunu doğru bilme oranı; rastgele tahmin = 0,5. Sabit (sıfır) tahminin sıralaması ve "
              "yönü olmadığından bu sütunlar '—'.", "", "## Arazi tipine göre (test)", "", "| Model | Arazi | n | Relief [m] | MAE [m] | Spearman | Yön doğr. | Eğim [°] |",
              "|---|---|---|---|---|---|---|---|"]
    for run, label in [("zero", "Sıfır tahmin")] + MAIN:
        m = metrics(run, "test")
        if not m:
            continue
        for t in TERR:
            v = m["by_terrain"].get(t)
            if v:
                z = run == "zero"
                lines.append(f"| {label} | {t} | {v['n']} | {v['relief']:.1f} | {v['mae']:.2f} | {f3(v['spearman'], zero=z)} | "
                             f"{f3(v['dir_acc'], zero=z)} | {v['slope_mae']:.2f} |")
    ab_ep = sorted({int(exp.loc[r, "epochs"]) for r in exp.index if str(r).startswith("ab_")}) if len(exp) else []
    lines += ["", "## Ablasyon ve hiperparametre deneyleri (" + "/".join(map(str, ab_ep)) + " epoch, tek tohum)", "",
              "| Deney | En iyi epoch | Doğr. MAE [m] | Test MAE [m] | Test Spearman | Test yön doğr. | Test eğim [°] |",
              "|---|---|---|---|---|---|---|"]
    for run in exp.index if len(exp) else []:
        if not str(run).startswith("ab_"):
            continue
        mv, mt = metrics(run, "val"), metrics(run, "test")
        if not (mv and mt):
            continue
        lines.append(f"| {run} | {int(exp.loc[run, 'best_epoch'])} | {mv['overall']['mae']:.2f} | {mt['overall']['mae']:.2f} | "
                     f"{mt['overall']['spearman']:.3f} | {mt['overall']['dir_acc']:.3f} | {mt['overall']['slope_mae']:.2f} |")
    lines += ["", "## Genlik kalibrasyonu (katsayı yalnız doğrulamada bulunur, teste aynen uygulanır)", "",
              "| Model | Katsayı | Test MAE ham → kalibre [m] | Test eğim hatası ham → kalibre [°] |", "|---|---|---|---|"]
    for run, label in MAIN:
        m = metrics(run, "test")
        if m and "amplitude_calibrated" in m:
            c = m["amplitude_calibrated"]
            lines.append(f"| {label} | ×{c['scale_from_val']:.3f} | {m['overall']['mae']:.2f} → {c['overall']['mae']:.2f} | "
                         f"{m['overall']['slope_mae']:.2f} → {c['overall']['slope_mae']:.2f} |")
    m = metrics("unet_r34_unc", "test")
    if m and "uncertainty" in m:
        u = m["uncertainty"]
        lines += ["", "## Belirsizlik (unet_r34_unc, test)", "",
                  f"* Ham: %90 aralık kapsaması {100 * u['coverage_90']:.1f} % (ideal 90 %), %50 kapsama "
                  f"{100 * u.get('coverage_50', float('nan')):.1f} % (ideal 50 %)",
                  f"* Tahmin edilen b ile gerçek |hata| korelasyonu: {u['corr_b_abs_err']:.3f}"]
        if "uncertainty_recalibrated" in m:
            uc = m["uncertainty_recalibrated"]
            lines.append(f"* Doğrulamada bulunan katsayı ×{uc['k_from_val']:.3f} ile: %90 kapsama {100 * uc['coverage_90']:.1f} %, "
                         f"%50 kapsama {100 * uc['coverage_50']:.1f} %")
    (C.REPORTS / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default="unet_r34")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    best = a.best if metrics(a.best, "test") else "unet_r34"
    fig_learning_curves()
    fig_terrain_bars()
    fig_ablation()
    fig_examples(best)
    fig_calibration("unet_r34_unc")
    fig_landcover(best)
    results_md(best)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
