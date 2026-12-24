"""Training entry point.

  PYTHONPATH=src python -m izohips.train --name unet_r34 --model unet
Writes runs/<name>/{config.json, history.csv, last.pt, best.pt, summary.json} and appends one row to
runs/experiments.csv (seed, every setting, best validation metrics). Re-running the same command resumes from last.pt.
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .dataset import FixedPatches, TrainCrops, load_stats
from .losses import HeightLoss, masked_center
from .models import build_model, n_params


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="unet", choices=["zero", "mlp", "cnn", "unet", "unetpp"])
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--uncertainty", action="store_true", help="2nd output channel + Laplace NLL")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--iters", type=int, default=500, help="iterations per epoch")
    p.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    p.add_argument("--lam", type=float, default=1.0, help="gradient-loss weight")
    p.add_argument("--scale_invariant", action="store_true")
    p.add_argument("--grad_scales", type=int, default=1, help="multi-scale gradient matching levels (MiDaS uses 4)")
    p.add_argument("--augment", default="photometric", choices=["none", "photometric", "photometric+rot"])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--bands", default="rgbn", choices=["rgbn", "rgb"], help="rgb = NIR channel zeroed (ablation)")
    p.add_argument("--scenes", default="all", choices=["all", "primary"], help="primary = drop 2nd-date scenes")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overfit", type=int, default=0, help="sanity check: train on N fixed crops")
    return p.parse_args(argv)


def atomic_save(obj, path):
    """write to a temp file and rename: an interrupted save can never leave a corrupt checkpoint"""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def validate(model, loader, crit, sh, dev, bands):
    model.eval()
    tot = {"loss": 0.0, "mae": 0.0, "rmse": 0.0, "n": 0}
    for x, t, m in loader:
        x, t, m = x.to(dev, non_blocking=True), t.to(dev), m.to(dev)
        if bands == "rgb":
            x[:, 3] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        out = out.float()
        loss, _ = crit(out, t, m)
        p = masked_center(out[:, :1] * sh, m)
        mf = m.float()
        n = mf.sum((1, 2, 3)).clamp_min(1)
        mae = ((p - t).abs() * mf).sum((1, 2, 3)) / n
        rmse = torch.sqrt((((p - t) ** 2) * mf).sum((1, 2, 3)) / n)
        b = x.shape[0]
        tot["loss"] += loss.item() * b
        tot["mae"] += mae.sum().item()
        tot["rmse"] += rmse.sum().item()
        tot["n"] += b
    return {k: tot[k] / tot["n"] for k in ("loss", "mae", "rmse")}


def append_experiment(table, summary):
    """Append one row; if new settings appeared since the table was created, rewrite it with the union of columns
    (older rows get empty cells) so the CSV always stays rectangular."""
    rows, cols = [], []
    if table.exists():
        with open(table, newline="") as f:
            r = csv.reader(f)
            header = next(r, [])
            for line in r:
                rows.append(dict(zip(header, line)))      # rows written with a newer column set are realigned below
        cols = header
    for k in summary:
        if k not in cols:
            cols = cols + [k]
    rows.append(summary)
    tmp = table.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, table)


def main(argv=None):
    a = get_args(argv)
    seed_all(a.seed)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    stats = load_stats()
    sh, sg = stats["sigma_h"], stats["sigma_g"]
    run = C.RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(a), indent=2))

    scenes = None if a.scenes == "all" else ["svg_0912", "swg_0911", "swf_0911"]
    train_ds = TrainCrops(a.iters * a.bs, stats, augment=a.augment, scenes=scenes, seed=a.seed)
    if a.overfit:
        fixed = [train_ds[i] for i in range(a.overfit)]
        train_ds = [fixed[i % a.overfit] for i in range(a.iters * a.bs)]
    val_ds = FixedPatches("val")
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(train_ds, batch_size=a.bs, shuffle=bool(a.overfit), num_workers=0 if a.overfit else a.workers,
                    pin_memory=True, drop_last=True, generator=g, persistent_workers=False)
    vl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    out_ch = 2 if a.uncertainty else 1
    model = build_model(a.model, out_ch=out_ch, encoder=a.encoder, pretrained=not a.no_pretrained,
                        dropout=a.dropout).to(dev).to(memory_format=torch.channels_last)   # ~13 % faster (measured)
    crit = HeightLoss(sh, sg, lam=a.lam, kind="laplace" if a.uncertainty else "l1", scale_invariant=a.scale_invariant,
                      grad_scales=a.grad_scales)
    if a.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
    total = a.epochs * a.iters
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    start, best, bad, hist = 0, float("inf"), 0, []
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        print(f"resumed from epoch {start}")
    print(f"{a.name}: {a.model} params={n_params(model) / 1e6:.2f}M  sigma_h={sh:.1f} m  sigma_g={sg:.2f} m", flush=True)

    trainable = a.model != "zero"
    for ep in range(start, a.epochs):
        if hasattr(train_ds, "epoch"):
            train_ds.epoch = ep
        model.train()
        t0, run_loss, parts_acc, n = time.time(), 0.0, {"data": 0.0, "grad": 0.0}, 0
        for x, t, m in tl:
            x, t, m = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            x = x.contiguous(memory_format=torch.channels_last)
            if a.bands == "rgb":
                x[:, 3] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            loss, parts = crit(out.float(), t, m)
            if trainable:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
            run_loss += loss.item(); n += 1
            for k in parts_acc:
                parts_acc[k] += parts[k]
        v = validate(model, vl, crit, sh, dev, a.bands)
        rec = {"epoch": ep, "train_loss": run_loss / n, "train_data": parts_acc["data"] / n,
               "train_grad": parts_acc["grad"] / n, "val_loss": v["loss"], "val_mae_m": v["mae"],
               "val_rmse_m": v["rmse"], "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
        hist.append(rec)
        improved = v["mae"] < best
        if improved:
            best, bad = v["mae"], 0
            atomic_save({"model": model.state_dict(), "args": vars(a), "epoch": ep, "val": v}, run / "best.pt")
        else:
            bad += 1
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                     "best": best, "bad": bad, "hist": hist}, run / "last.pt")
        with open(run / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec)); w.writeheader(); w.writerows(hist)
        print(f"ep {ep:3d} train {rec['train_loss']:.4f} (data {rec['train_data']:.4f} grad {rec['train_grad']:.4f}) "
              f"| val loss {v['loss']:.4f} MAE {v['mae']:.2f} m RMSE {v['rmse']:.2f} m {'*' if improved else ''} "
              f"| {rec['sec']:.0f}s", flush=True)
        if not trainable or bad >= a.patience:
            break

    bestrec = min(hist, key=lambda r: r["val_mae_m"])
    summary = {"name": a.name, **{k: v for k, v in vars(a).items() if k != "name"}, "params_M": n_params(model) / 1e6,
               "best_epoch": bestrec["epoch"], "best_val_mae_m": bestrec["val_mae_m"],
               "best_val_rmse_m": bestrec["val_rmse_m"], "epochs_run": len(hist),
               "final_train_loss": hist[-1]["train_loss"]}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    append_experiment(C.RUNS / "experiments.csv", summary)
    print("summary", json.dumps(summary))


if __name__ == "__main__":
    main()
