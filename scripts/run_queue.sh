#!/usr/bin/env bash
# Night plan (2026-12-23): main models first, then the most informative ablations.
# Finished runs are skipped (summary.json); interrupted runs resume from last.pt; each run is retried twice.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONWARNINGS=ignore
PY=./.venv/bin/python
mkdir -p logs

run() {  # run <name> <args...>
  local name=$1; shift
  for attempt in 1 2 3; do
    [ -f "runs/$name/summary.json" ] && break
    echo "=== $(date '+%F %T') train $name (attempt $attempt) $*"
    $PY -u -m izohips.train --name "$name" "$@" >> "logs/$name.log" 2>&1 || { echo "    failed attempt $attempt"; sleep 20; }
  done
  [ -f "runs/$name/summary.json" ] || { echo "GAVE UP $name"; return; }
  for split in val test; do
    [ -f "runs/$name/eval_$split/metrics.json" ] || $PY -u -m izohips.evaluate --run "$name" --split $split >> "logs/$name.eval.log" 2>&1
  done
  tail -n 6 "logs/$name.eval.log"
}

# ---- main comparison: same loss and budget (40 epochs x 500 it x batch 16, early stopping patience 10)
run zero          --model zero --epochs 1 --iters 1
run unet_r34      --model unet --epochs 40
run unet_r34_unc  --model unet --epochs 40 --uncertainty
run cnn           --model cnn  --epochs 40 --lr 1e-3
run mlp           --model mlp  --epochs 40 --lr 1e-3

# ---- ablations: 12 epochs each, all compared with ab_ref (same budget)
A="--model unet --epochs 12 --patience 99"
run ab_ref        $A
run ab_msgrad     $A --grad_scales 4
run ab_scaleinv   $A --scale_invariant
run ab_lam0       $A --lam 0
run ab_rot        $A --augment photometric+rot
run ab_rgb        $A --bands rgb
run ab_scratch    $A --no_pretrained
run ab_sgd        $A --optimizer sgd --lr 1e-2
run ab_lr1e-3     $A --lr 1e-3
run ab_bs32       $A --bs 32 --iters 250
run ab_reg        $A --wd 1e-2 --dropout 0.2
run ab_primary    $A --scenes primary
run ab_lr1e-4     $A --lr 1e-4
run ab_bs8        $A --bs 8 --iters 1000
run ab_lam3       $A --lam 3
echo "=== $(date '+%F %T') queue finished"
