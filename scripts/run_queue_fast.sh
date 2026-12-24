#!/usr/bin/env bash
# Morning plan (2026-12-24, shortened budget): finish main model, demo map, then uncertainty model, baselines, ablations.
# Finished runs are skipped (summary.json); interrupted runs resume from last.pt; each run is retried up to 3 times.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONWARNINGS=ignore
PY=./.venv/bin/python
mkdir -p logs outputs
WAIT_PID=${1:-}
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done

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
demo() {  # demo <run>: 30.72 km x 30.72 km map inside the held-out test area of 36SUG (x < 397400 m)
  [ -f "outputs/$1_sug_demo.tif" ] || $PY -u -m izohips.infer --run "$1" --scene sug_0912 --row 5888 --col 384 --size 3072 \
      --out "outputs/$1_sug_demo.tif" >> logs/infer.log 2>&1 && echo "=== $(date '+%F %T') demo map $1 written"
}

run unet_r34      --model unet --epochs 40
demo unet_r34
run unet_r34_unc  --model unet --epochs 25 --uncertainty
demo unet_r34_unc
run cnn           --model cnn  --epochs 10 --lr 1e-3
run mlp           --model mlp  --epochs 10 --lr 1e-3

A="--model unet --epochs 8 --patience 99"
run ab_ref        $A
run ab_lam0       $A --lam 0
run ab_rot        $A --augment photometric+rot
run ab_rgb        $A --bands rgb
run ab_scratch    $A --no_pretrained
run ab_msgrad     $A --grad_scales 4
run ab_scaleinv   $A --scale_invariant
echo "=== $(date '+%F %T') queue finished"
