#!/usr/bin/env bash
# Sequential GPU queue: waits for the running RSICD full-FT chain to finish,
# then runs the remaining E1 seeds, E2 LoRA main runs and E2 linear probes.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue.log
mkdir -p outputs

log() { echo "[$(date '+%F %T')] $*" >> "$QLOG"; }

# 1) wait until the background RSICD full-FT chain has written its final line
log "queue waiting for rsicd_full_s2026 to finish"
while ! grep -q "best val CIDEr" "$OUT/rsicd_full_s2026.log" 2>/dev/null; do
  sleep 30
done
sleep 10
log "queue start"

run_full() {
  local ds=$1 seed=$2
  local name="${ds}_full_s${seed}"
  if grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then log "skip $name"; return; fi
  log "start $name"
  $PY src/train.py --data "$ds" --mode full --epochs 15 --batch_size 8 --grad_accum 4 \
    --lr 2e-5 --weight_decay 0.05 --image_size 256 --seed "$seed" --run_name "$name" \
    > "$OUT/${name}.log" 2>&1
  log "done $name rc=$?"
}

run_linear() {
  local ds=$1 seed=$2
  local name="${ds}_linear_s${seed}"
  if grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then log "skip $name"; return; fi
  log "start $name"
  $PY src/train.py --data "$ds" --mode linear --epochs 15 --batch_size 8 --grad_accum 4 \
    --lr 1e-4 --weight_decay 0.01 --image_size 256 --seed "$seed" --run_name "$name" \
    > "$OUT/${name}.log" 2>&1
  log "done $name rc=$?"
}

run_lora() {
  local ds=$1 seed=$2 placements=$3
  local name="${ds}_lora_${placements}_s${seed}"
  if grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then log "skip $name"; return; fi
  log "start $name"
  $PY src/train.py --data "$ds" --mode lora --placements "$placements" --r 16 --alpha 32 --dropout 0.05 \
    --epochs 15 --batch_size 8 --grad_accum 4 --lr 1e-4 --weight_decay 0.01 --image_size 256 \
    --seed "$seed" --run_name "$name" > "$OUT/${name}.log" 2>&1
  log "done $name rc=$?"
}

# 2) remaining E1 full-FT seeds
run_full ucm 1024
run_full ucm 2026
for s in 42 1024 2026; do run_full sydney "$s"; done

# 3) E2 LoRA main (A+B, r=16; small datasets first for early signal)
for ds in ucm sydney; do
  for s in 42 1024 2026; do run_lora "$ds" "$s" AB; done
done
for s in 42 1024 2026; do run_lora rsicd "$s" AB; done

# 4) E2 linear probe (3 datasets x 3 seeds)
for ds in ucm sydney rsicd; do
  for s in 42 1024 2026; do run_linear "$ds" "$s"; done
done

log "queue finished"
