#!/usr/bin/env bash
# Sequential GPU queue v2: E1 remaining full-FT seeds, E2 LoRA main runs and E2 linear probes.
# After each training run the best checkpoint is evaluated on the test split on GPU.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue.log
mkdir -p outputs

log() { echo "[$(date '+%F %T')] $*" >> "$QLOG"; }

eval_run() {
  local ds=$1 name=$2 mode=$3
  local ev="outputs/eval_${name}_test.json"
  if [ -f "$ev" ]; then log "skip eval $name"; return; fi
  log "eval $name"
  if [ "$mode" = "lora" ]; then
    $PY src/evaluate.py --data "$ds" --split test --lora "$OUT/$name" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
  else
    $PY src/evaluate.py --data "$ds" --split test --model_dir "$OUT/$name" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
  fi
  log "eval done $name rc=$?"
}

run_full() {
  local ds=$1 seed=$2
  local name="${ds}_full_s${seed}"
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name"
    $PY src/train.py --data "$ds" --mode full --epochs 15 --batch_size 8 --grad_accum 4 \
      --lr 2e-5 --weight_decay 0.05 --image_size 256 --seed "$seed" --patience 15 --run_name "$name" \
      > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_run "$ds" "$name" full
}

run_linear() {
  local ds=$1 seed=$2
  local name="${ds}_linear_s${seed}"
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name"
    $PY src/train.py --data "$ds" --mode linear --epochs 15 --batch_size 8 --grad_accum 4 \
      --lr 1e-4 --weight_decay 0.01 --image_size 256 --seed "$seed" --patience 15 --run_name "$name" \
      > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_run "$ds" "$name" linear
}

run_lora() {
  local ds=$1 seed=$2 placements=$3
  local name="${ds}_lora_${placements}_s${seed}"
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name"
    $PY src/train.py --data "$ds" --mode lora --placements "$placements" --r 16 --alpha 32 --dropout 0.05 \
      --epochs 15 --batch_size 8 --grad_accum 4 --lr 1e-4 --weight_decay 0.01 --image_size 256 \
      --seed "$seed" --patience 15 --run_name "$name" > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_run "$ds" "$name" lora
}

# E1 remaining full-FT seeds
run_full ucm 1024
run_full ucm 2026
for s in 42 1024 2026; do run_full sydney "$s"; done
for s in 42 1024 2026; do run_full rsicd "$s"; done

# E2 LoRA main (A+B, r=16)
for ds in ucm sydney rsicd; do
  for s in 42 1024 2026; do run_lora "$ds" "$s" AB; done
done

# E2 linear probe
for ds in ucm sydney rsicd; do
  for s in 42 1024 2026; do run_linear "$ds" "$s"; done
done

log "queue finished"
