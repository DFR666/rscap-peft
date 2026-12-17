#!/usr/bin/env bash
# Queue v6: E4 few-shot on UCM.
# Grid: subset ratio {1,5,10,25,50}% x mode {lora(ABCD r16), full, linear} x 3 seeds.
# The 100% row is already covered by the E1/E2/E3 runs.
# Usage: bash scripts/run_queue6.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue6.log
mkdir -p outputs

log() { echo "[$(date '+%F %T')] $*" >> "$QLOG"; }

eval_run() {
  local ds=$1 name=$2 kind=$3
  local ev="outputs/eval_${name}_test.json"
  if [ -f "$ev" ]; then log "skip eval $name"; return; fi
  log "eval $name"
  if [ "$kind" = "lora" ]; then
    $PY src/evaluate.py --data "$ds" --split test --lora "$OUT/$name" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
  else
    $PY src/evaluate.py --data "$ds" --split test --model_dir "$OUT/$name" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
  fi
  log "eval done $name rc=$?"
}

run_fs() {
  local ds=$1 mode=$2 pct=$3 seed=$4
  local ratio name kind
  ratio=$(awk "BEGIN{printf \"%.4f\", $pct/100}")
  case "$mode" in
    lora)   name="${ds}_lora_ABCD_fs${pct}_s${seed}"; kind="lora" ;;
    full)   name="${ds}_full_fs${pct}_s${seed}";       kind="model" ;;
    linear) name="${ds}_linear_fs${pct}_s${seed}";     kind="model" ;;
  esac
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name (ratio=$ratio)"
    case "$mode" in
      lora)
        $PY src/train.py --data "$ds" --mode lora --placements ABCD --r 16 --alpha 32 \
          --dropout 0.05 --lr 1e-3 --weight_decay 0.01 --epochs 15 --batch_size 8 \
          --grad_accum 4 --image_size 256 --seed "$seed" --patience 15 \
          --subset_ratio "$ratio" --subset_seed "$seed" --run_name "$name" \
          > "$OUT/${name}.log" 2>&1 ;;
      full)
        $PY src/train.py --data "$ds" --mode full --lr 2e-5 --weight_decay 0.05 \
          --epochs 15 --batch_size 8 --grad_accum 4 --image_size 256 --seed "$seed" \
          --patience 15 --subset_ratio "$ratio" --subset_seed "$seed" --run_name "$name" \
          > "$OUT/${name}.log" 2>&1 ;;
      linear)
        $PY src/train.py --data "$ds" --mode linear --lr 1e-4 --weight_decay 0.01 \
          --epochs 15 --batch_size 8 --grad_accum 4 --image_size 256 --seed "$seed" \
          --patience 15 --subset_ratio "$ratio" --subset_seed "$seed" --run_name "$name" \
          > "$OUT/${name}.log" 2>&1 ;;
    esac
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_run "$ds" "$name" "$kind"
}

log "queue6 start (E4 few-shot UCM)"
for pct in 1 5 10 25 50; do
  for mode in lora full linear; do
    for seed in 42 1024 2026; do
      run_fs ucm "$mode" "$pct" "$seed"
    done
  done
done
log "queue6 finished"
