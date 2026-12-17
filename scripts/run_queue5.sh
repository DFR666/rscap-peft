#!/usr/bin/env bash
# Queue v5: E3 refinement at lr=1e-3 (placement + rank + lr upper bound),
# then hand over to queue4 (confirmation at LR=1e-3 + E5 cross-dataset).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue5.log
mkdir -p outputs

log() { echo "[$(date '+%F %T')] $*" >> "$QLOG"; }

eval_lora() {
  local ds=$1 name=$2
  local ev="outputs/eval_${name}_test.json"
  if [ -f "$ev" ]; then log "skip eval $name"; return; fi
  log "eval $name"
  $PY src/evaluate.py --data "$ds" --split test --lora "$OUT/$name" --image_size 256 \
    --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
  log "eval done $name rc=$?"
}

run_lora() {
  local ds=$1 seed=$2 name=$3 pl=$4 r=$5 alpha=$6 lr=$7
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name"
    $PY src/train.py --data "$ds" --mode lora --placements "$pl" --r "$r" --alpha "$alpha" \
      --dropout 0.05 --epochs 15 --batch_size 8 --grad_accum 4 --lr "$lr" --weight_decay 0.01 \
      --image_size 256 --seed "$seed" --patience 15 --run_name "$name" \
      > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_lora "$ds" "$name"
}

log "queue5 start"

# finish the AB@5e-4 row of the placement table (checkpoint exists, test eval missing)
eval_lora ucm ucm_lora_AB_lr5e-4

# placement / rank at lr=1e-3
run_lora ucm 42 ucm_lora_AB_r16_lr1e-3   AB   16 32 1e-3
run_lora ucm 42 ucm_lora_ABC_r16_lr1e-3  ABC  16 32 1e-3
run_lora ucm 42 ucm_lora_ABCD_r8_lr1e-3  ABCD 8  16 1e-3
# upper bound of the lr sweep
run_lora ucm 42 ucm_lora_ABCD_lr1.5e-3   ABCD 16 32 1.5e-3
run_lora ucm 42 ucm_lora_ABCD_lr2e-3     ABCD 16 32 2e-3

log "queue5 refinement done; handing over to queue4 (LR=1e-3)"
LR=1e-3 bash scripts/run_queue4.sh
log "queue5 finished"
