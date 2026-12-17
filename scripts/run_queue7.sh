#!/usr/bin/env bash
# Queue v7: E5b light target-domain adaptation (1 epoch LoRA continuation).
# Two directions (rsicd->ucm, ucm->rsicd) x lr {1e-4, 1e-3}, then test eval.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue7.log
mkdir -p outputs

log() { echo "[$(date '+%F %T')] $*" >> "$QLOG"; }

adapt_eval() {
  local src=$1 tgt=$2 lr=$3 name=$4
  if [ ! -f "$OUT/$name/adapt_info.json" ]; then
    log "adapt $name (lr=$lr)"
    $PY scripts/e5b_adapt.py --src_lora "$src" --target "$tgt" --lr "$lr" --epochs 1 --run_name "$name" \
      > "$OUT/$name.log" 2>&1
    log "adapt done $name rc=$?"
  else
    log "skip adapt $name"
  fi
  local ev="outputs/eval_${name}_test.json"
  if [ ! -f "$ev" ]; then
    log "eval $name"
    $PY src/evaluate.py --data "$tgt" --split test --lora "$OUT/$name" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${name}_test.log" 2>&1
    log "eval done $name rc=$?"
  fi
}

log "queue7 start (E5b)"
adapt_eval outputs/runs/rsicd_lora_ABCD_s42 ucm 1e-4 e5b_rsicd_to_ucm_lr1e-4
adapt_eval outputs/runs/rsicd_lora_ABCD_s42 ucm 1e-3 e5b_rsicd_to_ucm_lr1e-3
adapt_eval outputs/runs/ucm_lora_ABCD_lr1e-3 rsicd 1e-4 e5b_ucm_to_rsicd_lr1e-4
adapt_eval outputs/runs/ucm_lora_ABCD_lr1e-3 rsicd 1e-3 e5b_ucm_to_rsicd_lr1e-3
log "queue7 finished"
