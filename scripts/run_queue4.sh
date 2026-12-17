#!/usr/bin/env bash
# Queue v4: confirm the E3 best LoRA config (3 datasets x 3 seeds) and run the
# E5 cross-dataset zero-shot transfer evaluations (LoRA + full-FT anchors).
# Usage: LR=5e-4 bash scripts/run_queue4.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue4.log
LR=${LR:-5e-4}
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
  local ds=$1 seed=$2 name=$3
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name (lr=$LR)"
    $PY src/train.py --data "$ds" --mode lora --placements ABCD --r 16 --alpha 32 \
      --dropout 0.05 --epochs 15 --batch_size 8 --grad_accum 4 --lr "$LR" --weight_decay 0.01 \
      --image_size 256 --seed "$seed" --patience 15 --run_name "$name" \
      > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_lora "$ds" "$name"
}

# eval_xfer <target_ds> <tag> <kind: lora|model> <path> <out_name>
eval_xfer() {
  local ds=$1 kind=$2 path=$3 out_name=$4
  local ev="outputs/eval_${out_name}.json"
  if [ -f "$ev" ]; then log "skip xfer $out_name"; return; fi
  log "xfer $out_name"
  if [ "$kind" = "lora" ]; then
    $PY src/evaluate.py --data "$ds" --split test --lora "$path" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${out_name}.log" 2>&1
  else
    $PY src/evaluate.py --data "$ds" --split test --model_dir "$path" --image_size 256 \
      --batch_size 16 --num_beams 3 --max_new_tokens 30 --out "$ev" > "outputs/eval_${out_name}.log" 2>&1
  fi
  log "xfer done $out_name rc=$?"
}

log "queue4 start (lr=$LR)"

# ---------- stage 1: confirm LoRA ABCD r16 at the chosen lr ----------
# UCM: seed 42 is ucm_lora_ABCD_lr5e-4 when LR=5e-4; other seeds new
run_lora ucm 1024 ucm_lora_ABCD_s1024
run_lora ucm 2026 ucm_lora_ABCD_s2026
run_lora sydney 42 sydney_lora_ABCD_s42
run_lora sydney 1024 sydney_lora_ABCD_s1024
run_lora sydney 2026 sydney_lora_ABCD_s2026
run_lora rsicd 42 rsicd_lora_ABCD_s42
run_lora rsicd 1024 rsicd_lora_ABCD_s1024
run_lora rsicd 2026 rsicd_lora_ABCD_s2026

# ---------- stage 2: E5 cross-dataset zero-shot transfer ----------
# LoRA source models
eval_xfer sydney lora "$OUT/ucm_lora_ABCD_s1024"  xfer_ucm_lora_to_sydney
eval_xfer rsicd  lora "$OUT/ucm_lora_ABCD_s1024"  xfer_ucm_lora_to_rsicd
eval_xfer ucm    lora "$OUT/sydney_lora_ABCD_s42" xfer_sydney_lora_to_ucm
eval_xfer rsicd  lora "$OUT/sydney_lora_ABCD_s42" xfer_sydney_lora_to_rsicd
eval_xfer ucm    lora "$OUT/rsicd_lora_ABCD_s42"  xfer_rsicd_lora_to_ucm
eval_xfer sydney lora "$OUT/rsicd_lora_ABCD_s42"  xfer_rsicd_lora_to_sydney
# full-FT anchors for comparison
eval_xfer sydney model "$OUT/ucm_full_s42"    xfer_ucm_full_to_sydney
eval_xfer rsicd  model "$OUT/ucm_full_s42"    xfer_ucm_full_to_rsicd
eval_xfer ucm    model "$OUT/sydney_full_s42" xfer_sydney_full_to_ucm
eval_xfer rsicd  model "$OUT/sydney_full_s42" xfer_sydney_full_to_rsicd
eval_xfer ucm    model "$OUT/rsicd_full_s42"  xfer_rsicd_full_to_ucm
eval_xfer sydney model "$OUT/rsicd_full_s42"  xfer_rsicd_full_to_sydney

log "queue4 finished"
