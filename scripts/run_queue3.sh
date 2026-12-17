#!/usr/bin/env bash
# Queue v3: RSICD epoch probe + E3 exploration grid on UCM (seed 42).
#   stage 0: probe later epochs of the RSICD full-FT anchor on test
#   stage 1: placement sweep {A},{B},{A+B+C},{A+B+C+D} at r=16, lr=5e-4
#   stage 2: rank sweep r in {4,8,16,32,64} at ABCD, alpha=2r, lr=5e-4
#   stage 3: lr sweep {3e-4, 5e-4, 1e-3} at ABCD, r=16
# Every LoRA run is followed by a beam-3 test evaluation on GPU.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/runs
QLOG=outputs/queue3.log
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

# run_lora <ds> <seed> <name> <placements> <r> <alpha> <lr> [extra args...]
run_lora() {
  local ds=$1 seed=$2 name=$3 pl=$4 r=$5 alpha=$6 lr=$7
  shift 7
  local extra="$*"
  if ! grep -q "best val CIDEr" "$OUT/${name}.log" 2>/dev/null; then
    log "start $name"
    $PY src/train.py --data "$ds" --mode lora --placements "$pl" --r "$r" --alpha "$alpha" \
      --dropout 0.05 --epochs 15 --batch_size 8 --grad_accum 4 --lr "$lr" --weight_decay 0.01 \
      --image_size 256 --seed "$seed" --patience 15 --run_name "$name" $extra \
      > "$OUT/${name}.log" 2>&1
    log "done $name rc=$?"
  else
    log "skip $name"
  fi
  eval_lora "$ds" "$name"
}

log "queue3 start"

# ---------- stage -1: finish the running trial (lr2e-4 + train_head) ----------
PREV=outputs/runs/ucm_lora_ABCD_lr2e-4_head
for i in $(seq 1 120); do
  if grep -q "best val CIDEr" "$PREV.log" 2>/dev/null; then break; fi
  sleep 15
done
if grep -q "best val CIDEr" "$PREV.log" 2>/dev/null; then
  log "prev run finished"
  eval_lora ucm ucm_lora_ABCD_lr2e-4_head
else
  log "prev run still running after wait; aborting queue3"
  exit 1
fi

# ---------- stage 0: RSICD epoch probe ----------
if [ ! -f outputs/probe_rsicd_s42/probe_log.jsonl ] || [ "$(wc -l < outputs/probe_rsicd_s42/probe_log.jsonl)" -lt 8 ]; then
  log "start probe_rsicd_epochs"
  $PY scripts/probe_rsicd_epochs.py > outputs/probe_rsicd_s42.log 2>&1
  log "done probe_rsicd_epochs rc=$?"
else
  log "skip probe_rsicd_epochs"
fi

# ---------- stage 1: placements (r=16, lr=5e-4) ----------
run_lora ucm 42 ucm_lora_A_r16_lr5e-4      A       16 32 5e-4
run_lora ucm 42 ucm_lora_B_r16_lr5e-4      B       16 32 5e-4
run_lora ucm 42 ucm_lora_ABC_r16_lr5e-4    ABC     16 32 5e-4

# ---------- stage 2: rank (ABCD, alpha=2r, lr=5e-4) ----------
run_lora ucm 42 ucm_lora_ABCD_r4_lr5e-4    ABCD    4  8  5e-4
run_lora ucm 42 ucm_lora_ABCD_r8_lr5e-4    ABCD    8  16 5e-4
run_lora ucm 42 ucm_lora_ABCD_r32_lr5e-4   ABCD    32 64 5e-4
run_lora ucm 42 ucm_lora_ABCD_r64_lr5e-4   ABCD    64 128 5e-4

# ---------- stage 3: learning rate (ABCD, r=16, alpha=32) ----------
run_lora ucm 42 ucm_lora_ABCD_lr3e-4       ABCD    16 32 3e-4
run_lora ucm 42 ucm_lora_ABCD_lr1e-3       ABCD    16 32 1e-3

log "queue3 finished"
