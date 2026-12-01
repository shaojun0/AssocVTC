#!/bin/bash
# s5-fsq1 训练结束后自动: rFID(5000, --render pixel) → FSQ 审计(1000) → 落 JSON
set -u
cd /root/AssocVTC_tok448
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
ST=${ST:-/root/autodl-tmp/v20_224}
EV="$ST/eval"
mkdir -p "$EV"
LOG="$EV/s5fsq1_watch.log"
echo "[s5watch] start $(date -Is)" >> "$LOG"
for i in $(seq 1 240); do
  if [ -f "$ST/status_s5fsq1" ] && grep -qE 'rc=(0|1|137)' "$ST/status_s5fsq1"; then
    RC=$(grep -oE 'rc=[0-9]+' "$ST/status_s5fsq1" | tail -1)
    echo "[s5watch] train $RC $(date -Is)" >> "$LOG"
    [ "$RC" = "rc=0" ] || { echo "[s5watch] train failed, no eval" >> "$LOG"; exit 1; }
    break
  fi
  sleep 30
done
if [ ! -f "$ST/s5fsq1/ckpt_best.pt" ]; then echo "[s5watch] no ckpt_best" >> "$LOG"; exit 1; fi
[ -f "$EV/s5fsq1_rfid.json" ] || MUSA_VISIBLE_DEVICES=0 python3 fast_rfid.py \
  --ckpt "$ST/s5fsq1/ckpt_best.pt" --out "$EV/s5fsq1_rfid.json" --tag s5fsq1_527bit_1step \
  --img_size 224 --num_images 0 --render pixel --batch_size 64 --amp 1 --num_workers 8 \
  >> "$LOG" 2>&1
echo "[s5watch] rfid rc=$? $(date -Is)" >> "$LOG"
[ -f "$EV/s5fsq1_audit.json" ] || MUSA_VISIBLE_DEVICES=0 python3 fsq_audit.py \
  --ckpt "$ST/s5fsq1/ckpt_best.pt" --n 1000 --out "$EV/s5fsq1_audit.json" >> "$LOG" 2>&1
echo "[s5watch] audit rc=$? $(date -Is)" >> "$LOG"
echo "[s5watch] ALL DONE $(date -Is)" >> "$LOG"
