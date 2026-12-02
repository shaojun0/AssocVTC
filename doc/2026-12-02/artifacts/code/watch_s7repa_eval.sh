#!/bin/bash
# 等 s7repa 训完 → 自动跑逐 step rFID（n=5000, pixel 渲染）
set -u
ST=/root/autodl-tmp/v20_224
cd /root/AssocVTC_tok448
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export SDPA_BACKEND=math PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
LOG=$ST/eval/s7repa_watch.log
mkdir -p "$ST/eval"
echo "[watch] start $(date -Is)" >> "$LOG"
for i in $(seq 1 400); do
  if grep -q "rc=0" "$ST/status_s7repa" 2>/dev/null && [ -f "$ST/s7repa/ckpt_best.pt" ]; then
    echo "[watch] training done $(date -Is), start eval" >> "$LOG"
    MUSA_VISIBLE_DEVICES=0 python fast_rfid.py \
      --ckpt "$ST/s7repa/ckpt_best.pt" --out "$ST/eval/s7repa_rfid.json" \
      --tag s7repa_full --img_size 224 --num_images 0 --render pixel \
      --batch_size 64 --amp 1 --num_workers 8 >> "$LOG" 2>&1
    echo "[watch] eval rc=$? $(date -Is)" >> "$LOG"
    touch "$ST/eval/s7repa_eval_DONE"
    exit 0
  fi
  if grep -qE "retries exhausted|abort" "$ST/status_s7repa" 2>/dev/null; then
    echo "[watch] training FAILED $(date -Is)" >> "$LOG"; touch "$ST/eval/s7repa_eval_FAILED"; exit 1
  fi
  sleep 60
done
echo "[watch] timeout $(date -Is)" >> "$LOG"; exit 2
