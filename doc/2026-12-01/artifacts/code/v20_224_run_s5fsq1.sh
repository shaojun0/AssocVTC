#!/bin/bash
# ── s5-fsq1: s2 起点 + FSQ 瓶颈 + **单步渲染**（T=1, 一次读满 K=32 个 z_s）──
#   与 s4-FSQ 的唯一差别: 解码步数 16 → 1（`--step_plan cumulative --dec_steps 32`
#   ⇒ 单窗口 [0,32] = z_cls + 全部 32 个 z_s；不再逐步披露、无跨步 carry）。
#   其余逐项相同: 224²/p16/K=32/FSQ 6维 [8,8,8,5,5,5]+z_cls ⇒ 526.87 bit/图 / 像素 L1 /
#   3 ep=5703 步 / 等效 bs64(micro 8×accum 2)/AdamW 2e-4 cosine+8% warmup / s2 热启动。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/s5fsq1"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s5fsq1] wrapper start $(date -Is)" > "$ST/status_s5fsq1"
[ -f "$ST/s5fsq1.log" ] && mv "$ST/s5fsq1.log" "$ST/s5fsq1_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/s5fsq1"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_dim 1440 --dec_depth 7 --dec_heads 16 --pixel_hidden 1024
  --dec_recurrent 1 --step_plan cumulative --dec_steps "32" --dec_grad_ckpt 1
  --fsq 1 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1
  --epochs 3 --batch_size 64 --accum_steps 2
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/s5fsq1/ckpt_last.pt" ]; then INIT=(--resume "$ST/s5fsq1/ckpt_last.pt");
    else INIT=(--init_from "$ST/s2/ckpt_best.pt"); fi
  else INIT=(--resume "$ST/s5fsq1/ckpt_last.pt"); fi
  echo "[s5fsq1] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_s5fsq1"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30181+ATTEMPT)) train_linattn.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$ST/s5fsq1.log" 2>&1
  RC=$?
  echo "[s5fsq1] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_s5fsq1"
  if [ "$RC" -eq 0 ]; then echo "[s5fsq1] rc=0 $(date -Is)" >> "$ST/status_s5fsq1"; exit 0; fi
  if [ ! -f "$ST/s5fsq1/ckpt_last.pt" ]; then
    echo "[s5fsq1] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_s5fsq1"; exit "$RC"
  fi
  echo "[s5fsq1] attempt $ATTEMPT failed (MUSA/MCCL?); resume in 30s" >> "$ST/status_s5fsq1"
  sleep 30
done
echo "[s5fsq1] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_s5fsq1"; exit 1
