#!/bin/bash
# ── s4-fsq: 阶段2 + FSQ 量化瓶颈（2026-11-30 新臂）──
#   协议与 s3 各臂**逐项一致**（224²/p16/K=32/T=16/fixed-block2/像素 L1/3ep/等效 bs64/
#   AdamW 2e-4 cosine+8% warmup/wd 0.05/clip 1.0/bf16/s2 热启动），唯一变化:
#   编码器→解码器之间插入 FSQ（6 维 [8,8,8,5,5,5] = 64,000 码 = 16 bit/token;
#   z_cls 也量化 ⇒ 33×16 = 527 bit/图, 对比阶段3-CE 臂 196×14 = 2,744 bit/图）。
#   无学习码本、无 commitment loss、无 CE、无 argmax 失配; 解码器一行不改。
#   加固: 周期 ckpt(300 步) + 崩溃自动 --resume（最多 5 次）。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/s4fsq"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s4fsq] wrapper start $(date -Is)" > "$ST/status_s4fsq"
[ -f "$ST/s4fsq.log" ] && mv "$ST/s4fsq.log" "$ST/s4fsq_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/s4fsq"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_dim 1440 --dec_depth 7 --dec_heads 16 --pixel_hidden 1024
  --dec_recurrent 1 --step_plan fixed --block 2
  --dec_steps "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16" --dec_grad_ckpt 1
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
    if [ -f "$ST/s4fsq/ckpt_last.pt" ]; then INIT=(--resume "$ST/s4fsq/ckpt_last.pt");
    else INIT=(--init_from "$ST/s2/ckpt_best.pt"); fi
  else INIT=(--resume "$ST/s4fsq/ckpt_last.pt"); fi
  echo "[s4fsq] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_s4fsq"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30141+ATTEMPT)) train_linattn.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$ST/s4fsq.log" 2>&1
  RC=$?
  echo "[s4fsq] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_s4fsq"
  if [ "$RC" -eq 0 ]; then echo "[s4fsq] rc=0 $(date -Is)" >> "$ST/status_s4fsq"; exit 0; fi
  if [ ! -f "$ST/s4fsq/ckpt_last.pt" ]; then
    echo "[s4fsq] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_s4fsq"; exit "$RC"
  fi
  echo "[s4fsq] attempt $ATTEMPT failed (MUSA/MCCL?); resume in 30s" >> "$ST/status_s4fsq"
  sleep 30
done
echo "[s4fsq] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_s4fsq"; exit 1
