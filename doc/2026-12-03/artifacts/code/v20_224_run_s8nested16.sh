#!/bin/bash
# ── s8-nested16: s6-nested 微调, 每 32 个 FSQ 码连续循环 2 次（T=16 步）──
#   起点: s6nested/ckpt_best.pt（嵌套 FSQ, 8 步 × 32 码, 末步 4,103 bit, rFID 91.29）
#   唯一变化: 解码器从「每步新增 32 码、共 8 步」改为「每组 32 码连续循环 2 次、共 16 步」
#     dec_steps = 1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8
#     ⇒ 第 2i/2i+1 步读同一组前缀（i+1 组）; 循环第 2 次时 carry Y 已由上一步更新,
#       相当于在同样信息下多做一次 refinement（解码器权重跨步共享, ckpt 无形状变化）。
#   码率不变: 末步仍 256 码 (+z_cls 16 bit) = 4,103.2 bit/图; 只有解码算力 ×2。
#   微调协议: 2 ep, AdamW 2e-4 cosine + 8% warmup, wd 0.05, clip 1.0, bf16,
#             等效 bs64 (micro8 × accum2 × 4GPU), 其余与 s6/s7 逐项一致。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/s8nested16"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s8nested16] wrapper start $(date -Is)" > "$ST/status_s8nested16"
[ -f "$ST/s8nested16.log" ] && mv "$ST/s8nested16.log" "$ST/s8nested16_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/s8nested16"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_dim 1440 --dec_depth 7 --dec_heads 16 --pixel_hidden 1024
  --dec_recurrent 1 --step_plan fixed --block 4
  --dec_steps "1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8" --dec_grad_ckpt 1
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1
  --epochs 2 --batch_size 64 --accum_steps 2
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/s8nested16/ckpt_last.pt" ]; then INIT=(--resume "$ST/s8nested16/ckpt_last.pt");
    else INIT=(--init_from "$ST/s6nested/ckpt_best.pt"); fi
  else INIT=(--resume "$ST/s8nested16/ckpt_last.pt"); fi
  echo "[s8nested16] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_s8nested16"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30201+ATTEMPT)) train_linattn.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$ST/s8nested16.log" 2>&1
  RC=$?
  echo "[s8nested16] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_s8nested16"
  if [ "$RC" -eq 0 ]; then echo "[s8nested16] rc=0 $(date -Is)" >> "$ST/status_s8nested16"; exit 0; fi
  if [ ! -f "$ST/s8nested16/ckpt_last.pt" ]; then
    echo "[s8nested16] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_s8nested16"; exit "$RC"
  fi
  echo "[s8nested16] attempt $ATTEMPT failed (MUSA/MCCL?); resume in 30s" >> "$ST/status_s8nested16"
  sleep 30
done
echo "[s8nested16] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_s8nested16"; exit 1
