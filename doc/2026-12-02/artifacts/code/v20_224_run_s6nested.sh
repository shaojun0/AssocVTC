#!/bin/bash
# ── s6-nested: 嵌套 FSQ, 每步固定 32 码 × 8 步（2026-12-02 FlexTok 对齐臂）──
#   基于 s2 权重热启动（编码器/解码器逐 key 同形）, 唯一变化:
#     1) FSQ 码字 = 8 组 × 6 维（48 维 = 8×15.966 = 127.7 bit/token）
#     2) 解码器 T=8 步, 第 t 步只读**前 t 组**码（后缀组置零）⇒ 每步固定新增 32 码
#     3) 每步仍直接预测整图, 损失 = 逐步平权像素 L1（与 s2/s4 同口径）
#   ⇒ 每步信息量 = 32 码 = 510.9 bit; 末步 = 257 码 = 4,102.6 bit（FlexTok-256 档 4,087）
#   其余协议与 s3/s4 各臂逐项一致: 224²/p16/K=32/3ep/等效bs64/AdamW 2e-4 cosine+8% warmup/
#   wd 0.05/clip 1.0/bf16/micro8×accum2×4GPU。加固: 周期 ckpt(300 步)+崩溃自动 resume(≤5)。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/s6nested"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s6nested] wrapper start $(date -Is)" > "$ST/status_s6nested"
[ -f "$ST/s6nested.log" ] && mv "$ST/s6nested.log" "$ST/s6nested_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/s6nested"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_dim 1440 --dec_depth 7 --dec_heads 16 --pixel_hidden 1024
  --dec_recurrent 1 --step_plan fixed --block 4
  --dec_steps "1,2,3,4,5,6,7,8" --dec_grad_ckpt 1
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1
  --epochs 3 --batch_size 64 --accum_steps 2
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/s6nested/ckpt_last.pt" ]; then INIT=(--resume "$ST/s6nested/ckpt_last.pt");
    else INIT=(--init_from "$ST/s2/ckpt_best.pt"); fi
  else INIT=(--resume "$ST/s6nested/ckpt_last.pt"); fi
  echo "[s6nested] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_s6nested"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30161+ATTEMPT)) train_linattn.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$ST/s6nested.log" 2>&1
  RC=$?
  echo "[s6nested] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_s6nested"
  if [ "$RC" -eq 0 ]; then echo "[s6nested] rc=0 $(date -Is)" >> "$ST/status_s6nested"; exit 0; fi
  if [ ! -f "$ST/s6nested/ckpt_last.pt" ]; then
    echo "[s6nested] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_s6nested"; exit "$RC"
  fi
  echo "[s6nested] attempt $ATTEMPT failed (MUSA/MCCL?); resume in 30s" >> "$ST/status_s6nested"
  sleep 30
done
echo "[s6nested] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_s6nested"; exit 1
