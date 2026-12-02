#!/bin/bash
# ── s7-repa: s6-nested + REPA 语义特征对齐（2026-12-02 解码器先验路线）──
#   起点: s6nested/ckpt_best.pt（嵌套 FSQ, 8 步 × 32 码, 末步 4,103 bit, rFID 91.29）
#   唯一新增: 解码器像素头前特征 norm_out(Y_t) → Linear(1440→1024) 与冻结
#   DINOv2-L/14 的 patch 特征做 cosine 对齐（L_repa = 1 − cos, λ=0.5, 逐 step 平均）。
#   其余协议逐项同 s6（T=8/平权像素 L1/等效 bs64/AdamW 2e-4 cosine/wd 0.05/clip 1.0/bf16）。
#   目的: 测「语义特征先验」能否把 L1 解码器的 rFID 从 91 拉下来（FlexTok 消融: 23.28→5.98）。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/s7repa"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s7repa] wrapper start $(date -Is)" > "$ST/status_s7repa"
[ -f "$ST/s7repa.log" ] && mv "$ST/s7repa.log" "$ST/s7repa_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/s7repa"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_dim 1440 --dec_depth 7 --dec_heads 16 --pixel_hidden 1024
  --dec_recurrent 1 --step_plan fixed --block 4
  --dec_steps "1,2,3,4,5,6,7,8" --dec_grad_ckpt 1
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1
  --repa 1 --repa_weight 0.5 --repa_ckpt /root/autodl-tmp/hf/dinov2-large --repa_grid 14
  --epochs 2 --batch_size 64 --accum_steps 2
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/s7repa/ckpt_last.pt" ]; then INIT=(--resume "$ST/s7repa/ckpt_last.pt");
    else INIT=(--init_from "$ST/s6nested/ckpt_best.pt"); fi
  else INIT=(--resume "$ST/s7repa/ckpt_last.pt"); fi
  echo "[s7repa] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_s7repa"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30171+ATTEMPT)) train_linattn.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$ST/s7repa.log" 2>&1
  RC=$?
  echo "[s7repa] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_s7repa"
  if [ "$RC" -eq 0 ]; then echo "[s7repa] rc=0 $(date -Is)" >> "$ST/status_s7repa"; exit 0; fi
  if [ ! -f "$ST/s7repa/ckpt_last.pt" ]; then
    echo "[s7repa] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_s7repa"; exit "$RC"
  fi
  echo "[s7repa] attempt $ATTEMPT failed (MUSA/MCCL?); resume in 30s" >> "$ST/status_s7repa"
  sleep 30
done
echo "[s7repa] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_s7repa"; exit 1
