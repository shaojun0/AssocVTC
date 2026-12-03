#!/bin/bash
# v2.1 (2026-12-03) — 由 v2.0 派生，见 CONTRACT_v21.md
# ── s1-v21: v2.1 阶段1（从 0; T=1 单步读满 K=32; 双向注意力解码器 + 可外推位置编码）──
#   与 v2.0 s1bidir 的差别只有: 位置编码（--pe_type rope2d --rope_base 100
#   --rope_dim 0 --max_steps 64）与模型/驱动文件名（model_v2_1.py / train_linattn_1.py）;
#   运行目录 v21_s1、log/status 配套改名、端口 30601+。
#   T=1 口径照旧: --dec_recurrent 1 + --step_plan cumulative --dec_steps 32 ⇒ 单窗口
#   [0,32]（z_cls + 全部 32 个 z_s 一次读满）。
#   其余逐项照旧: 224²/p16/K=32/45ep/bs128/accum1/lr 2e-4 cosine+8% warmup/wd 0.05/
#   clip 1.0/bf16/像素 L1/val_batches 40。
#   加固: 周期 ckpt(300 步) + 崩溃自动 resume(≤5 次从 ckpt_last.pt 续训)。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
mkdir -p "$ST/v21_s1"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s1v21] wrapper start $(date -Is)" > "$ST/status_v21_s1"
[ -f "$ST/v21_s1.log" ] && mv "$ST/v21_s1.log" "$ST/v21_s1_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/v21_s1"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_arch bidir --dec_attn std --dec_dim 1440 --dec_depth 9 --dec_heads 16
  --pixel_hidden 1024
  --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64
  --dec_recurrent 1 --step_plan cumulative --dec_steps "32" --dec_grad_ckpt 0
  --epochs 45 --batch_size 128 --accum_steps 1
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 40 --log_interval 50
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/v21_s1/ckpt_last.pt" ]; then INIT=(--resume "$ST/v21_s1/ckpt_last.pt");
    else INIT=(); fi        # ★从 0 训练
  else INIT=(--resume "$ST/v21_s1/ckpt_last.pt"); fi
  if [ "${#INIT[@]}" -gt 0 ]; then TAG="${INIT[*]}"; else TAG="<from scratch>"; fi
  echo "[s1v21] attempt $ATTEMPT $(date -Is) $TAG" >> "$ST/status_v21_s1"
  # ── 训练进程 + 挂死看门狗（2026-12-03: MUSA/MCCL 会偶发"GPU 99% 但日志停住"的挂死;
  #    ckpt_last 模式下 kill 掉, 让外层 attempt 循环按设计从 ckpt_last resume）──
  TLOG="$ST/v21_s1.log"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30600+ATTEMPT)) train_linattn_1.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$TLOG" 2>&1 &
  TPID=$!
  while kill -0 "$TPID" 2>/dev/null; do
    sleep 60
    if [ -f "$TLOG" ]; then
      _AGE=$(( $(date +%s) - $(stat -c %Y "$TLOG") ))
      if [ "$_AGE" -gt "${WATCHDOG_STALE_S:-1200}" ]; then
        echo "[s1v21] WATCHDOG log stale ${_AGE}s (>${WATCHDOG_STALE_S:-1200}s) => kill & resume $(date -Is)" \
          >> "$ST/status_v21_s1"
        kill -9 "$TPID" 2>/dev/null; pkill -9 -f "train_linattn_1.py" 2>/dev/null
        break
      fi
    fi
  done
  wait "$TPID" 2>/dev/null; RC=$?
  echo "[s1v21] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_v21_s1"
  if [ "$RC" -eq 0 ]; then echo "[s1v21] rc=0 $(date -Is)" >> "$ST/status_v21_s1"; exit 0; fi
  if [ ! -f "$ST/v21_s1/ckpt_last.pt" ]; then
    echo "[s1v21] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_v21_s1"; exit "$RC"
  fi
  echo "[s1v21] attempt $ATTEMPT failed (MUSA/MCCL/OOM?); resume from ckpt_last in 30s" \
    >> "$ST/status_v21_s1"
  sleep 30
done
echo "[s1v21] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_v21_s1"; exit 1
