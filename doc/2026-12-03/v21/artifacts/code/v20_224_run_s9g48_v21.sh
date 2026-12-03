#!/bin/bash
# v2.1 (2026-12-03) — **对照臂**: s9 groups48（同 v2.1 PE, 同 v21_s2 起点, 只换 FSQ 行布局）
#   目的: 干净分离 "(256,6) 行式布局" 与 "位置编码" 两个自变量。
#     v21_s9      = rope2d + token6  (256,6)  → memory 257 行
#     v21_s9_g48  = rope2d + groups48 (v2.0 口径) → memory 33 行
#   其余逐项相同: 同一 v21_s2/ckpt_best.pt 起点、3 ep、T=8、fsq flat、同 4,103.2 bit/图。
#   用法: 主链跑完后 GPU 空出时 `bash v20_224_run_s9g48_v21.sh`（约 3ep/4-5h）。
#   由 s9 脚本机械派生, 只改: 输出目录/状态文件名/端口/--fsq_layout。
# v2.1 (2026-12-03) — 由 v2.0 派生，见 CONTRACT_v21.md
# ── s9-v21: v2.1 上的 (256,6) FSQ 臂（token6 行式布局 × 8 次循环）──
#   起点: v21_s2/ckpt_best.pt（v2.1 s2, 双向注意力解码器 + rope2d）
#   与 v2.0 s9bidir 的差别:
#     · 位置编码: --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64
#     · FSQ 布局: --fsq_layout groups48（v2.0 = groups48）⇒ 每个 6 维码单独一行,
#       memory = 1 + 32×8 = 257 行（v2.0 为 33 行）; 码网格/码数/比特与 v2.0 完全相同
#       （8 组 × 6 维 = 48 维/token = 256 码 + z_cls; `--fsq_flat 1` 每步读满全部 8 组）;
#       T=8 步纯迭代, 步间不新增信息。
#     · 模型/驱动文件名 model_v2_1.py / train_linattn_1.py; 运行目录 v21_s9;
#       log/status 配套改名; 端口 30801+。
#   其余逐项照旧: --dec_specials_carry 1、T=8（--block 4 --dec_steps 1..8 --dec_grad_ckpt 1）、
#   --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1、
#   3 ep、bs64/accum2、lr 2e-4 cosine+8% warmup、wd 0.05、clip 1.0、bf16、像素 L1、
#   val_batches 80。
#   加固: 周期 ckpt(300 步) + 崩溃自动 resume(≤5 次从 ckpt_last.pt 续训)。
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
EP=${EP:-3}
mkdir -p "$ST/v21_s9_g48"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
echo "[s9g48v21] wrapper start $(date -Is) epochs=$EP" > "$ST/status_v21_s9_g48"
[ -f "$ST/v21_s9_g48.log" ] && mv "$ST/v21_s9_g48.log" "$ST/v21_s9_prev_$(date +%Y%m%d_%H%M).log"
COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$ST/v21_s9_g48"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_arch bidir --dec_attn std --dec_dim 1440 --dec_depth 9 --dec_heads 16
  --pixel_hidden 1024
  --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64
  --dec_recurrent 1 --step_plan fixed --block 4 --dec_specials_carry 1
  --dec_steps "1,2,3,4,5,6,7,8" --dec_grad_ckpt 1
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1
  --fsq_layout groups48
  --epochs "$EP" --batch_size 64 --accum_steps 2
  --lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 0 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0 --num_workers 16
  --save_every_steps 300)
ATTEMPT=0
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ "$ATTEMPT" -eq 1 ]; then
    if [ -f "$ST/v21_s9/ckpt_last.pt" ]; then
      INIT=(--resume "$ST/v21_s9/ckpt_last.pt");
    else
      # ★CONTRACT §5: s9_v21 从 v21_s2 的 best ckpt 热启动
      if [ ! -f "$ST/v21_s2/ckpt_best.pt" ]; then
        echo "[s9g48v21] rc=1 (missing init ckpt: $ST/v21_s2/ckpt_best.pt; abort) $(date -Is)" \
          >> "$ST/status_v21_s9_g48"; exit 1
      fi
      INIT=(--init_from "$ST/v21_s2/ckpt_best.pt");
    fi
  else INIT=(--resume "$ST/v21_s9/ckpt_last.pt"); fi
  echo "[s9g48v21] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$ST/status_v21_s9_g48"
  # ── 训练进程 + 挂死看门狗（2026-12-03: MUSA/MCCL 会偶发"GPU 99% 但日志停住"的挂死;
  #    ckpt_last 模式下 kill 掉, 让外层 attempt 循环按设计从 ckpt_last resume）──
  TLOG="$ST/v21_s9_g48.log"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30810+ATTEMPT)) train_linattn_1.py \
      "${COMMON[@]}" "${INIT[@]}" >> "$TLOG" 2>&1 &
  TPID=$!
  while kill -0 "$TPID" 2>/dev/null; do
    sleep 60
    if [ -f "$TLOG" ]; then
      _AGE=$(( $(date +%s) - $(stat -c %Y "$TLOG") ))
      if [ "$_AGE" -gt "${WATCHDOG_STALE_S:-1200}" ]; then
        echo "[s9g48v21] WATCHDOG log stale ${_AGE}s (>${WATCHDOG_STALE_S:-1200}s) => kill & resume $(date -Is)" \
          >> "$ST/status_v21_s9_g48"
        kill -9 "$TPID" 2>/dev/null; pkill -9 -f "train_linattn_1.py" 2>/dev/null
        break
      fi
    fi
  done
  wait "$TPID" 2>/dev/null; RC=$?
  echo "[s9g48v21] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$ST/status_v21_s9_g48"
  if [ "$RC" -eq 0 ]; then echo "[s9g48v21] rc=0 $(date -Is)" >> "$ST/status_v21_s9_g48"; exit 0; fi
  if [ ! -f "$ST/v21_s9/ckpt_last.pt" ]; then
    echo "[s9g48v21] rc=$RC (no ckpt_last; abort) $(date -Is)" >> "$ST/status_v21_s9_g48"; exit "$RC"
  fi
  echo "[s9g48v21] attempt $ATTEMPT failed (MUSA/MCCL/OOM?); resume from ckpt_last in 30s" \
    >> "$ST/status_v21_s9_g48"
  sleep 30
done
echo "[s9g48v21] rc=1 (retries exhausted) $(date -Is)" >> "$ST/status_v21_s9_g48"; exit 1
