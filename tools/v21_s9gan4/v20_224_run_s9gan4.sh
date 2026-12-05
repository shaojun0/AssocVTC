#!/bin/bash
# ── s9gan4: v2.1 token6 臂（257 codes, 4103.21 bit/img）T=4 全参 + PatchGAN 对抗 ──
# 2026-12-05 晚 启动，用户指定"基于 s9 花 36 小时做对抗学习"，并指定 B 方案（端到端）
# + T=4：
#   · 起点 = v21_s9/ckpt_best.pt（s9: T=8, 3ep, L1；PSNR 23.44 / rFID 87.08）
#   · 解码步 T=4（s9 的逐步曲线显示 PSNR 第 4 步即饱和 23.45、rFID 84.25 最低,
#     故 T=4 不损失质量而解码算力减半 ⇒ 同样 36h 能走更多优化步）
#   · 全参训练（freeze_encoder=0, 用户选 B）；对抗+感知作用在**全部 4 个解码步**
#     （2026-11-22 的负结果 = 只对末步施加对抗 ⇒ rFID 86.5→153 且逐步单调反转）
#   · Loss = 像素 L1（逐步平权, 原 loss） + 0.05·VGG16(L3,8,15)逐步 + λ_t·hinge_adv逐步
#     λ_t = 0.8·‖∂L_rec/∂w_pixelhead‖/‖∂L_adv/∂w_pixelhead‖（VQGAN 自适应, 带 start+ramp）
#   · 判别器 70×70 PatchGAN(ndf64, l3, InstanceNorm, hinge); D lr 5e-5（2026-11-22
#     复盘: D 太强/太弱都会坏, 用自适应 λ 兜底）; D 的 real/fake 全部 fp32
#   · 探针: 独立的 s9gan4_probe.sh 每 3h 用 fast_rfid_1_gan.py 评一次 ckpt_last（n=5000,
#     与链上评测同口径），写 probes/probe_*.json + probes.jsonl —— 36h 太长, 必须中途
#     知道 rFID 方向, 否则可能白跑
#   · 加固: 周期 ckpt(300 步, 原子落盘) + 崩溃自动 resume(≤5 次) + 日志停更看门狗
# 用法: bash v20_224_run_s9gan4.sh           # 正式 36h
#       SMOKE=1 bash v20_224_run_s9gan4.sh   # 冒烟 ~3min（另一个 out 目录）
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
MODE=${SMOKE:-0}
if [ "$MODE" = "1" ]; then
  TAG=${TAG:-s9gan4_smoke}
  OUT=${OUT:-$ST/v21_s9gan4_smoke}
  TB_H=${TB_H:-0.04}          # ~2.4 min 训练
  EP=${EP:-2}
  LOG=$ST/v21_s9gan4_smoke.log
else
  TAG=${TAG:-s9gan4}
  OUT=${OUT:-$ST/v21_s9gan4}
  TB_H=${TB_H:-35.5}          # 训练 35h（+末次 val/eval ≈ 0.4h ⇒ 总 ~36h）
  EP=${EP:-21}                # 1901 步/ep × 19 = 36,119 总步; 时间预算兜底
  LOG=$ST/v21_s9gan4.log
fi
LR=${LR:-6e-5}
DLR=${DLR:-5e-5}
GW=${GW:-0.8}
PW=${PW:-0.05}
GW_START=${GW_START:-0.02}
GW_RAMP=${GW_RAMP:-0.05}
WATCHDOG_STALE_S=${WATCHDOG_STALE_S:-1800}
PROBE_S=${PROBE_S:-10800}     # 3h 一次 rFID 探针
STATUS=$ST/status_$TAG
DONE=$ST/DONE_$TAG
FAILED=$ST/FAILED_$TAG
SELF=/root/autodl-tmp/v20_224

mkdir -p "$OUT" "$OUT/snaps" "$OUT/probes" "$ST/eval"
echo "[$TAG] wrapper start $(date -Is) mode=$MODE ep=$EP tb=${TB_H}h lr=$LR d_lr=$DLR gw=$GW pw=$PW" \
  > "$STATUS"
echo "[$TAG] wrapper start $(date -Is) out=$OUT ep=$EP tb=${TB_H}h" >> "$LOG"
[ -f "$OUT/ckpt_last.pt" ] && [ "$MODE" = "0" ] && \
  echo "[$TAG] 发现已有 ckpt_last.pt ⇒ 本次从它 resume（断点续训）" >> "$STATUS"

# ── 单实例护栏 ───────────────────────────────────────────────────────────────
if pgrep -f "train_linattn_1_gan.py" >/dev/null 2>&1; then
  echo "[$TAG] rc=2 (已有训练进程, 拒绝重复启动) $(date -Is)" >> "$STATUS"; exit 2
fi

export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math

COMMON=(--data_dir /root/autodl-tmp/datasets/imagenet100 --output_dir "$OUT"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_arch bidir --dec_attn std --dec_dim 1440 --dec_depth 9 --dec_heads 16
  --pixel_hidden 1024
  --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64
  --dec_recurrent 1 --step_plan fixed --block 4 --dec_specials_carry 1
  --dec_steps "1,2,3,4" --dec_grad_ckpt 0
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1
  --fsq_layout token6
  --epochs "$EP" --batch_size 64 --accum_steps 2
  --lr "$LR" --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.02 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --val_batches 80 --log_interval 20
  --sample_interval 1901 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0
  --num_workers 16 --save_every_steps 300 --time_budget_h "$TB_H"
  # ── GAN 变体参数（train_linattn_1_gan.py）──
  --gan_weight "$GW" --gan_ndf 64 --gan_layers 3 --gan_d_lr "$DLR"
  --gan_start_frac "$GW_START" --gan_ramp_frac "$GW_RAMP" --gan_adaptive 1
  --gan_steps all --gan_d_fake all
  --perc_weight "$PW" --perc_layer 3,8,15 --perc_resize 224 --perc_steps all)

# ── 探针循环（正式跑才开; 冒烟不开）──────────────────────────────────────────
PROBE_PID=""
if [ "$MODE" = "0" ]; then
  ( PROBE_S=$PROBE_S OUT=$OUT ST=$ST TAG=$TAG bash "$SELF/s9gan4_probe.sh" \
      > "$OUT/probe_loop.out" 2>&1 ) &
  PROBE_PID=$!
  echo "[$TAG] probe loop pid=$PROBE_PID every ${PROBE_S}s" >> "$STATUS"
fi

cleanup(){ [ -n "$PROBE_PID" ] && kill "$PROBE_PID" 2>/dev/null; }
trap cleanup EXIT

ATTEMPT=0
RC=1
while [ "$ATTEMPT" -lt 5 ]; do
  ATTEMPT=$((ATTEMPT+1))
  if [ -f "$OUT/ckpt_last.pt" ]; then
    INIT=(--resume "$OUT/ckpt_last.pt")
  else
    if [ ! -f "$ST/v21_s9/ckpt_best.pt" ]; then
      echo "[$TAG] rc=1 (缺起点 $ST/v21_s9/ckpt_best.pt; abort) $(date -Is)" \
        >> "$STATUS"; exit 1
    fi
    INIT=(--init_from "$ST/v21_s9/ckpt_best.pt")
  fi
  echo "[$TAG] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$STATUS"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((30900+ATTEMPT)) \
      train_linattn_1_gan.py "${COMMON[@]}" "${INIT[@]}" >> "$LOG" 2>&1 &
  TPID=$!
  while kill -0 "$TPID" 2>/dev/null; do
    sleep 60
    if [ -f "$LOG" ]; then
      _AGE=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
      if [ "$_AGE" -gt "$WATCHDOG_STALE_S" ]; then
        echo "[$TAG] WATCHDOG log stale ${_AGE}s (>${WATCHDOG_STALE_S}s) => kill & resume $(date -Is)" \
          >> "$STATUS"
        kill -9 "$TPID" 2>/dev/null; pkill -9 -f "train_linattn_1_gan.py" 2>/dev/null
        break
      fi
    fi
  done
  wait "$TPID" 2>/dev/null; RC=$?
  echo "[$TAG] attempt $ATTEMPT rc=$RC $(date -Is)" >> "$STATUS"
  if [ "$RC" -eq 0 ]; then break; fi
  if [ ! -f "$OUT/ckpt_last.pt" ]; then
    echo "[$TAG] rc=$RC (无 ckpt_last 可续; abort) $(date -Is)" >> "$STATUS"; exit "$RC"
  fi
  echo "[$TAG] attempt $ATTEMPT failed; 30s 后从 ckpt_last resume" >> "$STATUS"
  sleep 30
done

if [ "$RC" -ne 0 ]; then
  echo "[$TAG] rc=$RC (retries exhausted) $(date -Is)" >> "$STATUS"
  echo "[$TAG] failed rc=$RC $(date -Is)" > "$FAILED"
  exit "$RC"
fi

# ── 末次 rFID（与探针同口径; 若探针已评过同一 ckpt 则跳过）──────────────────
if [ "$MODE" = "0" ]; then
  echo "[$TAG] train done $(date -Is), final eval start" >> "$STATUS"
  if [ -f "$OUT/ckpt_last.pt" ]; then
    MUSA_VISIBLE_DEVICES=0 python fast_rfid_1_gan.py \
      --ckpt "$OUT/ckpt_last.pt" --out "$OUT/probes/final_last.json" \
      --tag "${TAG}_last" --data_dir /root/autodl-tmp/datasets/imagenet100 \
      --img_size 224 --batch_size 16 --amp 1 --val_per_class 50 \
      >> "$OUT/final_eval.log" 2>&1 \
      && echo "[$TAG] final eval ok $(date -Is)" >> "$STATUS" \
      || echo "[$TAG] final eval FAILED (ckpt 仍在, 可离线补评) $(date -Is)" >> "$STATUS"
  fi
fi

echo "[$TAG] rc=0 $(date -Is)" >> "$STATUS"
echo "[$TAG] done $(date -Is)" > "$DONE"
exit 0
