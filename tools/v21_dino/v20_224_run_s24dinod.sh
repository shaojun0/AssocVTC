#!/bin/bash
# ── v21_s24dinod: 24h 对抗训练 — 判别器 = DINOv2-L/14（全参数）+ D 冷启动阶段 ──
# 2026-12-09 用户: 「把 NLayerDiscriminator 换成 facebook/dinov2-large」
#   「要冷启动，保证一上来就有一定的效果」
# ⇒ 判别器不再是 2.77M 小卷积网，而是 **DINOv2-L/14 全参数（304M）+ patch 头**;
#   "冷启动" = 开头 GAN_D_ONLY_STEPS 步只训 D（G 冻结、先只训 patch 头）:
#   用当前 G 的重建图当假样本，把 D 训到能判真/假，再解冻骨干进入联合训练。
#
# 与 s9g48k2 (48h) 的差异 = **只有一处变量**: D 的初始权重
#   s9g48k2: 随机初始化 (PatchGANTrainer.__init__ 默认)
#   s24dino: GAN_D_INIT=$ST/dino_coldstart/d_patchgan_dino.pt
#            （D 骨干 4 个 block 与 DINOv2-L/14 layer 6/12/18/24 patch token
#              做 cosine 蒸馏 3000 步; 最后 1×1 logit 头校准到 real≈+1）
# 其余超参逐项相同 (T=2 / IN-1K / lr 2.5e-5 / GAN 0.8 自适应λ / D lr 5e-5 /
#   perceptual 0.05 / D ndf64·3层) ⇒ 这一个变量可归因。
# 训练时长: 24h (--time_budget_h 23.5 + 末评 ≈ 0.5h); 2 epoch = 40,036 步
#   (s9g48k2 实测 1686 步/h ⇒ 23.5h ≈ 39.6k 步, 正好填满 2 epoch)
# 起点: s9g48k2/ckpt_last.pt (48h 收尾权重, --init_from 只载权重, lr 调度从头算)
#
# ⚠️ 补丁前提: train_linattn_1_gan.py 已加 GAN_D_INIT / GAN_LAM_CAP 两个环境变量
#    (2026-12-09, 见本目录 patch; 不设 = 旧行为逐位不变)。
#
# 用法: bash v20_224_run_s24dino.sh            # 正式 24h
#       SMOKE=1 bash v20_224_run_s24dino.sh    # 冒烟 (~6min)
set -u
cd /root/AssocVTC_tok448 || exit 1
ST=${ST:-/root/autodl-tmp/v20_224}
DATA=${DATA:-/root/autodl-tmp/datasets/imagenet1k_256}
MODE=${SMOKE:-0}
if [ "$MODE" = "1" ]; then
  TAG=${TAG:-s24dinod_smoke}
  OUT=${OUT:-$ST/v21_s24dinod_smoke}
  TB_H=${TB_H:-0.10}
  EP=${EP:-1}
  LOG=$ST/s24dinod_smoke.log
else
  TAG=${TAG:-s24dinod}
  OUT=${OUT:-$ST/v21_s24dinod}
  TB_H=${TB_H:-23.5}
  EP=${EP:-2}
  LOG=$ST/s24dinod.log
fi
LR=${LR:-2.5e-5}
DLR=${DLR:-5e-5}
GW=${GW:-0.8}
PW=${PW:-0.05}
DEC_STEPS=${DEC_STEPS:-1,2}
BATCH=${BATCH:-64}
ACCUM=${ACCUM:-2}
WATCHDOG_STALE_S=${WATCHDOG_STALE_S:-1800}
PROBE_S=${PROBE_S:-10800}     # 3h 一次 rFID 探针
# ── 判别器 = DINOv2-L/14 全参数 + patch 头（用户 2026-12-09 指定）──
export GAN_D_ARCH=${GAN_D_ARCH:-dinov2}
export GAN_D_MODEL=${GAN_D_MODEL:-facebook/dinov2-large}
export GAN_D_AMP=${GAN_D_AMP:-1}                 # D 前向 bf16 autocast
export GAN_D_ONLY_STEPS=${GAN_D_ONLY_STEPS:-600} # D 冷启动阶段步数（G 冻结, 只训 D）
export GAN_D_COLD_HEAD_ONLY=${GAN_D_COLD_HEAD_ONLY:-1}  # 冷启动期骨干冻结, 只训头
GAN_D_INIT=${GAN_D_INIT:-}                       # dinov2 架构不看这个
GAN_LAM_CAP=${GAN_LAM_CAP:-0.05}
STATUS=$ST/status_$TAG
DONE=$ST/DONE_$TAG
FAILED=$ST/FAILED_$TAG
SELF=/root/AssocVTC_tok448
PROBE_SH=${PROBE_SH:-/root/autodl-tmp/v20_224/s48h_probe.sh}
START_CKPT=${START_CKPT:-$ST/v21_s9g48k2/ckpt_last.pt}

mkdir -p "$OUT" "$OUT/snaps" "$OUT/probes" "$ST/eval"
echo "[$TAG] wrapper start $(date -Is) mode=$MODE ep=$EP tb=${TB_H}h lr=$LR d_lr=$DLR gw=$GW pw=$PW batch=$BATCH D_arch=$GAN_D_ARCH D_only=$GAN_D_ONLY_STEPS" > "$STATUS"
echo "[$TAG] wrapper start $(date -Is) out=$OUT ep=$EP tb=${TB_H}h data=$DATA" >> "$LOG"

# ── 单实例护栏（方括号模式避免 ssh bash -c 自匹配）──────────────────────────
if pgrep -f "[t]rain_linattn_1_gan.py" >/dev/null 2>&1; then
  echo "[$TAG] rc=2 (已有训练进程, 拒绝重复启动) $(date -Is)" >> "$STATUS"; exit 2
fi
# DINOv2-L 权重来自 HF 缓存（HF_HOME 已 export; 无需本地 D 初始化文件）
if [ "$MODE" = "0" ] && [ ! -f "$START_CKPT" ]; then
  echo "[$TAG] rc=1 (缺起点 $START_CKPT) $(date -Is)" >> "$STATUS"; exit 1
fi

export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
# ★2026-12-09 实测: 该 allocator 会让 DINOv2-L 前向 NaN (fp32/bf16 都是)
if [ "${GAN_D_ARCH:-patchgan}" = "dinov2" ]; then
  export PYTORCH_MUSA_ALLOC_CONF=""
  echo "[$TAG] (dinov2 D) 不设 expandable_segments (MUSA 上会让 DINOv2-L NaN)" >> "$LOG"
else
  export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
fi
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
export GAN_LAM_CAP
echo "[$TAG] D = DINOv2-L/14 (全参数可训) + patch 头; 冷启动 $GAN_D_ONLY_STEPS 步 (G 冻结)" >> "$STATUS"

SMOKE_FLAG=()
[ "$MODE" = "1" ] && SMOKE_FLAG=(--smoke)

COMMON=(--data_dir "$DATA/train" --val_dir "$DATA/val" --output_dir "$OUT"
  --img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_arch bidir --dec_attn std --dec_dim 1440 --dec_depth 9 --dec_heads 16
  --pixel_hidden 1024
  --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64
  --dec_recurrent 1 --step_plan fixed --block 4 --dec_specials_carry 1
  --dec_steps "$DEC_STEPS" --dec_grad_ckpt 0
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1
  --fsq_layout token6
  --epochs "$EP" --batch_size "$BATCH" --accum_steps "$ACCUM"
  --lr "$LR" --min_lr 5e-7 --weight_decay 0.05 --warmup_frac 0.01 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 5 --val_batches 78 --log_interval 20
  --sample_interval 2000 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0
  --num_workers 16 --save_every_steps 500 --time_budget_h "$TB_H")
COMMON+=(--gan_weight "$GW" --gan_ndf 64 --gan_layers 3 --gan_d_lr "$DLR"
  --gan_start_frac 0.02 --gan_ramp_frac 0.05 --gan_adaptive 1
  --gan_steps all --gan_d_fake all
  --perc_weight "$PW" --perc_layer 3,8,15 --perc_resize 224 --perc_steps all)

# ── 探针循环（正式跑才开; 冒烟不开）──────────────────────────────────────────
PROBE_PID=""
if [ "$MODE" = "0" ]; then
  ( cd "$SELF" && PROBE_S=$PROBE_S OUT=$OUT ST=$ST TAG=$TAG bash "$PROBE_SH" \
      > "$OUT/probe_loop.out" 2>&1 ) &
  PROBE_PID=$!
  echo "[$TAG] probe loop pid=$PROBE_PID every ${PROBE_S}s ($PROBE_SH)" >> "$STATUS"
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
    INIT=(--init_from "$START_CKPT")
  fi
  echo "[$TAG] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$STATUS"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((32100+ATTEMPT)) \
      train_linattn_1_gan.py "${COMMON[@]}" "${SMOKE_FLAG[@]}" "${INIT[@]}" >> "$LOG" 2>&1 &
  TPID=$!
  while kill -0 "$TPID" 2>/dev/null; do
    sleep 60
    if [ -f "$LOG" ]; then
      _AGE=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
      if [ "$_AGE" -gt "$WATCHDOG_STALE_S" ]; then
        echo "[$TAG] WATCHDOG log stale ${_AGE}s (>${WATCHDOG_STALE_S}s) => kill & resume $(date -Is)" >> "$STATUS"
        kill -9 "$TPID" 2>/dev/null; pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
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

# ── 末次 rFID: 5k + 10k（与 s9g48k2 同口径, 可直接对比）─────────────────────
if [ "$MODE" = "0" ] && [ "${SKIP_FINAL:-0}" != "1" ] && [ -f "$OUT/ckpt_last.pt" ]; then
  echo "[$TAG] train done $(date -Is), final eval start" >> "$STATUS"
  MUSA_VISIBLE_DEVICES=0 timeout 3600 python fast_rfid_1_gan.py \
    --ckpt "$OUT/ckpt_last.pt" --out "$OUT/probes/final_last.json" \
    --tag "${TAG}_last" --data_dir "$DATA/val" --img_size 224 --batch_size 16 \
    --amp 1 --num_workers 4 --val_per_class 5 >> "$OUT/final_eval.log" 2>&1 \
    && echo "[$TAG] final eval 5k ok $(date -Is)" >> "$STATUS" \
    || echo "[$TAG] final eval 5k FAILED (ckpt 仍在, 可离线补评) $(date -Is)" >> "$STATUS"
  MUSA_VISIBLE_DEVICES=0 timeout 5400 python fast_rfid_1_gan.py \
    --ckpt "$OUT/ckpt_last.pt" --out "$OUT/probes/final_last_10k.json" \
    --tag "${TAG}_last10k" --data_dir "$DATA/val" --img_size 224 --batch_size 16 \
    --amp 1 --num_workers 4 --val_per_class 10 >> "$OUT/final_eval.log" 2>&1 \
    && echo "[$TAG] final eval 10k ok $(date -Is)" >> "$STATUS" \
    || echo "[$TAG] final eval 10k FAILED $(date -Is)" >> "$STATUS"
fi

echo "[$TAG] rc=0 $(date -Is)" >> "$STATUS"
echo "[$TAG] done $(date -Is)" > "$DONE"
exit 0
