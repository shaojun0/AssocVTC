#!/bin/bash
# ── v21_s9g48k2: 48h 对抗训练续跑, IN-1K 全量 + 解码循环 T=4→2 ────────────────
# 2026-12-07 用户指定: 「继续训练 48 小时对抗，数据看看这次能不能使用 imagenet-1k」
#                     「为了兼顾速度，这次改成循环 2 次」
#   ★2026-12-07 11:30 用户澄清: "循环 2 次" = **解码循环 T 从 4 次改 2 次**
#     (mem 256×d + patch 196×d → 输出 → 回灌输入, 这个循环跑 2 次而不是 4 次),
#     不是 epoch 数。⇒ --dec_steps 1,2。数据仍完整过 2 遍只是自然结果；
#     实测 per-step rFID: T=2 本来就最优 (新 val 61.32 vs T=4 62.34) ⇒ 又快又准。
#
# 与 s9gan4 (36h, IN-100 19ep, rFID 65.996) 的差异 **只有 3 处**:
#   1) 数据: IN-100 (121,689 img / 100 类) → ImageNet-1K train (1,281,167 img / 1000 类),
#      验证集换成 IN-1K **官方 val** (50,000, 每类 50 张, 无泄漏 —— 旧 IN-100 的 5k val
#      是从 train 池等距抽的, 换 IN-1K 训练后会被训练集覆盖 ⇒ 必须换干净 val)
#   2) 解码步数: T=4 → T=2 (--dec_steps 1,2), 每步计算量约减半;
#      时长: T=2 实测 32 img/s (2.0s/步) ⇒ 4 ep = 80,072 步 ≈ 44.5h, 填满 48h;
#      剩余时间用于 val/探针/末评; 若吞吐低于预期以 --time_budget_h 兜底)
#   3) 起点/调度: 不再 resume 旧优化器状态, 而是 --init_from s9gan4/ckpt_last.pt 起
#      新阶段 (2 epoch 的 cosine 从头算, lr 2.5e-5 → 5e-7), 否则旧 schedule 已在
#      step 36,460 ≈ 尾部, lr 会立刻掉到 min_lr 附近、等于不再学习
# 其余超参与 s9gan4 **逐项相同** (T=4 全参, 逐步平权 L1 + 0.05 VGG perc + 0.8 自适应
# PatchGAN hinge, D ndf64/l3/lr5e-5) ⇒ 数据规模这一个变量可归因。
#
# 用法: bash v20_224_run_s48h_in1k.sh            # 正式 48h
#       SMOKE=1 bash v20_224_run_s48h_in1k.sh    # 冒烟 (~6min, 另一个 out 目录)
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
DATA=${DATA:-/root/autodl-tmp/datasets/imagenet1k_256}
MODE=${SMOKE:-0}
if [ "$MODE" = "1" ]; then
  TAG=${TAG:-s48h_smoke}
  OUT=${OUT:-$ST/v21_s9g48k2_smoke}
  TB_H=${TB_H:-0.10}          # ~6 min（--smoke 自带 limit=512 小数据）
  EP=${EP:-2}
  LOG=$ST/s9g48k2_smoke.log
else
  TAG=${TAG:-s9g48k2}
  OUT=${OUT:-$ST/v21_s9g48k2}
  TB_H=${TB_H:-47.5}          # 训练上限 47.5h（+末评 ≈ 0.5h ⇒ 总 ~48h）
  EP=${EP:-4}                 # T=2 实测 32 img/s ⇒ 4 ep = 80,072 步 ≈ 44.5h, 填满 48h
  LOG=${LOG:-$ST/${TAG}.log}   # 支持回退臂: TAG=s9grev LOG=$ST/s9grev.log
fi
LR=${LR:-2.5e-5}
DLR=${DLR:-5e-5}
# ★2026-12-11 (s9gres4 激进 lr 臂) 参数化, 默认值 = 旧行为逐位不变:
MINLR=${MINLR:-5e-7}      # --min_lr
WUFRAC=${WUFRAC:-0.01}    # --warmup_frac
MAXTRAIN=${MAXTRAIN:-0}   # >0 ⇒ --max_train_steps N: cosine 总步数钉成 N, 正好在 N 步退到 min_lr
GW=${GW:-0.8}
PW=${PW:-0.05}
DEC_STEPS=${DEC_STEPS:-1,2}  # ★用户指定 T=4 → T=2 (循环 2 次)
# ★2026-12-10 参数化（默认 = 旧行为逐位不变）: 续跑时若已在 total_steps 中段
#   (例如从 step 24,500/40,036 接), 老的 0.02/0.05 会让 λ 一步到位、把刚重建的 D
#   的随机梯度直接打进已收敛的 G ⇒ 用 GSF/GRF 从当前步重新 ramp。
GSF=${GSF:-0.02}    # --gan_start_frac
GRF=${GRF:-0.05}    # --gan_ramp_frac
BATCH=${BATCH:-64}            # 全局等效批量（每卡 micro = BATCH/(accum×world)）
#  ★冒烟实测 (2026-12-07): batch 128 ⇒ micro 16/卡, VRAM 40.2G/49G 且只有 12 img/s
#   (比 batch 64 的 17.8 img/s 更慢, 且探针并发易 OOM) ⇒ 正式跑用 64
ACCUM=${ACCUM:-2}
WATCHDOG_STALE_S=${WATCHDOG_STALE_S:-1800}
PROBE_S=${PROBE_S:-10800}     # 3h 一次 rFID 探针
STATUS=$ST/status_$TAG
DONE=$ST/DONE_$TAG
FAILED=$ST/FAILED_$TAG
SELF=/root/AssocVTC_tok448
START_CKPT=${START_CKPT:-$ST/v21_s9gan4/ckpt_last.pt}

mkdir -p "$OUT" "$OUT/snaps" "$OUT/probes" "$ST/eval"
echo "[$TAG] wrapper start $(date -Is) mode=$MODE ep=$EP tb=${TB_H}h lr=$LR d_lr=$DLR gw=$GW pw=$PW batch=$BATCH" > "$STATUS"
echo "[$TAG] wrapper start $(date -Is) out=$OUT ep=$EP tb=${TB_H}h data=$DATA" >> "$LOG"

# ── 单实例护栏（方括号模式避免 ssh bash -c 自匹配）──────────────────────────
if pgrep -f "[t]rain_linattn_1_gan.py" >/dev/null 2>&1; then
  echo "[$TAG] rc=2 (已有训练进程, 拒绝重复启动) $(date -Is)" >> "$STATUS"; exit 2
fi

export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math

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
  --lr "$LR" --min_lr "$MINLR" --weight_decay 0.05 --warmup_frac "$WUFRAC" --grad_clip 1.0
  --amp 1 --seed ${SEED:-0} --val_per_class 5 --val_batches 78 --log_interval 20
  --sample_interval 2000 --save_every_epochs 1 --save_epoch_ckpts 0 --save_opt 0
  --num_workers 16 --save_every_steps 500 --time_budget_h "$TB_H")
  # ── GAN 变体参数（与 s9gan4 逐项相同）──
COMMON+=(--gan_weight "$GW" --gan_ndf 64 --gan_layers 3 --gan_d_lr "$DLR"
  --gan_start_frac "$GSF" --gan_ramp_frac "$GRF" --gan_adaptive 1
  --gan_steps all --gan_d_fake all
  --perc_weight "$PW" --perc_layer 3,8,15 --perc_resize 224 --perc_steps all)
# ★s9gres4: MAXTRAIN>0 ⇒ cosine 总步数 = N（退火正好走完; --epochs 不再决定步数）
if [ "$MAXTRAIN" -gt 0 ]; then COMMON+=(--max_train_steps "$MAXTRAIN"); fi

# ── 探针循环（正式跑才开; 冒烟不开）──────────────────────────────────────────
PROBE_PID=""
if [ "$MODE" = "0" ]; then
  # ★2026-12-09 20:00 修: s48h_probe.sh 实际在 $ST (autodl-tmp), **不在** $SELF
  #   (/root/AssocVTC_tok448) ⇒ 19:00 起的 s9grev 探针循环一启动就
  #   "bash: .../s48h_probe.sh: No such file or directory" 静默死掉 (探针全丢)。
  #   改成先找 $SELF 再退回 $ST, 两边都没有才报错。
  PROBE_SH="$SELF/s48h_probe.sh"; [ -f "$PROBE_SH" ] || PROBE_SH="$ST/s48h_probe.sh"
  [ -f "$PROBE_SH" ] || { echo "[$TAG] FATAL 缺 s48h_probe.sh ($SELF / $ST)" | tee -a "$STATUS"; }
  ( PROBE_S=$PROBE_S OUT=$OUT ST=$ST TAG=$TAG bash "$PROBE_SH" \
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
    if [ ! -f "$START_CKPT" ]; then
      echo "[$TAG] rc=1 (缺起点 $START_CKPT; abort) $(date -Is)" >> "$STATUS"; exit 1
    fi
    INIT=(--init_from "$START_CKPT")
  fi
  echo "[$TAG] attempt $ATTEMPT $(date -Is) ${INIT[*]}" >> "$STATUS"
  MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    torchrun --nproc_per_node=4 --master_port=$((31500+ATTEMPT)) \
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

# ── 末次 rFID: 5k (与探针/旧口径同) + 10k (更紧的置信区间) ────────────────────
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
