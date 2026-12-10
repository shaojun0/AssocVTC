#!/bin/bash
# ── ResNet 单分类判别器 8h 臂 (2026-12-10) ─────────────────────────────────
# 用户 10:47: 「任何可能的优化都不能放过，要不我们试试几M的resnet单分类？」
#       11:51 拍板: 方案 A（立刻杀掉 global-D 臂）+ 配置 1。
#
# D = ResNetDiscriminator(ndf=48, blocks=(2,2,2,2)) = **6.28M**
#   · 残差块 ×8（4 stage），**无 BatchNorm / 无 InstanceNorm**（旧 D 每 stage 做逐样本
#     归一化会把亮度/对比/噪声这类全局统计抹掉；去掉后 D 能用全局统计）
#   · 输出仍是**整图 1 个 logit**（GAP → Linear(1)）⇒ "单分类"
#   · 损失换成 **logistic(BCE 单分类)**: real=1 / fake=0 ⇒ 梯度是 σ(-|D|)，
#     不会像 hinge 那样在 D_real>1 & D_fake<-1 之后**精确为 0**（昨晚/今早实测的老问题）
#   · 加 **lazy R1**（0.5·γ·E‖∇_x D(real)‖², γ=10, 每 16 步）⇒ 抑制 D 饱和成阶梯函数
#   · spectral_norm 关（留给下一臂做消融; GAN_D_SN=1 可开）
#
# 其它与 s9grev 逐项相同: gw=2.0、GAN_LAM_CAP=0.25、d_lr=5e-5、T=2、IN-1K、
#   batch64/accum2、bf16、4×S4000; 起点 **v21_s9grev/ckpt_last.pt (step 24,500)**
#   ⇒ 用 --resume（步数/lr 无缝; lr 8.5e-6 沿同一 cosine 走）。
#   λ 从当前步重新 ramp：GSF=0.6119 (=24,500/40,036)、GRF=0.02（D 是新初始化的）。
#   注: 10:52–11:05 的 global-D 臂（v21_s9gglob, step 24,500→~26,500, 无探针）
#       按用户 11:51 决定终止, 其 1h 数据保留在 v21_s9gglob/ 不再续。
#
# 用法: bash kickoff_resd.sh            # 真跑
#       DRY_RUN=1 bash kickoff_resd.sh
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
DRY=${DRY_RUN:-0}
TAG=${TAG:-s9gres}
TB=${TB:-7.7}
PS=${PS:-5400}
EP=${EP:-2}
GW=${GW:-2.0}
CAP=${CAP:-0.25}
GSF=${GSF:-0.6119}
GRF=${GRF:-0.02}
SRC=${SRC:-$ST/v21_s9grev/ckpt_last.pt}
OUT=$ST/v21_$TAG
LOG=$ST/$TAG.log

if [ ! -f "$SRC" ]; then echo "[res] FATAL 缺起点权重: $SRC"; exit 1; fi
if [ "$DRY" = "1" ]; then
  echo "[dry] SRC=$SRC mtime=$(stat -c %y "$SRC")"
  echo "[dry] D=res-single 6.28M (no IN, logistic, R1=10/16步, SN=0)"
  echo "[dry] launch TAG=$TAG OUT=$OUT TB_H=$TB EP=$EP PROBE_S=$PS GW=$GW cap=$CAP"
  exit 0
fi

# ── 1. 清场 ───────────────────────────────────────────────────────────────
pkill -f "[v]20_224_run_s48h_in1k.sh" 2>/dev/null; sleep 2
pkill -f "[k]ickoff_globald.sh" 2>/dev/null
pkill -f "[t]rain_linattn_1_gan.py" 2>/dev/null; sleep 8
pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
pkill -f "[s]48h_probe.sh" 2>/dev/null; sleep 1
pkill -f "[f]ast_rfid_1_gan.py" 2>/dev/null
for _ in $(seq 1 30); do
  [ "$(pgrep -cf '[f]ast_rfid_1_gan.py')" = "0" ] && break
  sleep 2
done
pkill -9 -f "[f]ast_rfid_1_gan.py" 2>/dev/null; sleep 2
# 记录被终止的 global-D 臂现场
if [ -f "$ST/status_s9gglob" ]; then
  echo "[s9gglob] STOPPED-AT-11:05 by user pivot to ResNet-D $(date -Is)" >> "$ST/status_s9gglob"
  tail -1 "$ST/s9gglob.log" | cut -c1-200 >> "$ST/status_s9gglob"
fi
echo "[res] clean: train=$(pgrep -cf '[t]rain_linattn_1_gan.py') eval=$(pgrep -cf '[f]ast_rfid_1_gan.py')"

# ── 2. 起点 cp 进新 OUT ⇒ wrapper 走 --resume ─────────────────────────────
mkdir -p "$OUT"
if [ ! -f "$OUT/ckpt_last.pt" ]; then
  cp -f "$SRC" "$OUT/ckpt_last.pt.tmp" || { echo "[res] FATAL cp 起点失败"; exit 1; }
  mv -f "$OUT/ckpt_last.pt.tmp" "$OUT/ckpt_last.pt"
fi
echo "[res] resume ckpt: $(ls -l "$OUT/ckpt_last.pt" | awk '{print $5}') bytes"

# ── 3. 起 8h 臂 ───────────────────────────────────────────────────────────
nohup env TAG="$TAG" OUT="$OUT" LOG="$LOG" START_CKPT="$SRC" TB_H="$TB" EP="$EP" \
  PROBE_S="$PS" GW="$GW" GAN_LAM_CAP="$CAP" GSF="$GSF" GRF="$GRF" \
  GAN_D_RES=1 GAN_D_RES_NDF=48 GAN_D_LOSS=logistic GAN_D_R1=10 GAN_D_R1_EVERY=16 \
  GAN_D_SN=0 \
  bash "$ST/v20_224_run_s48h_in1k.sh" > "$ST/${TAG}_wrapper.out" 2>&1 &
echo "[res] launched $(date -Is) pid=$! D=res-single6.28M logistic+R1(10/16) gw=$GW cap=$CAP tb=${TB}h probe=${PS}s"
sleep 75
echo "[res] status: $(tail -1 "$ST/status_$TAG" 2>/dev/null)"
echo "[res] log:"; grep -E "\[gan-D\]|\[gan\] arch|\[resume\]|probe loop" "$LOG" 2>/dev/null | tail -4 | cut -c1-230
tail -3 "$LOG" 2>/dev/null | cut -c1-230
