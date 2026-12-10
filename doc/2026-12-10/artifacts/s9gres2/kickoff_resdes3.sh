#!/bin/bash
# ── s9gres2 的续训臂（TAG=s9gres3, 8h, 同配方 + 新 cosine 周期）──────────────
# 触发条件（用户 23:0x 拍板）: s9gres2 末评相对起点 54.951(5k) 改善 ≥ ~4% ⇒ 再续 8h。
# 做法: 起点 = v21_s9gres2/ckpt_last.pt（s9gres2 终点），**--init_from（不 resume）**
#       ⇒ step=0、lr 2.5e-5 起新 cosine（再给 0.31 的 lr×步数预算，等于把同一配方
#       的总预算翻倍）；D 配置一字不改: res-single 6.28M + logistic + lazy R1(γ=10/16) + SN=0。
# 探针: PS=28800（等于不设中途探针）—— 16:08 的事故证明并发 5k 探针会把训练拖进 MCCL 超时；
#       改为纯磁盘快照 snap_loop_s9gres2.sh（需同步改 OUT 为新臂目录）。
#
# 用法: bash kickoff_resdes3.sh   |   DRY_RUN=1 bash kickoff_resdes3.sh
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
DRY=${DRY_RUN:-0}
TAG=${TAG:-s9gres3}
TB=${TB:-8.0}
PS=${PS:-28800}
EP=${EP:-2}
GW=${GW:-2.0}
CAP=${CAP:-0.25}
GSF=${GSF:-0.05}
GRF=${GRF:-0.05}
SRC=${SRC:-$ST/v21_s9gres2/ckpt_last.pt}
OUT=$ST/v21_$TAG
LOG=$ST/$TAG.log

if [ ! -f "$SRC" ]; then echo "[res3] FATAL 缺起点权重: $SRC"; exit 1; fi
if [ "$DRY" = "1" ]; then
  echo "[dry] SRC=$SRC mtime=$(stat -c %y "$SRC")"
  echo "[dry] 新 cosine 周期: --init_from ⇒ step=0, lr 2.5e-5 起, TB=${TB}h"
  echo "[dry] D=res-single 6.28M (logistic, R1=10/16步, SN=0) gw=$GW cap=$CAP GSF=$GSF GRF=$GRF"
  echo "[dry] TAG=$TAG OUT=$OUT PROBE_S=$PS(≈无探针)"
  exit 0
fi

# ── 1. 清场（s9gres2 wrapper/训练/探针/评估） ───────────────────────────────
pkill -f "[v]20_224_run_s48h_in1k.sh" 2>/dev/null; sleep 2
pkill -f "[t]rain_linattn_1_gan.py" 2>/dev/null; sleep 8
pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
pkill -f "[s]48h_probe.sh" 2>/dev/null; sleep 1
pkill -f "[f]ast_rfid_1_gan.py" 2>/dev/null
for _ in $(seq 1 20); do
  [ "$(pgrep -cf '[f]ast_rfid_1_gan.py')" = "0" ] && break
  sleep 2
done
pkill -9 -f "[f]ast_rfid_1_gan.py" 2>/dev/null; sleep 2
echo "[s9gres2-cont] STOPPED by decision: 改善达标 ⇒ 起 s9gres3 续 8h $(date -Is)" >> "$ST/status_s9gres2"
echo "[res3] clean: train=$(pgrep -cf '[t]rain_linattn_1_gan.py') eval=$(pgrep -cf '[f]ast_rfid_1_gan.py')"

# ── 2. 新 OUT 必须干净（没有 ckpt_last.pt ⇒ wrapper 走 --init_from 新 cosine）──
if [ -f "$OUT/ckpt_last.pt" ]; then
  echo "[res3] FATAL $OUT/ckpt_last.pt 已存在 ⇒ wrapper 会 --resume，拒绝启动"; exit 1
fi
mkdir -p "$OUT"

# ── 3. 起 8h 续训臂 ────────────────────────────────────────────────────────
nohup env TAG="$TAG" OUT="$OUT" LOG="$LOG" START_CKPT="$SRC" TB_H="$TB" EP="$EP" \
  PROBE_S="$PS" GW="$GW" GAN_LAM_CAP="$CAP" GSF="$GSF" GRF="$GRF" \
  GAN_D_RES=1 GAN_D_RES_NDF=48 GAN_D_LOSS=logistic GAN_D_R1=10 GAN_D_R1_EVERY=16 \
  GAN_D_SN=0 \
  bash "$ST/v20_224_run_s48h_in1k.sh" > "$ST/${TAG}_wrapper.out" 2>&1 &
echo "[res3] launched $(date -Is) pid=$! 新cosine lr=2.5e-5 D=res6.28M logistic+R1(10/16) gw=$GW cap=$CAP tb=${TB}h"
sleep 90
echo "[res3] status: $(tail -2 "$ST/status_$TAG" 2>/dev/null | tr '\n' ' | ')"
echo "[res3] log:"; grep -E "\[gan-D\]|\[gan\] arch|\[init_from\]|\[fsq-flat\]" "$LOG" 2>/dev/null | tail -5 | cut -c1-240
tail -2 "$LOG" 2>/dev/null | cut -c1-240
