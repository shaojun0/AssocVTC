#!/bin/bash
# ── s9gres4（激进 lr 臂, 8h）: cosine 7.5e-5 → 7.5e-6, 总步数钉 13,200 ─────
# 用户 12-11 09:48 决策: 「5e-7 说实话太小了…对抗学习不能采用传统的学习率的方式,
#   我们这次激进一些尝试一下 cosine: 7.5e-5 → 7.5e-6, 然后训练 8 小时。」
#
# 相对 s9gres2/3 只改 lr 一个变量（D/GAN 配方逐项不动）:
#   base 2.5e-5 → 7.5e-5 (3×), min 5e-7 → 7.5e-6 (15×), warmup 0.01→0.03 (=396 步, 与旧臂 400 步对齐)
#   ★首次让 cosine **真正排满 8h**: --max_train_steps 13200（旧臂 total=40,036，实际只走到 1/3
#     ⇒ lr 从没退到 min；这次 Σlr≈0.53 vs 旧臂 0.30–0.33, 且终点 lr 正好 = 7.5e-6）
# 起点: v21_s9gres3/ckpt_last.pt（step 13,415, 5k 49.635 / 10k 44.164）, --init_from 新 cosine
# D: res-single 6.28M, logistic, lazy R1(γ=10/每16步), SN=0, gw 2.0, cap 0.25, d_lr 5e-5
# GAN: GSF/GRF=0.15 ⇒ λ 从 step≈1,980 起 ramp 1,980 步（与 s9gres2/3 的绝对步数一致, 便于对照）
# 探针: PS=28800（无中途 rFID 探针, 16:08 事故教训）；快照循环本次不开（省盘）
#
# 用法: bash kickoff_resdes4.sh   |   DRY_RUN=1 bash kickoff_resdes4.sh
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
DRY=${DRY_RUN:-0}
TAG=${TAG:-s9gres4}
TB=${TB:-8.2}
PS=${PS:-28800}
EP=${EP:-2}
GW=${GW:-2.0}
CAP=${CAP:-0.25}
GSF=${GSF:-0.15}
GRF=${GRF:-0.15}
LR=${LR:-7.5e-5}
MINLR=${MINLR:-7.5e-6}
WUFRAC=${WUFRAC:-0.03}
MAXTRAIN=${MAXTRAIN:-13000}
DLR=${DLR:-5e-5}
SRC=${SRC:-$ST/v21_s9gres3/ckpt_last.pt}
OUT=$ST/v21_$TAG
LOG=$ST/$TAG.log

# ── 0. 预检 ────────────────────────────────────────────────────────────────
if [ ! -f "$SRC" ]; then echo "[res4] FATAL 缺起点权重: $SRC"; exit 1; fi
FREE_G=$(df -Pk /root/autodl-tmp | awk 'NR==2{printf "%d", $4/1048576}')
if [ "$FREE_G" -lt 6 ]; then echo "[res4] FATAL 磁盘只剩 ${FREE_G}G (<6G)"; exit 1; fi
echo "[res4] SRC=$SRC size=$(stat -c %s "$SRC") mtime=$(stat -c %y "$SRC")"
echo "[res4] 计划: TAG=$TAG TB=${TB}h total_steps=$MAXTRAIN lr=$LR→$MINLR warmup=$WUFRAC d_lr=$DLR"
echo "[res4] GAN: gw=$GW cap=$CAP start_frac=$GSF ramp_frac=$GRF D=res48nl logistic R1(10/16) SN=0"
python3 - "$MAXTRAIN" "$LR" "$MINLR" "$WUFRAC" <<'PY'
import math,sys
N,base,minlr,wf=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
w=max(1,int(N*wf))
def lr_at(s):
    if s<w: return base*(s+1)/w
    t=(s-w)/max(1,N-w)
    return minlr+(base-minlr)*0.5*(1+math.cos(math.pi*min(1.0,t)))
l=[lr_at(s) for s in range(1,N+1)]
print("[res4] warmup=%d 步; 平均 lr=%.3e 中位=%.3e 末 lr=%.2e; Σlr=%.2f; 最后1k步均值=%.2e"%(
    w,sum(l)/N,sorted(l)[N//2],l[-1],sum(l),sum(l[-1000:])/1000))
PY
echo "[res4] 旧臂对照: s9gres2 Σlr=0.33(末 1.77e-5) / s9gres3 Σlr=0.30(末 1.90e-5); 本臂首次真退火到 min"
[ "$DRY" = "1" ] && { echo "[dry] 只做预检, 不启动"; exit 0; }

# ── 1. 清场（任何训练/评估/探针/快照/自动收尾）─────────────────────────────
pkill -f "[v]20_224_run_s48h_in1k.sh" 2>/dev/null; sleep 2
pkill -f "[t]rain_linattn_1_gan.py" 2>/dev/null; sleep 8
pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
pkill -f "[s]48h_probe.sh" 2>/dev/null
pkill -f "[f]ast_rfid_1_gan.py" 2>/dev/null
pkill -f "[s]nap_loop_s9gres" 2>/dev/null
pkill -f "[a]uto_finish_s9gres" 2>/dev/null
for _ in $(seq 1 20); do
  [ "$(pgrep -cf '[f]ast_rfid_1_gan.py')" = "0" ] && break
  sleep 2
done
pkill -9 -f "[f]ast_rfid_1_gan.py" 2>/dev/null; sleep 2
echo "[res4] clean: train=$(pgrep -cf '[t]rain_linattn_1_gan.py') eval=$(pgrep -cf '[f]ast_rfid_1_gan.py')"

# ── 2. 新 OUT 必须干净（没有 ckpt_last.pt ⇒ wrapper 走 --init_from 新 cosine）──
if [ -f "$OUT/ckpt_last.pt" ]; then
  echo "[res4] FATAL $OUT/ckpt_last.pt 已存在 ⇒ wrapper 会 --resume，拒绝启动"; exit 1
fi
mkdir -p "$OUT"

# ── 3. 起 8h 激进 lr 臂 ────────────────────────────────────────────────────
nohup env TAG="$TAG" OUT="$OUT" LOG="$LOG" START_CKPT="$SRC" TB_H="$TB" EP="$EP" \
  PROBE_S="$PS" GW="$GW" GAN_LAM_CAP="$CAP" GSF="$GSF" GRF="$GRF" \
  LR="$LR" MINLR="$MINLR" WUFRAC="$WUFRAC" MAXTRAIN="$MAXTRAIN" DLR="$DLR" \
  GAN_D_RES=1 GAN_D_RES_NDF=48 GAN_D_LOSS=logistic GAN_D_R1=10 GAN_D_R1_EVERY=16 \
  GAN_D_SN=0 \
  bash "$ST/v20_224_run_s48h_in1k.sh" > "$ST/${TAG}_wrapper.out" 2>&1 &
echo "[res4] launched $(date -Is) pid=$! cosine lr=$LR→$MINLR N=$MAXTRAIN D=res6.28M logistic+R1(10/16) gw=$GW cap=$CAP tb=${TB}h"
sleep 120
echo "[res4] status: $(tail -3 "$ST/status_$TAG" 2>/dev/null | tr '\n' ' | ')"
echo "[res4] log:"; grep -E "\[data\]|\[gan-D\]|\[gan\] arch|\[init_from\]|\[fsq-flat\]|warmup=" "$LOG" 2>/dev/null | tail -6 | cut -c1-240
tail -3 "$LOG" 2>/dev/null | cut -c1-240
