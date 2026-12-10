#!/bin/bash
# ── 18:00 回退脚本 (2026-12-09) ─────────────────────────────────────────────
# 用户 16:37 指令: 「今天 18:00 就直接回退吧！从上午改之前的架构开始。」
# ⇒ 停 s24dinod (DINOv2-L 304M 全参训 D 的试验臂), 回到 **今天 11:37 改动之前**的架构:
#     D = PatchGAN NLayerDiscriminator(ndf=64, n_layers=3, InstanceNorm) = 2.77M,
#     hinge + VQGAN 自适应 λ（**不设 GAN_LAM_CAP ⇒ 官方 0.80× 重建梯度**），
#     无 D 冷启动（GAN_D_ONLY_STEPS 不设），bf16 同 48h 臂。
#   起点 = v21_s9g48k2/ckpt_last.pt（48h 终点 55.37/24.150，正是"上午改之前"的权重状态）。
# 即 18:00 起就是「48h 臂配置 + 从 48h 终点续 7.5h」，唯一新增的是探针更密（2h）。
#
# 用法: bash kickoff_revert.sh            # 真跑
#       DRY_RUN=1 bash kickoff_revert.sh  # 只打印
# 可选: TAG=s9grev TB=7.5 PS=7200 EP=2
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
DRY=${DRY_RUN:-0}
TAG=${TAG:-s9grev}
TB=${TB:-7.5}
PS=${PS:-7200}
EP=${EP:-2}
GW=${GW:-2.0}       # ★用户 12-09 16:45 拍板: 0.8→2.0 (对抗梯度 0.80×→2.0×)
CAP=${CAP:-0.25}    # 一并设置(小 D 下 λ≈1e-5, 实际不触发)
SRC=$ST/v21_s9g48k2/ckpt_last.pt
OUT=$ST/v21_$TAG
LOG=$ST/$TAG.log

if [ ! -f "$SRC" ]; then echo "[rev] FATAL 缺 48h 终点权重: $SRC"; exit 1; fi
if [ "$DRY" = "1" ]; then
  echo "[dry] SRC=$SRC mtime=$(stat -c %y "$SRC")"
  echo "[dry] 旧架构: D=patchgan ndf64/l3 (2.77M), GW=$GW (对抗梯度=${GW}×重建梯度), cap=$CAP(不触发), 无冷启动"
  echo "[dry] launch: TAG=$TAG OUT=$OUT LOG=$LOG TB_H=$TB EP=$EP PROBE_S=$PS"
  exit 0
fi

# ── 1. 停 s24dinod: 先杀 wrapper (防它 5 次 retry 把训练拉回来) ──
pkill -f "[v]20_224_run_s24dinod.sh" 2>/dev/null; sleep 2
pkill -f "[t]rain_linattn_1_gan.py"  2>/dev/null; sleep 6
pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
pkill -f "[s]48h_probe.sh" 2>/dev/null; sleep 2
# ★2026-12-09 18:00 实测事故修复: 旧臂的评测子进程
#   `timeout 2400 python fast_rfid_1_gan.py --ckpt .../v21_s24dinod/snaps/...`
#   是独立后台作业, 杀 probe 循环脚本**不会**带走它 ⇒ 它继续吃 GPU0 100%,
#   把新臂的 DDP init/broadcast 卡了 16min (18:00:17 起 → 18:09 才跑第一步)。
#   ⇒ 这里显式补杀并等它真的退干净 (必须在新臂 launch 之前)。
pkill -f "[f]ast_rfid_1_gan.py" 2>/dev/null
for _ in $(seq 1 30); do
  [ "$(pgrep -cf '[f]ast_rfid_1_gan.py')" = "0" ] && break
  sleep 2
done
pkill -9 -f "[f]ast_rfid_1_gan.py" 2>/dev/null; sleep 2
echo "[rev] leftover eval killed: fast_rfid=$(pgrep -cf '[f]ast_rfid_1_gan.py') (2026-12-09 事故修复)"
echo "[s24dinod] STOPPED-AT-18:00 revert-to-old-arch $(date -Is) trainer=$(pgrep -cf '[t]rain_linattn_1_gan.py')" \
  >> "$ST/status_s24dinod"

# ── 2. 起回退臂 (旧架构 wrapper, 不设任何 dinov2/cap 环境变量) ──
mkdir -p "$OUT"
nohup env TAG="$TAG" OUT="$OUT" LOG="$LOG" START_CKPT="$SRC" TB_H="$TB" EP="$EP" PROBE_S="$PS" \
  GW="$GW" GAN_LAM_CAP="$CAP" \
  bash "$ST/v20_224_run_s48h_in1k.sh" > "$ST/${TAG}_wrapper.out" 2>&1 &
echo "[rev] 旧架构臂 launched $(date -Is) pid=$! gw=$GW cap=$CAP tb=${TB}h ep=$EP probe=${PS}s"
sleep 45
echo "[rev] status: $(tail -1 "$ST/status_$TAG" 2>/dev/null)"
echo "[rev] log: $(tail -2 "$LOG" 2>/dev/null | cut -c1-200)"
