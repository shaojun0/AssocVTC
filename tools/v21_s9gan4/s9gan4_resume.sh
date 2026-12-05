#!/bin/bash
# ── s9gan4_resume.sh — 幂等拉起 36h 对抗训练（mon_s9gan4.sh --fix 调用）──
# 只在「没有训练进程 + 没有 DONE/FAILED 标记」时重新 setsid 启动 wrapper。
# wrapper 自身会从 ckpt_last 续训（每次 attempt 都重新判断），所以这里只要拉起来即可。
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
TAG=s9gan4
OUT=$ST/v21_s9gan4
say(){ echo "[resume-$TAG $(date -Is)] $*" >> "$ST/status_$TAG"; }

if [ -f "$ST/DONE_$TAG" ]; then say "已 DONE, 不复活"; exit 0; fi
if [ -f "$ST/FAILED_$TAG" ]; then say "已 FAILED, 不自动复活（需人工）"; exit 3; fi
if pgrep -f "v20_224_run_s9gan4.sh" >/dev/null 2>&1; then say "wrapper 已在跑, 跳过"; exit 0; fi
if pgrep -f "train_linattn_1_gan.py" >/dev/null 2>&1; then
  say "训练进程在但 wrapper 不在（异常）; 先杀掉训练进程再重启 wrapper"
  pkill -9 -f "train_linattn_1_gan.py" 2>/dev/null
  sleep 5
fi
if [ ! -f "$OUT/ckpt_last.pt" ]; then
  say "无 ckpt_last（首次或全丢）; 从 v21_s9/ckpt_best.pt 冷启动"
fi

cd /root/autodl-tmp/v20_224 || exit 1
say "resume 检查: 无进程, 重新拉起 wrapper（自动从 ckpt_last 续训）"
nohup setsid bash /root/autodl-tmp/v20_224/v20_224_run_s9gan4.sh \
  >> "$ST/s9gan4_resume.out" 2>&1 < /dev/null &
sleep 20
if pgrep -f "v20_224_run_s9gan4.sh" >/dev/null 2>&1; then
  say "拉起成功 pid=$(pgrep -f v20_224_run_s9gan4.sh | head -1)"
else
  say "拉起失败（请看 $ST/s9gan4_resume.out）"; exit 4
fi
exit 0
