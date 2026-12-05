#!/bin/bash
# mon_s9gan4.sh — 巡检远端 36h 对抗训练 s9gan4（AutoDL）。
#   用法:
#     ./mon_s9gan4.sh              只读巡检，打印一行状态 + 明细
#     ./mon_s9gan4.sh --fix        判定 STALL/DEAD/FAILED 时自动远端断点续训
#     ./mon_s9gan4.sh --probe      同时打印全部探针轨迹（rFID 随训练步变化）
#   退出码: 0=正常/已完成  2=异常(需处理)  3=SSH 不通
set -u
cd "$(dirname "$0")" || exit 1
FIX=0; SHOW_PROBE=0
for a in "$@"; do
  [ "$a" = "--fix" ] && FIX=1
  [ "$a" = "--probe" ] && SHOW_PROBE=1
done

probe(){ ./rsh 'bash /root/autodl-tmp/v20_224/s9gan4_check.sh' < /dev/null 2>&1; }

OUT=$(probe); RC=$?
if [ $RC -ne 0 ]; then
  sleep 15
  OUT=$(probe); RC=$?
fi
if [ $RC -ne 0 ]; then
  echo "VERDICT=SSH_FAIL"
  echo "SSH_RC=$RC"
  echo "$OUT" | tail -3
  echo "JUDGE=SSH_FAIL 远端 SSH 不通（无法自动处置，需人工确认实例状态）"
  exit 3
fi

get(){ echo "$OUT" | grep -m1 "^$1=" | cut -d= -f2- ; }
NOW=$(get NOW); WRAP=$(get WRAP_PID); NTRAIN=$(get TRAIN_PROCS); PROBE_PID=$(get PROBE_PID)
EVAL_PID=$(get EVAL_PID); STEP=$(get STEP); EPOCH=$(get EPOCH); LOSS=$(get LOSS)
ETA=$(get ETA_H); BEST=$(get BEST_PSNR); AGE=$(get LOG_AGE_S); DISK=$(get DISK_FREE_GB)
GMU=$(get GPU_UTIL_AVG); GTEMP=$(get GPU_TEMP_MAX); GN=$(get GPU_N); VRAM=$(get VRAM_GB)
STEPTOT=$(get STEP_TOTAL); NPROBE=$(get N_PROBE); PLR=$(get PROBE_LAST_RFID)
PLS=$(get PROBE_LAST_STEP); PBR=$(get PROBE_BEST_RFID); PBS=$(get PROBE_BEST_STEP)
VERDICT=$(echo "$OUT" | grep "^VERDICT=" | tail -1 | cut -d= -f2)
MARK=$(get MARK_DONE); SLOG=$(get LOG_TAIL); GSTAT=$(get GAN_STAT)
[ -z "${VERDICT:-}" ] && VERDICT=UNKNOWN
case "${BEST:-}" in -*e+09|-1000000000*) BEST="-" ;; esac

# 基准: s9 ckpt 在 T=4（末步=第4步）的 L1 基线 —— 这是本臂要打败的数字
BASE_RFID=84.825
line="[$NOW] $VERDICT  s9gan4(T=4,token6) step=${STEP:-?}/${STEPTOT:-39921} ep=${EPOCH:-?} loss=${LOSS:-?}"
line="$line best_psnr=${BEST:-?}"
[ "$VERDICT" = "DONE" ] || [ "$VERDICT" = "FAILED" ] || line="$line eta=${ETA:-?}h"
line="$line | probes=${NPROBE:-0} last_rfid=${PLR:-?}(s${PLS:-?}) best_rfid=${PBR:-?}"
line="$line | GPU=${GMU:-?}%x${GN:-?} ${GTEMP:-?}C vram=${VRAM:-?}G | disk=${DISK}G | logAge=${AGE}s"
echo "$line"
echo "detail: wrapper=${WRAP:-none} train=${NTRAIN:-0}p probe_loop=${PROBE_PID:-none} eval=${EVAL_PID:-none} | 基线 rFID(T=4)=${BASE_RFID}"
[ -n "${GSTAT:-}" ] && echo "gan: $GSTAT"
[ -n "${SLOG:-}" ] && echo "log: $SLOG"
[ -n "${MARK:-}" ] && echo "mark: $MARK"

if [ "$SHOW_PROBE" = "1" ]; then
  echo "--- 探针轨迹（与 T=4 基线的差）---"
  python3 - "$NPROBE" <<'PY' 2>/dev/null
import subprocess, sys
out = subprocess.run(["bash", "-lc", "./rsh 'cat /root/autodl-tmp/v20_224/v21_s9gan4/probes.jsonl' < /dev/null"],
                     capture_output=True, text=True).stdout
for l in out.splitlines():
    import json
    try:
        r = json.loads(l)
    except Exception:
        continue
    d = (r.get("rfid") or 0) - 84.825
    print("  step=%6s rfid=%8.3f (%+.3f) psnr=%.3f  %s"
          % (r.get("train_step"), r.get("rfid") or -1, d, r.get("psnr") or -1, r.get("wall", "")))
PY
fi

fix_it(){
  echo "--- 触发远端续训: bash /root/autodl-tmp/v20_224/s9gan4_resume.sh ---"
  ./rsh 'bash /root/autodl-tmp/v20_224/s9gan4_resume.sh; echo RESUME_RC=$?' < /dev/null 2>&1 | tail -5
}

case "$VERDICT" in
  DONE)  echo "JUDGE=DONE 36h 对抗训练已完成（DONE_s9gan4 存在）"; exit 0 ;;
  OK)    echo "JUDGE=OK 训练在推进，无需干预"; exit 0 ;;
  SSH*)  echo "JUDGE=SSH_FAIL"; exit 3 ;;
  BAD)   echo "JUDGE=BAD 训练在跑但疑似无效（近 20 行 skip=100% 或 loss=nan/inf），不自动重启，需人工判断"; exit 2 ;;
  FAILED)
    if [ $FIX -eq 1 ]; then
      ./rsh 'cd /root/autodl-tmp/v20_224 && mkdir -p FAILED_bak && mv -f FAILED_s9gan4 FAILED_s9gan4.bak_$(date +%Y%m%d_%H%M) 2>/dev/null; echo CLEARED' < /dev/null 2>&1 | tail -2
      fix_it; sleep 25; echo "--- 续训后 ---"; probe | grep -E "^(VERDICT|WRAP_PID|TRAIN_PROCS|PROBE_PID|STEP|SLOG_TAIL)=" ; exit 2
    else echo "JUDGE=FAILED 需人工确认: ./mon_s9gan4.sh --fix（会清 FAILED 标记并重拉）"; exit 2; fi ;;
  DEAD)
    if [ $FIX -eq 1 ]; then fix_it; sleep 25; echo "--- 续训后 ---"; probe | grep -E "^(VERDICT|WRAP_PID|TRAIN_PROCS|PROBE_PID|STEP|SLOG_TAIL)="; exit 2
    else echo "JUDGE=DEAD wrapper/训练都不在了: ./mon_s9gan4.sh --fix"; exit 2; fi ;;
  STALL)
    A=${AGE:-0}
    if [ "$A" -gt 3600 ] && [ -z "${WRAP:-}" ]; then
      if [ $FIX -eq 1 ]; then fix_it; sleep 25; echo "--- 续训后 ---"; probe | grep -E "^(VERDICT|WRAP_PID|TRAIN_PROCS|PROBE_PID|STEP|SLOG_TAIL)="; exit 2
      else echo "JUDGE=STALL 日志停 ${A}s 且 wrapper 已死，需 ./mon_s9gan4.sh --fix"; exit 2; fi
    else
      echo "JUDGE=STALL 日志停 ${A}s（wrapper 仍活着，watchdog 会自动 kill+resume，观察）"; exit 2
    fi ;;
  *) echo "JUDGE=UNKNOWN 巡检输出异常"; exit 2 ;;
esac
