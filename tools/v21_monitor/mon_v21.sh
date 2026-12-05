#!/bin/bash
# mon_v21.sh — 巡检远端 v2.1 训练链（AutoDL）。
#   用法:
#     ./mon_v21.sh            只读巡检，打印一行状态 + 明细
#     ./mon_v21.sh --fix      判定 STALL/DEAD/FAILED 时自动远端断点续跑
#   退出码: 0=正常/已完成  2=异常(需处理)  3=SSH 不通
set -u
cd "$(dirname "$0")" || exit 1
FIX=0; [ "${1:-}" = "--fix" ] && FIX=1

probe(){
  ./rsh 'bash /root/autodl-tmp/v21_check.sh' < /dev/null 2>&1
}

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
NOW=$(get NOW); CHAIN=$(get CHAIN_PID); NTRAIN=$(get TRAIN_PROCS); RFID=$(get RFID_PID)
RESUME=$(get RESUME_PID); STAGE=$(get STAGE); STEP=$(get STEP); EPOCH=$(get EPOCH)
LOSS=$(get LOSS); ETA=$(get ETA_H); BEST=$(get BEST_PSNR); AGE=$(get LOG_AGE_S)
DISK=$(get DISK_FREE_GB); GMU=$(get GPU_UTIL_AVG); GTEMP=$(get GPU_TEMP_MAX); GN=$(get GPU_N)
VERDICT=$(echo "$OUT" | grep "^VERDICT=" | tail -1 | cut -d= -f2)
MARK=$(get MARK)
SLOG=$(get SLOG_TAIL)

[ -z "${VERDICT:-}" ] && VERDICT=UNKNOWN
# 进度显示: s2/s9 总步数不同
TOTAL="-"; [ "$STAGE" = "v21_s2" ] && TOTAL=11406
STEPTOT=$(echo "${SLOG:-}" | sed -n 's/.*step [0-9]*\/\([0-9]*\).*/\1/p')
[ -n "${STEPTOT:-}" ] && TOTAL=$STEPTOT
case "${BEST:-}" in -*e+09|-1000000000*) BEST="-" ;; esac
line="[$NOW] $VERDICT  stage=${STAGE:-?}"
[ -n "${STEP:-}" ] && [ "$STEP" != "None" ] && line="$line step=${STEP}/${TOTAL} ep=${EPOCH} loss=${LOSS} best_psnr=${BEST}"
[ "$VERDICT" = "DONE" ] || [ "$VERDICT" = "FAILED" ] || line="$line eta=${ETA}h"
line="$line | GPU=${GMU:-?}%x${GN:-?} ${GTEMP:-?}C | disk_free=${DISK}G | logAge=${AGE}s"
echo "$line"
TR="none"; [ "${NTRAIN:-0}" -gt 0 ] 2>/dev/null && TR="alive(${NTRAIN}p)"
echo "detail: chain=${CHAIN} train=${TR} rfid=${RFID} resume=${RESUME}"
[ -n "${SLOG:-}" ] && echo "slog: $SLOG"
[ -n "${MARK:-}" ] && echo "mark: $MARK"
echo "$OUT" | grep "^CHAIN_TAIL=" | sed 's/^CHAIN_TAIL=/chain: /'

fix_it(){
  echo "--- 触发远端续跑: bash /root/autodl-tmp/v21_resume_chain.sh ---"
  ./rsh 'cd /root/autodl-tmp && setsid nohup bash /root/autodl-tmp/v21_resume_chain.sh >> /root/autodl-tmp/v20_224/resume_v21.log 2>&1 < /dev/null & sleep 2; echo LAUNCHED' < /dev/null 2>&1 | tail -3
}

case "$VERDICT" in
  DONE)  echo "JUDGE=DONE 链路已全部完成（DONE_v21 存在）"; exit 0 ;;
  OK)    echo "JUDGE=OK 训练在推进，无需干预"; exit 0 ;;
  SSH*)  echo "JUDGE=SSH_FAIL"; exit 3 ;;
  BAD)   echo "JUDGE=BAD 训练在跑但疑似无效（近 20 行 skip=100% 或 loss=nan/inf），不自动重启，需人工判断是否停训调参"; exit 2 ;;
  DEAD|FAILED)
    if [ $FIX -eq 1 ]; then fix_it; sleep 25; OUT2=$(probe) ; echo "--- 续跑后 ---"; echo "$OUT2" | grep -E "^(VERDICT|CHAIN_PID|TRAIN_PROCS|RESUME_PID|STAGE|STEP|SLOG_TAIL)=" ; exit 2
    else echo "JUDGE=$VERDICT 需续跑: ./mon_v21.sh --fix"; exit 2; fi ;;
  STALL)
    A=${AGE:-0}; CH=${CHAIN:-none}
    if [ "$A" -gt 3600 ] && [ "$CH" = "none" ]; then
      if [ $FIX -eq 1 ]; then fix_it; sleep 25; echo "--- 续跑后 ---"; probe | grep -E "^(VERDICT|CHAIN_PID|TRAIN_PROCS|RESUME_PID|STAGE|STEP|SLOG_TAIL)=" ; exit 2
      else echo "JUDGE=STALL 日志停 ${A}s 且 chain 已死，需 ./mon_v21.sh --fix"; exit 2; fi
    else
      echo "JUDGE=STALL 日志停 ${A}s（chain=${CH} 仍活着，wrapper 自带 resume，观察即可）"; exit 2
    fi ;;
  *) echo "JUDGE=UNKNOWN 巡检输出异常"; exit 2 ;;
esac
