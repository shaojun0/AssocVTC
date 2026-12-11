#!/bin/bash
# 周末 chain 本地监控：每 600s 一次；训练 log 30min 不动且无 eval ⇒ 报警
RSH=/home/linaro/dsh/v20_work/rsh
warn=0
while true; do
  ts=$(date '+%H:%M:%S'); res=""
  for i in 1 2 3 4 5; do
    res=$(timeout 90 bash "$RSH" "bash /root/autodl-tmp/v20_224/mon_remote_s9gres5.sh" < /dev/null 2>/dev/null)
    [ -n "$res" ] && break
    sleep 8
  done
  echo "[mon5] $ts"
  if [ -z "$res" ]; then
    warn=$((warn+1)); echo "[mon5] RSH_FAIL x$warn"; [ $warn -ge 3 ] && echo "[mon5] WARN_SSH_DEAD"
  else
    warn=0; echo "$res"
    age=$(echo "$res" | sed -n 's/.*TRAIN_LOG_AGE_MIN=\([0-9]*\).*/\1/p')
    eage=$(echo "$res" | sed -n 's/.*EVAL_LOG_AGE_MIN=\([0-9]*\).*/\1/p')
    if [ -n "$age" ] && [ "$age" -gt 30 ] && { [ -z "$eage" ] || [ "$eage" -gt 30 ]; }; then
      echo "[mon5] WARN_STALL train_log ${age}min / eval ${eage:-?}min 无更新"
    fi
    echo "$res" | grep -q 'CHAIN_FAILED\|STATE=DONE_chain\|CHAIN_FAILED' && { echo "[mon5] CHAIN_STOPPED"; break; }
  fi
  sleep 600
done
