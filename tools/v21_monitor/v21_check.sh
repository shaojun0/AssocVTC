#!/bin/bash
# v21_check.sh — 只读巡检 v2.1 远端训练链；输出 KEY=VALUE，供本地 mon_v21.sh 解析。
# 用法: bash /root/autodl-tmp/v21_check.sh
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
NOW=$(date +%s)
echo "NOW=$(date -Is)"

# ── 完成/失败标记 ────────────────────────────────────────────────────────────
if [ -f "$ST/DONE_v21" ]; then echo "VERDICT=DONE"; echo "MARK=$(cat "$ST/DONE_v21")"; sh=1; else sh=0; fi
if [ -f "$ST/FAILED_v21" ]; then echo "VERDICT=FAILED"; echo "MARK=$(head -1 "$ST/FAILED_v21")"; fi

# ── 进程 ─────────────────────────────────────────────────────────────────────
CHAIN=$(pgrep -f "v20_224_chain_v21_restart_s2.sh" | head -1)
TRAIN=$(pgrep -fc "train_linattn_1.py")
RFID=$(pgrep -f "fast_rfid_1.py" | head -1)
RESUME=$(pgrep -f "v21_resume_chain.sh" | head -1)
echo "CHAIN_PID=${CHAIN:-none}"
echo "TRAIN_PROCS=${TRAIN:-0}"
echo "RFID_PID=${RFID:-none}"
echo "RESUME_PID=${RESUME:-none}"

# ── 当前阶段 + 进度 ──────────────────────────────────────────────────────────
CUR=""
for st in v21_s2 v21_s9; do
  if ! { [ -f "$ST/status_$st" ] && grep -q "rc=0" "$ST/status_$st"; }; then CUR=$st; break; fi
done
echo "STAGE=${CUR:-eval_or_done}"
if [ -n "$CUR" ] && [ -f "$ST/$CUR/status.json" ]; then
  python3 - "$ST/$CUR/status.json" <<'PY' 2>/dev/null
import json,sys
d=json.load(open(sys.argv[1]))
print("STEP=%s" % d.get("step"))
print("EPOCH=%s" % d.get("epoch"))
print("LOSS=%s" % d.get("loss"))
print("GN=%s" % d.get("grad_norm"))
print("ETA_H=%s" % d.get("eta_h"))
print("RUNNING=%s" % d.get("running"))
print("BEST_PSNR=%s" % d.get("best_psnr"))
PY
fi

# ── 日志新鲜度 = 训练是否真在推进 ────────────────────────────────────────────
NEWEST=0
for f in "$ST"/v21_s2.log "$ST"/v21_s9.log "$ST"/eval/*.log "$ST"/v21_s2/train_log.jsonl "$ST"/v21_s9/train_log.jsonl; do
  [ -f "$f" ] || continue
  m=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$m" -gt "$NEWEST" ] && NEWEST=$m
done
if [ "$NEWEST" -gt 0 ]; then echo "LOG_AGE_S=$((NOW-NEWEST))"; else echo "LOG_AGE_S=-1"; fi

# ── 病态训练检测（s2 曾出现 grad_ckpt 全量 skip 的"白跑"）────────────────────
if [ -n "$CUR" ] && [ -f "$ST/$CUR.log" ]; then
  echo "SKIP_BAD=$(tail -20 "$ST/$CUR.log" | grep -c "skip=100%")"
  echo "LOSS_NAN=$(tail -50 "$ST/$CUR.log" | grep -cE "loss=(nan|inf|NaN|Inf)")"
else
  echo "SKIP_BAD=0"; echo "LOSS_NAN=0"
fi

# ── 磁盘 ─────────────────────────────────────────────────────────────────────
echo "DISK_FREE_GB=$(df -Pk /root/autodl-tmp 2>/dev/null | awk 'NR==2{printf "%.0f",$4/1048576}')"

# ── GPU 温度/利用率（取 4 卡 %GPU 与最高温）────────────────────────────────
if command -v mthreads-gmi >/dev/null 2>&1; then
  mthreads-gmi 2>/dev/null | awk '
    /^[0-9]+ +MTT/ {n++; for(i=1;i<=NF;i++) if($i ~ /%$/){v=$i; gsub(/[^0-9]/,"",v); u+=v}}
    /^ +Physical/ {for(i=1;i<=NF;i++) if($i ~ /C$/){v=$i; gsub(/[^0-9]/,"",v); if(v+0>mt)mt=v+0}}
    END{if(n>0) printf "GPU_UTIL_AVG=%d\nGPU_TEMP_MAX=%d\nGPU_N=%d\n", u/n, mt, n}' 2>/dev/null
fi

# ── 尾部状态文本 ─────────────────────────────────────────────────────────────
echo "CHAIN_TAIL=$(tail -2 "$ST/chain_v21_status" 2>/dev/null | tr '\n' '|' | sed 's/|$//')"
[ -n "$CUR" ] && echo "SLOG_TAIL=$(tail -1 "$ST/$CUR.log" 2>/dev/null | tr -d '\n' | cut -c1-180)"

# ── 判定 ─────────────────────────────────────────────────────────────────────
if [ "$sh" = "1" ]; then exit 0; fi
if [ -f "$ST/FAILED_v21" ]; then exit 0; fi
if [ -z "$CHAIN" ] && [ -z "$RESUME" ]; then echo "VERDICT=DEAD"; exit 0; fi
if [ "${TRAIN:-0}" -gt 0 ]; then
  A=0; [ "$NEWEST" -gt 0 ] && A=$((NOW-NEWEST))
  SB=$(tail -20 "$ST/$CUR.log" 2>/dev/null | grep -c "skip=100%")
  LN=$(tail -50 "$ST/$CUR.log" 2>/dev/null | grep -cE "loss=(nan|inf|NaN|Inf)")
  if [ "${SB:-0}" -ge 10 ] || [ "${LN:-0}" -gt 0 ]; then echo "VERDICT=BAD"
  elif [ "$A" -gt 1500 ]; then echo "VERDICT=STALL"; else echo "VERDICT=OK"; fi
elif [ -n "$RFID" ] || [ -n "$RESUME" ]; then
  echo "VERDICT=OK"
else
  A=0; [ "$NEWEST" -gt 0 ] && A=$((NOW-NEWEST))
  if [ "$A" -gt 1200 ]; then echo "VERDICT=STALL"; else echo "VERDICT=OK"; fi
fi
exit 0
