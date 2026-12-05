#!/bin/bash
# ── s9gan4_check.sh — 只读巡检 36h 对抗训练（s9 臂, T=4, token6, PatchGAN）──
# 输出 KEY=VALUE + 末行 VERDICT=...，供本地 mon_s9gan4.sh 解析。
# VERDICT: OK / STALL / DEAD / BAD / DONE / FAILED / SSH_FAIL(本地端判)
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
OUT=$ST/v21_s9gan4
TAG=s9gan4
NOW=$(date +%s)
echo "NOW=$(date -Is)"
echo "TRAIN_DIR=$OUT"

# ── 标记 ────────────────────────────────────────────────────────────────────
DONE=0; FAILED=0
[ -f "$ST/DONE_$TAG" ] && { DONE=1; echo "MARK_DONE=$(cat "$ST/DONE_$TAG")"; }
[ -f "$ST/FAILED_$TAG" ] && { FAILED=1; echo "MARK_FAILED=$(head -1 "$ST/FAILED_$TAG")"; }

# ── 进程 ─────────────────────────────────────────────────────────────────────
WRAP=$(pgrep -f "v20_224_run_s9gan4.sh" | head -1)
TRAIN=$(pgrep -fc "train_linattn_1_gan.py")
PROBE=$(pgrep -f "s9gan4_probe.sh" | head -1)
EVAL=$(pgrep -f "fast_rfid_1_gan.py" | head -1)
echo "WRAP_PID=${WRAP:-none}"
echo "TRAIN_PROCS=${TRAIN:-0}"
echo "PROBE_PID=${PROBE:-none}"
echo "EVAL_PID=${EVAL:-none}"

# ── 训练进度 ─────────────────────────────────────────────────────────────────
if [ -f "$OUT/status.json" ]; then
  python3 - "$OUT/status.json" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
for k_src, k_dst in (("step", "STEP"), ("epoch", "EPOCH"), ("loss", "LOSS"),
                     ("grad_norm", "GN"), ("eta_h", "ETA_H"),
                     ("vram_gb", "VRAM_GB"), ("best_psnr", "BEST_PSNR"),
                     ("running", "RUNNING")):
    if k_src in d:
        print("%s=%s" % (k_dst, d[k_src]))
PY
fi
STEP_TOT=$(tail -1 "$ST/$TAG.log" 2>/dev/null | sed -n 's/.*step [0-9]*\/\([0-9]*\).*/\1/p')
[ -n "${STEP_TOT:-}" ] && echo "STEP_TOTAL=$STEP_TOT"

# ── 日志新鲜度 ───────────────────────────────────────────────────────────────
NEWEST=0
for f in "$OUT/train_log.jsonl" "$ST/$TAG.log" "$OUT/probe_loop.log"; do
  [ -f "$f" ] || continue
  m=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$m" -gt "$NEWEST" ] && NEWEST=$m
done
if [ "$NEWEST" -gt 0 ]; then echo "LOG_AGE_S=$((NOW-NEWEST))"; else echo "LOG_AGE_S=-1"; fi

# ── 病态信号（对抗训练: 看 GAN 侧统计, 不只 skip=100%）──────────────────────
if [ -f "$ST/$TAG.log" ]; then
  echo "SKIP_BAD=$(tail -20 "$ST/$TAG.log" | grep -c 'skip=100%')"
  echo "LOSS_NAN=$(tail -60 "$ST/$TAG.log" | grep -cE 'loss=(nan|inf|NaN|Inf)')"
  echo "LOG_TAIL=$(tail -1 "$ST/$TAG.log" | tr -d '\n' | cut -c1-220)"
  # 最近一次日志里的 D/G 统计（d_real 长期 >0.5 且 acc_f=0 ⇒ D 过强）
  echo "GAN_STAT=$(tail -1 "$ST/$TAG.log" | grep -o 'gan(λ=[^)]*' | head -1)"
fi

# ── 探针（中途 rFID）─────────────────────────────────────────────────────────
echo "N_PROBE=$(wc -l < "$OUT/probes.jsonl" 2>/dev/null || echo 0)"
if [ -f "$OUT/probes.jsonl" ] && [ -s "$OUT/probes.jsonl" ]; then
  python3 - "$OUT/probes.jsonl" <<'PY' 2>/dev/null
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if rows:
    last = rows[-1]
    best = min(rows, key=lambda r: (r.get("rfid") if r.get("rfid") is not None else 1e9))
    print("PROBE_LAST_STEP=%s" % last.get("train_step"))
    print("PROBE_LAST_RFID=%s" % last.get("rfid"))
    print("PROBE_LAST_PSNR=%s" % last.get("psnr"))
    print("PROBE_BEST_RFID=%s" % best.get("rfid"))
    print("PROBE_BEST_STEP=%s" % best.get("train_step"))
    print("PROBE_WALL=%s" % last.get("wall"))
PY
fi
[ -f "$OUT/final_last.json" ] && echo "FINAL_EVAL=present"

# ── 磁盘 / GPU ───────────────────────────────────────────────────────────────
echo "DISK_FREE_GB=$(df -Pk /root/autodl-tmp 2>/dev/null | awk 'NR==2{printf "%.0f",$4/1048576}')"
if command -v mthreads-gmi >/dev/null 2>&1; then
  mthreads-gmi 2>/dev/null | awk '
    /^[0-9]+ +MTT/ {n++; for(i=1;i<=NF;i++) if($i ~ /%$/){v=$i; gsub(/[^0-9]/,"",v); u+=v}}
    /^ +Physical/ {for(i=1;i<=NF;i++) if($i ~ /C$/){v=$i; gsub(/[^0-9]/,"",v); if(v+0>mt)mt=v+0}}
    END{if(n>0) printf "GPU_UTIL_AVG=%d\nGPU_TEMP_MAX=%d\nGPU_N=%d\n", u/n, mt, n}' 2>/dev/null
fi

# ── 判定 ─────────────────────────────────────────────────────────────────────
[ "$DONE" = "1" ] && { echo "VERDICT=DONE"; exit 0; }
[ "$FAILED" = "1" ] && { echo "VERDICT=FAILED"; exit 0; }
if [ -z "${WRAP:-}" ] && [ -z "${PROBE:-}" ]; then echo "VERDICT=DEAD"; exit 0; fi
if [ "${TRAIN:-0}" -gt 0 ]; then
  A=$((NOW-NEWEST))
  SB=$(tail -20 "$ST/$TAG.log" 2>/dev/null | grep -c 'skip=100%')
  LN=$(tail -60 "$ST/$TAG.log" 2>/dev/null | grep -cE 'loss=(nan|inf|NaN|Inf)')
  if [ "${SB:-0}" -ge 10 ] || [ "${LN:-0}" -gt 0 ]; then echo "VERDICT=BAD"
  elif [ "$A" -gt 1800 ]; then echo "VERDICT=STALL"; else echo "VERDICT=OK"; fi
elif [ -n "${EVAL:-}" ] || [ -n "${PROBE:-}" ]; then
  echo "VERDICT=OK"
else
  A=$((NOW-NEWEST)); if [ "$A" -gt 1200 ]; then echo "VERDICT=STALL"; else echo "VERDICT=OK"; fi
fi
exit 0
