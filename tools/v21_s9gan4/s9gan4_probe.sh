#!/bin/bash
# ── s9gan4 中途 rFID 探针 ────────────────────────────────────────────────────
# 每 PROBE_S 秒（默认 3h）把当前 ckpt_last.pt 复制快照并用 fast_rfid_1_gan.py 评一次
# （n=5000, 与链上 SUMMARY_v21 同口径: InceptionV3 pool3 / uint8 量化 / 逐解码步）。
# 输出: $OUT/probes/s<step>_rfid.json + $OUT/probes.jsonl（一行一个探针点）
# 为什么必须并发跑: 36h 太长, 若 rFID 方向错了要尽早知道; 训练占 32.4G/49G,
# 探针在 GPU0 上 batch16 再占几 G, 尚可共存（OOM 则自动退 batch 8 重试一次）。
set -u
ST=${ST:-/root/autodl-tmp/v20_224}
OUT=${OUT:-$ST/v21_s9gan4}
TAG=${TAG:-s9gan4}
PROBE_S=${PROBE_S:-10800}
PROBE_GPU=${PROBE_GPU:-0}
DONE=$ST/DONE_$TAG
FAILED=$ST/FAILED_$TAG
SELF=/root/AssocVTC_tok448
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
mkdir -p "$OUT/snaps" "$OUT/probes"
LOOPLOG=$OUT/probe_loop.log
LAST_STEP_FILE=$OUT/probes/.last_probed_step
cd "$SELF" || exit 1

echo "[probe] loop start $(date -Is) every ${PROBE_S}s" >> "$LOOPLOG"
while [ ! -f "$DONE" ] && [ ! -f "$FAILED" ]; do
  sleep "$PROBE_S"
  [ -f "$DONE" ] && break
  [ -f "$FAILED" ] && break
  [ -f "$OUT/ckpt_last.pt" ] || continue
  # 正在跑 eval 就跳过这一轮（避免叠加占显存）
  pgrep -f "fast_rfid_1_gan.py" >/dev/null 2>&1 && { echo "[probe] skip: eval busy" >> "$LOOPLOG"; continue; }

  STEP=$(python3 -c "
import json
try:
    print(int(json.load(open('$OUT/status.json'))['step']))
except Exception:
    print(-1)" 2>/dev/null)
  [ "${STEP:-0}" -gt 0 ] || continue
  LAST=$(cat "$LAST_STEP_FILE" 2>/dev/null || echo 0)
  if [ "$STEP" -le "$LAST" ]; then continue; fi

  SNAP=$OUT/snaps/ckpt_s$(printf %07d "$STEP").pt
  if [ ! -f "$SNAP" ]; then
    cp -f "$OUT/ckpt_last.pt" "$SNAP.tmp" 2>/dev/null && mv -f "$SNAP.tmp" "$SNAP" \
      || { echo "[probe] snap copy failed step=$STEP" >> "$LOOPLOG"; continue; }
  fi
  echo "$STEP" > "$LAST_STEP_FILE"
  echo "[probe] step=$STEP eval start $(date -Is)" >> "$LOOPLOG"

  ok=0
  for BS in 16 8; do
    MUSA_VISIBLE_DEVICES=$PROBE_GPU python fast_rfid_1_gan.py \
      --ckpt "$SNAP" --out "$OUT/probes/s${STEP}_rfid.json" --tag "${TAG}_s${STEP}" \
      --data_dir /root/autodl-tmp/datasets/imagenet100 --img_size 224 \
      --batch_size "$BS" --amp 1 --val_per_class 50 >> "$LOOPLOG" 2>&1 && { ok=1; break; }
    echo "[probe] eval failed step=$STEP batch=$BS, retry smaller" >> "$LOOPLOG"
    rm -f "$OUT/probes/s${STEP}_rfid.json"
  done
  [ "$ok" = "1" ] || { echo "[probe] eval give up step=$STEP (ckpt 已留快照)" >> "$LOOPLOG"; continue; }

  python3 - "$OUT/probes/s${STEP}_rfid.json" "$STEP" "$OUT/probes.jsonl" "$(date -Is)" <<'PY' 2>/dev/null
import json, sys
j = json.load(open(sys.argv[1]))
step = int(sys.argv[2])
ps = j.get("per_step") or {}
last = ps[max(ps, key=lambda k: int(k))] if ps else {}
rec = {"wall": sys.argv[4], "train_step": step, "T": j.get("T"),
       "psnr": last.get("psnr"), "l1_255": last.get("l1_255"),
       "rfid": last.get("rfid"),
       "per_step_rfid": {k: v.get("rfid") for k, v in ps.items()},
       "per_step_psnr": {k: v.get("psnr") for k, v in ps.items()}}
open(sys.argv[3], "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
print("[probe] rfid=%.3f psnr=%.3f T=%s at step=%d"
      % (rec["rfid"] or -1, rec["psnr"] or -1, rec["T"], step))
PY

  # 磁盘保护: 快照总数 > 14 时删最老的（保留最近 14 个, 约 27G）
  n=$(ls -1 "$OUT/snaps"/ckpt_s*.pt 2>/dev/null | wc -l)
  if [ "$n" -gt 14 ]; then
    ls -1t "$OUT/snaps"/ckpt_s*.pt | tail -n $((n-14)) | while read -r f; do
      echo "[probe] prune $f" >> "$LOOPLOG"; rm -f "$f"
    done
  fi
done
echo "[probe] loop exit $(date -Is)" >> "$LOOPLOG"
