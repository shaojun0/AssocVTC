#!/bin/bash
# 立即探针一次（不改循环周期），用于 48h 续训开始后尽早确认 T=2 热启没有坏
set -u
ST=/root/autodl-tmp/v20_224
OUT=${OUT:-$ST/v21_s9g48k2}
TAG=${TAG:-s9g48k2}
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
mkdir -p "$OUT/snaps" "$OUT/probes"
cd /root/AssocVTC_tok448 || exit 1
LOG=$OUT/oneprobe.log
echo "[oneprobe] start $(date -Is)" >> "$LOG"

STEP=$(python3 -c "
import json
try: print(int(json.load(open('$OUT/status.json'))['step']))
except Exception: print(-1)" 2>/dev/null)
[ "${STEP:-0}" -gt 0 ] || { echo "[oneprobe] no step" >> "$LOG"; exit 1; }

SNAP=$OUT/snaps/ckpt_s$(printf %07d "$STEP").pt
cp -f "$OUT/ckpt_last.pt" "$SNAP.tmp" 2>/dev/null && mv -f "$SNAP.tmp" "$SNAP" \
  || { echo "[oneprobe] snap copy failed step=$STEP" >> "$LOG"; exit 1; }
echo "$STEP" > "$OUT/probes/.last_probed_step"
echo "[oneprobe] step=$STEP eval start $(date -Is)" >> "$LOG"

ok=0
for BS in 16 8; do
  MUSA_VISIBLE_DEVICES=${PROBE_GPU:-0} timeout 2400 python fast_rfid_1_gan.py \
    --ckpt "$SNAP" --out "$OUT/probes/s${STEP}_rfid.json" --tag "${TAG}_s${STEP}" \
    --data_dir /root/autodl-tmp/datasets/imagenet1k_256/val --img_size 224 \
    --batch_size "$BS" --amp 1 --num_workers 4 --val_per_class 5 \
    >> "$LOG" 2>&1 && { ok=1; break; }
  echo "[oneprobe] eval failed/timeout step=$STEP batch=$BS $(date -Is)" >> "$LOG"
  rm -f "$OUT/probes/s${STEP}_rfid.json"
done
[ "$ok" = "1" ] || exit 1

python3 - "$OUT/probes/s${STEP}_rfid.json" "$STEP" "$OUT/probes.jsonl" "$(date -Is)" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
step = int(sys.argv[2])
ps = j.get("per_step") or {}
last = ps[max(ps, key=lambda k: int(k))] if ps else {}
rec = {"wall": sys.argv[4], "train_step": step, "T": j.get("T"),
       "psnr": last.get("psnr"), "l1_255": last.get("l1_255"),
       "rfid": last.get("rfid"),
       "per_step_rfid": {k: v.get("rfid") for k, v in ps.items()},
       "per_step_psnr": {k: v.get("psnr") for k, v in ps.items()},
       "source": "oneprobe"}
open(sys.argv[3], "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
print("[oneprobe] rfid=%.3f psnr=%.3f T=%s at step=%d"
      % (rec["rfid"] or -1, rec["psnr"] or -1, rec["T"], step))
PY
echo "[oneprobe] done $(date -Is)" >> "$LOG"
