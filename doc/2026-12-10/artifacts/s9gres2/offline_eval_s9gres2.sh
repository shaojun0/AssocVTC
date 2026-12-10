#!/bin/bash
# 停训后并行离线评 5k rFID（每卡一个，最多 2 个挤 GPU0；纯 GPU，无 MCCL/DDP）
set -u
SELF=/root/AssocVTC_tok448
OUT=/root/autodl-tmp/v20_224/v21_s9gres2
VAL=/root/autodl-tmp/datasets/imagenet1k_256/val
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
export HF_HOME=/root/autodl-tmp/hf_cache
mkdir -p "$OUT/probes"
cd "$SELF" || exit 1
: > "$OUT/off_eval_status.txt"
names=(pre_gan_s0001840 mid1_s05360 mid2_s08660 ckpt_s11980)
i=0
pids=()
for n in "${names[@]}"; do
  ck="$OUT/snaps/$n.pt"
  gpu=$(( (i % 3) + 1 ))   # 避开 GPU0（wrapper 末评占用）
  ( MUSA_VISIBLE_DEVICES=$gpu timeout 2400 python fast_rfid_1_gan.py \
      --ckpt "$ck" --out "$OUT/probes/off_$n.json" --tag "off_$n" \
      --data_dir "$VAL" --img_size 224 --batch_size 16 --amp 1 --num_workers 4 \
      --val_per_class 5 >> "$OUT/off_eval_$n.log" 2>&1
    echo "rc=$? $n gpu=$gpu $(date -Is)" >> "$OUT/off_eval_status.txt" ) &
  pids+=($!)
  i=$((i+1))
done
wait "${pids[@]}"
echo "all done $(date -Is)" >> "$OUT/off_eval_status.txt"
echo done > "$OUT/OFF_EVAL_DONE"
