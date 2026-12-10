#!/bin/bash
# s9gres2 收尾评估：终点 ckpt_last（5k + 10k）+ 4 个快照的 5k，全部并行/串行排队在 4 张卡上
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
: > "$OUT/final_eval_status.txt"
run() { # name gpu ckpt vpc
  local name=$1 gpu=$2 ck=$3 vpc=$4
  MUSA_VISIBLE_DEVICES=$gpu timeout 5400 python fast_rfid_1_gan.py \
    --ckpt "$ck" --out "$OUT/probes/eval_${name}_vpc${vpc}.json" --tag "${name}_vpc${vpc}" \
    --data_dir "$VAL" --img_size 224 --batch_size 16 --amp 1 --num_workers 4 \
    --val_per_class "$vpc" >> "$OUT/eval_${name}_vpc${vpc}.log" 2>&1
  echo "rc=$? $name vpc=$vpc gpu=$gpu $(date -Is)" >> "$OUT/final_eval_status.txt"
}
run final 0 "$OUT/ckpt_last.pt" 5 &
run final10k 1 "$OUT/ckpt_last.pt" 10 &
run pre_gan 2 "$OUT/snaps/pre_gan_s0001840.pt" 5 &
run mid1 3 "$OUT/snaps/mid1_s05360.pt" 5 &
wait
run mid2 2 "$OUT/snaps/mid2_s08660.pt" 5 &
run mid3 3 "$OUT/snaps/mid3_s11980.pt" 5 &
wait
echo "ALLDONE $(date -Is)" >> "$OUT/final_eval_status.txt"
touch "$OUT/EVAL_ALL_DONE"
