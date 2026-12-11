#!/bin/bash
# s9gres4 末评复现：同 ckpt、同协议、空载 GPU0 重跑 5k（脚本在 /root/AssocVTC_tok448）
cd /root/AssocVTC_tok448 || exit 1
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export HF_HUB_OFFLINE=1 SDPA_BACKEND=math HF_HOME=/root/autodl-tmp/hf_cache
O=/root/autodl-tmp/v20_224/v21_s9gres4
MUSA_VISIBLE_DEVICES=0 timeout 1800 python fast_rfid_1_gan.py \
  --ckpt "$O/ckpt_last.pt" --out "$O/probes/repro_final.json" \
  --tag s9gres4_repro --data_dir /root/autodl-tmp/datasets/imagenet1k_256/val \
  --img_size 224 --batch_size 16 --amp 1 --num_workers 4 --val_per_class 5 \
  > "$O/repro_final.log" 2>&1
echo "repro rc=$? $(date -Is)" > "$O/repro_done.txt"
