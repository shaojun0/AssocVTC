#!/bin/bash
# ── DINOv2-L/14 → PatchGAN 判别器冷启动（一次性特征蒸馏, 约 1–1.5h）────────────
# 2026-12-09 用户: 「利用 DINOv2 的 large 做一下 PatchGAN 判别器的冷启动吧！
#   然后后面花 24 小时换成这个试试。冷启动就直接蒸馏 PatchGAN 判别器。」
#
# 做什么: 冻结 DINOv2-L/14 当教师, 把 D 的 4 个卷积 block 输出投影到 1024 维后
#   与 teacher layer 6/12/18/24 的 patch token 做 cosine 对齐 (+CLS 对齐),
#   产出 d_patchgan_dino.pt; 投影头丢弃, 只留 D 骨干。
#   ⚠️ 这是**一次性离线阶段**, 与 24h 训练脚本无耦合; 24h 训练只通过
#      GAN_D_INIT=<该文件> 加载 D 权重。
#
# 用法: bash dino_coldstart.sh                      # 默认 3000 步 / 1.6h 上限
#       STEPS=1500 TB_H=0.8 bash dino_coldstart.sh  # 压缩版
#       FORCE=1 bash dino_coldstart.sh              # 覆盖已有产物
set -u
cd /root/AssocVTC_tok448 || exit 1
ST=${ST:-/root/autodl-tmp/v20_224}
DATA=${DATA:-/root/autodl-tmp/datasets/imagenet1k_256}
OUT=${OUT:-$ST/dino_coldstart}
STEPS=${STEPS:-3000}
BATCH=${BATCH:-16}        # 每 rank 批大小（全局 = BATCH×NGPU）
NGPU=${NGPU:-4}           # 24h 训练结束后末评占用 GPU0 ⇒ 可用 NGPU=3 DEVS=1,2,3 抢跑
DEVS=${DEVS:-0,1,2,3}
TB_H=${TB_H:-1.6}
LR=${LR:-2e-4}
DLOG=$OUT/coldstart.log
mkdir -p "$OUT"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310:/root/AssocVTC_tok448:/root/autodl-tmp/v20_224${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
# ⚠️ 2026-12-09 排障: **不要**在冷启动里设 PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
#   实测它会让 DINOv2-L 教师前向在 MUSA 上产生 NaN（hs[0]=emb 有限、layer 内部 NaN;
#   同一代码/数据/卡去掉该 env 后全 finite, 4 组对照验证见 doc）。
#   24h 训练脚本仍保留该设置（生成器 48h 稳定, 不受影响）。

echo "[coldstart] wrapper start $(date -Is) steps=$STEPS batch=$BATCH ngpu=$NGPU devs=$DEVS tb=${TB_H}h lr=$LR" >> "$DLOG"
if [ -f "$OUT/d_patchgan_dino.pt" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "[coldstart] $OUT/d_patchgan_dino.pt 已存在 (FORCE=1 覆盖) => skip" >> "$DLOG"
  exit 0
fi

MUSA_VISIBLE_DEVICES=$DEVS DDP_BACKEND=mccl \
  torchrun --nproc_per_node=$NGPU --master_port=31900 \
    /root/autodl-tmp/v20_224/distill_dino_d.py \
    --data_dir "$DATA/train" --val_dir "$DATA/val" --out "$OUT" \
    --teacher facebook/dinov2-large --teacher_layers 6,12,18,24 \
    --steps "$STEPS" --batch "$BATCH" --lr "$LR" \
    --img_size 224 --val_per_class 5 --eval_batches 40 \
    --calib_steps 600 --calib_lr 3e-4 --time_budget_h "$TB_H" \
    --num_workers 8 --save_every 500 --log_every 20 >> "$DLOG" 2>&1
RC=$?
echo "[coldstart] rc=$RC $(date -Is)" >> "$DLOG"
if [ "$RC" -eq 0 ] && [ -f "$OUT/d_patchgan_dino.pt" ]; then
  echo "[coldstart] ok $(date -Is) $(md5sum "$OUT/d_patchgan_dino.pt")" >> "$DLOG"
fi
exit "$RC"
