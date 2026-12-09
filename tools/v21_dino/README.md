# v21_dino — 判别器换成 DINOv2-L/14（全参数）+ D 冷启动 → 24h 对抗训练

用户要求（2026-12-09）：「**把 NLayerDiscriminator 换成 facebook/dinov2-large**」，
「**要冷启动，保证一上来就有一定的效果**」，「后面花 24 小时换成这个试试」。

> ⚠️ 历史：`distill_dino_d.py` / `dino_coldstart.sh` / `v20_224_run_s24dino.sh` 是**被更正前的误读方向**
> （把 DINOv2-L 当教师、蒸馏 2.77M 小 PatchGAN），对应的 `s24dino` 已于 2026-12-09 11:37 停掉（step 1,160）。
> 保留它们只作排障记录（MUSA allocator NaN、蒸馏管线）；**正式线是 `dinov2_disc.py` + `v20_224_run_s24dinod.sh`**。
> 详见 `doc/2026-12-09/EXPERIMENT_dinov2_as_discriminator_24h.md`。

## 正式设计（s24dinod）

| 项 | 值 |
|---|---|
| 判别器 | **DINOv2-L/14 骨干全参数（304.4M）+ patch 头（0.265M）**：每 patch token `LayerNorm→Linear(1024→256)→GELU→Linear(256→1)`，16×16 patch logits，取均值 |
| 输入 | 训练里 D 的 `[0,1]` 图像 → ImageNet mean/std 归一化（与数据集张量同口径） |
| 损失 | hinge（同 PatchGAN）：D `0.5(relu(1-D(real))+relu(1+D(fake)))`，G `-D(fake)` |
| 并行 | D 不走 DDP（G/D 两次反向语义不干净）⇒ 304M 梯度手动 allreduce；bf16 autocast |
| 冷启动 | 前 `GAN_D_ONLY_STEPS` 步：G 冻结（no_grad 前向产 fakes）、D 只训 patch 头（骨干冻结）⇒ 联合开始时 D 已能判真/假 |
| 24h | warm-start `s9g48k2/ckpt_last.pt`、T=2、IN-1K、G lr 2.5e-5、`--time_budget_h 23.5`、3h 探针、5k/10k 末评 |

## 文件

| 文件 | 作用 |
|---|---|
| `dinov2_disc.py` | `Dinov2PatchDiscriminator` + `Dinov2GANTrainer`（接口与 `patchgan.PatchGANTrainer` 一致：`.D/.update_d/.g_adv_loss/.last_layer_weight/.grad_ratio/.lam_at`） |
| `v20_224_run_s24dinod.sh` | 24h wrapper（TAG `s24dinod`；自动禁用 `expandable_segments`，见坑 1） |
| `../v21_s9g48k/train_linattn_1_gan.py` | 远端 trainer 镜像：新增 `GAN_D_ARCH=dinov2` / `GAN_D_ONLY_STEPS` / `GAN_D_COLD_HEAD_ONLY`（不设 = 旧行为逐位不变）、`GAN_D_INIT`、`GAN_LAM_CAP` |
| `distill_dino_d.py`, `dino_coldstart.sh`, `v20_224_run_s24dino.sh` | 误读方向的遗留（见上），仅作记录 |

## 环境变量

```
GAN_D_ARCH=dinov2              # 换判别器（缺省 patchgan = 旧路径）
GAN_D_MODEL=facebook/dinov2-large
GAN_D_AMP=1                    # D 前向/反向 bf16 autocast（0 = fp32）
GAN_D_ONLY_STEPS=600           # 冷启动步数
GAN_D_COLD_HEAD_ONLY=1         # 冷启动期骨干冻结，只训头
GAN_D_INIT=                    # 仅 patchgan arch 用（小 D 冷启动权重）
GAN_LAM_CAP=0.05               # 自适应 λ 护栏
```

## ⚠️ 已知坑（2026-12-09 实测）

1. **`PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 会让 DINOv2-L 前向 NaN**（fp32/bf16 都是；
   4 组对照：无 ALLOC fp32/bf16 均 finite，有 ALLOC 均 NaN + 444 个坏梯度）。
   ⇒ wrapper 在 `GAN_D_ARCH=dinov2` 时清空该 env；生成器单独跑 48h 保留它没问题。
2. **SMOKE 冒烟前必须清空输出目录**：残留 `ckpt_last.pt` 会让 wrapper 走 `--resume`，直接到 total_steps 原地结束（1 分钟"跑完"）。
3. D 在联合初期 logits 会明显抖动（骨干刚解冻 + 头是在冻结特征上训的），只要 finite、G 的 grad_norm 正常就不干预；
   `acc_fake` 会很快到 0（判别面饱和），这是本任务里第二次看到，不构成 bug。
4. `hidden_states[-1]` 是 final-LN 之前（蒸馏脚本里用到），`last_hidden_state = LN(hs[-1])`。

## 复现

```bash
# 远端 /root/autodl-tmp/v20_224/
bash v20_224_run_s24dinod.sh     # 24h（含 600 步 D 冷启动 + 5k/10k 末评, 产物 DONE_s24dinod）
```
