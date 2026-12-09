# v21_dino — DINOv2-L/14 蒸馏 PatchGAN 判别器做冷启动（2026-12-09）

用户要求：「利用 DINOv2 的 large 做一下 PatchGAN 判别器的冷启动，然后后面花 24 小时换成这个试试。
冷启动就直接蒸馏 PatchGAN 判别器。」

## 为什么做

`s9g48k2`（48h, T=2, IN-1K）复盘（见 `doc/2026-12-09/RESULT_s9g48k2_48h.md`）：PatchGAN D 在 ~4h 内
就把 `acc_fake` 打到 0.000 并维持到结束（`d_real` 1.25→11.08）、自适应 λ 被压到 1e-5~1e-4
⇒ 随机初始化的 3 层小 D 只学会了「模糊/高频缺失」这类低级统计量，对抗梯度≈0。
本目录用**冻结 DINOv2-L/14 当教师**，先把 D 的卷积骨干蒸馏到语义特征空间，再把它作为
`GAN_D_INIT` 交给 24h 对抗训练 —— **唯一变量是 D 的初始权重**，其余超参与 s9g48k2 逐项相同。

## 文件

| 文件 | 作用 |
|---|---|
| `distill_dino_d.py` | 冷启动蒸馏脚本（一次性离线阶段；只训 D 骨干 + 临时投影头，投影头最后丢弃） |
| `dino_coldstart.sh` | 4 卡启动器（含 img/s、eta、保存 `d_patchgan_dino.pt`） |
| `v20_224_run_s24dino.sh` | 24h 训练 wrapper（warm-start `s9g48k2/ckpt_last.pt` + `GAN_D_INIT`） |
| `../v21_s9g48k/train_linattn_1_gan.py` | 远端对抗训练脚本镜像，2026-12-09 起多了 `GAN_D_INIT` / `GAN_LAM_CAP` 两个 env 开关（默认不设 = 旧行为逐位不变） |

## 蒸馏设计

- 学生 = `patchgan.NLayerDiscriminator(ndf=64, n_layers=3)`；输入口径 = **训练里 D 实际看到的
  `[0,1]` 图像**（`denorm01(...).clamp(0,1)` 之后），不是 `[-1,1]`。
- 教师 = `facebook/dinov2-large`（304.4M, patch 14, 24 层, 1024 维），fp32 冻结、`attn_implementation="eager"`；
  输入口径 = 同一张图按 ImageNet mean/std 归一化（恰好等于 `data_linattn_gan` 数据集张量本身）。
- 对齐：D 的 4 个 block 输出（net 索引 1/4/7/10 = 64@112², 128@56², 256@28², 512@28²）
  各接临时 1×1 conv → 1024 维 → bilinear 到 16×16 → 与教师 layer 6/12/18/24 的 patch token（CLS 除外）做 cosine；
  另加 block4 全局平均 → Linear → 对齐最后一层 CLS（权重 0.2）。
- 结尾：只训练最后 1×1 logit conv 600 步（lr 3e-4, target=1）让 real 图 logit≈+1（"believe real" 冷启动），
  最后只保存 D 骨干 → `{"d": state_dict, "meta": {...}}`。

## ⚠️ 已知坑（2026-12-09 实测）

1. **`PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 会让教师前向出 NaN**（hs[0] 有限、layer 内部 NaN）。
   4 组对照：python3+ALLOC=NaN / python3 无 ALLOC=finite / torchrun 无 ALLOC=finite / torchrun+ALLOC=NaN。
   ⇒ 冷启动**不要**设该 env；24h 训练脚本仍保留（生成器 48h 验证稳定）。
2. 冷启动里 `BROADCAST_INIT` 默认关闭：同 seed 各 rank 初始化本就一致，broadcast 冗余。
3. `hidden_states[-1]` 是 final-LN **之前**，`last_hidden_state = LN(hs[-1])`；本脚本用 hs[i]（pre-LN）。
4. 教师 pos-emb 是 37×37（image_size=518），224 输入每步 bicubic 插值到 16×16 —— 可用，特征与原生 518 有差异。

## 复现

```bash
# 1) 冷启动（4 卡, ~25min）→ /root/autodl-tmp/v20_224/dino_coldstart/d_patchgan_dino.pt
bash dino_coldstart.sh
# 2) 24h 训练（自动跑 5k/10k 末评, DONE_s24dino）
bash v20_224_run_s24dino.sh
```
