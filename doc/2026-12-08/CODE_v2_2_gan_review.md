# model_v2_2.py / v2.2 对抗代码 评审说明（2026-12-08）

> 一句话：`model_v2_2.py` = 仓库根 `model_v2_1.py` **只加 10 行**（token6 单步 FSQ 支持）；
> 「对抗」全部在训练脚本 `tools/v21_s9g48k/train_linattn_1_gan.py` 里，模型本身没有 GAN 结构。
> 这份快照就是训练机上正在跑 48h 实验（s9g48k2）的那两份文件原样（仅改 import 与加注释头）。

> 人工审核/学习版（15 项主体逻辑清单 + 逐字代码摘录 + diff）见 [`review/README.md`](review/README.md)。

## 1. 文件清单

| 仓库路径 | 来源（训练机） | 说明 |
|---|---|---|
| `model_v2_2.py` | `model_v2_1_gan.py` | 模型；正文逐位未改，仅加注释头 |
| `tools/v21_s9g48k/train_linattn_1_gan.py` | `train_linattn_1_gan.py` | 训练器（含 GAN / VGG 感知 / 自适应 λ）；仅把 `from model_v2_1_gan` 改为 `from model_v2_2` |
| `tools/v21_s9g48k/data_linattn_gan.py` | 同名 | 数据模块：IN-1K 1000 类、`--val_dir` 独立验证集、类数断言放宽（支持 1000 类） |
| `patchgan.py`、`perc_loss.py` | 仓库已有，**逐位相同** | 判别器 / VGG16 感知，无需改动 |
| `tools/v21_s9g48k/v20_224_run_s48h_in1k.sh` | 同名 | 48h 启动包装（重启/看门狗/末评/探针） |

## 2. 模型侧与 v2.1 的全部差异（3 处 / 10 行）

v2.1 的 `fsq_layout=token6` 行式布局里，解码步数被硬编码为 `T = G × 每组循环次数`。
本变体放开这个约束，让「flat 单步臂」可以任意 T：

```python
# ① __init__ 里记录 dec_steps 的条目数
_dsl_all = [x for x in str(getattr(cfg, "dec_steps", "") or "").split(",") if x.strip()]
self._flat_steps = int(len(_dsl_all)) if _dsl_all else 0

# ②③ token6 decode 里：flat 时步数用 _flat_steps，否则维持 g*rep（v2.1 原样）
_n_steps = (int(getattr(self, "_flat_steps", 0)) or (g * rep)) if flat else (g * rep)
for si in range(_n_steps):
```

语义（**这是 token6 臂的核心口径**）：
- token6 + `fsq_flat=1`：每步都读满全部 **257 码**（8 组 × 32 行 + cls），码率恒为 **4,103.2 bit/图**，T 只是**纯迭代次数**、步间不新增信息。
- 因此 **T=2 / T=4 共用同一套权重**，推理时任意截断（实测同 ckpt：T=2 rFID 61.32 < T=4 62.34，PSNR 持平 ⇒ T=2 是最优点，且快 1.5×）。
- 非 flat 路径（v2.0/v2.1 默认嵌套披露）**逐位不变**；`model_ver` 仍写 `"v2.1"`（ckpt 兼容，评测脚本按 cfg 构造模型）。
- 其余（rope2d、encoder 13 层 1248、decoder 9 层 1440、472.9M 参数）与 v2.1 完全一致。

## 3. 对抗实现（trainer，全部默认关，`--gan_weight 0`）

1. **判别器**：`PatchGANTrainer(NLayerDiscriminator ndf=64, n_layers=3, InstanceNorm)`，Adam `(0.5, 0.9)`、`d_lr=5e-5`；D 不参与 DDP，参数手动广播 + 梯度 all-reduce。
2. **G 侧对抗项**：`g_adv_loss = -mean(D(fake))`（对所有解码步取平均，`--gan_steps all`）。
3. **D 侧更新**：hinge `0.5·(relu(1−D(real)) + relu(1+D(fake)))`；`--gan_d_fake all` 把**全部解码步的 fake 拼批**喂 D（否则 D 只认末步分布）。
4. **自适应 λ**（VQGAN 思路）：`λ = gan_weight × ‖∂L_rec/∂w_head‖ / ‖∂L_adv/∂w_head‖`，`w_head` = 解码器 `pixel_head` 最后一层权重；从 2% 步数启用、线性 ramp 到 5%。目的是让对抗梯度与重建梯度同量级（否则 L1 收敛后对抗项要么无效要么炸）。
5. **VGG16 感知**（`perc_loss.py`）：layers 3,8,15、resize 224、权重 0.05。
6. 保护：`--skip_grad` 梯度爆炸跳步（历史事故：PSNR 19.6→11.8 不可恢复）。

## 4. 实测：D 已饱和 ⇒ 对抗项≈0（本变体的已知问题）

s9g4 / s9g48k2 两次实验都出现同一形态（2026-12-07 12:00 → 12-08 06:00 采样）：

```
acc_real → 1.00, acc_fake → 0.00, d_loss → 0.0, d_real 5~7.8, d_fake -6~-7.7
λ: 0.005 → 0.0002 → 5e-5（被自适应公式压到极低）
```

含义：D 100% 赢，G 从未骗过 D；λ 又因 `|∇L_adv|` 大而被压得极小 ⇒ **对抗项实质停摆**，这几轮实际在跑「数据扩张 + 纯重建」。推断根因：token6/T=2 重建图偏低频模糊，3 层小 PatchGAN 一眼看穿 ⇒ D 无压力；它不是超参没调好，而是**D 太容易**。

## 5. 下一轮建议（按性价比排序，待定）

1. **R1 梯度惩罚**（λ≈10，对真样本）或 spectral norm —— 最直接地限制 D；PatchGAN 文献标配。
2. **D 输入加实例噪声**（σ 0.05–0.1）给 real/fake 同时加 —— 让 D 无法 100% 分开。
3. **G:D 更新比 1:0.5**（D 隔步更新）或 n_critic 思路 —— 给 G 喘息。
4. 可选：D 侧改用 LSGAN 目标；`--gan_d_fake last`（只对末步）减少分布不匹配。
5. 若只想冻结「对抗」变量：`--gan_weight 0` 跑对照，把 FID 改善归因到数据扩张。

## 6. 复现（48h 实验的实际配置）

见 `tools/v21_s9g48k/v20_224_run_s48h_in1k.sh`（会带全部 flags）。核心：

```
--fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1 --fsq_layout token6
--dec_steps 1,2  (T=2)  --pe_type rope2d --max_steps 64
--gan_weight 0.8 --gan_ndf 64 --gan_layers 3 --gan_d_lr 5e-5
--gan_start_frac 0.02 --gan_ramp_frac 0.05 --gan_adaptive 1
--gan_steps all --gan_d_fake all --perc_weight 0.05 --perc_layer 3,8,15
--init_from v21_s9gan4/ckpt_last.pt --epochs 4 --lr 2.5e-5 --min_lr 5e-7 --batch_size 64 --accum_steps 2
```

## 7. 当前进度（截至 2026-12-08 10:44）

- s9g48k2：step 38,700 / 80,072（ep2 尾，约 10:45 进 ep3），31 img/s、vram 18.7G、ETA ≈23.8h → 预计 12-09 09:50 结束；之后自动跑末评（5k + 10k）并写结果。
- 探针（T=2，IN-1K 官方 val 5,000）：**61.32（基线）→ 59.69 → 57.42 → 58.28 → 56.79 → 57.60 → 57.06 → 56.86**；PSNR 24.05 → **24.11**。即 rFID 平台 ≈57、PSNR 略升，**数据扩张在赚钱**，但 4 个 epoch 内不可能到 rFID<20。
