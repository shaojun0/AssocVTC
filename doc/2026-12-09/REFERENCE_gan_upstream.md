# 上游 GAN 参考实现取证 + 我们的实现偏差对账（2026-12-09）

背景：用户 16:25 提出「这对抗模块自己造轮子我有点不放心，要不要参考一下别人的对抗学习是怎么学习的」。
取证方式：子 agent 用 curl 抓取上游源码（`web_fetch` 在本机对 GitHub 全部 `fetch failed`，故改 curl），
版本 taming-transformers `master@3ba01b2`、projected-gan `main`、stylegan2-ada-pytorch `main`。
**全文（含行号、代码块、论文原文）落盘在 `artifacts/reference/UPSTREAM_REFERENCE_SUMMARY.md`**，本文只放结论与对账。

## 1. 三份上游的配方（速查）

| 项 | VQGAN（taming） | Projected GAN | StyleGAN2-ADA |
|---|---|---|---|
| D 损失 | hinge `0.5(relu(1−D(x)) + relu(1+D(x̂)))` | hinge `relu(1+D(fake)) + relu(1−D(real))`（**无 0.5**） | 非饱和 logistic `softplus(D(fake)) + softplus(−D(real))` |
| G 对抗项 | `−mean(D(fake))` | `−mean(D(fake))` | `mean(softplus(−D(fake)))` |
| 自适应权 | `‖∇_{conv_out}L_nll‖/(‖∇L_adv‖+1e-4)`，clamp `[0,1e4]`，×`disc_weight`(配置 0.8) | 无 | 无（R1 固定 γ） |
| GAN 起点 | `disc_start` 硬开关（imagenet_vqgan 250001 / custom 10000 / faceshq 30001），之前 λ≡0；论文建议 ≥1 epoch warmup | 第 0 步 | 第 0 步 |
| 优化器 | Adam betas(0.5,0.9)，lr=4.5e-6×bs×ngpu×accum；G/D 1:1 | Adam betas[0,0.99] eps1e-8；D lr≈G lr；1:1 | Adam betas[0,0.99]；D×16/17、G×4/5；1:1 |
| 精度（D） | **fp32**（全仓无 autocast） | **fp32** | 混合精度（num_fp16_res=4、conv_clamp=256） |
| D 结构 | `NLayerDiscriminator(ndf=64, n_layers=3)` **BatchNorm2d**、4×4 conv、输出 1 通道 patch 图、`weights_init` N(0,0.02)、**无 spectral norm** | **冻结** timm 特征网+`Projector`+小头、spectral_norm+BatchNorm2d、per-patch logits、DiffAugment 默认开、**无 R1** | 卷积 D + lazy R1（γ=10，每 16 个 D step） |

## 2. 我们的实现 vs VQGAN 官方（逐项对账）

| 项 | VQGAN 官方 | 我们（s9g48k2 / s24dinod） | 判定 |
|---|---|---|---|
| D 损失 | hinge `0.5(...)` | 同 | ✅ 一致 |
| G 对抗项 | `−mean(D(fake))` | 同 | ✅ 一致 |
| 自适应 λ 公式 | 对 `decoder.conv_out.weight` 求梯度比 | 同（`last_layer_weight` 取 decoder 末层 Conv/Linear） | ✅ 一致 |
| 自适应 λ 上限 | clamp `[0,1e4]`（实际等于没有） | **s24dinod 起 I 加了 `GAN_LAM_CAP=0.05`** | ❌ **我造轮子造坏的**：实测把对抗梯度压到中位 **0.30×** 重建梯度，官方语义是 0.80×（=gan_weight）；128/234 步被截断 |
| λ 启动 | `disc_start` 硬开关，之前 λ≡0，论文建议 ≥1 epoch warmup | `gan_start_frac=0.02` + 2002 步线性 ramp | ⚠️ 启动早得多（2% vs 官方 ≥1 epoch），无实验依据，沿用 21h/48h 臂 |
| 优化器 | Adam(0.5,0.9)，G/D 同 lr | Adam(0.5,0.9)，D lr=2×G lr（TTUR） | ⚠️ 大体合理，非官方默认 |
| D 精度 | **fp32** | **bf16 autocast**（`GAN_D_AMP=1`） | ⚠️ 偏差，未做对照 |
| D 结构 | NLayerDiscriminator ndf64/3层 + **BatchNorm2d** + weights_init | 同名结构但 **InstanceNorm**、初始化用 torch 默认 | ⚠️ 偏差（norm 类型/初始化） |
| D 参数量 | **2.77M**（G 的 1/170） | s9g48k2 2.77M ✅ / **s24dinod 304M 全参可训** ❌ | s24dinod 无先例 |
| D 看到的 fake | 单张重建（末步） | 全部 T 步 fake 拼批（`--gan_d_fake all`） | ⚠️ 自选 |
| R1 / DiffAugment / EMA | 都没有 | 都没有 | ✅ 与 VQGAN 一致 |

## 3. 与本次最相关的文献原文（只引用，不解释）

- Projected GAN README：「make sure that the feature network is not trained, i.e., explicitly set `D.feature_network.requires_grad_(False)`」→ 官方用预训练特征时是**冻结**。
- arXiv 2111.01007 §4.1：「adding discriminators at deep layers hurts performance ... these more semantic features do not respond well to direct adversarial losses.」→ **把深层语义特征直接当对抗损失面**正是这条警告的对象，而我们 s24dinod 干的正是这个（DINOv2-L layer 24 语义 token 直接接对抗损失）。
- 同文 §4.2：「naïvely combining non-projected with projected adversarial optimization impairs training dynamics.」
- 同文 Appendix：「adaptive augmentation is unnecessary for Projected GANs as the logits are already stable.」

## 4. 对实验的含义（今晚 / 明天）

1. **今晚 arm2 不变**（用户 16:32 拍板）：唯一变量 = `GAN_LAM_CAP 0.05→0.25`，把对抗梯度中位数从 0.30× 恢复到官方 0.80×（65% 步达标）；D 仍为 DINOv2-L 304M 全参训。
2. 这条改动只是「把盖子掀回官方水平」，不是"参考别人的结构"，所以 **304M 全参训 D 本身仍无先例**——文献（2111.01007 §4.1）预测这种用法效果差，与我们 4h 实测 rFID 不动一致。
3. **明天按用户决定换回小参数量 D**，两档候选：
   - **A. 回到 VQGAN 官方 D**：`NLayerDiscriminator(ndf=64, n_layers=3)` + **BatchNorm2d** + `weights_init`(N(0,0.02))，去掉 `GAN_LAM_CAP`（或放到 1e4），D 改 **fp32**，即"21h/48h 臂的配置 + 官方细节修正"。
   - **B. ProjectedGAN 官方配方**（若还想保留 DINOv2 语义特征）：**冻结** DINOv2-B/L（`requires_grad_(False)`）+ `Projector`+小头（可训 1–5M）+ DiffAugment，无自适应 λ。这才是"用 DINOv2 当判别器"的**有出处**写法；注意官方警告"深层语义特征不宜直接做对抗面"，故 projector 取多尺度浅层/中层特征更符合原文。
4. 我们的核心实现（hinge、`−D(fake)`、梯度比自适应 λ、G/D 1:1、两个独立 Adam）与 VQGAN 一致，**不是自创**；风险集中在 ① 我加的上限（今晚修）② 304M 全参训 D ③ bf16 D ④ D 的 norm/初始化偏差。
