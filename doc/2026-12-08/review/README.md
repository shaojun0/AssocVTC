# v2.2 对抗代码评审包（人工审核 + 学习）

> 目标：让你在 30–40 分钟内判断**主体逻辑对不对**，顺带把 token6 / FSQ / 循环解码 / PatchGAN 这几个概念拿下。
> 全部结论都带 `文件:行号`；代码摘录是脚本按行号切的 verbatim 片段（`annotated/`）。

## 30 秒摘要

- **这是什么**：AssocVTC 的自训 codec（编码器 + 循环解码 transformer + FSQ 离散瓶颈），
  正在 4×MTT S4000 上跑 48h 的 **GAN 微调**实验 s9g48k2。模型 472.9M 参数，输入 224×224。
- **码率**：token6 行式布局 ⇒ 每图 **257 个 6 维码**（32 token × 8 组 + 1 个 cls 码）= **4,103.2 bit/图**，**与解码步数 T 无关**。
  T=2 与 T=4 共用同一套权重。
- **损失组合**：`L = mean_t L1 + λ_perc·VGG + λ_gan·hinge_adv + λ_kd·KD + λ_rfid·rFID`（本轮 λ_kd = λ_rfid = 0，
  λ_perc = 0.05，λ_gan 自适应）。
- **当前指标**：IN-1K 官方 val 5k 上 rFID 61.32 → **~57**（平台期），PSNR 24.05 → **24.11**。
- **已知病灶**：PatchGAN 判别器饱和（acc_real=1.0 / acc_fake=0 / d_loss→0），自适应 λ 被压到 **5e-5** ⇒ 对抗项**实质停摆**。
  机理见 `04_gan_review.md`，最该先读的独立判断见 `05_review_checklist.md`。

## 推荐阅读顺序（30–40 分钟）

| 分钟 | 读什么 | 目的 |
|---|---|---|
| 0–3 | 本文件 | 建立地图 |
| 3–12 | `03_fsq_token6.md`（重点） | 搞清「码率为什么恒定」和「T 只是迭代次数」 |
| 12–20 | `01_forward.md` | 一张图的形状流水线；顺手纠正「线性注意力」这个误解 |
| 20–30 | `05_review_checklist.md`（灵魂） | 15 个检查项：5 个「对」、7 个「可疑」、3 个「错」 |
| 30–36 | `04_gan_review.md` | D 为什么饱和、下一轮怎么改 |
| 36–40 | `02_train_step.md` | 一个训练步的完整顺序（想改代码时再看） |
| 随手 | `06_glossary.md` / `annotated/` / `diff/` | 术语小抄 / 真实代码 / 与主线的差异 |

## 文件清单

- `README.md` — 本文件：摘要 + 路线 + 术语气泡。
- `01_forward.md` — 前向主链路：数据→patch→encoder→FSQ→token6 memory→循环解码→像素。
- `02_train_step.md` — 一个训练 step 的完整流程（loss 组合、累积、clip/skip、D 更新、lr）。
- `03_fsq_token6.md` — FSQ 数学 + token6 行式布局 + flat 单步臂 + T 截断（**核心**）。
- `04_gan_review.md` — 与 taming VQGAN 逐项对照、D 饱和机理、下一轮建议。
- `05_review_checklist.md` — 15 个「对/错/可疑」检查项，每条带证据与后果。
- `06_glossary.md` — 术语与数学小抄。
- `diff/*.patch` — 三份 `git diff --no-index`（model v2.2 vs v2.1 / GAN trainer vs 主线 trainer / data）。
- `annotated/*.py` — 按行号 verbatim 摘录（27 段，已自校验）+ 阅读注释，**不可 import**。

## 术语气泡（读正文时回查）

`FSQ`=逐维取整的离散瓶颈（无码本） · `token6`=每个 6 维码占 memory 一行 · `flat`=每步都读满全部码 ·
`T`=解码迭代步数 · `STE`=直通估计器 · `hinge`=D 的 margin 损失 · `自适应 λ`=用梯度范数比自动定对抗权重 ·
`D`=判别器 · `rFID`=重建版 FID · `margin`=hinge 的合格线（本文里是 ±1，不是 0）。
