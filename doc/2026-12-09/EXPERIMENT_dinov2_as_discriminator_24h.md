# EXPERIMENT：判别器直接换成 DINOv2-L/14（全参数）+ D 冷启动 → 24h 对抗训练（2026-12-09）

> 用户指令（2026-12-09）：「**把 NLayerDiscriminator 换成 facebook/dinov2-large**」，
> 并「**要冷启动，保证一上来就有一定的效果**」。「后面花 24 小时换成这个试试」。
>
> ⚠️ 前一版（`EXPERIMENT_dino_coldstart_24h.md`、TAG `s24dino`）把方向搞反了（DINOv2 当教师、
> 蒸馏 2.77M 小 PatchGAN），已于 11:37 停掉（step 1,160）。**本文件是更正后的正式实验。**

## 1. 设计

| 项 | 值 |
|---|---|
| 判别器 | **`Dinov2Model(facebook/dinov2-large)` 骨干全参数（304.4M）+ patch 头 0.265M = 304.6M** |
| 头 | 每 patch token → `LayerNorm(1024) → Linear(1024→256) → GELU → Linear(256→1)` → 16×16 patch logits → 均值 |
| 输入口径 | 训练里 D 的 `[0,1]` 图像 → `(x - IMAGENET_MEAN)/IMAGENET_STD`（与数据集张量同口径） |
| 损失 | hinge（与 PatchGAN 相同）：D `0.5(relu(1-D(real)) + relu(1+D(fake)))`，G `-D(fake)` |
| 分布 | D 不走 DDP（G/D 两次反向语义不干净）⇒ 304M 参数梯度**手动 allreduce**；bf16 autocast（`GAN_D_AMP=1`） |
| 优化器 | Adam(β=0.5/0.9)；**冷启动期头 lr 5e-4、骨干冻结**；联合期骨干+头 lr 5e-5，grad clip 1.0 |
| 冷启动 | 前 `GAN_D_ONLY_STEPS=600` 步：**G 冻结**（只前向 no_grad 产 fakes），D 只训 patch 头（骨干冻结）⇒ 联合开始时 D 已能判真/假 |
| 训练 | warm-start `s9g48k2/ckpt_last.pt`；T=2、IN-1K、G lr 2.5e-5、perceptual 0.05；`--time_budget_h 23.5`、`--epochs 2`（40,036 步是 lr 调度长度，时间预算先停）；探针 3h；末评 5k/10k |
| λ | 自适应 λ 保留；`GAN_LAM_CAP=0.05` 护栏（实测 λ≈3e-6~5e-5，未触发） |

代码：`tools/v21_dino/dinov2_disc.py`（D 模块 + 训练器，接口与 `PatchGANTrainer` 一致）、
`tools/v21_dino/v20_224_run_s24dinod.sh`（24h wrapper）、
trainer 镜像 `tools/v21_s9g48k/train_linattn_1_gan.py`（新增 `GAN_D_ARCH=dinov2` 与 `GAN_D_ONLY_STEPS` /
`GAN_D_COLD_HEAD_ONLY`；不设 env = 旧行为逐位不变）。

## 2. 工程排障（两条，均已写进代码注释）

### 2.1 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 会让 DINOv2-L 前向 NaN

4 组对照（同卡、随机 224 输入、D 前向 + 反向）：

| expandable_segments | AMP | out finite | 坏梯度数 |
|---|---|---|---|
| ❌ | fp32 | ✅ finite | 0 |
| ❌ | bf16 | ✅ finite | 0 |
| ✅ | fp32 | ❌ NaN | 444 |
| ✅ | bf16 | ❌ NaN | 444 |

⇒ 本实验的 wrapper 在 `GAN_D_ARCH=dinov2` 时**不设**该 env（生成器单独跑 48h 时它没问题）。
（同一条坑先在前一版蒸馏实验里踩过一次，这次直接从诊断脚本复现。）

### 2.2 冒烟坑：残留 `ckpt_last.pt` 会让 `SMOKE=1` 直接 `--resume` 到 total_steps 原地结束

清掉 smoke 输出目录再跑即可；生产 wrapper 的 resume 语义是对的。

## 3. 冷启动阶段结果（11:50:04 → ~11:58:30，600 步，8.6 min）

| 指标 | step 100 | step 300 | step 600（冷启动末） |
|---|---|---|---|
| 吞吐 | 69 img/s | 72 img/s | 74 img/s |
| vram | 6.5G/卡 | 6.5G | 6.5G |
| `d_real` | 3.45 | 2.7–3.0 | **5.34** |
| `d_fake` | -4.97 | -3.7~-4.8 | **-6.66** |
| `acc_real` / `acc_fake` | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / **0.00** |

⇒ **冷启动达成目标**：联合训练开始时 D 已经把"真图判真、当前 G 的重建判假"（acc_f=0），
不是随机初始化的判别器；且 G 冻结阶段的 fakes 来自当前 G 的真实前向（不是代理数据）。

## 4. 联合训练阶段（step 601 解冻 DINOv2 骨干；GAN 于 step 800 起按 2% 比例启用）

| 指标 | 观测 |
|---|---|
| 吞吐 | **≈18 img/s（3.5 s/步）**；23.5h ≈ 2.3–2.4 万步 |
| vram | **30.6G / 48G**（G 18.5G + D 参数/梯度/Adam + 激活） |
| G 稳定性 | loss/recon 0.15–0.21、grad_norm 0.6–0.9，无 NaN/跳步 |
| λ 自适应 | 3e-6 ~ 5e-5（护栏 0.05 未触发） |
| `adv` | 9.5 ~ 23.6 |
| `d_real` | 振荡：-4.4(820) → +19.1(840) → +9.1(860) → +18.1(880) → +5.1(900) |
| `d_fake` | -9.5 ~ -23.6，`acc_fake` 恒 0.00 |

**诚实描述**：D 的 logits 在联合初期抖动明显（骨干刚解冻 + 头是在冻结特征上训的），
但始终 finite、G 侧梯度正常；`acc_fake=0` 说明 D 判别面很快饱和（与 s9g48k2 的结论一致：
G 的输出很容易被强判别器分开）。因此本轮真正要回答的是**「DINOv2-L 语义特征的对抗梯度
是否把 G 推向更好的纹理」**，而不是「D 是否会饱和」。

**对照口径**（同一 eval 协议，IN-1K 官方 val 5k、T=2）：
- 起点 = s9g48k2 末评：**rFID 55.792 / PSNR 24.153**（这是本轮唯一的直接基线——同一 ckpt 再训 24h）
- s9gan4 ckpt 基线：61.32 / 24.047（更早的起点，仅作历史参照）
- s9g48k2 探针在最后 30h 已平台（55.4–57.6）⇒ 若不换 D，再训 24h 预期改善很小

## 5. 时间线与产物

```
2026-12-09 11:37:29  s24dino（误读的蒸馏小 D）停止于 step 1,160
2026-12-09 11:50:04  s24dinod wrapper 启动（warm-start s9g48k2/ckpt_last）
         11:50–11:58  冷启动 600 步（G 冻结，只训 patch 头）→ 解冻骨干
         12:00+       联合训练（GAN 于 step 800 启用）
         ~12-10 11:20 训练预算 23.5h 到点 → 5k/10k 末评 → DONE_s24dinod ≈11:50
```
远端：`$ST=/root/autodl-tmp/v20_224`；`$ST/s24dinod.log`、`$ST/status_s24dinod`、
`$ST/v21_s24dinod/{ckpt_last.pt,train_log.jsonl,probes.jsonl,probes/*.json}`；

## 6. 判定（等 12-10 结果）

- **rFID 明显低于 55.79** ⇒ DINOv2-L 语义对抗有效（或至少不拖后腿）；
- **rFID 持平、PSNR 掉 >0.05dB** ⇒ 语义 D 把 G 拉向 DINOv2 纹理但牺牲像素指标；
- **rFID 持平、PSNR 持平** ⇒ 在这个码率/分辨率的重建任务上，判别器换成 304M 语义模型也没有边际收益
  ⇒ 结论应转向「瓶颈在 renderer/码率分配，不在对抗判别器」，停止在 D 上加预算。
- 注意归因边界：本轮 **D 结构变了**（304.6M DINOv2-L vs 2.77M PatchGAN）⇒ 不是"只换初始化"的对照；
  若要分离「冷启动 vs 结构」还需另跑一条小 D 冷启动臂（已有 `d_patchgan_dino.pt` 可复用，见前一文件）。
