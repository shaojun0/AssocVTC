# NOTE — 判别器为什么会「学死」：hinge / logistic 饱和、R1，与 5 个 D 变体的实测

> **一行结论**：在「重建 + GAN」里，判别器 D 的死亡不是玄学——hinge 的 `relu(1−D)`/
> `relu(1+D_fake)` 一旦满足 `D_real>1 ∧ D_fake<−1`，**D 的参数梯度精确为 0**（不是"变小"，
> 是数学上的 0），D 从此变成一块不动的石头；换成 logistic 只把「精确 0」换成「指数级小」
> （实测 400 步后 `|∂L_D/∂θ|=2.6e−7`），**照样死**。唯一让 D 持续学习的是
> **lazy R1（StyleGAN2-ADA，γ=10 / 每 16 步）**——实测 400 步后 `|∂L_D/∂θ|=1.4e+2` 且
> `d_real/d_fake` 稳定在 ±2.2/−2.4 不跑飞。今天的 8h 臂 `s9gres` 就是
> **res 残差 D（6.28M）+ logistic + R1** 这一套。
>
> 配套：`artifacts/d_compare_probe.py`（400 步 CPU 对照脚本）、
> `artifacts/d_compare_probe_out.txt`（本文所有数字的原始输出）、
> `artifacts/kickoff_resd.sh`（起臂脚本）、`artifacts/probes_s9gres.jsonl`（现场探针）。
> 代码：`patchgan.py`（D 的三种结构 + 损失 + R1）、`train_linattn_1.py`（环境变量与接线）。

时间：2026-12-10。协议：IN-1K 官方 val，`--val_per_class 5`（5k）为主，T=2、token6 flat FSQ（4,103.2 bit/img）。

---

## 0. 结论速览

| D 配置 | 400 步后 D 还学吗 | d_real / d_fake @400 | 关键证据 |
|---|---|---|---|
| patch（逐 patch 26×26 logits）+ hinge | ❌ 第 100 步死 | +1.579 / −1.407 | `|∂L_D/∂θ|=0.000e+00`、`d_loss=0.0000` |
| global（整图 1 值）+ hinge | ❌ 第 200 步死 | +1.036 / −1.055 | 同上（39s 最快） |
| res（6.28M 残差）+ hinge | ❌ 第 200 步死 | **+4.412** / −1.572 | 死前 d_real 冲到 4.4，仍然后来 0 |
| res + logistic | ⚠️ 数值上 ~200 步死 | **+44.745 / −21.511** | `|∂L_D/∂θ|=2.591e−07`（指数小，非 0） |
| **res + logistic + R1(γ=10/16)** | ✅ **400 步仍活** | +2.195 / −2.373 | `|∂L_D/∂θ|=1.395e+02`，`d_loss=3.31`（含 R1 项） |

读法一句话：**hinge 是"撞线就死"，logistic 是"越自信越死得慢"，R1 是"把 D 钉在还能学的状态"。**

---

## 1. 先说清楚：对抗项在重建任务里到底给 G 什么梯度

G（编码器+解码器，472.9M）的总损失大致是
`L_G = L_rec (L1) + λ_perc·L_perc + λ_adv·L_adv`。
对抗项对 G 的梯度是链式两份：

```
∂L_adv/∂θ_G = (∂L_adv/∂D(fake)) · (∂D(fake)/∂x_fake) · (∂x_fake/∂θ_G)
              └── 标量，小 ──┘   └── D 的输入梯度 ──┘   └── G 的雅可比 ──┘
```

因此"对抗项有没有用"取决于**两个**东西，而不是一个：

1. `∂L_adv/∂D`：G 被推的方向/力度（hinge 下是 −1，logistic 下是 `−σ(−D)`）；
2. `∂D/∂x`：这个推力经过 D 传到像素上还剩多少（实测 1e−5 ~ 6e−4 量级）。

而 **D 自己的参数梯度** `∂L_D/∂θ_D` 是第三件独立的事——它才是"裁判还在不在学习"的指标。
今天所有讨论的核心是：**观测到 `L_D` 不再下降、`∂L_D/∂θ≈0`，但 `∂D/∂x` 仍然不小** ⇒
死的是裁判，G 还在被一个**固定的、不再更新的**目标推着走。这就是"GAN 白干"的典型形态。

---

## 2. 两种损失 + 梯度推导

### 2.1 hinge（VQGAN 口径，本仓库默认）

```python
# patchgan.py:233  update_d
L_D = 0.5 * [ relu(1 - D(real)).mean() + relu(1 + D(fake)).mean() ]
L_G = -D(fake).mean()
```

对 D 的每个输出值 `r = D(real)`, `f = D(fake)`：

```
∂L_D/∂r = -0.5 · 1[r < 1]     （r ≥ 1 后：精确 0）
∂L_D/∂f = +0.5 · 1[f > -1]    （f<-1 后：精确 0）
```

⇒ **当 `r>1` 且 `f<−1` 同时成立时，D 的整条反向图没有任何梯度**，D 冻结。
实测时间：patch 100 步、global 200 步、res 200 步（res 因为容量大、过拟合更快，`d_real` 直接冲 4.4）。

顺带解释一个常见误读：`d_loss=0.0000` **不是"训练坏了"**，它表示"判官 100% 分对且都超过 margin"。
问题在于 `L_G=−D(fake)` 的梯度**不会**因此消失（`∂L_G/∂x` 仍然存在），于是 G 继续被推，
而 D 不再反弹 ⇒ 分布越漂越远，rFID 反而变差。

### 2.2 logistic（BCE 单分类，`GAN_D_LOSS=logistic`）

```python
# patchgan.py:223 g_adv_loss / :239 update_d
L_D = softplus(-D(real)).mean() + softplus(D(fake)).mean()
L_G = softplus(-D(fake)).mean()
```

梯度（`σ` = sigmoid）：

```
∂L_D/∂r = -σ(-r)      r→+40 时 ≈ -4e-18
∂L_D/∂f = +σ( f)      f→-20 时 ≈ +2e-9
```

⇒ 数学上永不精确为 0，但**指数级衰减**：`σ(−|z|)` 在 |z|=40 时 ~1e−18。
实测 res/logistic 第 400 步 `|∂L_D/∂θ| = 2.591e−07`——比 hinge 的"0"只多了几个数量级的"半死不活"。
更糟的是 logistic **没有 margin 上限**：`d_real` 一路冲到 **+44.7**（hinge 封顶在 1 附近），
D 用极高的 logit 换更低的 loss，输入梯度 `|∂D/∂x|` 反而升到 6.14e−4（更"陡"但方向不再更新）。

**结论：换 logistic 本身不解决问题**，它只把死亡时间从"第 100–200 步"推到"第 200–400 步"。

---

## 3. 三个 D 的结构（`patchgan.py`）

| | 类 / 行号 | 输出 | 参数量 | 归一化 | 残差 |
|---|---|---|---|---|---|
| patch（旧） | `NLayerDiscriminator` L28 | `(B,1,26,26)` 逐块 logits | 2.766M | InstanceNorm(affine) | 无 |
| global（今早，已停） | `GlobalDiscriminator` L56 | `(B,1)` 整图 1 值 | 2.758M | InstanceNorm(affine) | 无 |
| **res（今天）** | `ResNetDiscriminator` L115（`ResBlock` L94） | `(B,1)` 整图 1 值 | **6.278M** | **无**（StyleGAN2-D 口径） | **有**（1×1 conv 对齐 skip） |

细节：
- global 与 patch 主干**完全相同**（同容量），只把最后一层 `stride 1→2`（26→14）后 GAP ⇒ 196 个 patch 被平均成 1 个分数；
- res：`stem conv3×3 s2 → 4 个 stage（48→96→192→384，各 2 个 ResBlock，stage 首块 stride 2）→ LeakyReLU → GAP → Linear(384→1)`；
  去掉了 InstanceNorm 是**有意**的（StyleGAN2 判别器不用 BN/IN），让 D 能利用全局统计（亮度/对比/噪声）；
- `ResBlock` 里 `LeakyReLU(inplace=False)` 是踩过的坑：复用同一个 `act` 模块 + `inplace=True` 会触发
  `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`；
- 可选 `spectral_norm`（`sn=True`，env `GAN_D_SN=1`），今天没开。

为什么 res 值得试：patch/global 的容量 ~2.76M 且第一层 4×4/s2 感受野扩张快，D 只要"局部纹理统计"就能饱和；
残差 D 有 6M 参数、感受野更大、又去掉 IN，理论上更难被"一个方向"喂饱——实测确实更晚死（200 步），
但**光换结构不够**，最终还是要靠 R1。

---

## 4. R1 为什么能救（lazy R1，StyleGAN2-ADA）

### 4.1 公式

对**真图**做梯度惩罚（只加在 real 上，fake 不算）：

```
L_D ← L_D + 0.5 · γ · E_x~real ‖ ∇_x D(x) ‖² ₂
```

实现：每 `r1_every`(=16) 步才做一次，且用 `torch.autograd.grad(..., create_graph=True)`
（对梯度再求一次导 ⇒ **二次反传**），否则惩罚项本身不产生梯度。代码在 `patchgan.py:244-260`。

### 4.2 为什么有效

R1 在惩罚「D 输出对输入太陡」。对**最优 D** 而言，`‖∇_x D‖` 有一个非零的理论下界，
所以 R1 实际上是在说：**"别把 logit 用无限的斜率推到 ±∞"**。
D 想靠"把真实图 logit 拉高到 +40"来降 loss，就必须付出 `γ·‖∇D‖²` 的代价 ⇒ 被按在
"还能区分、但斜率有限"的区间，于是 `d_real/d_fake` 稳定在 ±2 附近，`∂L_D/∂θ` 持续非零。

### 4.3 实测副作用

- 实测在 MUSA 上 `create_graph=True` 二次反传可用（现场 `R1 不可用` 计数 = 0），
  代价：vram 18.6G → **19.2G**，img/s 28.6 → 28.4（可忽略）；
- **`d_loss` 会周期性跳**：含 R1 惩罚的那一步是 3.3，不含的是 ~0.6。看日志/做统计必须按
  `step % 16 != 0` 过滤，否则会误判"D 崩了"；
- γ=10 不是调出来的最优值，是 StyleGAN2-ADA 的常用量级（他们按分辨率/损失缩放），
  今天先照抄，下一步要做 γ 标定。

---

## 5. 5 变体 400 步实测（CPU，8 张真图 + 糊/噪声假图，lr 5e−5，batch 8）

原始输出 `artifacts/d_compare_probe_out.txt`；脚本 `artifacts/d_compare_probe.py`。
"梯度存活"= hinge 下 `mean(1[r<1])` 与 `mean(1[f>−1])` 的平均；logistic 下 `mean(σ(−|r|)+σ(−|f|))/2`。

| 配置 | step50 | step100 | step200 | step400 | 400 步耗时 |
|---|---|---|---|---|---|
| patch/hinge | +1.041/−0.983，存活 0.446，\|∂θ\|=5.10e0 | +1.440/−1.327，**0.000**，2.30e−2 | +1.579/−1.407，0，**0** | 同 200 | 51s |
| global/hinge | +0.620/−0.217，1.000，4.20e0 | +0.893/−0.465，0.938，5.98e0 | +1.014/−1.018，**0**，5.19e−1 | +1.036/−1.055，0，**0** | 39s |
| res/hinge | −1.309/−1.740，0.500，5.85e1 | +0.979/−1.631，0.375，1.88e1 | **+4.412**/−1.572，**0**，0 | 同 200 | 108s |
| res/logistic | +1.913/+0.341，0.367，2.99e1 | +10.551/+0.282，0.267，8.65e1 | +24.309/−9.456，0.000，1.27e−2 | **+44.745/−21.511**，0，**2.59e−7** | 247s |
| res/logistic+R1 | +1.552/+0.477，0.405，6.18e0 | +1.320/−0.492，0.319，4.74e0 | +2.405/−1.532，0.157，1.37e1 | **+2.195/−2.373**，**0.115**，**1.40e2** | 95s |

两个值得注意的副产品读数：
- **`|∂D/∂x|` 在 D 死之后反而是升高的**（patch 1.04e−4、res/logistic 6.14e−4）⇒ 不能拿它当"D 活着"的证据；
  D 死亡后 `∂D/∂x` 只是"陡但不更新"，G 被推的方向固定不变。
- res/hinge 在 step50 出现 `d_real=−1.309`（D 还没学会分），到 step200 直接冲到 +4.412 —— hinge 的
  "过冲—撞线—冻结"过程在容量大的 D 上更剧烈。

---

## 6. 现场 8h 臂 `s9gres`（res+logistic+R1，起于 step 24,500）

起臂：2026-12-10 10:53:35，`GAN_D_RES=1 GAN_D_RES_NDF=48 GAN_D_LOSS=logistic GAN_D_R1=10 GAN_D_R1_EVERY=16 GAN_D_SN=0`，
其余与 arm2 `s9grev` 相同（gw 2.0 / cap 0.25 / d_lr 5e−5 / 起点 `v21_s9grev/ckpt_last.pt` = step 24,500）。

现场读数（step 29,680，elapsed 195.6 min，74.1%）：

```
28.3 img/s · vram 19.26G · skipped 0 · grad_norm 0.44
λ = 0.0049（r = 0.0020）· adv = 1.263 · cap 0.25 未触发
```

D 按 640 步分桶（已滤 R1 步）仍在持续学习，**没有崩**：

| step | d_loss | d_real | d_fake | acc_real | acc_fake |
|---|---|---|---|---|---|
| 24,960 | 1.278 | +0.33 | −0.10 | 0.59 | 0.30 |
| 26,240 | 1.194 | +0.51 | −0.25 | 0.64 | 0.28 |
| 27,520 | 1.105 | +0.68 | −0.43 | 0.64 | 0.24 |
| 28,160 | 1.057 | +0.79 | −0.54 | 0.66 | 0.20 |
| 29,440 | 1.149 | +0.59 | −0.36 | 0.61 | 0.21 |

对比 CPU 探针：探针里 R1 变体 400 步 `d_real` 就从 +1.55 到 +2.2，而现场 5,000 步只走到 +0.6 —— 因为现场
喂的是**正在训练的 G 生成的、越来越像真图的 fake**，D 面对的难度在涨，能保持 `d_loss≈1.1` 且分桶均值
单调扩张，说明 R1 在真实训练尺度上同样有效（这是今天最重要的"不是只在玩具设置里成立"的证据）。

**但 rFID 目前是坏的**：探针 #1（step 26,920）= **57.412**、探针 #2（step 29,540）= **57.828**，
相对起点 54.951 是 **+2.46 / +2.88**。对照 arm2（patch D + hinge）在自身 +3,360 步是 57.36、
+6,800 步回落到 55.19 —— 本臂**没有出现"先弹高再回落"**，暂时判为"D 活着但 G 没跟上"。
真正判据留给 15:47 / 17:25 两个探针与末评（见 `RESULT_*.md` 后续）。

---

## 7. 代码导读（从哪读起）

`patchgan.py`（309 行，今天同步到 main）：

| 行 | 内容 |
|---|---|
| L28 | `NLayerDiscriminator`：patch D（旧路径，默认 `variant="patch"` 时逐位不变） |
| L56 | `GlobalDiscriminator`：整图单值；与 patch D 同主干，尾部 stride 2 + GAP + `Linear(512,1)` |
| L94 | `ResBlock`：LReLU→3×3conv→LReLU→3×3conv→+skip→LReLU；无 BN/IN；`inplace=False` |
| L115 | `ResNetDiscriminator`：48/96/192/384 四个 stage，`sn` 可选 |
| L158 | `PatchGANTrainer`：`in_ch/global_head/variant/res_ndf/res_blocks/spectral_norm/loss_type/r1_gamma/r1_every` |
| L213 | `self.n_params` + 启动日志 `[gan-D] arch=... params=... output=... loss=... R1=...` |
| L223 | `g_adv_loss(fake)`：hinge `-D(fake)` / logistic `softplus(-D(fake))` |
| L233 | `update_d(real, fake, step=...)`：hinge `0.5[relu(1−r)+relu(1+f)]` / logistic `softplus(-r)+softplus(f)` |
| L244–260 | lazy R1（`create_graph=True`；失败自动关闭并打印 `[gan-D] R1 不可用`） |
| L305 | `lam_at`：`λ = gw · r · ramp`，`r = ‖∂L_rec/∂w‖/‖∂L_adv/∂w‖`（基准层 `pixel_head` 末层权重） |

`train_linattn_1.py`（今天同步到 main：GAN 变体的 `*_gan` 文件以 canonical 名并入）：

| 行 | 内容 |
|---|---|
| L1306–1326 | 读 env：`GAN_D_GLOBAL / GAN_D_RES / GAN_D_RES_NDF / GAN_D_LOSS / GAN_D_R1 / GAN_D_R1_EVERY / GAN_D_SN` ⇒ `_D_VARIANT` |
| L1334 | `PatchGANTrainer(...)` 实例化（把上面参数接进去） |
| L1519–1526 | `gan_lam` 的 ramp 计算（`--gan_start_frac`/`--gan_ramp_frac`） |
| L1637 | G 侧：对**每个解码步** `_pred_steps[t]` 调 `gan.g_adv_loss` 再平均（`--gan_steps`） |
| L1647–1657 | 自适应 λ：`gan_lam = lam_at(...)` 后 `GAN_LAM_CAP` 裁剪 |
| L1705–1710 | D 侧：`gan.update_d(_tgt01, fake, step=step)`（R1 依赖 `step`） |
| L1777–1784 | 日志：`rec["d"] = {d_loss,d_real,d_fake,acc_real,acc_fake}` |

起臂脚本：`doc/2026-12-10/artifacts/kickoff_resd.sh`（把 env 里的开关交给
`v20_224_run_s48h_in1k.sh` 透传给 `torchrun train_linattn_1.py`）。

---

## 8. 复现

```bash
# 需要一张 224 缓存图目录（含类别子目录）；patchgan.py 放在 PATH 上
DCOMPARE_IMAGES=/path/to/imagenet1k_256/val \
DCOMPARE_PATCHGAN_DIR=/path/to/code \
python3 doc/2026-12-10/artifacts/d_compare_probe.py 400
```

远端 CPU 上 5 个配置合计约 9 分钟，输出格式即 §5 表格。想加配置：改脚本底部的 `CFGS` 列表，
`dict(variant="res", loss_type="logistic", r1_gamma=10.0, r1_every=16)` 透传给 `PatchGANTrainer`。

---

## 9. 下一步消融矩阵（一次只动一个）

| # | 改动 | 想回答的问题 | 预测 |
|---|---|---|---|
| A | `res + hinge + R1` | R1 是否**单独**就能救（不依赖 logistic）？ | hinge 有 margin 上限 + R1 防无界 ‖∇D‖ ⇒ 最可能同时"不跑飞"且"不死" |
| B | `γ ∈ {1, 10, 100}`（其余同 A 或 logistic） | γ 的量级该多大？ | γ 太小 ≈ 无 R1；γ 太大会把 D 压成直线（`d_real−d_fake→0`） |
| C | `d_lr 5e−5 → 1e−5` | D 学太快是不是主因？ | 降低 d_lr 只推迟死亡，不改变极限 |
| D | 加 `spectral_norm`（`GAN_D_SN=1`） | SN 与 R1 是否等价/互补？ | SN 限制 Lipschitz 上界，形态不同；可能可与 R1 叠加 |
| E | `--gan_weight 0` 对照（**从未跑过**） | GAN 项到底有没有正贡献？ | 若 0 权重臂 rFID 与 gan 臂持平 ⇒ 所有 GAN 努力都是噪声，应该换目标（感知/lpips）而不是继续调 D |

顺序建议：先 E（成本最低、信息量最大：决定"这条路还值不值得走"），再 A → B；C/D 作为补充。

---

## 10. 常见误读清单（今天踩过/差点踩的）

1. **单 batch 的 `d_real` 不能当信号**：现场某一步读到 `d_real=−0.179`，按 640 步分桶后其实是 +0.59。
   监控"D 是否活着"要么看分桶均值，要么看 `|∂L_D/∂θ|`（需要探针）。
2. **`d_loss=0.0000` 不是崩，是"完美判别 + 撞 margin"**；真正要看的是 `d_real/d_fake` 有没有冲飞
   （`d_real>3` 基本等于"下一个死的就是它"）。
3. **`λ` 小 ≠ 对抗项无效**：`λ = gw·r`，`r` 是"重建梯度 / 对抗梯度"的比值；`r` 小意味着
   "对抗梯度本来就大"，`λ` 自然会小。要判断对抗项占比看的是 `λ/r = gw`（再乘 ramp）和 cap 是否触发。
4. **`|∂D/∂x|` 不是"D 活着"的指标**：它在 D 冻结后反而变大（§5）。要看 `∂L_D/∂θ`。
5. **5k 与 10k rFID 不可混比**：同一 ckpt 上 10k 读数比 5k 低约 4.8（50.0 vs 55.8）；跨臂比较必须同协议。
6. **探针噪声很大**：48h 臂 gw=0.8 时相邻探针 sd 0.87，gw=2.0 时 sd 1.88；单点 ±2 的差异不能当结论。
7. **R1 步的 `d_loss` 不可比**：含惩罚项时会从 ~0.6 跳到 3.3，统计时要按 `step%r1_every != 0` 过滤。

---

## 11. 后续实测（12-11 补记）

> 同一套 res 单 logit + logistic + lazy R1，在 `--init_from` 给足新 cosine 预算（8h、step 15,200）后，
> 5k rFID **54.951 → 50.981（−3.97 / −7.2%）**、10k **49.101 → 45.472（−7.4%）**，PSNR −0.72dB；
> D 在 11.3k 步里全程没塌（d_real +0.45→+0.70、d_fake −0.16→−0.50），λ 中位仅 0.025。
> 详见 `RESULT_s9gres2_r1_logistic_d_rfid_gain.md`。
> 上午 `s9gres` 的“R1 臂有害”结论作废——那是 lr 预算只有 1/16 的产物；**本文 §9 的 E（`gan_weight 0` 对照）仍未做**，
> 是下一步最该补的决定性实验。
