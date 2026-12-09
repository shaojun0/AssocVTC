# EXPERIMENT：DINOv2-L/14 蒸馏冷启动 PatchGAN 判别器 → 24h 对抗训练（2026-12-09）

> 用户指令（2026-12-09 09:25）：**「利用 DINOv2 的 large 做一下 PatchGAN 判别器的冷启动吧！
> 然后后面花 24 小时换成这个试试。冷启动就直接蒸馏 PatchGAN 判别器。」**
>
> ⚠️ **本文件记录的是被用户 11:37 更正前的误读方向**（把 DINOv2-L 当教师、蒸馏 2.77M 小 PatchGAN）；
> 正确设计是「判别器直接换成 DINOv2-L/14 全参数」，见 `EXPERIMENT_dinov2_as_discriminator_24h.md`。
> 本文件保留仅为排障记录（MUSA allocator NaN、蒸馏管线）。对应 24h 跑 `s24dino` 已于 11:37 停掉（step 1,160）。
>
> 状态：冷启动 ✅ 10:51:45 完成；24h 训练 ✅ 10:58:29 启动（TAG `s24dino`，预计 12-10 10:30
> 训完 + 末评，结果另见 `doc/2026-12-10/RESULT_s24dino_24h.md`）。

## 1. 动机（来自 48h 复盘）

`doc/2026-12-09/RESULT_s9g48k2_48h.md`：s9g48k2（48h, T=2, IN-1K）里 **PatchGAN D 的判别面在 ~7.6k 步后饱和**
——`acc_fake` 0.489(step 4,140) → **0.000**(step 7,580 起全程 0)，`d_real` 1.25→11.08。
（注意：自适应 λ 数值小 **不等于**对抗无效 —— 该机制把对抗梯度归一化到 `gan_weight≈0.8×`重建梯度；
本轮 s9g48k2 的对抗净贡献因缺 `--gan_weight 0` 对照而**无法判定**，见 48h 文档勘误。）
判断：随机初始化的 3 层小 D 只学会「模糊/高频缺失」这类**低级统计量**（`acc_fake` 很快到 0 且再不见反弹）。
本实验用**冻结 DINOv2-L/14（`large`, 304.37M）当教师**，先把 D 的卷积骨干蒸馏进语义特征空间，
再把它作为 24h GAN 的 D 初始权重 ⇒ **唯一变量 = D 的初始化**。

## 2. 冷启动设计（`tools/v21_dino/distill_dino_d.py`）

| 项 | 设置 |
|---|---|
| 学生 | `patchgan.NLayerDiscriminator(ndf=64, n_layers=3)`，**2,765,633 参数**（只保存它；蒸馏用临时投影头 1.508M 最后丢弃） |
| 学生输入口径 | **训练里 D 实际看到的 `[0,1]` 224×224 图像**（= `denorm01(...).clamp(0,1)` 之后），不是 [-1,1] |
| 教师 | `facebook/dinov2-large`：patch 14 / 24 层 / 1024 维 / 16 heads，fp32 冻结，`attn_implementation="eager"` |
| 教师输入口径 | 同一张图 ImageNet mean/std 归一化（恰好 = `data_linattn_gan` 数据集张量，无需二次缩放） |
| 对齐点 | D 的 net 索引 1/4/7/10（64@112², 128@56², 256@28², 512@28²）→ 1×1 conv→1024 → bilinear 到 16×16 → 与教师 **layer 6/12/18/24** 的 patch token（CLS 除外）做 cosine；权重 0.20/0.25/0.25/0.30 |
| 全局项 | block4 全局平均 → Linear(512→1024) → 对齐最后一层 CLS，权重 0.2 |
| 校准 | 只训最后 1×1 logit conv 600 步（lr 3e-4, target=1）⇒ real 图 logit≈+1（"believe real" 冷启动） |
| 数据/优化 | IN-1K train 1,281,167 图（RRC 224 + flip，与训练同 pipeline）；AdamW lr 2e-4 cosine→2%，wd 0.01，batch 16/rank × 4 rank，4000 步，wall **27.3 min**，**159.8–161 img/s** |

**产出**：`/root/autodl-tmp/v20_224/dino_coldstart/d_patchgan_dino.pt`
（11,068,813 B, md5 `d579fa616d7544c01dd398d749c0090c`，`{"d": state_dict, "meta": {...}}`；
`NLayerDiscriminator` strict=True 加载 missing/unexpected = **0/0**，13/13 key）。

### 冷启动结果（`coldstart_summary.json` / `artifacts/coldstart_summary.json`）

| 指标 | init（随机投影头） | final（4000 步） | Δ |
|---|---|---|---|
| cos tap1（block1 ↔ layer6） | 0.0043 | **0.4853** | +0.481 |
| cos tap2（block2 ↔ layer12） | -0.0090 | **0.2382** | +0.247 |
| cos tap3（block3 ↔ layer18） | -0.0224 | **0.3580** | +0.380 |
| cos tap4（block4 ↔ layer24） | -0.0042 | **0.2798** | +0.284 |
| cos CLS | -0.0109 | 0.1910 | +0.202 |
| real 图 logit 均值 | -0.1996 | **0.9565** | ≈+1（校准目标达成） |

> 说明：tap1 最易对齐（浅层细纹理），tap2 最低（56²→16² 压缩最狠）；cos 绝对值不代表"语义质量达标"，
> 它只证明「D 的 4 个尺度特征都能从 DINOv2 对应深度层线性预测」——这正是冷启动要的初始化。
> 4000 步后 cos 已平台（step 700→4000：tap0 0.51→0.52、tap1 0.21→0.24），继续加步收益边际。

## 3. 工程排障：MUSA 教师前向 NaN（重要，写进代码注释与 README）

首 3 次启动（10:02 / 10:08 / 10:16）全部 **`cos@step0` 即 NaN**、训练步全被护栏跳过。

定位（4 组对照，同卡/同数据/同 batch16，只看 `cos@step0`）：

| 启动方式 | `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` | 结果 |
|---|---|---|
| `python3` 直跑 | ✅ 设 | **NaN** |
| `python3` 直跑 | ❌ 不设 | finite（0.014/-0.010/-0.019/-0.000） |
| `torchrun` 单进程 | ❌ 不设 | finite（同上） |
| `torchrun` 单进程 | ✅ 设 | **NaN** |

⇒ **根因 = MUSA 的 expandable_segments allocator**：教师 ViT-L 前向在 `hs[0]`（embedding 输出）有限、
进入 transformer 层后 NaN；与 eager/sdpa、多进程、数据、broadcast 都无关。
处置：`dino_coldstart.sh` **不设**该 env；24h 训练脚本保留（生成器 48h 已证稳定）。
（同时给蒸馏循环加了 NaN 护栏：loss/grad 非有限即跳过该步并计数 `nan_steps_skipped`，本次为 0。）

## 4. 24h 训练（`s24dino`）

| 项 | 值 |
|---|---|
| 启动 | 2026-12-09 **10:58:29**，`TAG=s24dino`，OUT=`$ST/v21_s24dino`，LOG=`$ST/s24dino.log` |
| 起点 | `--init_from $ST/v21_s9g48k2/ckpt_last.pt`（48h 收尾权重，step 80,072） |
| D 初始化 | `GAN_D_INIT=$ST/dino_coldstart/d_patchgan_dino.pt`（日志确认 `missing=0 unexpected=0, 2.77M 参数`） |
| 训练预算 | `--time_budget_h 23.5`，`--epochs 2` ⇒ 40,036 步（实测 30–31 img/s ⇒ 23.5h 正好填满） |
| 其余超参 | 与 s9g48k2 **逐项相同**：T=2（`dec_steps 1,2`）、IN-1K、lr 2.5e-5 cosine→5e-7、accum 2×micro 8×4 卡 = 等效 64、GAN 0.8 自适应 λ、D lr 5e-5 ndf64/3 层、perceptual VGG16(3,8,15) 0.05 |
| 唯一新增安全项 | `GAN_LAM_CAP=0.05`（λ 护栏，正常 λ≈1e-4 ⇒ 不触发；只有 D 崩溃分母→0 时才截断） |
| 探针 | 每 3h `fast_rfid_1_gan.py`（IN-1K 官方 val 5k, T=2），~13:58 起 |
| 末评 | 5k + 10k，完成后写 `DONE_s24dino`（预计 12-10 ≈10:45） |

**对照口径（同 eval 协议）**：
- 基线 `s9gan4/ckpt_last` + T=2：**rFID 61.32 / PSNR 24.047**
- s9g48k2（随机 D）终点：**55.79 / 24.153**；其 24h 点约 **56.9 / 24.10**
- 24h 后 s24dino 与 s9g48k2 的差异**只来自 D 初始化**（数据量/步数按比例缩小、超参不变）

### 4.1 首 120 步实测（2026-12-09 11:25 起 GAN 生效）

| step | gan_lam | d_real | d_fake | acc_fake |
|---|---|---|---|---|
| 820 | 0.0001 | 0.30 | 0.06 | **0.58** |
| 840 | 0.0001 | 0.46 | -0.51 | 0.17 |
| 860 | 0.0001 | 0.50 | -0.88 | 0.04 |
| 880 | 0.0001 | 0.97 | -1.04 | 0.09 |
| 900 | 0.0001 | 1.25 | -0.69 | 0.16 |
| 920 | 0.0001 | 0.53 | -1.51 | **0.00** |

**冷启动没有阻止 D 主导：`acc_fake` 在 ~100 步内就掉到 0**（s9g48k2 随机 D 花了约 6,000 步）。
这符合预期之外的方向——语义特征让 D 分辨真假更快。因此本实验 24h 后要回答的问题变成：
**"在 D 同样饱和的前提下，语义特征的对抗梯度是否把 G 推向更好的纹理（rFID 更低 / PSNR 不显著变差）"**，
而不是"D 会不会饱和"。对照：s9g48k2 同期 24h 点 ≈ 56.9 rFID / 24.10 PSNR（同口径基线 61.32/24.047）。

## 5. 文件清单

远端（只读，未改动）：
```
$ST/dino_coldstart/d_patchgan_dino.pt        冷启动产物 11.07MB (md5 d579fa61…)
$ST/dino_coldstart/coldstart_summary.json    本次蒸馏 meta（cos/calib/吞吐）
$ST/dino_coldstart/coldstart.log             蒸馏日志（4000 步 + 校准 600 步）
$ST/dino_coldstart/racer.out, wrapper4.out   启动/守候日志
$ST/s24dino.log                              24h 训练日志
$ST/status_s24dino                           wrapper 状态
$ST/v21_s24dino/{train_log.jsonl,probes.jsonl,probes/*.json,ckpt_last.pt}
```
本地副本：`doc/2026-12-09/artifacts/{coldstart_summary.json,coldstart_args.json,coldstart.log}`。
代码：`tools/v21_dino/`（distill / 启动器 / 24h wrapper / README）；trainer 镜像
`tools/v21_s9g48k/train_linattn_1_gan.py` 新增 `GAN_D_INIT` / `GAN_LAM_CAP`（不设 = 旧行为逐位不变）。

## 6. 复现

```bash
# 远端 /root/autodl-tmp/v20_224/
NGPU=4 DEVS=0,1,2,3 STEPS=4000 BATCH=16 bash dino_coldstart.sh   # ~28min
bash v20_224_run_s24dino.sh                                       # 24h + 末评
```
