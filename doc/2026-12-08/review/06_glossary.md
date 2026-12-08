# 06 术语 / 数学小抄

> 只收本评审包里真正会用到的概念。每条 = 一句话定义 + 本项目的具体取值或坑。

| 术语 | 一句话 | 本项目的值 / 坑 |
|---|---|---|
| **线性注意力** | 用核函数 φ(x)=elu(x)+1 替代 softmax，把注意力写成 `φ(Q)(φ(K)ᵀV)` ⇒ O(N) 而非 O(N²) | 本实验臂**没启用**（用的是 softmax + RoPE2D）。代码在 `model_v2_2.py:214-374`；`--enc_attn linear` 才会走。坑：核形式无归一化分母，bf16 下会间歇梯度爆炸 ⇒ 默认 `qk_norm=True` 且聚合段强制 fp32 |
| **RoPE2D** | 把位置写成「对 q/k 的成对维度做旋转」，使 `q·k` 只依赖**相对**位移 ⇒ 长度可外推、无位置参数 | `model_v2_2.py:472-541`；`rope_base=100`、`rope_dim=0`（=自动取 head_dim 的前 76/88 维）。坑：`pe_type != learned` 时**只能配 `enc_attn='std'`**（2071-2072 断言） |
| **FSQ** | Finite Scalar Quantization：逐维 tanh→取整→归一化，无码本、无 commitment loss；码数 = ∏Lᵢ，比特 = log2∏Lᵢ | `model_v2_2.py:1648-1706`；每 token 6 维 `(8,8,8,5,5,5)` = 64,000 码 = 15.9658 bit。误差**逐维有界**（≤半档） |
| **STE（直通估计器）** | 前向用量化值、反向用恒等：`q_st = zh + (q−zh).detach()` | `1705`。坑：`quantize()` 返回 `±1/(1−ε)≈±1.001` 而非严格 ±1（`1693`、`1670`） |
| **token6 行式布局** | 一个 token 的 48 维码字按 6 维切成 G=8 组，每组单独占 memory 一行 ⇒ 行数 = 1+K·G | `1722-1725`（`up_grouped`）、`2331-2352`。行数 257 vs 旧布局 33（`2672-2679` 的审计键）。加性等价：`Σ_g 行嵌入 == up(48 维码字)` |
| **码率口径** | 「熵口径」= 码数 × log2(码本大小)；「定长口径」= 码数 × ceil(log2) | 本臂 257×15.9658 = **4,103.2 bit**（熵） / 257×16 = **4,112 bit**（定长）。混用会差 8.8 bit |
| **flat 单步臂** | `fsq_flat=1`：每步都读满全部 G 组码，步间不新增信息，T 只是迭代次数 | `2330-2345`。回答「只加迭代、不加信息，模糊能否变锐利」。实测 T=2 优于 T=4 |
| **循环解码** | 同一套权重跑 T 步，每步出一张整图，步间用 carry（query 输出 + memory 行）传递状态 | `BidirectionalLoopDecoder` 1251-1416；损失对 T 步**平权平均**（2567-2576）；`F_hat` 只取末步（2577） |
| **T 截断** | 同一 ckpt 可换 T 推理，靠三件事：无位置参数（RoPE）、`step_emb` 表长=max_steps、步数不被 G 绑定 | `1284-1289`、`1308`、`2129-2131`。改 T = 改 `--dec_steps` 的**条目数**（值被忽略） |
| **DDP / ManualDDP** | 多卡梯度同步。ManualDDP = 自己 `allreduce` + `broadcast`，不用 torch 的 DDP 包装 | `trainer:142-207`。本实验 `DDP_IMPL=patched` ⇒ 走**标准 DDP**（`1304-1308`）+ MUSA 补丁。D 单独走「broadcast + 手动 allreduce」（`patchgan.py:62-90`） |
| **MUSA** | 摩尔线程的 CUDA 兼容后端（`torch.musa`），torchvision/diffusers 常是空壳 | 代码里到处 `try/except` 兜底（如 `tvmini`、`data_linattn.py:36-40`）。坑：MUSA 对非叶子张量求导、双 backward 的行为与 CUDA 不同 |
| **AMP / skip** | 混合精度。bf16 前向 + fp32 关键算子；`--skip_grad` 是梯度爆炸跳步，**不是** AMP 溢出跳步 | `trainer:1486`（bf16）、`1619-1623`（skip）。**没有 GradScaler**（bf16 不需要）；D 与感知项强制 fp32（`patchgan.py:72,80`）。坑：skip 时 D 仍更新（`1625`） |
| **hinge 损失** | D 的 margin 目标：`relu(1−D(real)) + relu(1+D(fake))`；G 侧 `−D(fake)` | `patchgan.py:83`（**额外 ×0.5**）、`74`。坑：过 margin 后两项都输出 0 ⇒ **D 的 loss 与梯度同时归零**（D 冻结，但 G 仍有梯度） |
| **自适应 λ** | 用梯度范数比自动定对抗权重：`λ = λ₀·‖∂L_rec/∂w‖/‖∂L_adv/∂w‖` | `patchgan.py:116-130`、`trainer:1585-1595`。坑：无上界（`+1e-8`，无 clamp）⇒ D 一饱和 λ 就掉到 5e-5 |
| **rFID** | 重建版 FID：同一 InceptionV3 pool3 特征上算 Fréchet 距离（不是「真 vs 假」，是「重建 vs 原图」） | `fast_rfid_1.py`：n=5000、逐解码步统计、uint8 量化后再提特征。基线 61.32 → 现在 ~57 |
| **patch 布局** | 224/16 = 14×14 = 196 个 patch，每个展平成 768 维（通道优先） | `model_v2_2.py:142-149`。坑：`IMAGENET_MEAN/STD` 是 **[0,1] 标度** ⇒ 反归一化后**不要再除 255**（158-167 的历史事故） |
| **梯度累积** | micro-batch 多次反传再更新一次，等价大 batch | `trainer:1437-1441, 1600-1604`；`(loss/accum).backward()`。本轮 64 = micro 8 × accum 2 × 4 卡 |
| **梯度的 `pixel_head` 基准** | 自适应 λ 的求导对象是解码器像素头**最后一层 Linear 的 weight** | `patchgan.py:102-114`（`last_layer_weight`）。坑：它是「叶子参数」，与「对输出张量求导」不等价（见 `05` 第 6 项） |

## 三个一行的数学

```
FSQ:        zh = tanh(W_down·z) ⊙ half,  q = round(zh)/half,  out = W_up·q_st
码率:        bits = 码数 × log2(∏Lᵢ) = 257 × log2(64,000) = 4,103.2 bit
自适应 λ:    λ = gan_weight · ramp(step) · ‖∂L_rec/∂w‖ / (‖∂L_adv/∂w‖ + ε)
hinge:       L_D = ½[relu(1−D(x)) + relu(1+D(G(z)))] ,  L_G = −D(G(z))
损失:        L = mean_t L1 + 0.05·VGG + λ·adv + 0·KD + 0·rFID
```
