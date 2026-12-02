# v2.0 (224²) 嵌套 FSQ：与 FlexTok「每步信息量」对齐的 8 步 × 32 码臂（s6-nested）

- **实验日期**：2026-12-02 09:51 起训（3 ep / 5,703 步，wall **259.7 min**）→ 14:14 结束 → 14:19 逐 step rFID（n=5,000，一次前向出 8 个嵌套档位）
- **远端机器**：4×MTT S4000 48GB，DDP4（MCCL），torch 2.11 + torch_musa 2.11.4，bf16，`SDPA_BACKEND=math`
- **配套产物**：`artifacts/results/s6nested_rfid.json`、`artifacts/logs/s6nested.log`、`artifacts/code/`（`v20_224_run_s6nested.sh`、`test_nested_fsq_unit.py`、`verify_nested_causal.py`、`plot_nested_vs_flextok.py`）、`artifacts/figs/fig_nested_vs_flextok.png`

---

## 0. TL;DR

- **设计**：在 s2（224²、enc 13L×1248、dec 7L×1440、像素 L1）上把 FSQ 码拆成 **8 组 × 6 维**；解码器改 **T=8 步**，第 t 步只读前 t 组码（后组置零）⇒ **每步恰好新增 32 个码 = 510.9 bit**；z_cls 单组 16 bit 常驻。**末步 257 码 = 4,103.2 bit/图**（FlexTok-256 档 = 4,087 bit，同 64,000 码词表）。**s2 权重完整复用**，新增参数仅 13.5 万。
- **主结果（n=5,000）**：末步 **rFID = 91.291 / PSNR = 22.548 dB / L1 = 13.017**；从 527 bit 到 4,103 bit（**7.8× 比特**）rFID 只从 **172.110 → 91.291**（−46.9%）、PSNR **+3.94 dB**，且**逐档收益递减到饱和**（末档 rFID 仅再 −1.9）。
- **决定性对比（同 rFID 协议）**：FlexTok d18-d28（IN-1k val，256²，论文 Table 8）在 **511 bit（32 token）rFID 1.45 / PSNR 13.96**、**4,087 bit（256 token）rFID 1.08 / PSNR 17.70**；我们在同比特下 **PSNR 高 4.7–4.9 dB，rFID 差 85–119×**。
- **结论**：比特已不是瓶颈——**我们的像素 L1 解码器是"PSNR 更高、rFID 崩坏"的条件均值解码器**（输出过平滑、纹理统计远离真实分布）。这一档预算下缺的是**生成式解码器先验**；FlexTok 自己的消融（Table 3）也显示：同 token 结构下 MSE→Rectified-Flow 解码器 rFID 51.27→23.28，再加 REPA(DINOv2) → **5.98**。
- **独立验证**：verifier 独立做因果性审计 **20/20 PASS**（改「组 > t」的码后前 t 步输出逐位不变；每步恰 +32 码；梯度全通）。3 个低风险实现细节见 §6，均不影响本臂。

---

## 1. 设计与口径（与 s2/s4 的逐项差异）

| 项 | s2（基线） | s4-FSQ（527 bit） | **s6-nested（本臂）** |
|---|---|---|---|
| 编码器 | 13L×1248 std-attn | 同 s2 | 同 s2（逐 key 复用） |
| 瓶颈 | 无（39,936 浮点 ≈639k bit） | 33 token × 6 维 FSQ | **33 token × 8 组 × 6 维（分组嵌套）** |
| 解码器 | T=16 循环（fixed block2，逐步读更多 z_s） | 同 s2 | **T=8 循环；每步读全量 33 行，信息量由"码组"增长** |
| 每步信息 | — | 527 bit（全程） | **510.9 bit/步**（33→65→…→257 码） |
| 训练目标 | 逐步平权像素 L1（16 步） | 同 s2 | **逐步平权像素 L1（8 步）** |
| 其他协议 | 224²/p16/K=32/3ep/bs64/AdamW 2e-4 cosine+8% warmup/wd 0.05/clip 1.0/bf16 | 同 s2 | 同 s2 |

- **嵌套语义**：`u = down(z_s)` (B,32,48) → `zh = half·tanh(u)` → `q = round(zh)/half` → STE → `z_s,t = up(STE·mask_t)`，`mask_t` 只保留前 t 组（t=8 时 = 全量 48 维 = 8×15.966 = **127.726 bit/token**，可看成 8 个串联的 16-bit FSQ 码）。**同一 `up` 投影、组间为同一投影的维度子集**（不是残差 RVQ；后者留作后续消融）。
- **新增参数**：`fsq.down`(1248→48) + `fsq.up`(48→1248) + `fsq_cls_mod`（单组 6 维）≈ **13.5 万**；s2 ckpt 载入时 missing 仅 6 个 `fsq*` 张量（实测，其余逐 key 加载）。
- **训练期 val（5,000 张，末步）**：ep1 **21.65 dB**（ssim 0.5548）→ ep2 **22.38**（0.5846）→ ep3 **22.55**（0.5927，best）。吞吐 31 img/s（ep1）→ 25–26 img/s（ep2-3，长跑有热节流，wall 比线性外推慢约 15%）。
- **与 FlexTok 的口径差异（务必写进论文）**：① 我们 224² / IN-100，FlexTok 256² / IN-1k；② 我们末步 257 码 = 4,103 bit（多一个常驻 z_cls 码），FlexTok 256 token = 4,087 bit；③ rFID 协议相同（InceptionV3 pool3 2048d、resize 299、uint8 量化、Fréchet），他们用 IN-1k val 全量、我们用 5,000 张确定性 val ⇒ **作定量参照，不作严格同分发对比**。

---

## 2. 主结果：每步嵌套曲线（n=5,000）

| 步 t | 累计码数 | 比特/图 | PSNR | L1/255 | **rFID** | FlexTok 同比特 rFID* |
|---|---|---|---|---|---|---|
| 1 | 33 | 526.9 | 18.609 | 20.728 | **172.110** | 1.45 |
| 2 | 65 | 1,037.8 | 19.944 | 17.554 | **151.116** | 1.37 |
| 3 | 97 | 1,548.7 | 20.824 | 15.858 | **132.309** | 1.28 |
| 4 | 129 | 2,059.6 | 21.422 | 14.815 | **119.438** | 1.20 |
| 5 | 161 | 2,570.5 | 21.870 | 14.078 | **108.200** | 1.17 |
| 6 | 193 | 3,081.4 | 22.207 | 13.555 | **98.904** | 1.14 |
| 7 | 225 | 3,592.3 | 22.458 | 13.178 | **93.144** | 1.11 |
| 8 | **257** | **4,103.2** | **22.548** | **13.017** | **91.291** | 1.08 |

\* FlexTok d18-d28（IN-1k val，256²，Table 8）按 15.966 bit/token 在 1/2/4/8/16/32/64/128/256 token 点间线性插值；rFID 为重建 FID（与我们同协议）。图：`artifacts/figs/fig_nested_vs_flextok.png`（左 rFID、右 PSNR，横轴 log2 比特）。

**历史臂对照**：

| 臂 | 瓶颈 | 比特/图 | rFID | PSNR |
|---|---|---|---|---|
| s1（阶段1） | 无 | — | 6.657 | 32.107 |
| s2（无瓶颈） | 39,936 浮点 | ≈639k | 19.742 | 28.058 |
| s3-pix（像素对照，7,168 连续值） | 输出像素 | 7,168×16* | 36.870 | 26.104 |
| s4-FSQ（16 步） | 33×16 | 526.87 | 177.916 | 18.473 |
| s5-FSQ1（单步） | 33×16 | 526.87 | 179.547 | 18.826 |
| patch-mean | 0 | 0 | 280.523 | 18.448 |
| **s6-nested step1** | 33 码 | 526.9 | **172.110** | 18.609 |
| **s6-nested step8** | **257 码** | **4,103.2** | **91.291** | **22.548** |

\* s3-pix 的比特只计输出侧，其内部载体未压缩；此处仅作"同一 L1 解码器在更多信息下的 rFID"参照。

---

## 3. 逐步曲线解读

1. **嵌套严格生效、单调**：8 档 PSNR/rFID 全部单调改善，说明"每步 +32 码"的信息增量被解码器真实利用（对照 verifier 的因果性检查：前 t 步输出只由前 t 组码决定）。
2. **收益快速递减**：逐档 ΔrFID = **−21.0, −18.8, −12.9, −11.2, −9.3, −5.8, −1.9**；ΔPSNR = **+1.34, +0.88, +0.60, +0.45, +0.34, +0.25, +0.09**。末两档几乎饱和 ⇒ **在这个解码器+损失下，4k bit 已接近其信息利用率天花板（rFID ≈ 90）**。
3. **527 bit 档与 s4 可对表**：s6 step1（172.110 / 18.609）比 s4（177.916 / 18.473）略好，说明"分组 FSQ + T=8"没有引入表示损失（甚至略优），**主结论不受架构改动混淆**。
4. **PSNR 与 rFID 强烈脱钩**：PSNR 一路上升到 22.55 dB（比 s2 无瓶颈只低 5.5 dB），rFID 却停在 91。这是 L1 回归的固有行为——它把纹理平均掉，像素误差小、分布距离大。

---

## 4. 为什么是解码器先验，而不是比特

- **同比特对比**：527 bit 档我们 rFID 172.1 vs FlexTok-32 的 1.45（**119×**）；4,103 bit 档 91.3 vs FlexTok-256 的 1.08（**85×**）。而 **PSNR 我们反而高 4.7–4.9 dB**（18.61 vs 13.96；22.55 vs 17.70）。若是比特/容量不足，PSNR 不可能领先——**差距只能来自解码器输出的纹理统计**。
- **同解码器的信息扫描**：s3-pix（7,168 个连续值 ≈ 28× 我们的比特）rFID 36.870；s2（39,936 值）19.742。同一 L1 解码器把信息加 28× 也只到 36.9，说明**信息加得再多，L1 解码器的 rFID 收益也是缓慢且次线性的**；我们的 91.3 完全落在这条曲线上。
- **FlexTok 自己的消融（Table 3，同一 token 结构只换解码器/损失）**：2D VQ + **MSE** 解码器 rFID **51.27** → 2D VQ + **Rectified-Flow** **32.85** → 1D 256 token + RF **23.28** → **再加 REPA(DINOv2-L) 5.98**。也就是说：**生成式解码器（+特征先验）能把 rFID 从 50 量级压到 5 量级，而 token 结构本身只贡献 ~1/3**。我们的 91.3（d13-d7、IN-100、4.1k bit）与他们的 MSE 档 51.27（d12-d12、IN-1k、~3.5k bit）同量级，方向一致。
- **一句话**：527→4,103 bit 只买到 −81 rFID；要跨过最后 ~85× 的差距必须换**生成式解码器 + 特征空间先验**，而不是继续加码。

---

## 5. 结论与下一步

**结论**：与 FlexTok 的"每步信息量"对齐后，本臂在**完全相同的信息预算**下复现了"PSNR 高、rFID 差 85×"的分裂；瓶颈是**解码器先验**（L1 → 条件均值 → 无纹理），不是比特。该结果也给出了本架构在 224²/IN-100 下"纯 L1 解码器"的定标曲线（527→4,103 bit，rFID 172→91）。

**下一步（按性价比排序，均不需要从头预训练解码器）**：

| # | 方案 | 做法 | 增量成本 | 预期 |
|---|---|---|---|---|
| ① | **REPA（DINOv2-L 特征对齐）** | 解码器中间层 patch 特征对齐冻结 `hf/vit_l`，λ≈1；FlexTok 消融里 23.28→5.98（4×） | 训练 +15%，~2 h | rFID 有望 91→40–60 |
| ② | **VAE-latent 渲染** | 解码器输出改冻结 SD-VAE latent，由冻结 VAE decoder 出图（`--kd_space latent` 已有雏形） | ~1.5 h | rFID 60–100（纹理交给 VAE，但 latent 回归仍平滑） |
| ③ | **RF 解码器（FlexTok-lite）** | 小 DiT（12–16 层）在 32×32×16 latent 上做 rectified flow，token 作条件 | 1–2 天 | 预期 rFID 5–20（生成式先验） |
| ④ | **预训练 SD-Turbo img2img refiner** | 零训练探上限：以当前粗图为条件 1–4 步重绘 | ~1 h | 先量"有先验时能到多少" |

建议先做 **①（REPA）**：最便宜、FlexTok 论文内有直接证据，且我们本地已有 DINOv2-L 权重；若 ① 把 rFID 压到 40 以下，再上 ③ 收尾。

---

## 6. 独立验证（verifier，CPU-only，20/20 PASS）与已披露偏差

- 脚本 `artifacts/code/verify_nested_causal.py`（远程执行，exit 0），小配置 K=8,G=3,T=3,N=16。
- **因果性**：只改组 > t 的码 ⇒ 步 1..t 的 `Y_pix` 逐位相等（步 > t 变化 max|Δ|=0.24）；前缀级：改第 t 组 ⇒ 前缀 1..t-1 逐位相等；确认 1-based 步 t ↔ `Y_pix[:,t-1]`，无 off-by-one。
- **每步信息**：`fsq_codes_per_image = 25 = K·G+1`（本臂 257）；`bits/token = 127.7263`；state_dict strict 往返 OK。
- **梯度**：35 个相关参数反向后梯度全非零，`fsq.up.weight` 三个组列都吃到梯度（STE 掩码未断梯度）。
- **前缀重建**：max|prefix_t − up(q·mask_t)| = 1.19e-7；末前缀 == 全量 FSQ(z_s) 差 0.0。
- **已披露的低风险点（均不影响本臂）**：① 嵌套 + `refiner` 分支会静默丢弃生长 token（本臂 `refiner_layers=0`，未触发）；② `_nested_prefixes` 是 `encode()` 刷新的模块级缓存，外部直接调 `decode()` 会用旧前缀（训练每 iter 走 encode→decode，安全）；③ 嵌套路径 tanh/round 在 bf16 下执行（`FSQ.forward` 是 fp32），训练/评测同为 bf16 ⇒ 一致，但档位边界翻转 ~0.1–0.3% 属口径偏差；④ 嵌套路径绕过 `fsq.quant_mode` 审计开关（本臂未用）。

---

## 7. 复现与产物

```bash
# 训练（4×MUSA，3 ep，259.7 min）
bash /root/v20_224_run_s6nested.sh
# 逐 step rFID（一次前向出 8 档，n=5000，~5 min）
python fast_rfid.py --ckpt $ST/s6nested/ckpt_best.pt \
  --out $ST/eval/s6nested_rfid.json --tag s6nested_full \
  --img_size 224 --num_images 0 --batch_size 64 --amp 1
# 对比图 + 表（FlexTok Table 8 参照）
python plot_nested_vs_flextok.py --json $ST/eval/s6nested_rfid.json \
  --out_png figs/fig_nested_vs_flextok.png
```

- 模型改动：`model_v2_linattn.py`（新增 `fsq_groups` / `quant_prefixes` / `mem_per_step`；`fsq_groups=0` 时旧路径逐位不变；备份 `*.bak_s6nested_20261202`）、`train_linattn.py`（`--fsq_groups`）、`fast_rfid.py`（嵌套 codes/bits 字段）。
- FlexTok 参照数据：arXiv:2502.13967v2 Table 8（rFID/PSNR vs token 数，d18-d28，IN-1k val，256²）与 Table 3（解码器/REPA 消融）。
