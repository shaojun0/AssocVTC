# v2.0 (224²) s7-REPA：给像素 L1 解码器加 DINOv2-L/14 语义特征先验（λ=0.5，2 ep 微调）

- **实验日期**：2026-12-02 15:44:24 起训（2 ep / 3,802 步，训练 wall **181.8 min**）→ **18:46:42** rc=0 → **18:54:17** 逐 step rFID 完成（n=5,000，一次前向出 8 个嵌套档位；eval 7.6 min）
- **远端机器**：4×MTT S4000 48GB，DDP4（MCCL），torch 2.11 + torch_musa 2.11.4，bf16 训练，`SDPA_BACKEND=math`
- **起点**：s6-nested `ckpt_best.pt`（末步 rFID **91.291** / 4,103 bit / PSNR 22.548）
- **配套产物**：`artifacts/results/s7repa_rfid.json`、`artifacts/logs/s7repa.log`、`artifacts/code/`（`v20_224_run_s7repa.sh`、`model_v2_linattn_s7repa.py`、`train_linattn_s7repa.py`、`repa_loss.py`、`test_repa_unit.py`、`test_teacher_fp32.py`、`verify_repa_causal.py`、`plot_s7_vs_s6_flextok.py`、`s7_hardening_*.patch`）、`artifacts/figs/fig_s7repa_vs_s6_flextok.png`

---

## 0. TL;DR

- **设计**：在 s6-nested 的像素 L1 损失上**加一项 REPA 特征对齐**：解码器像素头前特征 `norm_out(Y_t)`（每步全部 196 个 patch，1440 维）经可训练投影 `1440→1024` 后，与冻结 **DINOv2-L/14** 对同一张图的 patch 特征（16×16→bicubic→14×14=196，1024 维）做 **cosine 对齐**，8 个嵌套步**平权**计入；`L = L1_recon + 0.5 · mean(1 − cos)`。只新增 **1.47M** 参数，从 s6 收敛权重微调 2 ep。
- **主结果（n=5,000）**：末步 **rFID = 80.383 / PSNR = 22.500 dB / L1 = 13.135**（s6：91.291 / 22.548 / 13.017）；step1 **rFID 162.699 / PSNR 18.569**（s6：172.110 / 18.609）。
- **相对 s6**：rFID **−10.9（−12.0%）**，8 档全部改善（逐档 **−9.4 … −13.2**，改善倍率 **1.06× → 1.14×**，比特越高收益越大）；PSNR 只降 **0.040–0.059 dB**（几乎白拿），L1 升 0.06–0.12/255。训练 `repa` 从 **1.007 → 0.501**（−50%）。
- **对 FlexTok**（d18-d28，IN-1k val，256²，Table 8）：同比特下 PSNR 仍高 **+4.80 dB**（22.500 vs 17.70），rFID 差距 **74.4×**（s6 为 84.5×，只从 84.5 收窄到 74.4）。FlexTok 自己的 REPA 消融是 23.28→5.98（**3.89×**），我们实测只有 **1.14×**。
- **结论**：**在确定性 L1 解码器上，REPA 特征先验只值 ~12%，远不能替代生成式解码器**。这与 FlexTok 消融的「乘法顺序」一致：MSE→RF（**1.56×**）是换解码器的大步，RF→+REPA（**5.50×**）才是特征先验的收益；REPA 是**生成式解码器上的放大器**，不是条件均值解码器的解药。本臂把这一判断从「论文间接证据」变成了「同协议同比特的实测数字」。

---

## 1. 设计与口径（与 s6 的差异）

| 项 | s6-nested（基线） | **s7-repa（本臂）** |
|---|---|---|
| 瓶颈 | 33 token × 8 组 × 6 维 FSQ（嵌套前缀） | 同 s6（**逐 key 复用 s6 权重**） |
| 解码器循环 | T=8；步 t 只读前 t 组码 | 同 s6 |
| 重建损失 | 逐步平权像素 L1 | 同 s6 |
| **新增特征损失** | — | **REPA：`0.5 · mean_{t,i}(1 − cos(repa_proj(norm_out(Y_t))_i, DINOv2(x)_i))`** |
| 教师 | — | **DINOv2-L/14**（303.23M，冻结、不存 ckpt、每 rank 一份） |
| 学生侧 | — | 像素头前特征（`decoder.norm_out(last_Y)`，B,8,196,1440）→ `repa_proj`(1440→1024) → L2 归一化 |
| 新增参数 | — | `repa_proj` = 1440×1024+1024 ≈ **1.47M** |
| 训练预算 | 3 ep（5,703 步） | **2 ep（3,802 步）微调**（初始化 = s6 `ckpt_best`） |
| 其他协议 | 224²/p16/K=32、等效 bs64、AdamW 2e-4 cosine + 8% warmup、wd 0.05、clip 1.0、bf16 | 同 s6 |

- **教师细节**：官方 `facebook/dinov2-large`（`model.safetensors` **1,217,522,888 B**，md5 `8f3784daed206ad129df0b98e067e00f`，经 ModelScope 镜像 `AI-ModelScope/dinov2-large` 下载；远端无 HF 直连）。`Dinov2Model` 24 层 / hidden 1024 / patch 14；pos-emb 37×37 → 16×16 用 HF v5 官方 `interpolate_pos_encoding` 语义（verifier 手工复算 **max|Δ|=0**）；224² 输入 ⇒ 16×16=256 patch → bicubic → **14×14=196**，与学生 patch 网格一一对应；去 cls/register token；`@no_grad` 且全部参数 `requires_grad=False`；VRAM 每卡 +1.43G（20.1G → 21.5G）。
- **损失接线**：`decode()` 内 `Y = decoder.last_Y`（B,T,N,1440）→ `norm_out` → `repa_proj` → L2 归一化 `_sf`；教师特征 `_tf` unsqueeze 到 step 维；`_repa = (1 − (_sf·_tf).sum(−1)).mean()`；`res["loss"] += repa_w · _repa`，日志单独记录 `repa` 键。`repa=0` 时旧路径**逐位不变**（单测确认）。
- **训练曲线**：`repa` **1.007（step20）→ ep1 尾段均值 0.600 → ep2 尾段均值 0.530（最后一条日志 0.501）**；末步 L1 `recon` ep1 尾段 0.2416 → ep2 尾段 0.2327（最后一条 0.2174）；梯度范数 ep1 尾段 3.54 → ep2 尾段 1.59（收敛）；skip=0 全程；吞吐 29 img/s（ep1）→ 25 img/s（ep2，长跑节流）。
- **逐 epoch val（5,000 张，末步）**：ep1 **22.21 dB / ssim 0.5791 / l1 0.2381** → ep2 **22.50 dB / ssim 0.5895 / l1 0.2280**（best=ep2，即评测用的 ckpt_best）。
- **与 FlexTok 的口径差异**：① 224²/IN-100 vs 256²/IN-1k；② 末步 257 码 = 4,103.2 bit（FlexTok-256 = 4,087 bit）；③ rFID 协议相同（InceptionV3 pool3 2048d、resize 299、uint8 量化、Fréchet），他们 IN-1k val 全量、我们 5,000 张确定性 val；④ **λ=0.5（FlexTok 用 1.0）**、**对齐全部 8 步**（FlexTok 对齐末层特征）、**微调 2 ep**（非从头训）、教师特征 16²→14² 双三次插值；⑤ 本臂训练用的教师特征在 bf16 autocast 内提取（详见 §6 硬化说明）。

---

## 2. 主结果：每步曲线（n=5,000，评测 = ckpt_best / ep2）

| 步 t | 累计码数 | 比特/图 | **rFID** | PSNR | L1/255 | s6 rFID | ΔrFID | s6 PSNR | ΔPSNR | FlexTok 同比特 rFID* |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 33 | 526.9 | **162.699** | 18.569 | 20.851 | 172.110 | −9.411 | 18.609 | −0.040 | 1.45 |
| 2 | 65 | 1,037.8 | **138.529** | 19.894 | 17.688 | 151.116 | −12.586 | 19.944 | −0.050 | 1.37 |
| 3 | 97 | 1,548.7 | **120.088** | 20.769 | 15.993 | 132.309 | −12.220 | 20.824 | −0.055 | 1.28 |
| 4 | 129 | 2,059.6 | **106.267** | 21.365 | 14.950 | 119.438 | −13.171 | 21.422 | −0.057 | 1.20 |
| 5 | 161 | 2,570.5 | **96.127** | 21.815 | 14.209 | 108.200 | −12.073 | 21.870 | −0.055 | 1.17 |
| 6 | 193 | 3,081.4 | **87.992** | 22.148 | 13.690 | 98.904 | −10.912 | 22.207 | −0.059 | 1.14 |
| 7 | 225 | 3,592.3 | **82.262** | 22.399 | 13.311 | 93.144 | −10.882 | 22.458 | −0.058 | 1.11 |
| 8 | **257** | **4,103.2** | **80.383** | **22.500** | **13.135** | 91.291 | **−10.908** | 22.548 | −0.048 | 1.08 |

\* FlexTok d18-d28（IN-1k val，256²，Table 8）按 15.966 bit/token 在 token 点间线性插值。图：`artifacts/figs/fig_s7repa_vs_s6_flextok.png`（左 rFID、右 PSNR，横轴 log2 比特；蓝 = FlexTok，灰虚线 = s6，红 = s7-repa）。

**同比特 rFID 差距**：112.2× / 101.1× / 93.8× / 88.6× / 82.2× / 77.2× / 74.1× / **74.4×**（s6 为 118.7× … 84.5×）。
**rFID 总变化**：91.291 → **80.383（−10.908，−11.95%）**；PSNR 22.548 → 22.500（**−0.048 dB**）。

**历史臂对照**：

| 臂 | 瓶颈 | 比特/图 | rFID | PSNR |
|---|---|---|---|---|
| s2（无瓶颈） | 39,936 浮点 | ≈639k | 19.742 | 28.058 |
| s3-pix（像素对照） | 7,168 连续值 | 7,168×16* | 36.870 | 26.104 |
| s4-FSQ（16 步） | 33×16 | 526.87 | 177.916 | 18.473 |
| s5-FSQ1（单步） | 33×16 | 526.87 | 179.547 | 18.826 |
| patch-mean | 0 | 0 | 280.523 | 18.448 |
| s6-nested step1 | 33 码 | 526.9 | 172.110 | 18.609 |
| s6-nested step8 | 257 码 | 4,103.2 | 91.291 | 22.548 |
| **s7-repa step1** | 33 码 | 526.9 | **162.699** | 18.569 |
| **s7-repa step8** | **257 码** | **4,103.2** | **80.383** | **22.500** |

\* s3-pix 的比特只计输出侧；s2/s3 的内部载体未压缩，仅作「同一 L1 解码器在更多信息下」的参照。

---

## 3. 逐档解读

1. **8 档全部改善、单调**：`−9.4, −12.6, −12.2, −13.2, −12.1, −10.9, −10.9, −10.9`（rFID）；PSNR 每档只降 0.04–0.06 dB。也就是说 **REPA 用 0.05 dB 的像素代价换了约 12% 的分布距离**，这是「真收益」而非「拿重建换指标」。
2. **收益随比特预算上升**：改善倍率 1.06×（527 bit）→ 1.12–1.14×（2.0–4.1k bit）。低比特档信息瓶颈占主导，特征先验无从发挥；高比特档重建已接近该解码器的条件均值上限，此时特征语义才有边际作用。
3. **PSNR 几乎不变**（22.548 → 22.500）：REPA 只改中间特征的语义方向，不改像素头的回归性质 ⇒ 输出仍是「条件均值」的平滑图，PSNR 依旧高、纹理依旧被平均。这与 s6 的结论（PSNR 与 rFID 脱钩）完全一致。
4. **`repa` 损失从 1.007 降到 0.501（−50%）**，但要注意 **raw cosine 本身有公共方向底**（verifier 实测：常数向量 cos 0.43–0.53 ⇒ 廉价底 L≈0.47–0.57；不同真实图 cos≈0.32）。我们的 0.501 正好落在该底下沿 ⇒ **一半以上的 raw cosine 是「所有图共享的方向」，真正实例级/空间语义的可优化空间被压缩**，这是 1.14× 收益的机制解释，也是下一轮该改进 REPA 的具体位置（见 §5）。
5. **与 s6 的绝对位置**：s7 step1（162.699/18.569）比 s4（177.916/18.473）好、与 s6 step1（172.110/18.609）同构 ⇒ 嵌套结构未变，改动只影响解码器特征而不影响信息预算口径（8 档码数/比特与 s6 逐位相同）。

---

## 4. 为什么 REPA 只值 12%：与 FlexTok 消融的乘法顺序

把 FlexTok 的消融（Table 3，同一 token 结构只换解码器/损失）和我们这次的实测放在一条轴上：

| 步骤 | FlexTok（IN-1k，≈3.5k token 档） | 倍率 | 我们（IN-100，4,103 bit） | 倍率 |
|---|---|---|---|---|
| 条件均值解码器（MSE/L1） | 51.27 | — | **91.291**（s6） | — |
| → 换成生成式解码器（rectified flow） | 32.85 | **1.56×** | 未做 | — |
| → 再加 REPA(DINOv2-L) | **5.98** | **5.50×** | **80.383**（s7） | **1.14×** |

- **REPA 是「乘在生成式解码器上」的因子**：FlexTok 的 5.5× 发生在 RF 解码器已经把输出从「条件均值」变成「随机纹理采样」之后；此时中间特征越接近 DINOv2 语义，采样出的纹理就越像真实图像。我们的像素头是确定性 L1 回归，**输出分布本身没有纹理自由度**，特征再语义化也无法恢复高频统计 ⇒ 只能小幅移动 rFID。
- **反过来说明我们的诊断是对的**：s6 已证明「比特不是瓶颈」，本臂进一步证明「单独的特征先验也不是瓶颈」——**生成式解码器才是**。三者叠加起来，本架构在 224²/IN-100 下的定标就完整了：527→4,103 bit 只买到 −81 rFID（s6）；再加 REPA 只再买到 −11（s7）；而 FlexTok 的 RF 解码器一步就买到 ~18（1.56×）且 REPA 在其上再乘 5.5×。**结论：下一步必须上 RF/DiT 解码器（FlexTok-lite），继续在 L1 解码器上换特征先验/损失项的边际收益 < 15%。**
- **可改进的 REPA 变体（本臂未做，供下一轮参考）**：① 特征**白化/去公共方向**（对 teacher/student 特征做 batch 内去均值 + PCA 白化，直接针对 raw cosine 公共方向底 0.47–0.57）；② λ=1.0（FlexTok 原值，本臂为保重建取 0.5）；③ 只对齐中间层而非末层 `norm_out`；④ 对 8 步做加权（末步权重更高，因为末步决定 rFID）。预期上限有限（估计 1.2–1.4×），不足以弥补 74× 的差距。

---

## 5. 结论与下一步

**结论**：从 s6 收敛权重微调 2 ep、加 REPA(DINOv2-L/14, λ=0.5, 逐 step cosine, 全部 8 档对齐)，**末步 rFID 91.291 → 80.383（−11.9%），PSNR 只降 0.048 dB，8 档全部改善且收益随比特上升（1.06×→1.14×）**；但相对 FlexTok 同比特仍有 **74.4×** 的 rFID 差距。REPA 单独作为「特征先验」在确定性 L1 解码器上收益约 12%，与 FlexTok 在自己 RF 解码器上 3.9× 的 REPA 增益形成鲜明对照 ⇒ **瓶颈是解码器的生成式建模（输出分布），不是特征语义**。本臂为该判断提供了同协议、同比特、同 val 的实测证据，同时给出本架构「L1 解码器 + 一切特征先验」路线的收益上界。

**下一步（按性价比排序，均不需要从头预训练大解码器）**：

| # | 方案 | 做法 | 增量成本 | 预期 rFID |
|---|---|---|---|---|
| ① | **RF/DiT 解码器（FlexTok-lite）** | 12–16 层小 DiT，在 FSQ 码条件上做 rectified flow（或对 32×32×16 latent 做 RF 再解 pixel）；复用现有 encoder/码本 | ~1–2 天 | **5–25**（唯一能跨量级的路径）|
| ② | **REPA 白化变体** | 去公共方向 + λ=1.0 + 中间层对齐，接在本臂代码上（改动 ~50 行） | ~2 h | 70–80（有限）|
| ③ | **冻结 SD-Turbo img2img refiner** | 零训练探上限：以 s7 粗图为条件 1–4 步重绘，量「有强先验时能到多少」 | ~1 h | 20–50（探针，非最终）|
| ④ | **VAE-latent 渲染** | 解码器输出改冻结 SD-VAE latent 再由 VAE decoder 出图 | ~1.5 h | 60–100 |

**建议**：① 为主攻（预期跨量级），② 作为廉价补充（先做也能验证「公共方向」假设），③ 只作上限探针。本报告已把 ② 的动机（raw cosine 公共方向底）量化，可直接开工。

---

## 6. 独立验证（verifier，CPU-only，20 PASS / 0 FAIL / 2 WARN）与已披露偏差

脚本 `artifacts/code/verify_repa_causal.py`（远程执行，exit 0；不触碰 GPU、不改训练代码）。**结论：可信**——教师正确且冻结、`L_repa` 数学精确、梯度/ckpt/eval 路径均符合设计。

- **教师身份**：构建后 **303.23M**（pos-emb 37²→16² 裁掉 1.14M，原版 304.37M）；patch=14/hidden=1024/24 层；前向 (2,196,1024) fp32、两次完全相同、`requires_grad=False`；手工 pos 插值与 HF v5 官方 `interpolate_pos_encoding` **max|Δ|=0**。
- **语义**：**真实 ImageNet 图** cos(同图+0.25 噪声)=**0.8145** vs cos(异图)=**0.1496**（**5.45×**，去均值后 6.46×）⇒ 特征确实携带实例级语义。合成平滑随机场上该判据不成立（OOD 退化，0.54<0.64），**非教师 bug**。
- **损失数学**：Δloss = **0.5080399** == 0.5×repa（|Δ|=0）；手工 `mean(1−cos)`=1.01607978 与日志 `repa` 键**逐位相等**；T=1 用自身投影(detach)当教师 repa=1.1e-8；网格不匹配正确 `AssertionError`。
- **梯度**：`repa_proj.grad_sum=10.15`、decoder 29 个张量 grad_sum=78.4；教师参数**无梯度**。
- **ckpt（step300，1.93GB）**：310 keys / 483.15M，与教师 key 交集 **∅**；`repa_proj.weight=(1024,1440)`+bias；cfg `repa=1` / `repa_weight=0.5` / `repa_dim=1024`。
- **eval 路径**：按 ckpt cfg 重建（strict=False）**0 missing / 0 unexpected**；不带 `repa_feat` 前向正常（fast_rfid 渲染不受影响）；无 repa 源 ckpt 仅缺 `repa_proj.*`（与 `init_from` 容忍规则一致）。
- **DDP**：教师 per-rank 独立、冻结、不需要梯度同步；不进 ckpt。
- **INFO（设计权衡）**：raw cosine 有公共方向底（不同真实图 cos≈0.32；常数向量 cos 0.43–0.53 ⇒ 存在 L≈0.47–0.57 的「廉价底」），REPA 原始设计同此；本臂实测 repa 降到 **0.501**（落在该底下沿），说明特征对齐**大半**在消除「所有图共享的方向」，实例级语义的可优化空间被压缩——这正是本臂收益只有 1.14× 的机制解释（§3/§4）。
- **硬化补丁（训练结束后应用，已独立验证，不影响本报告数字）**：本臂运行时用的是「未硬化」代码，差分为 4 处、约 15 行（`artifacts/code/s7_hardening_model.patch` + `s7_hardening_repa.patch`）：① `--repa`+`--token_ce` 同开改为显式 `RuntimeError`；② 教师前向 `torch.autocast(enabled=False)` 强制 fp32；③ `build_teacher` 补 `t.eval()`；④ REPA 通道数补显式 assert。硬化后：本地/远端 CPU 单测 **6/6 通过**（新增 [5] token_ce+repa 报错、[6] 通道不符 assert）；真实 DINOv2-L 权重上**外层 bf16 autocast 下教师输出仍是 fp32，与无 autocast 前向 max|Δ|=0.000e+00**、`teacher.training=False`。本臂实际训练用的是 bf16 教师特征（口径偏差，见 §1）。
- **本臂的其它实现偏差（s6 已披露，沿用）**：嵌套组是同一 48 维投影的**前缀**而非残差 RVQ；z_cls 多一个 16-bit 常驻码（257 vs 256）；嵌套 tanh/round 在 bf16（FSQ.forward 为 fp32）；训练/评测同为 bf16 ⇒ 档位边界翻转 ~0.1–0.3%。

---

## 7. 复现与产物

```bash
# 训练（4×MUSA，2 ep 微调，181.8 min；init = s6 ckpt_best）
bash /root/v20_224_run_s7repa.sh
# 逐 step rFID（一次前向出 8 档，n=5000，7.6 min）
python fast_rfid.py --ckpt $ST/s7repa/ckpt_best.pt \
  --out $ST/eval/s7repa_rfid.json --tag s7repa_full \
  --img_size 224 --num_images 0 --render pixel --batch_size 64 --amp 1
# 对比图 + 表（s6 + FlexTok Table 8 参照）
python plot_s7_vs_s6_flextok.py --json $ST/eval/s7repa_rfid.json \
  --ref $ST/eval/s6nested_rfid.json --out_png figs/fig_s7repa_vs_s6_flextok.png
```

- 模型改动：`model_v2_linattn.py`（`repa/repa_weight/repa_dim`、`repa_proj`、`decode(repa_feat=)`；`repa=0` 时旧路径逐位不变；md5 `da80a8da6ca207f4c64f2a615293e6df`）、`repa_loss.py`（新文件，教师加载 + 特征提取；md5 `c0776f38c448f07c747df84ec35280e6`）、`train_linattn.py`（`--repa*` 参数、教师构建、损失接线）；`fast_rfid.py` 无改动。
- 训练备份：`model_v2_linattn.py.bak_s7repa_20261202`、`train_linattn.py.bak_s7repa_20261202`、`*.bak_pre_harden`。
- 教师权重：`/root/autodl-tmp/hf/dinov2-large/{config.json, model.safetensors}`（后者 1,217,522,888 B，md5 `8f3784daed206ad129df0b98e067e00f`；config md5 `d2e8fb611cf213506305d7d3ab7bb0bc`）。
- 数据口径：IN-100（121,689 train / 5,000 确定性 val），224²，patch16。
