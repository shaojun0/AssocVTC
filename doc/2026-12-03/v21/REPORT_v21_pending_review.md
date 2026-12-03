# v2.1 提交说明（待用户审核）— 可外推位置编码 + s9bidir (256,6)

日期：2026-12-03（用户 19:11 留言后开始，20:xx 提交）
作者：lead（远端执行 + 两名独立验证：v21-train 工具链 / v21-verify 对抗审计）
**状态：代码已定稿并在远端 CPU/GPU smoke 通过后，由夜间编排自动起链（见 §7）。**

---

## 0. 用户指令（原文）

> 这次这样改改，编码器和解码器都用可外推的位置编码，看看主流别人都在用啥位置编码，
> 然后 s9bidir 采用 (256,6)。我先下班了，明天看看情况，代码作为 model_v2_1.py 提交上去。
> 我明天审核。

对应交付：`model_v2_1.py`（+ 训练驱动/评测/脚本，见 §3）+ 位置编码调研（`POS_ENC_SURVEY.md`）。

---

## 1. 位置编码调研结论（详见 `v21/POS_ENC_SURVEY.md`，43 KB，带 40+ 篇 URL）

**主流现状（一句话版）**：
- LLM/现代 VLM 的事实标准是 **RoPE**（RoFormer 2021 → Llama 3 / Qwen2）及其长度外推变体
  （PI / NTK / YaRN / LongRoPE）；多模态用 **M-RoPE**（Qwen2-VL 2024：旋转维切成 t/h/w 三段）。
- 视觉 transformer 里 2D 轴向 RoPE 已有生产级先例（RoPE-ViT 2024、EVA-02、ViTAR 2024）；
  另一条主流是**固定 2D sincos**（原版 Transformer / DiT 的 patch token，完全无参数）。
- ALiBi（BLOOM）无参数、可外推，但 1D 距离无法表达 2D 邻接；2D 变体属未经验证的改造。
- 相对位置 bias（T5 分桶 / Swin 2D 表）有"桶饱和"问题，>128 的偏移全同桶。
- Learned 绝对位置（ViT/DINOv2）+ 插值只能"插值"不能"外推"（上限约 2–4×）。
- NoPE 在**双向**注意力下会让模型置换等变（学不到空间结构）⇒ 本架构不能用。
- 迭代步条件：主流是连续 timestep 正弦嵌入（DDPM/DiT），学习表在 T 改变时越界/语义漂移。

**我们的三条约束**（也是选型依据）：
1. condition 行数 33 → 257（(256,6) 布局）；
2. patch 数 N 随分辨率变；
3. 迭代步数 T 16 → 8。
⇒ 原则："**用坐标做位置、且所有位置参数与长度无关**"。

**实现选择（与主流对齐）**：
- 编码器：删掉 learned `pos_embed (1,196,1248)`，每层注意力对 q/k 做 **2D 轴向 RoPE**。
- 解码器：整条序列（condition + query）做 **2D 轴向 RoPE**；此外**保留** `query_base`
  作为 query 的"身份表"（见 §5 偏离说明）。
- 步身份：`step_emb` 从 `(1,T,1,D)` 改成 `(1,max_steps,1,D)` 零初始化表（T 不再绑定形状）。

**head_dim 78/90 的处理**：v2.0 的 head_dim = 1248/16 = **78**、1440/16 = **90**，两者都不是 4 的
倍数（2D RoPE 若"两轴等分"要求 4 | head_dim）。本实现用 **partial RoPE**：每头取
≤ head_dim 的最大 4 的倍数旋转（**78→76 = 38+38 维，每轴 19 对**；**90→88 = 44+44，每轴 22 对**），
余下 2 维不旋转。调研里另给了"非对称分轴（78 = 40+38 全用满）"方案，差异 ~2% 维度，留作消融。

**频率 base = 100（不是 10000）**：14×14 patch 网格 + band 坐标最大 ~30，base=10000 时
后一半频率对（k≥11）在 30 个位置内相位变化 <0.01 rad ≈ 白给维度；base=100 让 19–22 对全部有效
（调研 §3.2/§3.8；RoPE-ViT 用同量级 base）。`--rope_base` 留作 CLI 开关，扫 {32,64,100,256} 是后续消融。

---

## 2. 模型改动（`model_v2_1.py`，自 v2.0 bidir 派生，3123 → ~2810 行）

| 项 | v2.0（bidir） | v2.1 |
|---|---|---|
| 编码器位置 | `pos_embed (1,196,1248)` 可学习 | **2D RoPE**（无参数，partial 76/78 维） |
| 解码器 query 位置 | `query_base + query_pos`（2×196×1440） | `query_base`（身份表）+ **2D RoPE** |
| 解码器 condition 行位置 | `mem_pos (1,33,1440)` 可学习 | **2D RoPE**（band 坐标，行数任意） |
| 迭代步 | `step_emb (1,T,1,1440)` | `step_emb (1,64,1,1440)` 零初始化表（T 可外推） |
| FSQ memory 行布局 | 每 token 48 维码 → 1 行（**33 行**） | 新增 `fsq_layout="token6"`：每个 6 维码 1 行（**257 行**） |
| 代码形态 | 打补丁进 canonical 文件 | **独立文件** `model_v2_1.py`，不覆盖 v2.0 |

**统一坐标口径**（一套坐标，两类 token；`position_coords`）：
- patch token：网格坐标 `(y, x)`；
- 非 patch token（cls / 特殊 token / FSQ 码行）：band 坐标 `(H + i//W_b, i%W_b)`，
  **W_b = 16 是常量**（cfg 字段 `band_width`）⇒ 行坐标只由行下标决定，与 H/W、总行数无关。
  所以 33 行 → 257 行时前 33 行坐标**逐位不变**（干净外推），且 256 个码行 = 16×16 整块。

**`fsq_layout="token6"`（= s9bidir 的 (256,6)）**：
- 码网格/码数/比特与 v2.0 **完全相同**：`down: Linear(1248→48)`，48 = 8 组 × 6 维，
  64,000 码/组 = 15.966 bit，256 码 + z_cls 1 码 = **4,103.2 bit/图**（FlexTok-256 = 4,087 bit）。
- 唯一差别：`up` 的权重按组切片使用 —— 行 `(i,g)` 的嵌入 = `up.weight[:, g*6:(g+1)*6] @ code_{i,g}`
  （组内 6→1248）。因此 **`up(48 维码字) = Σ_g 行嵌入`**（加性分解，实测 max|Δ| = 1.2e-7），
  且 `fsq` 参数形状/数量与 v2.0 完全一样（**不新增参数**）。
- `fsq_flat=1`（s9bidir 口径）：8 步每步都读满 257 行，步间不新增信息 ⇒ 纯迭代对照。
  嵌套口径（`fsq_flat=0`）也支持：第 t 步只披露前 t 组码，未披露码行 = 0。

**参数量（远端 CPU 实测，真尺寸）**：

| 配置 | encoder | decoder | total | memory 行 |
|---|---|---|---|---|
| v2.0 learned, T=16（= v2.0 s2 逐项一致） | 244,429,536 | 228,819,424 | 473,248,960 | 33 |
| v2.1 rope2d, T=16（s2） | 244,184,928 | 228,558,784 | **472,743,712** | 33 |
| v2.1 rope2d + FSQ, T=8, **token6**（s9） | 244,319,766 | 228,558,784 | **472,878,550** | **257** |
| v2.1 rope2d + FSQ, T=8, groups48（对照） | 244,319,766 | 228,558,784 | 472,878,550 | 33 |

⇒ v2.1 比 v2.0 少 50 万参数（三张长度绑定表被算法替代）；token6 与 groups48 **参数完全同形**（可 strict 互换）。

---

## 3. 交付文件（远端 `/root/AssocVTC_tok448/` 与本地 `/home/linaro/dsh/v20_work/v21/` 同 md5）

| 文件 | 作用 |
|---|---|
| **`model_v2_1.py`** | v2.1 模型（用户指定文件名）；含可运行自检 `python3 model_v2_1.py`（tiny CPU，7G 也能跑） |
| `train_linattn_1.py` | v2.1 训练驱动（v2.0 派生）：新增 `--pe_type/--rope_base/--rope_dim/--band_width/--max_steps/--fsq_layout`；ckpt 带 `model_ver="v2.1"` |
| `fast_rfid_1.py` | v2.1 评测（rFID/PSNR 协议与 v2.0 相同；日志/JSON 记录 pe_type/fsq_layout） |
| `v20_224_run_s1_v21.sh` / `s2` / `s9` | 三阶段运行脚本（目录 `$ST/v21_s1|s2|s9`，端口 30601+/30701+/30801+） |
| `preflight_v21.sh` | 静态检查 + 三段 20 步 GPU smoke（含 s2/s9 OOM 的 accum 2→4 兜底），写 `PREFLIGHT_OK_v21` |
| `v20_224_chain_v21.sh` | s1(45ep) → s2(6ep) → s9(3ep) → 三档 rFID → `SUMMARY_v21.md`，写 `DONE_v21/FAILED_v21` |
| `POS_ENC_SURVEY.md` | 位置编码调研（主流方案 + 我们世界的推荐 + 公式 + 失败模式 + 40+ URL） |
| `CONTRACT_v21.md` | 接口冻结（cfg 字段/state_dict 变化/坐标口径/三臂超参/分工） |
| `verify_v21_independent.py`, `regress_v21_vs_v20.py`, `AUDIT_v21.md` | v21-verify 的独立测试/回归/审计报告 |
| `night_v21.sh`（本地） | 夜间总编排：等旧 s9 → rFID → 方差分解 → v21 preflight → 启 v2.1 链 → 每 15 min 记录 |

**（19:30 更新）模型修了 v21-verify 抓到的第二个 bug**：`cfg.band_width` 原先只传给 encoder 没传 decoder
（band_width=16 默认值下无影响，非默认值会静默分叉）⇒ 已修 + 加防回归断言；当前 md5 = `86aa8bf8…`。
三个 v2.1 run 脚本已加**挂死 watchdog**（日志 20 min 不更新 ⇒ kill & 从 ckpt_last 自动 resume）：
旧 v2.0 s9 今晚在 ep2 边界出现过一次 MUSA/MCCL 挂死（GPU 99% 但日志停 15 min），已用同样手段恢复。

**注意：v2.0 的 canonical 文件（`model_v2_linattn.py` / `train_linattn.py`）和旧 run 目录/ckpt
一个字节都没动**——v2.1 是独立文件名，`preflight_v21.sh` 不做换名/备份。⇒ 回滚 = 什么都不用做，
停止 v2.1 链即可（或删 `$ST/v21_*`）。

---

## 4. 验证（为什么敢提交）

本地 + 远端 CPU 双跑，全部 PASS：
1. **RoPE 相对性质**：两 token 坐标同时平移 ⇒ q·k 不变（<1e-6）；旋转保范数；非旋转维原样。
2. **learned 口径与 v2.0 逐位一致**：同权重、同输入，`Y_pix/loss/step_l1` **maxdiff = 0.0**
   （证明"不该动的部分一点没动"；v21-verify 独立复现同样结论）。
3. **可外推（同一份权重）**：编码器 patch 数 16→36；T 2→3；`groups48 ↔ token6` 权重 strict 互换。
4. **token6 行分解**：`Σ_g 行嵌入 == up(48 维码字)`，max|Δ| = 1.2e-7；257 行 memory 前向/反向正常。
5. **梯度**：encoder/decoder/fsq.down/up/step_emb 全部有有限非零梯度。
6. **参数量**：真尺寸实测与公式逐项对齐（见 §2 表）；v2.1 learned 与 v2.0 完全一致。
7. 远端 py3.10 编译 + tiny self-test 通过（MUSA torch 2.11 CPU 路径）。
8. v2.1 三臂 20 步 GPU smoke（由 preflight 在旧 s9 结束后跑）——通过才起链。

---

## 5. 已知偏离 / 局限（诚实清单，明天请重点看这几条）

1. **编码器的 cls + 32 specials 也带 band 坐标旋转**。调研建议"special 不旋转（内容寻址的全局槽位）"。
   我保留统一坐标，理由：(a) 编码器/解码器用同一套坐标，语义一致；(b) (256,6) 的 257 行
   **必须**靠坐标区分，不可能不旋转。代价：special 相对 patch 的相位与 H 有关。
2. **`query_base` (196,1440) 表保留**（调研建议换成 Fourier 坐标 MLP）。所以：
   - "可外推"覆盖 **K/行数**（33→257 ✓）、**N（编码器侧 ✓）**、**T ✓**；
   - 但**解码器 query 数仍写死 196**（分辨率变化需重建/插值该表）。计划中的实验都是 224² ⇒ 不影响。
3. **步身份用学习表 `(1,64,1,D)` 而非连续进度 u=(t+0.5)/T**。形状 T-free，但语义仍是"绝对第几步"；
   s2(T=16)→s9(T=8) 热启动时复用前 8 行（是否最优是后续消融）。
4. **没有多分辨率/多行数/T 随机化训练**。所以"可外推"目前是**结构上**（不报错、不重建参数），
   不是"分布上"（没训练过 448² 或 512 行）。真外推需要随机化训练（调研 §3.1 第 3 条）。
5. `pe_type="sincos2d"` 与 `"learned"` 都实现且能跑，但今晚只跑 `rope2d`（作为兜底/消融保留）。
6. FSQ 的 `up` 复用为组内切片投影是**数学等价**的（加性分解已断言），但没有独立训过
   "per-code 独立投影"的变体。

---

## 6. s9bidir (256,6) 与 v2.0 的对照关系（读结果时注意）

| | v2.0 s9-flat8（旧） | v2.1 s9（今晚） |
|---|---|---|
| 信息量 | 4,103.2 bit/图（256 码 + cls） | **相同**（同 FSQ 码网格） |
| 迭代 | T=8 纯迭代（flat） | 相同（flat） |
| memory | 33 行 × 1248 维（每 token = up(48)） | **257 行 × 1248 维**（每码 = up_g(6)） |
| 位置 | learned `mem_pos (1,33,1440)` | **2D RoPE**（行数任意） |
| 起点 | v2.0 s2（cross 架构 chain） | v2.1 s2（**rope2d**，同 PE） |

⇒ s9-v21 vs s9-flat8 同时差 PE + 布局两项。**要干净分离布局效应**，建议（等 GPU 空）再跑
**s9-v21-groups48**：同一 v21_s2 起点、同一 rope2d，只把 `--fsq_layout` 换回 groups48（3 ep，约 4h）。
脚本只需复制 s9 脚本改 `--fsq_layout groups48 --output_dir v21_s9_g48`，我可以随后补。

---

## 7. 今晚跑的东西 & 明早看哪

**流水线（`night_v21.sh` 自动串起来；日志 `/home/linaro/dsh/v20_work/night_v21.log`）**：
1. 旧 v2.0 s9-flat8 训完（3 ep，~20:30）→ 逐迭代 rFID（8 档，n=5000）
2. 方差分解 s2/s6/s9（给之前的"方差差距"理论问题）
3. `preflight_v21.sh`（3 段 20 步 smoke；s9 token6 若 OOM 自动 accum 4）
4. 启链：**v21_s1 (45ep, T=1) → v21_s2 (6ep, T=16) → v21_s9 (3ep, (256,6) T=8)** → 三档 rFID → `SUMMARY_v21.md`
5. 之后每 15 min 在 `night_v21.log` 记一行进度；`DONE_v21` / `FAILED_v21` 落盘即结束

**明早先看 4 个文件**：
- `/home/linaro/dsh/v20_work/night_v21.log`（一行一段时间线）
- 远端 `$ST/chain_v21_status`、`$ST/v21_s1.log` 的 loss 曲线（对照 v2.0 s1 前几百步是否同量级）
- 远端 `$ST/eval/s9flat8_rfid.json`（v2.0 s9 结果）+ `$ST/eval/decomp_{s2,s6,s9}.md`（方差分解）
- `/home/linaro/dsh/v20_work/v21/AUDIT_v21.md`（独立审计，含未修复问题清单）

**ETA（粗估）**：s1 45ep ≈ 16–21h（T=1 比 s2 快）→ 12-04 傍晚；s2 6ep ≈ 13h → 12-05 早上；
s9 (256,6) 3ep ≈ 8h（257 行 memory ≈ 2× 计算量）→ 12-05 下午。中途崩溃会从 `ckpt_last.pt` 自动续训（≤5 次）。

---

## 8. 明天审核建议的 5 个动作（按性价比排序）

1. `python3 /home/linaro/dsh/v20_work/v21/model_v2_1.py`（tiny 自检，2 分钟，无 GPU 也能跑）。
2. 读 `v21/POS_ENC_SURVEY.md` §3（推荐）与 §3.8（失败模式），对比 §5 的偏离清单——**最需要你拍板的是
   偏离 1（编码器 special 要不要旋转）和偏离 3（步条件要不要改连续进度）**。
3. `diff -u bidir/model_v2_linattn.py v21/model_v2_1.py | head -400` 快速看改动面（主要在
   `RoPE2D`/`position_coords`/`StandardAttention`/`StandardAttentionEncoder`/`BidirectionalLoopDecoder`/FSQ/`SRPhase1LinAttn`）。
4. 拍板 `--rope_base`（现 100）与是否加跑 **groups48-rope2d 对照臂**（§6，约 4h，能干净分离布局效应）。
5. 如果审完要改：v2.1 是独立文件，改完重跑 `preflight_v21.sh` 即可；**当前链自动从 ckpt 续训，
   改代码不会污染已有 ckpt**（ckpt 里存了 cfg）。

---

## 附：为什么"33→257 行不需要重建任何参数"（本次改动的核心因果）

v2.0 的 `mem_pos (1,33,1440)` 是**按行下标索引的可学习表**：行数一变，表就缺行。
v2.1 把"第几行"换成**坐标** `(H+i//16, i%16)`，位置信息由 RoPE 的旋转角度 Δ 提供
（logits 只依赖相对位移），因此：
- 257 行时，前 33 行坐标逐位不变 ⇒ 已学到的"行间相对几何"不失效；
- 新增的 224 行落在 band 的下几行，模型无需任何新参数就能给它们位置；
- `step_emb` 同理（表变长到 64 行，T=8/16 都只是取前几行）。
⇒ 这就是 (256,6) 在 v2.0 里"必须从 0 重训 s2"、在 v2.1 里"能从 s2 热启动"的原因。
