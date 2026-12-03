# 位置编码方案技术调研：面向可变长两阶段图像 Tokenizer

> 目标模型：encoder = ViT（d=1248, 13 层, 16 头, patch16, 224→196 token, head_dim=78）；stage-2 = 双向 loop decoder（d=1440, 9 层, 16 头, head_dim=90, 单序列 `[1+K condition; N query]`, 无 causal mask、无 cross-attn, 迭代 T=8）。
> 新需求：(a) condition 行数 33→257（256 个 6-dim code + 1 cls）；(b) patch 数随分辨率变化；(c) 迭代步数 T 16→8。
> 本文所有具体论文结论均附本次实际抓取/检索过的 URL；无法核实的条目集中在 §6 标注。

## 0. 结论先行（TL;DR）

1. **统一原则：用"坐标"而不是"序号"做位置，且所有位置参数与长度无关。** 三条变化轴（condition 行数、patch 数、T）都应该表现为坐标范围变化，而不是 embedding 表变大。
2. **Encoder：删掉 learned `pos_embed (1,196,1248)`，对 patch token 的 q/k 施加 2D axial RoPE。** head_dim=78 用**非对称分轴**：x 轴 20 个频率（40 维）、y 轴 19 个频率（38 维），78 维全部用上。cls 与 32 个 special token 不旋转（它们是定长、内容寻址的全局槽位）。
3. **Decoder：整条序列（condition + query）都加 2D axial RoPE。** head_dim=90 → x 轴 23 个频率（46 维）、y 轴 22 个频率（44 维）。query 坐标 = 图像网格 `(y=i//W, x=i%W)`；condition 行 i 放在图像下方的延续带 `(y=H+i//16, x=i%16)`。
4. **query 的"绝对身份"用一个坐标 MLP 提供**（Fourier 特征 of 归一化 (x,y) → 1440），替代 `query_base + query_pos (2×196×1440)`；condition 行用 type embedding 替代 `mem_pos (1,33,1440)`。理由：RoPE 只给相对几何，像素 L1 监督下 query 需要绝对位置；坐标 MLP 是坐标的连续函数，天然可外推，而 196 行表不行。
5. **步数条件：删掉 `step_emb (1,T,1,1440)` 表，改成连续进度 u=(t+0.5)/T 的 Fourier 特征 + 2 层 MLP（末层零初始化）**，只加到 condition 行。T=8/16/32 都落在同一连续函数上；学习表在 T 改变时直接越界。
6. **head_dim 78/90 不是障碍**：二者都是偶数 → 各有 39/45 个旋转对；只要不强行"两轴等分"就不需要 `4 | head_dim`。若坚持等分，则退化为 76/88 维旋转 + 2 维不旋转。
7. **兜底方案**（若双向 + RoPE 训练不稳）：decoder 改用 2D Manhattan ALiBi（16 条几何斜率，无参数、无 head_dim 约束）或 T5 式 2D 分桶 bias；代价是丢掉旋转的 2D 几何、且长程分辨率较弱。
8. **训练时必须随机化** N、condition 行数、T（例如 N∈{196,400,784}、行数∈{33,257}、T∈[4,16]），否则再好的外推方案也只是"训练分布内插值"。
9. **预期收益**：删除约 87 万位置参数（§1），位置模块从"三张表"变成"一次 sin/cos + 两个小 MLP"。
10. **主要风险**：base 频率选错（太大→局部相位分辨率差，太小→远距离相位混叠）；band 布局 W_b 在训练/推理间不一致；query 坐标若按 W,H 归一化，分辨率变化时语义会漂移，必须多分辨率训练。

## 1. 约束与几何：为什么 head_dim 78/90 很尴尬

| 量 | Encoder | Decoder |
|---|---|---|
| d_model | 1248 | 1440 |
| heads | 16 | 16 |
| head_dim | **78 = 2·3·13** | **90 = 2·3²·5** |
| 旋转对数 head_dim/2 | 39（奇数） | 45（奇数） |
| 2D 等分要求 `head_dim % 4 == 0` | 78 mod 4 = **2** ✗ | 90 mod 4 = **2** ✗ |

- 1D RoPE 只要求 head_dim 为偶数：78/90 都能做（39/45 对）。
- 2D axial RoPE 若要求"x、y 各占一半维度"，则需要 head_dim/4 为整数，即 `4 | head_dim`；78/90 都不满足，78/4=19.5、90/4=22.5。
- **解法不是砍维度，而是允许两轴频率数不等**：x 取 `ceil(head_dim/4)` 对、y 取 `floor(head_dim/4)` 对。78 → 20+19 对（40+38 维）；90 → 23+22 对（46+44 维）。全部维度参与旋转，没有余数。
- 现有位置参数的算术规模（供迁移时核对）：`pos_embed` 196×1248 = 244,608；`query_base`+`query_pos` 2×196×1440 = 564,480；`mem_pos` 33×1440 = 47,520；`step_emb` 8×1440 = 11,520；合计 **868,128**。

## 2. 主流方案综述
### 2.0 总表

| 方案 | 机制（1 句） | 可外推到 | 长度相关可学参数 | 额外成本 | 代表工作（年） |
|---|---|---|---|---|---|
| 1D RoPE | 对 q/k 成对做角度 `θ_j·n` 的 2D 旋转，logits 只依赖 `Δn` | 序号无上界；**无缩放时**超出训练长度会退化 | 无 | O(N·d)，每 forward 一次 sin/cos | [RoFormer 2021](https://arxiv.org/abs/2104.09864)；[Llama 3 2024](https://arxiv.org/abs/2407.21783)；[Qwen2 2024](https://arxiv.org/abs/2407.10671) |
| RoPE 缩放变体 | 改 base / 线性压缩位置 / NTK 分频 / YaRN 温度 / 只转部分维度 | 约 2–32× 训练长度（多数需少量微调） | 无（只有超参） | 同 RoPE | [PI 2023](https://arxiv.org/abs/2306.15595)；[Code Llama 2023](https://arxiv.org/abs/2308.12950)；[YaRN 2023](https://arxiv.org/abs/2309.00071)；[LongRoPE 2024](https://arxiv.org/abs/2402.13753)；[xPos 2022](https://arxiv.org/abs/2212.10554)；[GPT-NeoX 2022](https://arxiv.org/abs/2204.06745) |
| 2D axial RoPE | head_dim 分给 x/y 两轴，各自 1D RoPE；logits 依赖 `(Δx,Δy)` | 分辨率 / 2D 网格尺寸 | 无 | 同 1D | [RoPE-ViT 2024](https://arxiv.org/abs/2403.13298)；[EVA-02 2023](https://arxiv.org/abs/2303.11331)；[Qwen2-VL 2024](https://arxiv.org/abs/2409.12191) |
| M-RoPE | 旋转维切成 t/h/w 三段，各用各自的 position id | 图像/视频 token 数与多模态混排 | 无 | 同 RoPE | [Qwen2-VL 2024](https://arxiv.org/abs/2409.12191) |
| ALiBi | logits 加 `-m_h·d(i,j)`（d 为距离），每头斜率取几何序列 | 有限（~2×，长程退化） | 无 | O(N²) 加法（可融合） | [ALiBi 2021](https://arxiv.org/abs/2108.12409)；[BLOOM 2022](https://arxiv.org/abs/2211.05100) |
| T5 rel bias | 每层每头一个标量 bias，32 个对数桶，偏移 >128 全同桶 | 桶范围内（128） | 32×heads/层（层间共享） | O(N²) gather | [T5 2019](https://arxiv.org/abs/1910.10683) |
| Swin 2D rel bias | 窗口内 2D 相对偏移查表 `(2M-1)²` | 窗口内（M=7 → 13×13） | `(2M-1)²×heads`/层 | O(M⁴) 查表 | [Swin 2021](https://arxiv.org/abs/2103.14030) |
| SwinV2 Log-CPB | 小 MLP 吃 log 间距的相对坐标 → bias | 窗口/分辨率可变 | MLP 权重（与长度无关） | 小 MLP | [Swin V2 2021](https://arxiv.org/abs/2111.09883) |
| Learned APE + 插值 | 每位置一个向量；换分辨率做 2D 双三次插值 | 约 2–4×（插值，不是外推） | N×d（随长度线性） | O(N·d) 参数 | [ViT 2020](https://arxiv.org/abs/2010.11929)；[FlexiViT 2022](https://arxiv.org/abs/2212.08013)；[ViTAR 2024](https://arxiv.org/abs/2403.18361) |
| 固定 2D sincos | `[sin/cos(ω·x) ; sin/cos(ω·y)]` 拼接，频率固定 | 任意坐标（无需训练） | 无 | O(N·d) 计算 | [Transformer 2017](https://arxiv.org/abs/1706.03762)；[MAE 2021 代码](https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py)；[DiT 2022](https://arxiv.org/abs/2212.09748) |
| NoPE | 完全不加位置 | causal LM 的序列长度 | 无 | 0 | [Haviv 2022](https://arxiv.org/abs/2203.16634)；[Kazemnejad 2023](https://arxiv.org/abs/2305.19466) |
| Step 条件 | 正弦 t / UT 的 (position,time) 正弦和 / 学习表 | 连续 t 可外推；**学习表不可** | 表 T×d | 小 | [DDPM 2020](https://arxiv.org/abs/2006.11239)；[DiT 2022](https://arxiv.org/abs/2212.09748)；[Universal Transformer 2018](https://arxiv.org/abs/1807.03819) |
### 2.1 1D RoPE 及其变体（LLM 主流）

**机制**：把 q/k 的相邻两维视为复数，按位置 n 旋转角度 `θ_j·n`；注意力 logits 只依赖相对位移 `(n-m)`，因此天然是"相对位置"编码，且不引入任何参数（[RoFormer, 2021](https://arxiv.org/abs/2104.09864)）。Llama 3 全系使用 RoPE，base θ=500,000 以支持长上下文（[Llama 3, 2024](https://arxiv.org/abs/2407.21783) 原文："we increase the RoPE base frequency hyperparameter to 500,000"）；Qwen2 的官方 config 为 `rope_theta = 1000000.0`（[Qwen2 2024](https://arxiv.org/abs/2407.10671)，[config](https://huggingface.co/Qwen/Qwen2-7B/blob/main/config.json)）。

**变体**（都在改"位置→角度"的映射，不改旋转本身）：
- **base 放大**：θ 10,000→500k/1M。Llama 3 用 θ=500k；Code Llama 把 θ 从 10,000 提到 1,000,000 做长上下文微调（[2308.12950](https://arxiv.org/abs/2308.12950)）。
- **Position Interpolation**：位置线性压缩回训练窗口 `n'=n·L_train/L`；PI 报告 LLaMA 可扩到 32768、≤1000 步（[2306.15595](https://arxiv.org/abs/2306.15595)）。
- **NTK-aware / NTK-by-parts**：按频率分组，低频插值、高频不动；YaRN 报告省 10× token、2.5× 步数（[2309.00071](https://arxiv.org/abs/2309.00071)）。
- **YaRN 温度**：softmax 前乘 `sqrt(1/t)`，`sqrt(1/t)=0.1·ln(s)+1`，s 为扩展倍数（同上，式(15)）。
- **xPos**：旋转矩阵上加指数衰减 + blockwise causal attention（[2212.10554](https://arxiv.org/abs/2212.10554)）；**LongRoPE** 用非均匀插值扩到 2M（[2402.13753](https://arxiv.org/abs/2402.13753)）。
- **partial RoPE**：只转部分维度，GPT-NeoX 只转前 **25%**（[2204.06745](https://arxiv.org/abs/2204.06745)）；Qwen2-VL 的 M-RoPE 在 128 维里只转 64 维（详见 §2.2）。

**能外推到哪**：位置序号本身无上界，但**没有缩放时，超过训练长度性能会下降**。YaRN 摘要直接说 RoPE 模型"fail to generalize past the sequence length they were trained on"；Kazemnejad 等的系统实验也把 RoPE 列为长度泛化不佳的方法之一（[2305.19466](https://arxiv.org/abs/2305.19466)）。所以"RoPE 天生可外推"是误解：**可外推的是相对性带来的结构，不是数值范围**。

**成本**：每个 token 每层 O(d) 旋转；cos/sin 只依赖坐标和频率，可全层共享。**无长度相关参数**——这正是我们想要的。
### 2.2 2D / axial RoPE 与 M-RoPE（视觉与 VLM）

**2D axial RoPE**：把 head_dim 劈成两半，一半用 x 坐标旋转、一半用 y 坐标旋转。RoPE-ViT 给出的形式是 `R(n,2t)=e^{iθ_t p_x}`、`R(n,2t+1)=e^{iθ_t p_y}`，频率 `θ_t = 100^{-t/(d_head/4)}`，`t∈{0..d_head/4}`（[RoPE-ViT, 2024](https://arxiv.org/abs/2403.13298) 式(12)(13)）。注意两点：(i) 视觉里 base 常用 100 而不是 10000；(ii) 每轴频率数只有 head/4，**这正是 4 | head_dim 约束的来源**。该文还提出 RoPE-Mixed：把两轴频率设为可学习参数，以处理对角方向；实验显示 2D RoPE 在推理分辨率升高时"maintaining precision while increasing image resolution"。

**EVA-02** 在 ViT 里用 2D RoPE 注入位置，并明确"不增加参数和 FLOPs"（[2303.11331](https://arxiv.org/abs/2303.11331)）。**Qwen2-VL** 进一步：ViT 端"removing the original absolute position embeddings and introducing 2D-RoPE"以支持任意分辨率（[2409.12191](https://arxiv.org/abs/2409.12191)）。

**M-RoPE**：把旋转维解构成 temporal/height/width 三段，各段用各自的 position id；文本输入三段 id 相同 → 退化为 1D RoPE；图像 token 的 temporal id 恒定、h/w 按网格递增；视频 temporal 逐帧递增。原文强调这不仅建模 3D 空间，还"reduces the value of position IDs for images and videos, enabling the model to extrapolate to longer sequences during inference"（[2409.12191](https://arxiv.org/abs/2409.12191)）。

**实现细节（已核实）**：HF transformers 的 Qwen2-VL 实现里 `mrope_section` 默认 `[16, 24, 24]`，三段相加 = 64，而 head_dim = 128（[modeling_qwen2_vl.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py)）。也就是说 **M-RoPE 实际上是"三段 partial RoPE"，只转一半维度**。这对我们是个重要提示：partial 并不损害效果，反而常见。

**对我们的问题**：M-RoPE 的三段拆分没有硬性整除约束（Qwen2-VL 用 `[16,24,24]`，只覆盖 128 维中的 64 维，各段宽度是约定而非推导）；但它的第三段语义是时间，而我们的"第三维"是 condition 行数。**不要照搬 M-RoPE**，用 2D axial 即可。
### 2.3 ALiBi（BLOOM / MosaicML）

**机制**：不加任何位置向量，直接在注意力 logits 上加 `-m_h·(i-j)`（j≤i，causal）。每个头一个固定斜率 `m_h`，取几何序列；8 头时为 `1/2, 1/4, ..., 1/256`，n 头时从 `2^{-8/n}` 开始、公比相同（[ALiBi, 2021](https://arxiv.org/abs/2108.12409) 式(1) 及 §3）。**没有任何可学参数**。

**为什么能外推**：bias 是距离的线性函数，训练时只见过 1024，测试 2048 时函数形式不变，只是数值变大；论文报告 1.3B 模型在 1024 上训练、2048 上仍达到"在 2048 上训练的 sincos 模型"的困惑度，且训练快 11%、省显存 11%。

**生产使用**：BLOOM 176B 采用 ALiBi，并报告"不仅外推，还在原长度上带来更平滑的训练和更好的下游性能"（[BLOOM, 2022](https://arxiv.org/abs/2211.05100)）。MosaicML 的 MPT 系列据其公开材料也使用 ALiBi，但本次抓取 HF 页面返回 401，**未逐字核实**（见 §6）。

**已知弱点**（都能找到出处）：
- **长程能力被 recency bias 削弱**：xPos 论文报告 ALiBi 的困惑度比 RoPE 高约 0.2–0.3，原因是"absence of long-term dependency"（[2212.10554](https://arxiv.org/abs/2212.10554)）。
- **外推有限**：YaRN 说"some methods such as ALiBi are able to do limited generalization, none are able to generalize to sequences significantly longer than their pre-trained length"（[2309.00071](https://arxiv.org/abs/2309.00071)）。
- **只有 1D 距离**：i-j 是线性序号，不是 2D 距离；同一行相邻与跨行相邻在 bias 上不可区分。视觉里必须自己改成 `-m_h(|Δy|+|Δx|)`（Manhattan）或欧氏距离——这是**我们的改造，不是原文结论**。
- **加法 bias 会饱和**：距离很大时 bias 线性增长，softmax 被最近 token 支配，远距离 key 的权重被压到数值下溢。
- 原论文是 causal LM；我们的 decoder 是双向的，需要对称版本 `-m_h|i-j|`（同样是改造）。
### 2.4 T5 相对位置 bias、Swin 2D 相对 bias、SwinV2 Log-CPB

**T5**：每层每头一个标量 bias，查表加到 logits；表大小 **32**，桶宽按对数增长，偏移超过 **128** 后所有相对位置共用同一个桶；参数在层间共享（[T5, 2019](https://arxiv.org/abs/1910.10683) §2.1）。原文自己指出"a given layer is insensitive to relative position beyond 128 tokens"——这就是**桶饱和**：超过 128 后模型分不清 129 和 1000。成本 O(N²) 的查表加法，参数量 32×heads。

**Swin**：窗口内 2D 相对偏移 `(Δy,Δx) ∈ [-(M-1), M-1]²`，参数化为 `B̂ ∈ R^{(2M-1)×(2M-1)}`，每个头一份；M=7 时是 13×13=169 个标量/头/层。相对位置在窗口外无法表示；换窗口大小时用双三次插值初始化（[Swin, 2021](https://arxiv.org/abs/2103.14030) §3.2）。RoPE-ViT 指出这种做法在更大分辨率下"zero-padding ... same as not using position embedding"（[2403.13298](https://arxiv.org/abs/2403.13298)）。

**SwinV2 Log-CPB**：用一个小 MLP 吃"对数间距的相对坐标"直接回归 bias，因此对任意窗口大小/坐标范围都能算，权重与长度无关；论文明确说双三次插值是"ad-hoc and usually sub-optimal"，Log-CPB 才能"freely transfer across window sizes"（[Swin V2, 2021](https://arxiv.org/abs/2111.09883) §3.3）。**这是"相对 bias 也能外推"的最好范例**，思路可直接借到我们的 decoder：把"表"换成"坐标的连续函数"。

**对我们的含义**：T5/Swin 式的表在 257 行 condition + 变长 patch 下会饱和或需要重排；若要用，必须 Log-CPB 化（坐标 → MLP → bias），否则就是又一张长度相关表。
### 2.5 Learned 绝对位置 + 插值（ViT / MAE / DINOv2）

**机制**：每个位置一个可学向量，`pos_embed ∈ R^{N×d}`；换分辨率时对 `(H,W)` 网格做 2D 双三次插值。

**什么时候 work**：ViT 原文："The Vision Transformer can handle arbitrary sequence lengths ... however, the pre-trained position embeddings may no longer be meaningful. We therefore perform 2D interpolation of the pre-trained position embeddings, according to their location in the original image."（[ViT, 2020](https://arxiv.org/abs/2010.11929)）注意措辞是"可能不再有意义"，不是"能外推"。

- **插值 = 内插**：目标网格落在训练网格范围内时最可靠；ViT 的 224→384（约 1.7× 边长）是典型成功区间。
- **2–4× 之后退化**：网格点变稀疏，插值出来的向量不再对应真实位置；同时参数随 N 线性增长（196×1248=244k），无法支持 N=784/1024。
- **改进训练策略**：FlexiViT 在训练时随机化 patch size，一套权重适配多 patch size（[2212.08013](https://arxiv.org/abs/2212.08013)）；ViTAR 的 Fuzzy PE 在训练时给坐标加 `[-0.5,0.5]` 的均匀抖动、在可学 PE 网格上 `grid_sample`，推理时用精确坐标并对新分辨率插值，从而在 1120×1120 / 4032×4032 上保持精度（[2403.18361](https://arxiv.org/abs/2403.18361) §3.3）。
- **与 RoPE 的组合效应**：RoPE-ViT 的消融显示 `RoPE+APE` 在插值（res<224）上几乎翻倍提升，但在外推（res>224）上会削弱 RoPE 的增益（[2403.13298](https://arxiv.org/abs/2403.13298) §4.4）。
- **MAE 实际用的是固定 2D sincos**，不是可学表（[MAE 代码](https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py) 的 `get_2d_sincos_pos_embed`）；DINOv2 沿用 ViT 的可学 pos embed，并在高分辨率下游任务里插值。

**结论**：可学 APE 是"精度高、外推差"的代表；适合作为**绝对位置的补充**，不适合作为唯一的长度机制。
### 2.6 固定 2D sincos（原始 Transformer / diffusion patch token）

**机制**：不学习，直接由坐标算：
```
PE(x,y,2k)=sin(ω_k·x), PE(x,y,2k+1)=cos(ω_k·x)            # 前 d/2 维
PE(x,y,d/2+2k)=sin(ω_k·y), PE(x,y,d/2+2k+1)=cos(ω_k·y)    # 后 d/2 维
ω_k = 10000^{-2k/(d/2)}
```
MAE 的实现就是"一半维度编码 h、一半编码 w"（[代码](https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py)）。DiT 对 patch token 用"standard ViT frequency-based positional embeddings (the sine-cosine version)"（[DiT, 2022](https://arxiv.org/abs/2212.09748) §2）。

**优点**：零参数、任意坐标可算、无需插值。**缺点**：这是**加法**编码，不是相对编码；坐标很大时高频维相位混叠、低频维几乎不变，注意力不会自然获得"距离越远越弱"的先验；在语言建模的对照里通常不如相对方案（T5 明确选择了 relative bias 而非 sincos/learned，见 [1910.10683](https://arxiv.org/abs/1910.10683) §2.1）。它适合**固定分辨率**的 diffusion/MAE，不适合"长度要变"的场景。
> 备注：任务描述里的 "ViT-5D" 未能检索到对应论文，疑为笔误（见 §6）。
### 2.7 NoPE 与 relative-vs-absolute 的实证结论

- **NoPE（无位置编码）**：Haviv 等发现 causal LM 完全不加位置编码仍有竞争力，并推测"causal attention enables the model to infer the number of predecessors"，从而隐式获得绝对位置（[2203.16634](https://arxiv.org/abs/2203.16634)）。
- **NoPE 在长度泛化上最好**：Kazemnejad 等系统比较 APE / T5 relative / ALiBi / Rotary / NoPE，结论是"ALiBi, Rotary, and APE are not well suited for length generalization in downstream tasks"，而"NoPE outperforms other explicit positional encoding methods"（[2305.19466](https://arxiv.org/abs/2305.19466)）。
- **关键限定**：这些结论都建立在 **causal decoder-only** 上，NoPE 依赖 causal mask 打破置换对称。**我们的 decoder 是双向、无 causal mask**，若完全不加位置，注意力对 token 置换等变，模型无法区分 patch 的空间位置——**NoPE 不可用于我们的 decoder**（这一点是本文的推理，不是某篇论文的结论）。
- **relative vs absolute**：Shaw 等报告相对位置比绝对位置在 WMT 上 +1.3 BLEU，且"combining relative and absolute position representations yields no further improvement"（[1803.02155](https://arxiv.org/abs/1803.02155)）。但视觉里的结论更微妙：RoPE-ViT 显示绝对 APE 对插值有益、对外推有害（见 §2.5）。

**可迁移的经验**：相对机制负责"外推"，绝对机制负责"精度/插值"；二者不是二选一，最佳实践是**相对为主 + 绝对为辅**。
### 2.8 迭代步/时间步条件（step / timestep conditioning）

**(a) 正弦 timestep（DDPM）**：扩散时间 t 用 Transformer 正弦位置编码，加进每个 residual block（[DDPM, 2020](https://arxiv.org/abs/2006.11239) §4："Parameters are shared across time, which is specified to the network using the Transformer sinusoidal position embedding"）。因为是 sin/cos 的连续函数，t 可以取任意整数，甚至插值到训练时没见过的 t。

**(b) DiT 的 AdaLN / AdaLN-Zero**：把 t 和 class 的 embedding 相加后回归 `γ, β`（adaLN），或再回归 gate 并零初始化（adaLN-Zero）；论文比较 in-context / cross-attention / adaLN 三种条件方式，结论是 adaLN-Zero "outperforms cross-attention and in-context conditioning at all stages of training"，且 adaLN 的额外 GFLOPs 最少（[DiT, 2022](https://arxiv.org/abs/2212.09748) §2.4、Fig.5）。

**(c) Universal Transformer 的 step embedding**：UT 的 `P^t` 是**固定的**二维 (position, time) 坐标嵌入——对位置 i 和时间步 t 分别算正弦向量再相加：
```
P^t_{i,2j}   = sin(i/10000^{2j/d}) + sin(t/10000^{2j/d})
P^t_{i,2j+1} = cos(i/10000^{2j/d}) + cos(t/10000^{2j/d})
```
原文称其为"fixed, constant, two-dimensional (position, time) coordinate embeddings"（[UT, 2018](https://arxiv.org/abs/1807.03819) 式(6)）。**没有学习表，因此 T 可以任意变**——这正是我们需要的性质。

**(d) 学习式 step 表（我们当前的做法）**：`step_emb ∈ R^{1×T×1×1440}`，按 t 索引。问题：(i) t≥T 直接越界；(ii) 表之间没有连续性，T 从 16 改 8 时语义完全变了；(iii) 只占 11.5k 参数，收益不大却锁死了 T。

**结论**：step 条件必须写成**步数的连续函数**（进度 u 或原始 t 的 Fourier 特征），而不是索引表。若要更强表达力，用 DiT 式 adaLN-Zero 从这个连续向量回归调制参数。

## 3. 针对我们的推荐
### 3.1 三条设计原则

1. **坐标化**：每个 token 携带一个 `(y,x)` 整数坐标；位置编码是坐标的函数，不是"第几个 token"的函数。
2. **长度无关参数**：任何参数的 shape 都不能含 N、K、T。
3. **训练期随机化**：多分辨率、多 condition 行数、多 T 混合训练——外推能力只能由"见过坐标范围的边界"保证，不能靠推理时魔法。
### 3.2 Encoder 推荐

| 项 | 选择 | 理由 |
|---|---|---|
| 位置机制 | **2D axial RoPE，只作用于 patch token 的 q/k** | 去掉 196×1248 表；分辨率变化只是网格变大 |
| cls + 32 special | **不旋转** | 它们是定长（1 cls + 32 special）、内容寻址的全局槽位；给它们坐标反而引入对 H 的依赖 |
| 分轴 | x: 20 对（40 维，dims 0–39），y: 19 对（38 维，dims 40–77） | 78 = 40+38，全部维度参与 |
| 频率 | `θ_t = b^{-t/m}`，`m_x=20, m_y=19`，**b=100**（扫 32/64/100/256） | 与 RoPE-ViT 的视觉 base 100 一致 |
| 层共享 | cos/sin 每 forward 算一次，13 层共享 | 频率与层无关 |
| 迁移 | 删除 `pos_embed`，其余权重不动；短程继续预训练（5–10% steps）适配 | RoPE 无参数，不需要重新初始化 |

**为什么不在 encoder 用 ALiBi**：encoder 是双向的，ALiBi 的 1D 距离无法表达 2D 邻接；2D 变体是未经验证的改造。RoPE 有 Qwen2-VL / EVA-02 / RoPE-ViT 三个生产级先例。
### 3.3 Decoder 推荐

| 项 | 选择 | 理由 |
|---|---|---|
| 位置机制 | **整条序列 2D axial RoPE（q/k）** | condition 与 query 在同一坐标系，长度变化只是坐标变多 |
| query 坐标 | `y=i//W, x=i%W`（W=图像 patch 宽，224 时 14） | 与 patch flatten 顺序一致 |
| condition 坐标 | `y=H+i//16, x=i%16`，i=0..K（i=0 是 cls） | 固定 `W_b=16`，256 code 恰好 16×16 一块，行 i 的坐标不随总行数变 |
| 分轴 | x: 23 对（46 维，dims 0–45），y: 22 对（44 维，dims 46–89） | 90 = 46+44 |
| 频率 | `b=100`（扫 32/64/100/256） | 坐标最大约 H+16≈30，b=100 覆盖足够 |
| query 绝对身份 | **Fourier 坐标 MLP**：`(x+0.5)/W, (y+0.5)/H` 各 8 个 octave → 32 维 → `Linear(32,1440)-SiLU-Linear(1440,1440)` | 替代 `query_base+query_pos`；坐标的连续函数，分辨率变化时语义稳定（归一化坐标） |
| condition 行身份 | **type embedding**（cls / code 两类）+ RoPE 自带的行序 | 替代 `mem_pos (1,33,1440)`；行数变化不增参 |
| 是否保留旧表 | 仅作为消融基线：保留 `query_base+query_pos`，N≠196 时 2D 双三次插值 | 保 checkpoint 质量，但外推上限约 2–4× |

**为什么 RoPE 与坐标 MLP 并存**：RoPE 给"相对几何"（外推好、无参数），坐标 MLP 给"绝对身份"（像素 L1 需要知道自己是哪个 patch）。RoPE-ViT 的消融也表明二者组合在插值上更好、外推略降（[2403.13298](https://arxiv.org/abs/2403.13298)）；这里把"绝对"部分换成平滑函数而非表，外推损失比 APE 小得多。

**为什么不用纯 RoPE**：layer-0 的 query 输入若完全相同，则只能靠"到 condition 行的相对相位"间接定位；数学上可辨识，但把定位负担全压给 attention，训练更慢、更脆。加一个坐标 MLP 成本仅 ~2×1440×1440 ≈ 4.1M 参数（相对 9 层 decoder 很小）。

**兜底（若双向 + RoPE 不稳）**：2D Manhattan ALiBi，`bias = -m_h(|Δy|+|Δx|)`，16 条斜率 `2^{-0.5(h+1)}, h=0..15`（即 `2^{-0.5}..2^{-8}`，按 ALiBi 的 `2^{-8/n}` 规则），加到 logits；无参数、无 head_dim 约束。代价：丢掉旋转的 2D 几何，长程分辨率较弱（§2.3 的弱点仍然存在）。
### 3.4 Step 条件推荐

```
u = (t + 0.5) / T                      # t = 0..T-1，进度而非绝对步数
PE(u) = [sin(2π·2^k·u), cos(2π·2^k·u)]_{k=0..7}   # 16 维
h_t = W2 · SiLU(W1 · PE(u))            # W1: 16→1440, W2: 1440→1440, W2 零初始化
x_cond ← x_cond + h_t                  # 只加在 condition 行；query 通过 attention 获得
```
- **零初始化 W2**：训练起点等价于"没有 step 条件"，不会破坏已有 checkpoint。
- **T 不变性**：T=8 时 u∈{0.0625,...,0.9375}，T=16 时是同区间的更密采样；两者在同一连续函数上，天然互相插值。
- **训练**：`T ~ Uniform{4..16}`，另加 10% 概率丢弃 `h_t`，迫使模型在无 step 信息时也能收敛（类似 classifier-free guidance 的 dropout）。
- **更强选项**：DiT 式 adaLN-Zero，每层用 `PE(u)` 回归 `(γ,β,gate)`，参数量约 9×2×1440×1440 ≈ 37M；如果 L1 对迭代步敏感，再上这个。
- **不要**：按 t 索引的学习表；按 `t/T_train` 归一化后再乘一个可学标量（会随 T 漂移）。
### 3.5 head_dim 78/90 的四种处理

| 方案 | 78 | 90 | 评价 |
|---|---|---|---|
| **A. 非对称分轴（推荐）** | 20+19 对，40+38 维 | 23+22 对，46+44 维 | 全部维度参与；只需 head_dim 偶数；两轴频率数差 1，可忽略 |
| B. 对称 + 余 2 维不转 | 19+19 对（76 维）+ 2 维恒等 | 22+22 对（88 维）+ 2 维恒等 | 符合"最大 4 的倍数"直觉；浪费 2.6%/2.2% 维度；代码更对称 |
| C. 改用 ALiBi / rel-bias | 无约束 | 无约束 | 无 head_dim 约束，但失去旋转几何；作为兜底 |
| D. 把 head_dim 补到 80/96 | 不推荐 | 不推荐 | 改 head 布局，收益为零 |

**实现注意**：A 和 B 都必须显式写出每轴的维数区间，**不能**用 `x[..., :d//2]` / `x[..., d//2:]` 这种"对半切"的写法——78/2=39 会把 x 的最后一对和 y 的第一对错配，产生隐蔽 bug。
### 3.6 超参总表

| 超参 | Encoder | Decoder | 备注 |
|---|---|---|---|
| RoPE base b | 100 | 100 | 扫 {32, 64, 100, 256}；b 越大越偏长程，越小越偏局部 |
| m_x / m_y | 20 / 19 | 23 / 22 | 由 head_dim 推出，不要手调 |
| 旋转维度 | 78/78 | 90/90 | 方案 A |
| band 宽 W_b | — | 16 | 固定，不随行数/分辨率变 |
| 坐标 MLP | — | 32→1440→1440，SiLU | 8 octave/轴，归一化坐标 |
| step MLP | — | 16→1440→1440，末层零初始化 | u=(t+0.5)/T |
| 训练分辨率 | {224, 320, 448, 560} | 同左 | patch16 → 14/20/28/35 网格 |
| condition 行数 | 固定 33 | 随机 {33, 257} | 至少 30% 的 batch 用 257 |
| T | — | Uniform{4..16} | 推理测 8/16/32 |
### 3.7 迁移步骤与消融

**迁移**（建议按序，每步都测重建 L1）：
1. 只删 `pos_embed`，加 encoder 2D RoPE；decoder 先不动。短程继续预训练 → 确认 224 不掉点。
2. decoder 加 2D RoPE，**保留** `query_base+query_pos` 与 `mem_pos` 作为"绝对补充"。此时位置 = RoPE + 旧表（表只在 N=196/33 行时有效）。
3. 用坐标 MLP 替换 `query_base+query_pos`：可先做最小二乘初始化（用旧表在 14×14 网格上的值拟合 MLP 输出），再联合训练。
4. 用 type embedding 替换 `mem_pos`；把 condition 行搬到 band 坐标。
5. 用 Fourier step MLP 替换 `step_emb`；开始随机化 T。
6. 多分辨率 + 多行数混合训练；最后做 33→257、224→448、T=16→8 的零样本测试。

**必做消融**：
- A vs B 分轴；b ∈ {32,64,100,256}；RoPE-only vs RoPE+坐标 MLP vs 旧表+插值。
- 33 行训练 → 257 行测试；33/257 混合训练 → 257 测试（预期后者显著更好）。
- T=16 训练 → T=8/32 测试；有/无 step dropout。
- 诊断指标：attention 熵随距离的变化、每个频率维的 cos/sin 方差（判断是否有维度"死掉"）、query 位置线性探针（从 hidden 预测 (y,x) 的 R²）。
### 3.8 已知失败模式（按发生概率排序）
1. **base 选错**：b 太大 → 所有频率维在 30 个 token 内几乎不转，相对信号弱、注意力近似位置无关；b 太小 → 最快维周期 2π，距离 >3 就相位混叠，远距离 key 被误判为近邻。**对策**：按 `2π·b ≈ 4·L_max` 估初值（L_max=30 → b≈20），再在 {32,64,100} 里扫。
2. **band 布局不一致**：训练用 `W_b=16`、推理用 `W_b=W`，同一个 code 行坐标变了 → 直接 OOD。**对策**：W_b 写成常量并进 checkpoint config。
3. **坐标归一化漂移 / 硬外推**：`x/W` 归一化使同一 patch 在不同分辨率下坐标不同（尺度不变是想要的，但像素统计没学过就会退化）；N 从 196 到 784 而无多分辨率训练时退化是**预期行为**（YaRN/Kazemnejad）。**对策**：多分辨率训练；必要时 NTK-aware 调 base（`b' = b·s^{m/(m-1)}`，s 为坐标扩展倍数）。
4. **相对 bias 饱和**：若用 T5/Swin 式表，>128 或 >窗口的偏移全同桶。**对策**：Log-CPB 化（SwinV2 思路）或直接用 RoPE。
5. **NoPE 陷阱**：双向注意力下无位置 = 置换等变，模型学不到空间结构。**对策**：不要用。
6. **step 表越界 / bf16 三角函数**：T 改变时 index error 或语义漂移；bf16 下算 `θ·coord` 再 sin/cos 会掉精度。**对策**：连续函数；角度用 float32 算再 cast。
7. **q/k 只转一个 / 广播错**：只转一侧会破坏相对性（logits 依赖绝对位置）；cos/sin 必须 per-sample `[B,N,P]`。**对策**：q、k 都转、v 不转，不要全局共享 cos/sin。

## 4. 实现要点
### 4.1 2D RoPE 的精确公式

对 head_dim = d（偶数），令
```
m_x = ceil(d/4),  m_y = d/2 - m_x = floor(d/4)
```
- x 轴：dims `[0, 2m_x)`，第 t 对为 `(2t, 2t+1)`，`θ_t^{(x)} = b^{-t/m_x}`，`t=0..m_x-1`
- y 轴：dims `[2m_x, d)`，第 t 对为 `(2m_x+2t, 2m_x+2t+1)`，`θ_t^{(y)} = b^{-t/m_y}`，`t=0..m_y-1`

对坐标 `(x_i, y_i)`：
```
a_t^{(x)} = θ_t^{(x)} · x_i
a_t^{(y)} = θ_t^{(y)} · y_i

q'_{2t}      = q_{2t}·cos(a_t^{(x)}) - q_{2t+1}·sin(a_t^{(x)})
q'_{2t+1}    = q_{2t}·sin(a_t^{(x)}) + q_{2t+1}·cos(a_t^{(x)})

q'_{2m_x+2t}   = q_{2m_x+2t}·cos(a_t^{(y)}) - q_{2m_x+2t+1}·sin(a_t^{(y)})
q'_{2m_x+2t+1} = q_{2m_x+2t}·sin(a_t^{(y)}) + q_{2m_x+2t+1}·cos(a_t^{(y)})
```
k 同理。**78**：`m_x=20, m_y=19`，x 占 dims 0–39，y 占 40–77。**90**：`m_x=23, m_y=22`，x 占 0–45，y 占 46–89。

> 与 RoPE-ViT 的"交替对"写法（`R(n,2t)=x, R(n,2t+1)=y`）只差一个维度置换，二者等价；选择"连续块"是为了实现简单、便于和 `torch.stack` 的 pair 视图对齐。
### 4.2 混合序列的坐标分配（band）

```python
# H, W: patch grid (e.g. 14, 14); N = H*W
# K: condition 行数（不含 cls）: 32 或 256; 行 0 是 cls
W_b = 16                      # 固定 band 宽，不随分辨率/行数变

def patch_coords(H, W):
    idx = torch.arange(H * W)
    return torch.stack([idx % W, idx // W], dim=-1)      # (x, y)

def cond_coords(H, K, W_b=16):
    idx = torch.arange(K + 1)                             # 0 = cls
    return torch.stack([idx % W_b, H + idx // W_b], dim=-1)  # (x, y)

coords = torch.cat([cond_coords(H, K, W_b), patch_coords(H, W)], dim=0)  # [1+K+N, 2]
```
- `W_b=16` 时 256 个 code 恰好排成 16×16，行 i 的 `(x,y)` 与总行数无关；33 行时只占 3 个 band（y=H, H+1, H+2），257 行时占 17 个 band（y 到 H+16）。
- 若把 `W_b` 设成图像宽 W，band 会随分辨率变宽，**不建议**（同一个 code 行在不同分辨率下坐标不同）。
- cls 放在 `(0, H)`：它是 band 的第一个位置，与图像左边界对齐。
### 4.3 相对性如何带来"按 token 数外推"

对 q 在坐标 `c_q`、k 在坐标 `c_k`，旋转后
```
q̃ = R(θ ⊙ c_q) q,   k̃ = R(θ ⊙ c_k) k
q̃ · k̃ = qᵀ R(θ ⊙ (c_q - c_k)) k
```
即 logits 只依赖 `Δx = x_q - x_k`、`Δy = y_q - y_k`。三个推论：
1. **没有任何参数的 shape 依赖 N 或 K**；增加 condition 行只是增加 key 的数量。
2. **已有 token 之间的 logits 不变**：把 33 行扩到 257 行，原来 33 行的坐标不动（`y=H+i//16` 只依赖 i），patch 坐标不动，所以旧 token 两两之间的注意力完全不变，只有新 token 参与进来。这是"干净外推"的核心。
3. **平移不变**：整体平移所有坐标不改变 logits；因此 band 相对图像下移 H 的绝对位置不影响注意力，只影响"距离图像多远"这一相对量。
### 4.4 参考实现（PyTorch，可直接嵌入 attention）

```python
def rope2d_cos_sin(coords, m_x, m_y, base=100.0, dtype=torch.float32):
    # coords: [B, N, 2] (x, y), float32
    dev = coords.device
    t_x = torch.arange(m_x, device=dev, dtype=torch.float32)
    t_y = torch.arange(m_y, device=dev, dtype=torch.float32)
    th_x = base ** (-t_x / m_x)          # [m_x]
    th_y = base ** (-t_y / m_y)          # [m_y]
    ang_x = coords[..., 0:1] * th_x      # [B,N,m_x]
    ang_y = coords[..., 1:2] * th_y      # [B,N,m_y]
    ang = torch.cat([ang_x, ang_y], -1)  # [B,N,P], P = m_x+m_y = d/2
    return ang.cos().to(dtype), ang.sin().to(dtype)

def apply_rope2d(x, cos, sin):
    # x: [B, H, N, d]; cos/sin: [B, N, P]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[:, None]                     # [B,1,N,P]
    s = sin[:, None]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack([o1, o2], dim=-1).flatten(-2)
```
- **不要**用 `rotate_half` 的"前半/后半"约定：它假设 `(i, i+d/2)` 成对，与 2D 的连续块布局冲突，会把 x 轴维度和 y 轴维度混在一起。
- `cos/sin` 每 forward 算一次，shape `[B,N,P]`，所有层、所有头共享（频率与层/头无关）。
- 角度必须 float32；若坐标可能到 1e3 以上，用 float64 算角度再 cast。
- **q 和 k 都转，v 不转**；若有 KV cache，k 可以在写入时旋转一次并缓存。
### 4.5 步条件的实现

```python
def step_features(t, T, n_freq=8, device="cuda"):
    u = (t + 0.5) / T                              # scalar in (0,1)
    k = torch.arange(n_freq, device=device, dtype=torch.float32)
    ang = 2 * math.pi * (2.0 ** k) * u             # [n_freq]
    return torch.cat([ang.sin(), ang.cos()])       # [2*n_freq] = 16

class StepMLP(nn.Module):
    def __init__(self, d=1440, n_feat=16):
        super().__init__()
        self.fc1 = nn.Linear(n_feat, d)
        self.fc2 = nn.Linear(d, d)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)  # 零初始化
    def forward(self, feat):
        return self.fc2(F.silu(self.fc1(feat)))
```
- 用法：`cond = cond + step_mlp(step_features(t, T))[None, None, :]`（加到 condition 行的每个 token；广播到 `[1, K+1, d]`）。
- 若用 adaLN-Zero：每个 block 用同一个 `step_features` 回归 `γ,β,gate`，`gate` 零初始化。
### 4.6 数值与工程检查清单

- [ ] `m_x + m_y == head_dim/2`，且 `2*(m_x+m_y) == head_dim`；78→(20,19)，90→(23,22)。
- [ ] 坐标 dtype 为 int64；角度 dtype 为 float32。
- [ ] `apply_rope2d` 前后 `x.norm(dim=-1)` 不变（保范数）；全局平移坐标后 logits 不变；交换序列并同步交换坐标后 pairwise logits 不变。
- [ ] 33→257 行：旧 33 行与 patch 之间的 logits 逐元素不变（这是"干净外推"的直接验证）。
- [ ] T=8/16/32：`step_features` 无 NaN、范数有界；`u∈(0,1)`。
- [ ] bf16 训练时确认 cos/sin 是 fp32 计算后再 cast。

## 5. 参考文献

1. Vaswani et al. *Attention Is All You Need*. 2017. https://arxiv.org/abs/1706.03762
2. Shaw, Uszkoreit, Vaswani. *Self-Attention with Relative Position Representations*. NAACL 2018. https://arxiv.org/abs/1803.02155
3. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. https://arxiv.org/abs/2104.09864
4. Black et al. *GPT-NeoX-20B*. 2022.（partial RoPE 25%）https://arxiv.org/abs/2204.06745
5. Sun et al. *A Length-Extrapolatable Transformer*（xPos）. 2022. https://arxiv.org/abs/2212.10554
6. Chen et al. *Extending Context Window of LLMs via Positional Interpolation*. 2023. https://arxiv.org/abs/2306.15595
7. Rozière et al. *Code Llama*. 2023.（RoPE base 10,000→1,000,000）https://arxiv.org/abs/2308.12950
8. Peng et al. *YaRN: Efficient Context Window Extension of LLMs*. 2023. https://arxiv.org/abs/2309.00071
9. Ding et al. *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*. 2024. https://arxiv.org/abs/2402.13753
10. Grattafiori et al. *The Llama 3 Herd of Models*. 2024.（RoPE θ=500,000）https://arxiv.org/abs/2407.21783
11. Yang et al. *Qwen2 Technical Report*. 2024. https://arxiv.org/abs/2407.10671
12. Qwen2-7B config（`rope_theta=1000000.0`）. https://huggingface.co/Qwen/Qwen2-7B/blob/main/config.json
13. Heo et al. *Rotary Position Embedding for Vision Transformer*. 2024. https://arxiv.org/abs/2403.13298
14. Fang et al. *EVA-02: A Visual Representation for Neon Genesis*. 2023.（2D RoPE）https://arxiv.org/abs/2303.11331
15. Wang et al. *Qwen2-VL*. 2024.（2D-RoPE in ViT + M-RoPE）https://arxiv.org/abs/2409.12191
16. HF transformers `modeling_qwen2_vl.py`（`mrope_section=[16,24,24]`）. https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
17. Fan et al. *ViTAR: Vision Transformer with Any Resolution*. 2024.（Fuzzy PE）https://arxiv.org/abs/2403.18361
18. Beyer et al. *FlexiViT: One Model for All Patch Sizes*. CVPR 2023. https://arxiv.org/abs/2212.08013
19. Press, Smith, Lewis. *Train Short, Test Long: ALiBi*. ICLR 2022. https://arxiv.org/abs/2108.12409
20. Scao et al. *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model*. 2022.（ALiBi）https://arxiv.org/abs/2211.05100
21. Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*（T5）. 2019. https://arxiv.org/abs/1910.10683
22. Liu et al. *Swin Transformer*. ICCV 2021. https://arxiv.org/abs/2103.14030
23. Liu et al. *Swin Transformer V2: Scaling Up Capacity and Resolution*. CVPR 2022.（Log-CPB）https://arxiv.org/abs/2111.09883
24. Dosovitskiy et al. *An Image is Worth 16x16 Words*（ViT）. 2020. https://arxiv.org/abs/2010.11929
25. He et al. *Masked Autoencoders Are Scalable Vision Learners*（MAE）. 2021. https://arxiv.org/abs/2111.06377
26. MAE 代码 `get_2d_sincos_pos_embed`. https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
27. Peebles & Xie. *Scalable Diffusion Models with Transformers*（DiT）. 2022. https://arxiv.org/abs/2212.09748
28. Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. 2020. https://arxiv.org/abs/2006.11239
29. Dehghani et al. *Universal Transformers*. ICLR 2019. https://arxiv.org/abs/1807.03819
30. Haviv et al. *Transformer Language Models without Positional Encodings Still Learn Positional Information*. EMNLP Findings 2022. https://arxiv.org/abs/2203.16634
31. Kazemnejad et al. *The Impact of Positional Encoding on Length Generalization in Transformers*. NeurIPS 2023. https://arxiv.org/abs/2305.19466

## 6. 未验证 / 存疑项

1. **MosaicML MPT 使用 ALiBi**：本次抓取 `https://huggingface.co/mosaicml/mpt-7b` 返回 HTTP 401，未取得原始 config 逐字确认；BLOOM 使用 ALiBi 已由论文原文验证（[2211.05100](https://arxiv.org/abs/2211.05100)）。
2. **"ViT-5D"**：未检索到同名论文，疑为笔误；本文按"固定 2D sincos"处理，代表工作为原始 Transformer、MAE 代码与 DiT。
3. **M-RoPE 的三段宽度分配**：论文正文只说"deconstructing into three components"，未给维度分配公式；`[16,24,24]` 来自 HF 实现，本文据此推断"三段 partial、总和 64"，未见论文显式声明。
4. **2D Manhattan ALiBi**：这是本文为双向 decoder 设计的改造，原论文只有 causal 1D 版本；视觉/双向场景下没有可引用的实验结论。
5. **"固定 sincos 在语言上较弱"**：这是对 T5 选择 relative bias、以及 Kazemnejad 等"显式 PE 普遍不利于长度泛化"的综合表述，不是单篇论文的直接结论。
6. **数字与经验规则**：868,128 是按题设维度手算的算术结果（非实测）；`2π·b ≈ 4·L_max` 是据 RoPE 周期公式的经验估计，RoPE-ViT 实际在 14×14 网格用 b=100，说明该估计偏保守，最终以消融为准。
