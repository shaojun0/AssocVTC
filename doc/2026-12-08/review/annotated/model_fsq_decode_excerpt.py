# ═════════════════════════════════════════════════════════════════════════════
# model_fsq_decode_excerpt.py — v2.2 模型侧逐字摘录（FSQ / token6 / 循环解码）
# 源文件：仓库根 model_v2_2.py（2,866 行；= 训练机 model_v2_1_gan.py + 18 行注释头）
# 摘录方式：python 按行号切片 open(f).readlines()[a-1:b]，逐字节未改；生成后自动比对源文件。
# ⚠️ 本文件**不能 import / 不能执行**：片段保留原始缩进与上下文，只供阅读。
# 阅读顺序建议：03 → 01 → 05 → 02 → 04（编号对应同目录上一层的 markdown）。
# 每段的 `▶` 是「在干什么/为什么」，`◀` 是「形状/坑」，两者都是注释，不是源码。
# ═════════════════════════════════════════════════════════════════════════════

# 目录：
#   01. model_v2_2.py L1648-1725  FSQ：构造 / 边界化 / 取整 / STE / 逐组投影
#   02. model_v2_2.py L2182-2202  _build_fsq：G 组 levels 重复 → 48 维码字
#   03. model_v2_2.py L2120-2157  __init__：FSQ 开关、_flat_steps、_nest_repeat、token6 前置断言
#   04. model_v2_2.py L2286-2301  quantize_code：G>0 走前缀缓存，否则单 FSQ
#   05. model_v2_2.py L2303-2362  quant_prefixes：每步的 memory 前缀（flat 分支是核心）
#   06. model_v2_2.py L1330-1345  解码器循环（1/3）：入口断言与 T
#   07. model_v2_2.py L1356-1374  解码器循环（2/3）：每步 memory 的两种口径
#   08. model_v2_2.py L1380-1416  解码器循环（3/3）：单步前向 + carry
#   09. model_v2_2.py L2541-2554  decode：把 T 个前缀拼成 mem_per_step 交给解码器
#   10. model_v2_2.py L2565-2581  decode：逐步 L1（loss）与末步 L1（recon 监控）
#   11. model_v2_2.py L2639-2647  count_params：码率是怎么算出来的
#   12. model_v2_2.py L2662-2679  count_params：审计键（行数 / 码数）

# ╔══ EXCERPT 01  model_v2_2.py L1648-1725 ══╗
# ▶ 在干什么（为什么）:
#   这段是整个离散瓶颈的全部数学。FSQ 没有码本、没有 commitment loss：
#   它把编码器输出的每个 token 向量线性压到 6 维（8×8×8×5×5×5 = 64,000 档），
#   逐维 tanh 压进 ±(L−1)/2、取整、再归一化回 [−1,1]，最后用 up 投回 1248 维。
#   关键点：误差**逐维有界**（≤ 半档），不会像 VQ 那样整码跳到无关码本项；
#   反向走直通估计器（前向=量化值，反向=恒等），所以梯度照常流。
#   down/up 用正交初始化 ⇒ 训练开始时前向 ≈ z 的秩-6 正交投影（不是随机噪声）。
# ── verbatim 开始 ──
class FSQ(nn.Module):
    """Finite Scalar Quantization（Mentzer et al. 2023; FlexTok 同款离散瓶颈）。

    作用在每个 token 的 (…, D) 向量上:
        Linear(D→d) → 逐维 tanh 压到 ±(L_i−1)/2 → 四舍五入到整数档
        → 归一化回 [−1,1] → **直通估计器**（前向=量化值, 反向=恒等）
        → Linear(d→D) 投回模型宽度（continuous reprojection）。
    **没有学习码本 / 没有 commitment loss**; 码数 = ∏L_i, 比特/token = log2(∏L_i)。

    与 VQ 的关键差别（本实验的动机）: 量化误差逐维**有界**（每维 ≤ 半个档位）,
    不会出现 VQ 那种"整码跳到无关码本项"的离谱错误 —— 正对应 2026-11-30 E3
    腐蚀曲线的结论: rFID 的灾难来自一小撮离谱码错误, 而非平均错误率。
    """

    def __init__(self, dim: int, levels, out_dim: int = 0, eps: float = 1e-3):
        super().__init__()
        levels_t = torch.as_tensor([int(x) for x in levels], dtype=torch.float32)
        assert levels_t.numel() >= 2 and int(levels_t.min()) >= 2, \
            f"FSQ levels 须 ≥2 维且每维 ≥2 档, got {levels}"
        self.codebook_dim = int(levels_t.numel())
        self.n_codes = int(levels_t.prod().item())
        self.eps = float(eps)
        half = (levels_t - 1.0) * (1.0 - self.eps) / 2.0
        # levels/half 不参与 state_dict 持久化（由 cfg 重建; 默认路径不受影响）
        self.register_buffer("levels_f", levels_t, persistent=False)
        self.register_buffer("half_w", half, persistent=False)
        self.down = nn.Linear(int(dim), self.codebook_dim)
        self.up = nn.Linear(self.codebook_dim, int(out_dim) or int(dim), bias=False)
        # 正交对初始化 ⇒ 前向初始 = z 的秩-d 正交投影（z 经 LayerNorm, 各维近似各向
        # 同性, 故随机正交与 PCA-6 差别很小; 几百步内会被训练改掉）
        with torch.no_grad():
            q, _ = torch.linalg.qr(torch.randn(int(dim), self.codebook_dim))
            self.down.weight.copy_(q.T)
            self.down.bias.zero_()
            self.up.weight.copy_(q)
        self.bits_per_token = float(math.log2(self.n_codes))
        # 审计开关（0=部署口径; 1=去取整; 2=纯 rank-d 线性投影, 无 tanh/round）
        self.quant_mode = 0

    def bound(self, u: Tensor) -> Tensor:
        """(…, d) → ±half 内的可微边界化值（tanh, 防 tanh 饱和留 eps）。"""
        return torch.tanh(u) * self.half_w

    def quantize(self, zh: Tensor) -> Tensor:
        """(…, d) 已边界化 → (…, d) 归一化到 [−1,1] 的量化值（常数, 无梯度）。"""
        return torch.round(zh) / self.half_w

    def forward(self, z: Tensor) -> Tensor:
        dt = z.dtype
        u = self.down(z).float()                 # fp32 量化（bf16 档位端点更稳）
        mode = int(getattr(self, "quant_mode", 0))
        if mode == 2:                            # 纯 rank-d 线性投影（无 tanh/无 round; 输入尺度≈u, 略大于码值）
            return self.up(u.to(dt))
        zh = self.bound(u)                       # 可微; 值在 ±half 内
        if mode == 1:                            # 去取整（tanh 连续值直通, 与码值同尺度 [−1,1]）
            return self.up((zh / self.half_w).to(dt))
        q = self.quantize(zh)                    # 常数
        q_st = zh + (q - zh).detach()            # STE: 前向 = q, 反向 = 1
        return self.up(q_st.to(dt))

    def up_grouped(self, codes: Tensor) -> Tensor:
        """v2.1 `fsq_layout="token6"`: 把 (…,G,gs) 个码**逐码**投回宽度。

        用 `self.up.weight` 的**组内列**: 第 g 组的 6 维码只乘 `weight[:, g*gs:(g+1)*gs]`
        （(out_dim, gs)）⇒ 行嵌入 = 该码在 v2.0 `up` 展平码字里的那一份贡献。
        因此“所有行求和”与 v2.0 布局的 `up(48 维码字)` **加性等价**（up 无 bias）,
        这是 (256,6) 与 (32,48) 两个布局可对照的关键（v21-verify 有 ≤1e-6 断言）。
        """
        assert self.up.bias is None, "token6 布局要求 up 无 bias（加性分解）"
        G = int(codes.shape[-2])
        gs = int(codes.shape[-1])
        assert G * gs == self.codebook_dim, \
            f"codes 形状 {tuple(codes.shape)} 与码字维 {self.codebook_dim} 不符"
        outs = []
        for g in range(G):
            W = self.up.weight[:, g * gs:(g + 1) * gs]          # (out_dim, gs)
            outs.append(F.linear(codes[..., g, :], W))
        return torch.stack(outs, dim=-2)
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：z (B,K,1248) → u (B,K,48) → zh/q/q_st (B,K,48) → out (B,K,1248)。
#   注意 1697 行 `u = self.down(z).float()`：量化全程 fp32（bf16 下档位端点不稳）。
#   坑①：`quantize()` 除以 half_w；half_w=(L−1)(1−eps)/2 ≥ 0.4995（L≥2）⇒ 不会除零，
#         但返回值落在 ±1/(1−eps) ≈ ±1.001 而非严格 ±1（round 到 ±(L−1)/2 时）。
#   坑②：1699-1703 的 quant_mode=1/2 是**审计开关**，部署口径必须是 0。

# ╔══ EXCERPT 02  model_v2_2.py L2182-2202 ══╗
# ▶ 在干什么（为什么）:
#   `fsq_groups=G>0` 时把单组 6 档 (8,8,8,5,5,5) 重复 G 次拼成 48 维码字，
#   于是**一个 token** 的码 = G 个 6 维码（G=8 ⇒ 8 个码/token）。
#   这就是 token6 行式布局的物料基础：48 维码字可以按 6 维切成 8 行。
#   `nest_groups` / `nest_group_size` 只是普通属性（不进 state_dict）⇒ 布局可换。
# ── verbatim 开始 ──
    @staticmethod
    def _build_fsq(cfg: "LinAttnConfig") -> Optional[nn.Module]:
        """FSQ 量化瓶颈: `fsq=0`（默认）⇒ None ⇒ 不注册参数 ⇒ 旧 ckpt 逐 key 不变。

        输入/输出宽度 = `zs_dim or enc_dim`（= `project_code` 之后、`mem_proj` 之前），
        因此 `mem_proj`/解码器**一行不改**；量化只发生在编码器末端 FC 与解码器之间。
        """
        g_nest = int(getattr(cfg, "fsq_groups", 0))
        if int(getattr(cfg, "fsq", 0)) <= 0 and g_nest <= 0:
            return None
        levels = parse_fsq_levels(getattr(cfg, "fsq_levels", "8,8,8,5,5,5"))
        dim = int(cfg.zs_dim) or int(cfg.enc_dim)
        if g_nest > 0:
            # 嵌套臂: 单组 levels 重复 G 次 ⇒ 码字 = 48 维 (G 组 × 6 维)
            m = FSQ(dim=dim, levels=levels * g_nest, out_dim=dim,
                    eps=float(getattr(cfg, "fsq_eps", 1e-3)))
            m.nest_groups = int(g_nest)          # 普通属性（不进 state_dict）
            m.nest_group_size = int(len(levels))
            return m
        return FSQ(dim=dim, levels=levels, out_dim=dim,
                   eps=float(getattr(cfg, "fsq_eps", 1e-3)))
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：levels = 6×8 = 48 项；codebook_dim=48；n_codes=64000**8（天文数字，
#         但真正用到的码字空间是每 6 维一组，见 03 文档的码率推导）。
#   坑：`dim = cfg.zs_dim or cfg.enc_dim` —— zs_dim=0 时 FSQ 直接吃 1248 维宽度。

# ╔══ EXCERPT 03  model_v2_2.py L2120-2157 ══╗
# ▶ 在干什么（为什么）:
#   这里定义三个容易混的量：
#     fsq_groups=G      每 token 切成几组 6 维码（=8）；
#     fsq_flat=1        单步臂：每步都读满全部 G 组（步间不新增信息）；
#     _flat_steps       = `--dec_steps` 的**条目数**（=T），v2.2 新增的 3 处里第 1 处；
#     _nest_repeat      = 嵌套臂的「每组码循环几步」，也由条目数推断。
#   ⚠️ 两个量都只看 dec_steps 的**条目数**，不看字符串里的**数值**。
#   2148-2157 的断言把 token6 的前置条件钉死（必须 bidir + 非 learned PE + 码字可分）。
# ── verbatim 开始 ──
        # ── FSQ 量化瓶颈（阶段2+FSQ 臂）: `fsq=0`（默认）⇒ None ⇒ 不进 state_dict ──
        self.fsq = self._build_fsq(cfg)
        self.fsq_cls = int(getattr(cfg, "fsq_cls", 1))
        self.fsq_groups = int(getattr(cfg, "fsq_groups", 0))
        # 单步臂（2026-12-03）: 每步读满全部 G 组, 步间不新增信息（纯迭代对照）
        self.fsq_flat = int(getattr(cfg, "fsq_flat", 0))
        # ★GAN 变体（2026-12-05）: flat 单步臂（每步读满全部 G 组）的解码步数不被
        #   G 绑定 —— 前缀只与"读满"有关, 允许 T = dec_steps 条目数（本臂 T=4）;
        #   非 flat（嵌套前缀）仍须 T = G × 循环数（旧口径）。
        _dsl_all = [x for x in str(getattr(cfg, "dec_steps", "") or "").split(",")
                    if x.strip()]
        self._flat_steps = int(len(_dsl_all)) if _dsl_all else 0
        # 嵌套臂「每组码循环次数」（2026-12-03）: 解码步数 T 须 = G × 循环数,
        # 由 --dec_steps 条目数推断（T=16, G=8 ⇒ 每组 32 码连续循环 2 次; T=G ⇒ 1）
        _nest_rep = 1
        _dsl = [x for x in str(getattr(cfg, "dec_steps", "") or "").split(",")
                if x.strip()]
        if self.fsq_groups > 0 and _dsl and len(_dsl) % self.fsq_groups == 0:
            _nest_rep = max(1, len(_dsl) // self.fsq_groups)
        self._nest_repeat = int(_nest_rep)
        self._nested_prefixes = None        # 嵌套臂: quantize_code 缓存的每步前缀
        self.fsq_cls_mod = None
        if self.fsq is not None and self.fsq_groups > 0 and self.fsq_cls:
            _dim_q = int(cfg.zs_dim) or int(cfg.enc_dim)
            _lv = parse_fsq_levels(getattr(cfg, "fsq_levels", "8,8,8,5,5,5"))
            self.fsq_cls_mod = FSQ(dim=_dim_q, levels=_lv, out_dim=_dim_q,
                                   eps=float(getattr(cfg, "fsq_eps", 1e-3)))
        # ── v2.1 (256,6) 行式布局的前置条件（显式 assert, 不静默降级）──
        if self.fsq_layout == "token6":
            assert self.fsq is not None and self.fsq_groups > 0, \
                "fsq_layout='token6' 需要 fsq_groups>0（每 token G 个 6 维码）"
            assert self.dec_arch == "bidir", \
                "fsq_layout='token6' 只支持 dec_arch='bidir'（memory 行数由 RoPE 外推）"
            assert self.pe_type != "learned", \
                "fsq_layout='token6' 需要可外推位置编码（learned 的 mem_pos 行数写死 33）"
            assert int(getattr(self.fsq, "nest_group_size", 0)) == len(
                parse_fsq_levels(getattr(cfg, "fsq_levels", "8,8,8,5,5,5"))), \
                "token6 要求 FSQ 码字 = G 组 × 每组 len(levels) 维"
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：fsq_cls_mod 是**另一个** FSQ（同一个 6 维 levels），专门量化 z_cls。
#   坑：`_flat_steps=0` 当 dec_steps 为空 ⇒ 解码步数会退回 g*rep=8，
#         而解码器 T 来自 square_block_starts(32)=5 ⇒ 1357 行 assert 会拦下来（不是静默）。

# ╔══ EXCERPT 04  model_v2_2.py L2286-2301 ══╗
# ▶ 在干什么（为什么）:
#   这是「量化发生在哪」的入口：project_code（编码器末端 FC）之后、mem_proj 之前。
#   G>0（本实验臂）时它并不直接返回量化值，而是**把 T 个逐步前缀缓存到模块属性**
#   `_nested_prefixes`，然后返回最后一个（= 全量）给调用方保证接口不变。
#   decode() 稍后从这个缓存里取每步的 memory（见 09 号摘录）。
# ── verbatim 开始 ──
    def quantize_code(self, z_cls: Tensor, z_s: Tensor) -> Tuple[Tensor, Tensor]:
        """FSQ 量化瓶颈（`fsq=0` 默认 ⇒ 原样返回, 逐位不变）。

        位置: `project_code`（zs_dim FC）**之后**、解码器 `mem_proj` **之前**。
        `fsq_cls=1` ⇒ z_cls 也量化; =0 ⇒ 只量化 z_s（FlexTok 只有 register token）。
        """
        if self.fsq is None:
            return z_cls, z_s
        if int(getattr(self, "fsq_groups", 0)) > 0:
            # 嵌套臂: 缓存 t=1..G 的前缀重建（第 t 个只含前 t 组码）, 末个 = 全量
            self._nested_prefixes = self.quant_prefixes(z_cls, z_s)
            return self._nested_prefixes[-1]
        z_s = self.fsq(z_s)
        if self.fsq_cls:
            z_cls = self.fsq(z_cls)
        return z_cls, z_s
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：返回 ((B,1,D),(B,K,D))。
#   坑①：缓存是**模块级可变状态** ⇒ 一个优化步里若 forward 两次会被覆盖；
#         且 decode() 断言缓存必须已存在（2547-2548），直接调 decode 会报错。
#   坑②：缓存持有计算图 ⇒ 在 no_grad 的 eval 下无害，训练下靠下次 forward 覆盖释放。

# ╔══ EXCERPT 05  model_v2_2.py L2303-2362 ══╗
# ▶ 在干什么（为什么）:
#   对一个 token 的 48 维码字，第 t 步只保留**前 t 组**（keep6 把 t..G 组置 0），
#   未披露组的行嵌入恰为 0（up 无 bias ⇒ 加性分解）⇒ 「无未来信息」。
#   flat=1 时 t 恒等于 G：**每一步都是全量 257 码**，T 步只是同一条件下的 T 次迭代。
#   2339-2340 是 v2.2 的第 2/3 处改动：flat 时步数改用 `_flat_steps`（不再被 G 绑定）。
#   非 flat（v2.1 默认嵌套披露）逐位不变：步数仍 g*rep，t = si//rep + 1。
# ── verbatim 开始 ──
    def quant_prefixes(self, z_cls: Tensor, z_s: Tensor):
        """嵌套 FSQ: 返回 [(z_cls_q, z_s_t)], T = G × 循环数（`fsq_groups=G`; 循环数由
        `dec_steps` 条目数推断, 每组码连续循环 `_nest_repeat` 步, =1 时旧行为逐位不变）。

        第 t 个元素 = 把 48 维码字里**第 t 组之后**的组置零后经同一个 `up` 投影:
            u = down(z_s) → zh=half·tanh(u) → q=round(zh)/half → STE
            z_s_t = up(STE·mask_t)     (mask_t 只保留前 t 组)
        ⇒ 每步新增恰 K 个码（K=num_specials）, 末步 = 全量 48 维 FSQ 重建。
        `fsq_cls=1` ⇒ z_cls 用单独的单组 FSQ（16 bit）**常驻**可见。

        `fsq_flat=1`（2026-12-03 单步臂）⇒ mask_t 恒为全 1: 每步都读满全部 G 组,
        步间不新增信息, T 步 = 同一条件下的 T 次迭代（与上面的嵌套臂共用同一 FSQ）。
        """
        g = int(self.fsq_groups)
        gs = int(self.fsq.nest_group_size)
        dt = z_s.dtype
        u = self.fsq.down(z_s.float())                 # (B,K,G*gs) fp32
        zh = self.fsq.bound(u)                         # ±half（可微）
        q = self.fsq.quantize(zh)                      # [−1,1] 常数
        q_st = (zh + (q - zh).detach()).to(dt)         # STE
        if self.fsq_cls:
            zcq = (self.fsq_cls_mod(z_cls) if self.fsq_cls_mod is not None
                   else self.fsq(z_cls))
        else:
            zcq = z_cls
        ones = torch.ones_like(q_st)
        rep = max(1, int(getattr(self, "_nest_repeat", 1)))
        flat = int(getattr(self, "fsq_flat", 0)) > 0
        if str(getattr(self, "fsq_layout", "groups48")).lower() == "token6":
            # ── v2.1 (256,6) 行式布局: 每个 6 维码单独占一行 memory ──
            #   codes (B,K,G,gs) → 行嵌入 (B,K,G,enc)=up 的组内列 × 该码 → 展平成
            #   (B,1+K*G,enc) 的 memory。未披露组置 0 ⇒ 行嵌入 = 0（无未来信息）。
            #   flat=1 时每步都读满 257 行（s9bidir 口径: 纯迭代, 步间不新增信息）。
            B, K, G = int(z_s.shape[0]), int(z_s.shape[1]), int(g)
            codes = q_st.reshape(B, K, G, gs)
            out = []
            _n_steps = (int(getattr(self, "_flat_steps", 0)) or (g * rep)) \
                if flat else (g * rep)
            for si in range(_n_steps):
                if flat:
                    t = G
                else:
                    t = min(si // rep + 1, G)   # 第 t 步只披露前 t 组码
                # 每步新建 mask（不能原地改: 会破坏反传的 inplace 版本计数）
                keep6 = torch.ones(1, 1, G, 1, dtype=codes.dtype,
                                   device=codes.device)
                keep6[..., t:, :] = 0.0
                rows = self.fsq.up_grouped(codes * keep6)         # (B,K,G,enc)
                out.append((zcq, rows.reshape(B, K * G, -1)))
            return out
        out = []
        for si in range(g * rep):
            if flat:
                t = g                          # 单步臂: 每步都读满全部 G 组（等价的 keep=全 1）
            else:
                t = min(si // rep + 1, g)      # 每组码连续重复 rep 步
            keep = ones.clone()
            keep[..., t * gs:] = 0.0
            out.append((zcq, self.fsq.up(q_st * keep)))
        return out
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：codes (B,K,G,gs)=(B,32,8,6) → rows (B,K,G,1248) → reshape (B,256,1248)；
#         每步 out 项 = (zcq (B,1,1248), rows (B,256,1248))，由 decode 拼成 257 行。
#   坑①：`codes * keep6` 每步**重新算一遍** up_grouped（T=2 ⇒ 同一投影算 2 次）；
#         反向时同一子图被走 2 遍、梯度相加，但 loss 对 T 步取平均 ⇒ 净效应等价于 1 步。
#   坑②：T 步共享同一个 `q_st`/`zcq` 节点 ⇒ 这是权重共享的 BPTT，不是 T 份独立码。

# ╔══ EXCERPT 06  model_v2_2.py L1330-1345 ══╗
# ▶ 在干什么（为什么）:
#   BidirectionalLoopDecoder 是本实验臂的解码器（dec_arch=bidir、softmax 自注意力 + RoPE2D）。
#   它在**一个序列**里同时放 memory 行和 query 行：`[mem(257); queries(196)]`，
#   每步把上一步的 query 输出与 memory 行的后段 carry 回去 ⇒ 循环读出。
#   1346 行 `T = self.T`，随后 1356-1358 断言「前缀条数 == 解码步数」——
#   这条断言就是 T 与 dec_steps 条目数配错时的**唯一硬护栏**。
# ── verbatim 开始 ──
    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5,
                mem_per_step: Optional[list] = None) -> Tensor:
        assert mem_extra is None, \
            "BidirectionalLoopDecoder 未实现 E-B3 生长 token（mem_extra）⇒ 请关掉 refiner"
        assert halt_target is None, \
            "BidirectionalLoopDecoder 未实现 E-B2 臂 4 的 halt stop-gradient"
        assert z_cls.dim() == 3 and z_s.dim() == 3, "z_cls/z_s 须为 (B,·,D)"
        assert z_cls.shape[1] == 1, \
            f"z_cls 应 1 列, got {tuple(z_cls.shape)}"
        # mem_per_step 给定时 z_s 不参与前向（v2.1 token6 的 mem 行 = 1+K*G 行, 不走 z_s）
        if mem_per_step is None:
            assert z_s.shape[1] == self.num_specials, \
                f"z_s 应 {self.num_specials} 列, got {tuple(z_s.shape)}"
        B = z_s.shape[0]
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：z_cls (B,1,D)、z_s (B,32,D)；mem_per_step 给定时 z_s 不参与前向（1341-1344）。
#   坑：T 来自 `len(self.steps)`（= dec_steps 条目数），而 `T <= max_steps=64`（1306）——
#         T 外推靠的是 step_emb 表长与 RoPE 无参数，不是重新训练。

# ╔══ EXCERPT 07  model_v2_2.py L1356-1374 ══╗
# ▶ 在干什么（为什么）:
#   mem_per_step 给定（FSQ 臂）⇒ 每步用该步的前缀重建（token6 下是 257 行）；
#   否则（普通臂）⇒ 按 `self.windows` 的读窗口从 z_s 里取前 vis 个特殊 token，
#   这就是 v2.0/v2.1 的「逐步披露」：第 t 步只看前 hi 个 z_s。
#   注意 mem_proj/mem_norm 在**每步**都对 257 行做一遍（T=2 ⇒ 2 次），这是纯重复计算。
# ── verbatim 开始 ──
        if mem_per_step is not None:
            assert len(mem_per_step) == T, \
                f"嵌套前缀数 {len(mem_per_step)} != 解码步数 {T}"
            a_specs, n_specs = [], []
            for m in mem_per_step:
                _a = self.mem_norm(self.mem_proj(m))
                _a = _mem_pos_slice(_a, 0, _a.shape[1])
                a_specs.append(_a)
                n_specs.append(_a.shape[1])
        else:
            a_cls = _mem_pos_slice(self.mem_norm(self.mem_proj(z_cls)), 0, 1)
            a_zs = _mem_pos_slice(self.mem_norm(self.mem_proj(z_s)), 1,
                                  1 + self.num_specials)
            a_specs, n_specs = [], []
            for (lo, hi) in self.windows:
                vis = max(0, min(int(hi), self.num_specials))
                a_specs.append(torch.cat([a_cls, a_zs[:, :vis]], dim=1))
                n_specs.append(1 + vis)
        if self.query_pos is not None:
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：a_specs[i] (B,257,1440)（token6）或 (B,1+vis,1440)；n_specs[i] 记录行数。
#   坑：token6 下 `self.windows` 完全不被使用 ⇒ `--step_plan/--block` 的读窗口语义失效，
#         只剩「条目数 = T」还起作用（见 05 清单第 2 项）。

# ╔══ EXCERPT 08  model_v2_2.py L1380-1416 ══╗
# ▶ 在干什么（为什么）:
#   一步 = 拼序列 → 加步嵌入 → 加坐标/RoPE → 9 层 block → 只取 query 段 → 像素头。
#   carry 有三条：x_q（上一步 query 输出，加到 query 基上）、x_spec（特殊/memory 行也回灌）、
#   step_emb（零初始化 ⇒ 初始时第 0 步与第 1 步的唯一差别就是 carry 是否为零）。
#   `seq[:, n_s:]` 只取 query 段做监督 ⇒ memory 行本身不直接受像素损失约束。
# ── verbatim 开始 ──
        for si in range(T):
            n_s = n_specs[si]
            if not self.carry_specials:
                # s2bidir 口径: 特殊 token **不参与循环**, 每步只用本步的锚当条件
                carry_s = 0.0
            elif x_spec is None:
                carry_s = 0.0
            elif x_spec.shape[1] < n_s:
                # 本步新披露的特殊 token: carry 初值 = 0（锚即输入）
                carry_s = torch.cat(
                    [x_spec, x_spec.new_zeros(B, n_s - x_spec.shape[1], self.dim)],
                    dim=1)
            else:
                carry_s = x_spec[:, :n_s]
            spec_t = a_specs[si] + carry_s
            seq = torch.cat([spec_t, a_q + (0.0 if x_q is None else x_q)], dim=1)
            seq = seq + self.step_emb[:, si].to(seq.dtype)
            # v2.1: 位置信息按本步实际行数现算（行数/N 变化都不需要新参数）
            coords = pe = None
            if self.pe_type in ("rope2d", "sincos2d"):
                coords = position_coords(n_s, self.grid_h, self.grid_w,
                                         self.band_width, device=seq.device)
                if self.pe_type == "sincos2d":
                    pe = sincos2d(self.dim, coords).to(seq.dtype)
                    seq = seq + pe
            seq = self._blocks_forward(seq, coords)
            out_q = seq[:, n_s:]                       # 只取 query 段（L1 只监督它）
            preds.append(self.pixel_head(self.norm_out(out_q)))
            hidden_q.append(out_q)
            spec_in.append(spec_t.detach())
            x_q = out_q
            if self.carry_specials:
                x_spec = seq[:, :n_s]                  # 特殊 token 也参与循环
        self.last_spec_in = spec_in                    # 诊断用（不参与计算图）
        self.last_Y_list = list(hidden_q)
        self.last_Y = torch.stack(hidden_q, dim=1)     # (B,T,N,dim), REPA/诊断用
        return torch.stack(preds, dim=1)               # (B,T,N,patch_px)
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：seq (B,257+196,1440) → out_q (B,196,1440) → preds_t (B,196,768)；
#         返回 stack → (B,T,196,768)，T=2 ⇒ (B,2,196,768)。
#   坑①：`x_spec = seq[:, :n_s]` 让 memory 行也进循环 ⇒ flat 时它每步都在变，
#         所以「memory 一样」并不等于「第 2 步与第 1 步完全相同」，差别全在 carry。
#   坑②：`spec_in.append(spec_t.detach())` 只是诊断，不参与计算图。

# ╔══ EXCERPT 09  model_v2_2.py L2541-2554 ══╗
# ▶ 在干什么（为什么）:
#   model.decode() 在这里把缓存的 (zcq, zs_t) 拼成 (B,1+K*G,D)=(B,257,1248) 的 T 份，
#   然后整包传给解码器；解码器只认「条数 == T」。
#   2551 行之后 decoder 返回 (B,T,N,768)，T 步**都**参与后续 L1（见 10 号摘录）。
# ── verbatim 开始 ──
        # ── 嵌套 FSQ 臂: 每步读该步的前缀重建（quantize_code 已缓存）──
        mem_per_step = None
        if int(getattr(self, "fsq_groups", 0)) > 0:
            assert self.recurrent and not self.parallel \
                and self.dec_attn == "std", "嵌套 FSQ 只支持 std 循环解码器"
            assert self.dh_mode != 3, "嵌套 FSQ 暂不支持 dh_mode=3（halt 需要逐步前缀）"
            assert self._nested_prefixes is not None, \
                "嵌套 FSQ 前缀未缓存：decode() 前须先走 encode()/quantize_code()"
            mem_per_step = [torch.cat([zc, zs], dim=1)
                            for (zc, zs) in self._nested_prefixes]   # (B,1+K,D)
        pix = self.decoder(z_cls, z_s, mem_extra=mem_extra,
                           extra_per_step=extra_per_step,
                           halt_target=halt_target, halt_quantile=self.dh_quantile,
                           mem_per_step=mem_per_step)
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：mem_per_step 是长度 T 的 list，每项 (B,257,1248)。
#   坑：assert（2544-2548）把 FSQ 臂钉在 std 循环解码器上 ⇒ linear 解码器 + FSQ 会报错。

# ╔══ EXCERPT 10  model_v2_2.py L2565-2581 ══╗
# ▶ 在干什么（为什么）:
#   损失口径：T 步**平权**取平均（默认 dh_mode=0），这是「每个解码步都是完整重建」的监督。
#   `F_hat = pix[:, -1]` 只用于对外接口（重建图/评测）；`Y_pix` 把 T 步都暴露给 trainer，
#   trainer 才能在**所有解码步**上施加感知/对抗项（v2.2 的关键改动之一）。
#   注意 2578 行 `recon` 恒为 L1，即使 recon_loss='l2' ⇒ 日志的 recon 与优化目标不同源。
# ── verbatim 开始 ──
        if pix.dim() == 3:
            pix = pix.unsqueeze(1)                           # (B,1,N,pp)
        if self.dh_mode == 0:
            # ★默认路径（逐位不变）: 平权全图逐步 L1；recon_loss="l2" 时改用 MSE。
            tgt = target_pix.unsqueeze(1).expand_as(pix)
            if getattr(self.cfg, "recon_loss", "l1") == "l2":
                per_step = F.mse_loss(pix, tgt, reduction="none").mean(dim=(0, 2, 3))
            else:
                per_step = F.l1_loss(pix, tgt, reduction="none").mean(dim=(0, 2, 3))
        else:
            per_step = self._dh_step_loss(pix, target_pix)
        loss = self._aggregate_loss(per_step)
        F_pix = pix[:, -1]                                   # 末步 = F_hat
        recon = F.l1_loss(F_pix, target_pix)
        res = {"loss": loss, "recon": recon, "F_hat": F_pix,
               "Y_pix": pix, "target_pix": target_pix,
               "step_l1": per_step.detach()}
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：pix (B,T,196,768)、target_pix (B,196,768)→expand (B,T,196,768)；
#         per_step (T,)、F_pix (B,196,768)。
#   坑：`step_l1` 是**归一化像素空间**的 L1，与 PSNR（[0,1] 空间）不是同一单位。

# ╔══ EXCERPT 11  model_v2_2.py L2639-2647 ══╗
# ▶ 在干什么（为什么）:
#   FSQ 的「比特/图」只有这一处权威定义：
#     G>0 分支：每个 6 维码 = bits_per_token/G 比特（48 维码字被 G 等分），
#               共 K*G 个码（K=32 token × G=8 组）+ z_cls 一个码，
#     ⇒ 4,103.2 = (32×8+1) × log2(64,000) = 257 × 15.9658。
#   注意这是**熵口径**（每码取 log2(码数) 的分数位），定长编码需 16 bit/码 = 4,112 bit。
# ── verbatim 开始 ──
        fsq = getattr(self, "fsq", None)
        n_tok = int(self.num_specials) + (1 if getattr(self, "fsq_cls", 0) else 0)
        if fsq is not None and int(getattr(self, "fsq_groups", 0)) > 0:
            # 嵌套臂: K×G 个 16-bit 码（z_cls 单组 16 bit 常驻）
            _per = float(fsq.bits_per_token) / int(self.fsq_groups)
            bits_img = (int(self.num_specials) * int(self.fsq_groups) * _per
                        + (_per if int(self.fsq_cls) else 0.0))
        else:
            bits_img = (n_tok * fsq.bits_per_token) if fsq is not None else 0.0
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：纯标量统计，不影响前向。
#   坑：默认分支（G=0，旧 FSQ 臂）用的是 n_tok×bits_per_token，与本臂口径不同，
#         跨臂比较码率时必须先确认 fsq_groups。

# ╔══ EXCERPT 12  model_v2_2.py L2662-2679 ══╗
# ▶ 在干什么（为什么）:
#   这两个键把「256 行 vs 33 行」的口径写进日志：token6 ⇒ mem_rows_full=1+K*G=257、
#   coded_rows_per_image=K*G=256；groups48 ⇒ 1+K=33 / 32。
#   日志里若看到 257/256，就说明走的是行式布局；看到 33/32 说明布局开关没生效。
# ── verbatim 开始 ──
                "fsq_groups": int(getattr(self, "fsq_groups", 0)),
                "fsq_codes_per_image": (
                    int(self.num_specials) * int(getattr(self, "fsq_groups", 0))
                    + (1 if (int(getattr(self, "fsq_groups", 0)) > 0
                             and int(getattr(self, "fsq_cls", 0))) else 0)
                    if fsq is not None else 0),
                # ── v2.1 审计键 ──
                "pe_type": str(getattr(self, "pe_type", "learned")),
                "fsq_layout": str(getattr(self, "fsq_layout", "groups48")),
                # 解码器 memory 的"满行数": (256,6) = 1+K*G = 257; groups48 = 1+K = 33
                "mem_rows_full": (
                    (1 + int(self.num_specials) * int(getattr(self, "fsq_groups", 0)))
                    if str(getattr(self, "fsq_layout", "groups48")) == "token6"
                    else 1 + int(self.num_specials)),
                "coded_rows_per_image": (
                    int(self.num_specials) * int(getattr(self, "fsq_groups", 0))
                    if str(getattr(self, "fsq_layout", "groups48")) == "token6"
                    else int(self.num_specials)),
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑：这两个键只反映**布局**，不反映 T；T 要从 `step_table` 和实际 decoder.steps 看。

# ═════════════════════════════════════════════════════════════════════════════
# 摘录结束。共 12 段。
# ═════════════════════════════════════════════════════════════════════════════
