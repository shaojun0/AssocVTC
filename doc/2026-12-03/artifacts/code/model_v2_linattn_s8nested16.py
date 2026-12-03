"""
AssocVTC Phase 1 v2 — **实验版 (linattn)**: 无预训练编码器
================================================================

本文件是 `model_v2.py` 的**实验性分支**, 与主线并存、互不影响
（主线 `model_v2.py` 逐位不变; 本文件不 import 它, 可独立自检）。

用户口径 (2026-10-15)
--------------------
> "把 model_v2 增加一个实验性的版本, 这个版本**不再使用预训练编码器**, 而是
>  自定义一个小的**线性注意力机制**的编码器, 参数量 **30 几 M** 就行, 解码器
>  是**同等体量的普通注意力机制**的 30 几 M 的 transformer。输入 224×224,
>  输出也是 224×224。"

=> 与主线 model_v2 的**唯一口径差异 = 编码器来源**:

| | 主线 `model_v2.py` | 本实验版 `model_v2_linattn.py` |
|---|---|---|
| 编码器 | DINOv2-large (304M, **预训练冻结/微调**) | `LinearAttentionEncoder` (**从零训练**, ~31M) |
| 编码器注意力 | softmax 全双向 (DINO 24 层) | **线性注意力** (elu+1 特征映射, O(N) 核形式) |
| 解码器 | `OutputQueryDecoder` (2 层, 循环读出, ~2M) | `StandardAttentionDecoder` (**普通 softmax 注意力**, 7 层, ~31M) |
| 分辨率 | 224×(126/252/…) | **224×224 → 224×224** (用户指定) |
| patch | 14 (DINO 原生) | **16** (从零, 无 DINO 约束) |

**保留的主线语义** (可与主线直接对照):
    · register 式 token 压缩: `[cls; specials(K); patches(N)]` 同一序列里做
      双向注意力, specials 与 patches 直接交互 ⇒ z_s 是"从像素里学出来的压缩"。
      K (`num_specials`) 与 N 解耦, K<N 即真压缩 (主线 doc 的核心杠杆)。
    · 输出查询式解码 (Perceiver IO / BLIP-2 口径): 查询基行 k ↔ patch k,
      行数恒为 N, 解码器对全部 patch 一次性给出直接预测。
    · 损失 = 像素 L1 (**直接预测**), 监控量 recon = L1(F_hat, target)。
    · 输出 dict 键与 `SRPhase1V2.forward` 完全一致
      (`loss/recon/F_hat/Y_pix/target_pix`) ⇒ 训练/推理脚本口径可复用。

**刻意偏离主线的一点 (诚实标注)**: 主线的循环读出 (BPTT carry) 在本实验版里
    改为**单步并行解码** (Y_pix 的 |T| 维 = 1)。理由: 本实验的自变量是
    "编码器是否预训练 + 注意力类型/体量", 循环读出是另一个自变量; 两者同时改
    会让结果无法归因。主线 `model_v2.py` 的循环路径不受影响, 需要时可按
    同一接口把 `StandardAttentionDecoder` 换成循环版。

架构 (默认配置, 见 `LinAttnConfig`)
----------------------------------
    输入 (B,3,224,224) --ImageNet 归一化-->
      patch_embed: Conv2d(3→448, k=16, s=16)  →  (B,196,448) + learnable pos
      序列 = [cls(1); specials(K); patches(196)] = 1+K+196 个 token
      13 × LinearAttentionBlock (LN → LinearAttn → 残差 → LN → FFN → 残差)
      末尾 LayerNorm → z_cls = seq[:,0], z_s = seq[:,1:1+K]
      ---------------------------------------------------------------
      解码器 memory = [z_cls; z_s] (K+1, 448) → Linear 448→512 → LN
      查询 = query_base(196,512) + query_pos(196,512)
      7 × nn.TransformerDecoderLayer (self-attn + cross-attn(memory) + FFN)
      末尾 LayerNorm → PixelHead(512→1024→768) → 每 patch 16×16×3
      重组 → 输出 (B,3,224,224)

参数量 (实测, 见 `python model_v2_linattn.py`):
    编码器 ≈ 31.8M (dim=448, depth=13) / 解码器 ≈ 31.1M (dim=512, depth=7)
    —— 两者"同等体量"; `count_params` 会打印精确值。

线性注意力 (Katharopoulos et al. 2020, "Transformers are RNNs")
-------------------------------------------------------------
    softmax(QK^T)V 的核形式: 把 softmax 换成特征映射 φ(x)=elu(x)+1, 则
        Attn(Q,K,V) = (φ(Q) (φ(K)^T V)) / (φ(Q) Σ_j φ(K_j))
    ⇒ 先算 (d×d) 的 KV 统计量, 复杂度 O(N d²) 而非 O(N² d); N 线性增长。
    本项目 N=196 不大, 用线性注意力的**动机不是省算力**, 而是:
      (a) 消融"预训练 + softmax"这一组合, 看从零方案的差距是否来自注意力形式;
      (b) 核形式无 softmax 归一化的强竞争, register token 的汇聚更"平均",
          与 token 压缩 (K≪N) 的聚合语义天然契合。
    块内另加**逐通道 3×3 卷积 (DWConv, 零初始化 ⇒ 初始为恒等)** 作为局部混合:
    纯线性注意力缺局部性, 这是线性注意力 ViT (MLLA / EfficientViT) 的通行做法,
    可由 `dwconv=False` 关掉做消融。

⚠️ **数值稳定性（2026-10-15 实测, 非可选）**: elu+1 核形式在 bf16 下会**间歇性
    梯度爆炸**（实测 grad_norm 0.6→26→338→1.2e6→3e8, 一步把 val PSNR 从
    19.6dB 打到 11.8dB 且不可恢复）。三处修复（详见 `LinearAttention` docstring）:
      ① 每 head 的 **QK LayerNorm**（`enc_qk_norm=True`, 默认开）;
      ② 线性注意力**聚合段强制 fp32**（`torch.autocast(enabled=False)`）;
      ③ train 侧**梯度爆炸跳步护栏**（`--skip_grad`, 默认 50）。
    `enc_qk_norm=False` 可复现旧的不稳定行为（用于消融）。

用法
----
    from model_v2_linattn import SRPhase1LinAttn, LinAttnConfig
    model = SRPhase1LinAttn(LinAttnConfig(num_specials=64))
    out = model(pixel_values)          # {"loss","recon","F_hat","Y_pix","target_pix"}
    out["loss"].backward()

    自检: python model_v2_linattn.py      # 形状/参数量/梯度/像素往返/eval 同路径

参考资料:
    [1] Katharopoulos et al. (ICML 2020), Transformers are RNNs: Fast Autoregressive
        Transformers with Linear Attention. https://arxiv.org/abs/2006.16236
    [2] Han et al. (ICCV 2023), FLatten Transformer (聚焦线性注意力).
        https://arxiv.org/abs/2308.00442
    [3] Cai et al. (ICCV 2023), EfficientViT (线性注意力 + 局部混合).
        https://arxiv.org/abs/2305.07027
    [4] Darcet et al. (ICLR 2024), Vision Transformers Need Registers
        (register token 式出处, 主线同款). https://arxiv.org/abs/2309.16588
    [5] Jaegle et al. (ICML 2022), Perceiver IO (输出查询式解码出处).
        https://arxiv.org/abs/2107.14795
"""

from dataclasses import dataclass, field, asdict
import json
import math
import os
from typing import Optional, Sequence, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

# ImageNet 统计量 (= 主线 DINO_MEAN/DINO_STD 同值); 输入归一化与像素目标同一口径
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ═══ 像素 patch ↔ 图像 的布局变换（patch=16 版, 主线的泛化）═══
# 布局权威定义: patch 向量 = (C, p, p) **通道优先**, patch 顺序 row-major (先 y 后 x)。
# 与 model_v2.patches_to_image 同一口径, 仅 patch 边长由 14 泛化为 p。

def image_to_patches(x: Tensor, patch: int = 16) -> Tensor:
    """(B,3,H,W) → (B,N,C*p*p)（row-major patch 序, 通道优先 patch 向量）。"""
    B, C, H, W = x.shape
    assert H % patch == 0 and W % patch == 0, f"{H}x{W} 不是 {patch} 的整数倍"
    gh, gw = H // patch, W // patch
    return x.reshape(B, C, gh, patch, gw, patch) \
            .permute(0, 2, 4, 1, 3, 5) \
            .reshape(B, gh * gw, C * patch * patch)


def patches_to_image(pixels: Tensor, H: int, W: int, patch: int = 16,
                     mean: Optional[Sequence[float]] = None,
                     std: Optional[Sequence[float]] = None,
                     clamp_255: bool = True) -> Tensor:
    """(B,N,C*p*p) → (B,3,H,W)；给定 mean/std 时反归一化, 并（默认）截断到 0-255。

    ⚠️ **单位契约（踩过坑, 见 metrics_linattn.py §4 回归测试）**:
    mean/std 的标度必须与**返回值**的标度一致。
      · 本文件顶层 `IMAGENET_MEAN/STD` 是 **[0,1] 标度**（0.485/0.229）
        ⇒ 反归一化结果就在 [0,1], 调用方**不要再 /255**; 需要 [0,1] 裁剪时
        传 `clamp_255=False` 后自己 `.clamp(0,1)`（0-255 截断对 [0,1] 是空操作,
        语义上会误导）。
      · 仓库主线 `model_v2.patches_to_image` 的 mean/std 是 **0-255 标度**
        ⇒ 那里才需要 /255。两处口径不同, 不要互相抄。
    2026-10-15 冒烟时正是把 [0,1] 标度的结果又除了 255, 导致"L1=0.85 却
    PSNR=61dB/SSIM=0.99"的自相矛盾指标（训练损失不受影响, 指标与可视化全错）。

    `image_to_patches` 的严格逆（自检 §4 有逐位往返断言）。
    """
    B, N, px = pixels.shape
    assert px == 3 * patch * patch, f"patch 向量长度应为 {3 * patch * patch}, got {px}"
    assert (H // patch) * (W // patch) == N, \
        f"N={N} 与 {H}x{W} (patch={patch}) 的 patch 数 {(H // patch) * (W // patch)} 不符"
    img = pixels.reshape(B, H // patch, W // patch, 3, patch, patch) \
                .permute(0, 3, 1, 4, 2, 5) \
                .reshape(B, 3, H, W)
    if mean is not None and std is not None:
        m = torch.as_tensor(mean, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
        s = torch.as_tensor(std, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
        img = img * s + m
    if clamp_255:
        img = img.clamp(0.0, 255.0)
    return img


# ═══ 线性注意力 (Katharopoulos et al. 2020) ═══

def phi(x: Tensor) -> Tensor:
    """特征映射 φ(x) = elu(x) + 1（保证非负 ⇒ 分母为正、无除零）。"""
    return F.elu(x) + 1.0


class DepthwiseConv(nn.Module):
    """逐通道 3×3 卷积 + 残差（局部混合）。

    **零初始化** ⇒ 初始时 `y + conv(y) == y`（恒等）, 不破坏训练初期的
    "纯线性注意力"行为, 之后按需学出局部性（MLLA 的做法）。
    """

    def __init__(self, dim: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        B, N, D = x.shape
        y = x.transpose(1, 2).reshape(B, D, h, w)
        y = y + self.conv(y)
        return y.reshape(B, D, N).transpose(1, 2)


class LinearAttention(nn.Module):
    """核形式线性注意力（双向, 无因果掩码）。

        out_i = Σ_j φ(q_i)·φ(k_j) v_j / (φ(q_i)·Σ_j φ(k_j))
              = (φ(Q) (φ(K)^T V)) / (φ(Q) Σ_j φ(K_j))

    先聚合 KV 统计量 (B,H,d,d) 再乘 Q ⇒ 对序列长度 N 线性。

    ⚠️ **数值稳定性（2026-10-15 实测踩坑, 这不是可选项）**
    elu+1 核形式没有 softmax 的归一化, `Σ_j φ(k_j)` 与 `Σ_j φ(k_j)v_jᵀ` 会随
    qkv 权重增大而**无界增长**; 在 bf16 下（尾数 8 位 ≈ 3 位十进制）分子分母
    都到 1e3 量级时相对误差 ~1e-3, 噪声经 13 层放大 ⇒ **梯度间歇性爆炸**。
    实测（K=64/bs128/lr3e-4）: 前 5000 步一切正常（val PSNR 19.58dB @ep5）,
    随后 grad_norm 从 0.6 跳到 26 → 338 → 1.2e6 → 3e8, 损失 0.32→0.96,
    PSNR 掉到 11.8dB 且**不可恢复**。三处修复（缺一不可）：

      1. **QK-Norm**（`qk_norm=True`, 默认开）: 在 φ 之前对每个 head 的 q/k 做
         LayerNorm(head_dim) ⇒ φ 的输出被钉在 [0, ~4], `Σφ(k)` 有界,
         分子分母不再随训练漂移（ViT-22B / FLatten 的同类做法）;
      2. **核内强制 fp32**: `.float()` 还不够 —— autocast 会把 fp32 的 matmul
         再降回 bf16, 必须用 `torch.autocast(enabled=False)` 包住聚合段
         （该段算力占比 <1%, 几乎不影响吞吐）;
      3. **梯度爆炸跳步护栏**（在 train 侧, `--skip_grad`）: 前向产出巨大
         activation 时参数本身还是好的, 只要**不做那一步优化器更新**就不会坏。

    分母 +1e-6 防除零（φ≥1 时理论不会发生, 但低精度下仍稳妥）。
    """

    def __init__(self, dim: int, heads: int = 8, dwconv: bool = True,
                 qk_norm: bool = True):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.local = DepthwiseConv(dim) if dwconv else None
        # 每 head 的 QK LayerNorm（参数极少: 13 层 × 2 × 2×56 ≈ 2.9k）
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None

    def forward(self, x: Tensor, h: int = 0, w: int = 0,
                n_prefix: int = 0) -> Tensor:
        """x: (B, n_prefix + h*w, D); 局部混合只作用在 patch 段（前 n_prefix 个
        token 是 cls/specials, 没有 2-D 网格语义, 不参与卷积）。

        `h/w` 默认 0：只有 `dwconv=True` 时才会用到（解码器侧不构造 DWConv,
        故可省略）。
        """
        if self.local is not None and n_prefix < x.shape[1]:
            pre = x[:, :n_prefix]
            pat = self.local(x[:, n_prefix:], h, w)
            x = torch.cat([pre, pat], dim=1) if n_prefix > 0 else pat
        B, N, D = x.shape
        H, d = self.heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, N, H, d).transpose(1, 2)           # (B,H,N,d)
        k = k.reshape(B, N, H, d).transpose(1, 2)
        v = v.reshape(B, N, H, d).transpose(1, 2)
        if self.q_norm is not None:                         # 稳定性修复 1
            q = self.q_norm(q)
            k = self.k_norm(k)
        out_dtype = q.dtype
        # 稳定性修复 2: 聚合段强制 fp32（autocast 会忽略 .float(), 必须关掉）
        with torch.autocast(device_type=x.device.type, enabled=False):
            qf = phi(q.float())
            kf = phi(k.float())
            vf = v.float()
            kv = kf.transpose(-1, -2) @ vf                  # (B,H,d,d)
            zs = kf.sum(dim=-2)                             # (B,H,d)  fp32 累加
            out = qf @ kv / (qf @ zs.unsqueeze(-1) + 1e-6)  # (B,H,N,d)
        out = out.to(out_dtype).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class LinearAttentionBlock(nn.Module):
    """pre-norm: x + LinearAttn(LN(x)) → x + FFN(LN(x))"""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0,
                 dwconv: bool = True, qk_norm: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LinearAttention(dim, heads, dwconv, qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    def forward(self, x: Tensor, h: int, w: int, n_prefix: int = 0) -> Tensor:
        x = x + self.attn(self.norm1(x), h, w, n_prefix)
        x = x + self.mlp(self.norm2(x))
        return x


# ═══ 线性注意力编码器（从零训练, 无预训练权重）═══

class LinearAttentionEncoder(nn.Module):
    """patch embed + register 式 specials + L 层线性注意力 → (z_cls, z_s)。

    序列 = `[cls(1); specials(K); patches(N)]`（与主线 register 式同口径）:
    specials 直接进主干、与 patches 双向交互 ⇒ z_s 由"内容路由"学出,
    而不是"无内容输入的可学习常量"。主干全双向（重建无因果需求）。
    序列总长 = 1 + K + N = 261 (K=64, N=196), 线性注意力对其为 O(N) 聚合。
    """

    def __init__(self, dim: int = 448, depth: int = 13, heads: int = 8,
                 mlp_ratio: float = 4.0, patch: int = 16, img_size: int = 224,
                 num_specials: int = 64, dwconv: bool = True,
                 qk_norm: bool = True, drop_rate: float = 0.0,
                 special_init_std: float = 0.02):
        super().__init__()
        assert img_size % patch == 0, f"img_size={img_size} 须被 patch={patch} 整除"
        self.patch = patch
        self.img_size = img_size
        self.num_patches = (img_size // patch) ** 2
        self.num_specials = num_specials
        self.dim = dim

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.special_tokens = nn.Parameter(
            torch.randn(1, num_specials, dim) * special_init_std)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        self.pos_drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()
        self.blocks = nn.ModuleList([
            LinearAttentionBlock(dim, heads, mlp_ratio, dwconv, qk_norm)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.special_tokens, std=special_init_std)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _pos(self, n: int) -> Tensor:
        """位置编码; n != num_patches 时线性插值（便于小分辨率冒烟）。"""
        if n == self.num_patches:
            return self.pos_embed
        pos = F.interpolate(self.pos_embed.transpose(1, 2), size=(n,),
                            mode="linear", align_corners=False)
        return pos.transpose(1, 2)

    def forward(self, pixel_values: Tensor,
                return_seq: bool = False) -> Tuple[Tensor, ...]:
        x = pixel_values
        B, C, H, W = x.shape
        assert H % self.patch == 0 and W % self.patch == 0, \
            f"{H}x{W} 不是 patch={self.patch} 的整数倍"
        h, w = H // self.patch, W // self.patch
        n = h * w
        p = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B,n,dim)
        p = self.pos_drop(p + self._pos(n))
        seq = torch.cat([self.cls_token.expand(B, -1, -1),
                         self.special_tokens.expand(B, -1, -1), p], dim=1)
        n_prefix = 1 + self.num_specials
        for blk in self.blocks:
            seq = blk(seq, h, w, n_prefix)
        seq = self.norm(seq)
        if return_seq:
            # E-B3: 额外回**末层 LayerNorm 后的 patch 段**（给 GrowthBlock 读; 默认关）
            return seq[:, :1], seq[:, 1:1 + self.num_specials], seq[:, 1 + self.num_specials:]
        return seq[:, :1], seq[:, 1:1 + self.num_specials]


# ═══ 消融臂: 普通 (softmax) 注意力编码器 ═══
#   2026-10-16 用户要求: 「把编码器换成普通的 transformer, 跑 BPTT」。
#   本节的 block 与 LinearAttentionBlock **结构逐项对应**（pre-norm: 注意力 →
#   残差 → FFN → 残差, GELU, mlp_ratio=4）, **唯一自变量 = 注意力形式**:
#       线性核注意力 (φ=elu+1, O(N))  →  标准 softmax 缩放点积注意力 (O(N²))
#   参数量天然对齐: 普通块少了 DWConv(9D+9) 与 QK-Norm(4·head_dim) 两项,
#   dim=448/depth=13 时 **31.848M vs 31.909M（−0.19%）** ⇒ 编码器体量不变,
#   对比可归因到注意力形式本身（见 __main__ §9 实测断言）。

class StandardAttention(nn.Module):
    """标准多头缩放点积注意力（softmax, 双向, 无因果掩码）。

    与 `LinearAttention` 的接口差异: 不需要 `h/w/n_prefix`（没有 DWConv 局部
    混合, 因而也不存在"只卷 patch 段"的问题）。

    为什么**不**需要 `LinearAttention` 那套数值稳定性修复:
        softmax 天然把每行权重归一化到 [0,1] 且和为 1 ⇒ 输出是 value 的凸组合,
        量级被 value 钉住, 不会像 elu+1 核形式那样随 qkv 权重无界增长。
        因此这里用 `F.scaled_dot_product_attention`（PyTorch 自选 flash /
        mem-efficient 后端, 自带 1/√d 缩放）, 直接吃 bf16 autocast。
        `qk_norm` 默认关闭（普通 transformer 的原貌）; 置 True 可做 QK-Norm 变体。
    """

    def __init__(self, dim: int, heads: int = 8, qk_norm: bool = False):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None

    def forward(self, x: Tensor) -> Tensor:
        B, N, D = x.shape
        H, d = self.heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, N, H, d).transpose(1, 2)            # (B,H,N,d)
        k = k.reshape(B, N, H, d).transpose(1, 2)
        v = v.reshape(B, N, H, d).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)        # softmax(QKᵀ/√d)V
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class StandardAttentionBlock(nn.Module):
    """pre-norm: x + MHSA(LN(x)) → x + FFN(LN(x))（与 LinearAttentionBlock 同构）。

    forward 保留 `(x, h, w, n_prefix)` 签名（与线性块一致, 便于编码器统一循环）,
    但普通注意力不使用这些参数（无局部混合）。
    """

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0,
                 qk_norm: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = StandardAttention(dim, heads, qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    def forward(self, x: Tensor, h: int = 0, w: int = 0,
                n_prefix: int = 0) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class StandardAttentionEncoder(nn.Module):
    """`LinearAttentionEncoder` 的**普通 transformer** 对应体（消融臂）。

    token 化逐位相同: `[cls(1); specials(K); patches(N)]` + learnable pos,
    patch_embed 同 Conv2d(3→dim, k=patch, s=patch), 末尾 LayerNorm, 返回
    `(z_cls, z_s)`。**只把 13 层线性注意力块换成 13 层标准 softmax 注意力块。**
    """

    def __init__(self, dim: int = 448, depth: int = 13, heads: int = 8,
                 mlp_ratio: float = 4.0, patch: int = 16, img_size: int = 224,
                 num_specials: int = 64, qk_norm: bool = False,
                 drop_rate: float = 0.0, special_init_std: float = 0.02):
        super().__init__()
        assert img_size % patch == 0, f"img_size={img_size} 须被 patch={patch} 整除"
        self.patch = patch
        self.img_size = img_size
        self.num_patches = (img_size // patch) ** 2
        self.num_specials = num_specials
        self.dim = dim

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.special_tokens = nn.Parameter(
            torch.randn(1, num_specials, dim) * special_init_std)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        self.pos_drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()
        self.blocks = nn.ModuleList([
            StandardAttentionBlock(dim, heads, mlp_ratio, qk_norm)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.special_tokens, std=special_init_std)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _pos(self, n: int) -> Tensor:
        """位置编码; n != num_patches 时线性插值（便于小分辨率冒烟）。"""
        if n == self.num_patches:
            return self.pos_embed
        pos = F.interpolate(self.pos_embed.transpose(1, 2), size=(n,),
                            mode="linear", align_corners=False)
        return pos.transpose(1, 2)

    def forward(self, pixel_values: Tensor,
                return_seq: bool = False) -> Tuple[Tensor, ...]:
        x = pixel_values
        B, C, H, W = x.shape
        assert H % self.patch == 0 and W % self.patch == 0, \
            f"{H}x{W} 不是 patch={self.patch} 的整数倍"
        h, w = H // self.patch, W // self.patch
        n = h * w
        p = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B,n,dim)
        p = self.pos_drop(p + self._pos(n))
        seq = torch.cat([self.cls_token.expand(B, -1, -1),
                         self.special_tokens.expand(B, -1, -1), p], dim=1)
        n_prefix = 1 + self.num_specials
        for blk in self.blocks:
            seq = blk(seq, h, w, n_prefix)
        seq = self.norm(seq)
        if return_seq:
            # E-B3: 额外回**末层 LayerNorm 后的 patch 段**（给 GrowthBlock 读; 默认关）
            return seq[:, :1], seq[:, 1:1 + self.num_specials], seq[:, 1 + self.num_specials:]
        return seq[:, :1], seq[:, 1:1 + self.num_specials]


# 编码器名 → 构造函数的注册表（`enc_attn` 的合法取值; 见 LinAttnConfig）
ENCODER_REGISTRY = {
    "linear": "LinearAttentionEncoder",
    "linattn": "LinearAttentionEncoder",
    "std": "StandardAttentionEncoder",
    "standard": "StandardAttentionEncoder",
    "softmax": "StandardAttentionEncoder",
}


# ═══ 像素头（与主线 PixelHead 同结构, patch_px 泛化到 16×16×3）═══

class PixelHead(nn.Module):
    """(...,N,dim) → (...,N,patch_px); 2 层 MLP + GELU, 输出不加激活。"""

    def __init__(self, dim: int, patch_px: int = 16 * 16 * 3, hidden: int = 1024):
        super().__init__()
        self.patch_px = patch_px
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, patch_px))

    def forward(self, feat: Tensor) -> Tensor:
        return self.net(feat)


# ═══ 标准（普通 softmax）注意力解码器 ═══

class StandardAttentionDecoder(nn.Module):
    """输出查询式 + 普通 softmax 注意力 Transformer 解码器（单步并行）。

    与主线 `OutputQueryDecoder` 的**接口**一致 (z_cls, z_s) → (B,N,patch_px),
    区别只在内部: 这里用 `nn.TransformerDecoder`（多头**softmax** 注意力:
    查询自注意力 + 对 memory 的交叉注意力 + FFN, pre-norm）堆叠 depth 层,
    memory = `[z_cls; z_s]` 一次算完, 不做循环读出（见文件头"刻意偏离"）。

    查询基行 k ↔ patch k（Perceiver IO 口径, 行数恒为 N）;
    `query_base` 静态 + `query_pos` 可学习位置; 两者相加后全 batch 共享。
    """

    def __init__(self, enc_dim: int = 448, dim: int = 512, depth: int = 7,
                 heads: int = 8, mlp_ratio: float = 4.0, patch: int = 16,
                 num_patches: int = 196, num_specials: int = 64,
                 pixel_hidden: int = 1024, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.enc_dim = enc_dim
        self.dim = dim
        self.num_patches = num_patches
        self.num_specials = num_specials
        self.patch_px = 3 * patch * patch

        self.mem_proj = (nn.Identity() if enc_dim == dim
                         else nn.Linear(enc_dim, dim))
        self.mem_norm = nn.LayerNorm(dim)
        self.query_base = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.stack = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=dim, nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True),
            num_layers=depth)
        self.norm_out = nn.LayerNorm(dim)
        self.pixel_head = PixelHead(dim, self.patch_px, pixel_hidden)
        nn.init.trunc_normal_(self.query_base, std=0.02)
        nn.init.trunc_normal_(self.query_pos, std=0.02)

    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5) -> Tensor:
        assert z_cls.dim() == 3 and z_s.dim() == 3, \
            f"z_cls/z_s 须为 (B,·,D), got {tuple(z_cls.shape)}/{tuple(z_s.shape)}"
        assert z_cls.shape[1] == 1, f"z_cls 应为 1 列, got {z_cls.shape[1]}"
        assert z_s.shape[1] == self.num_specials, \
            f"z_s 列数 {z_s.shape[1]} != num_specials={self.num_specials}"
        assert z_cls.shape[0] == z_s.shape[0], "batch 不一致"
        mem = torch.cat([z_cls, z_s], dim=1)                # (B,1+K,D_enc)
        mem = self.mem_norm(self.mem_proj(mem))             # (B,1+K,D_dec)
        if mem_extra is not None:
            # E-B3 生长 token（已在 GrowthBlock 内带位置/步嵌入）直接接在 z_s 之后;
            # 单步解码一次性读全量。halt_target 在单步（无 carry）下无意义, 忽略。
            assert mem_extra.dim() == 3 and mem_extra.shape[2] == self.dim, \
                f"mem_extra 须为 (B,M,{self.dim}), got {tuple(mem_extra.shape)}"
            mem = torch.cat([mem, mem_extra.to(mem.dtype)], dim=1)
        B = mem.shape[0]
        tgt = (self.query_base + self.query_pos).unsqueeze(0).expand(B, -1, -1)
        y = self.stack(tgt, mem)                            # (B,N,D_dec)
        return self.pixel_head(self.norm_out(y))            # (B,N,patch_px)


# ═══ 逐步（循环）读出：平方块读窗口 + BPTT carry（与主线 model_v2 同口径）═══
#   本节的 square_block_starts / step_windows 是主线 model_v2 同名函数的本地副本,
#   语义**逐位一致**（自检 §8 直接与主线对拍, 防止两处口径漂移）。

def square_block_starts(num_patches: int) -> list:
    """步集 = {k² | 1 ≤ k² ≤ num_patches}（主线同式）。

    N=196 → [1,4,9,…,196]（14 步）; K=64 → [1,4,9,16,25,36,49,64]（**8 步**）。
    块 k = [k², min((k+1)²−1, N)] —— 步值即"该步读完前 k² 个 token"。
    """
    K = math.isqrt(int(num_patches))
    return [k * k for k in range(1, K + 1)]


def scaled_square_cumsum(num_specials: int, num_steps: int) -> list:
    """「固定 T 步 × 总预算 K」的 square 形状缩放假定（2026-10-19 K-sweep 消融）。

    原生 square 计划在 T 步下的块尺寸是 `2i+1`（首步另含 z_cls），全部读完时
    累计 = (T+1)²−1 个 z_s。把它**按比例缩放到总预算 K**:
        C_i = round(K · ((i+1)²−1) / ((T+1)²−1))   (i = 1..T, C_T = K)
    再做「每步 ≥1、严格递增、C_T=K」的确定性修正。
    · K = T² 时近似原生 square（原生在 K=T² 处把末块裁成 1 个 token, 是边界裁剪）;
    · 用途: K 与步数解耦的受控消融（K=8/12/16/24/32 都固定 T=8 步）。
    返回长度 T 的累计 z_s 数列表, 直接喂给 `step_windows(..., plan="cumulative")`。
    """
    assert num_steps >= 1, f"num_steps={num_steps} 须 ≥1"
    assert num_specials >= num_steps, \
        f"固定 {num_steps} 步每步至少 1 个 token ⇒ 须 K≥T, got K={num_specials}"
    denom = (num_steps + 1) ** 2 - 1
    cs = [int(math.floor(num_specials * ((i + 1) ** 2 - 1) / denom + 0.5))
          for i in range(1, num_steps + 1)]
    cs = [max(1, c) for c in cs]
    for i in range(1, num_steps):                       # 严格递增（前向修正）
        cs[i] = max(cs[i], cs[i - 1] + 1)
    cs[-1] = int(num_specials)
    for i in range(num_steps - 2, -1, -1):              # 尾部贴 K 后回压
        cs[i] = min(cs[i], cs[i + 1] - 1)
    assert cs[0] >= 1 and cs[-1] == num_specials, cs
    assert all(cs[i] < cs[i + 1] for i in range(num_steps - 1)), cs
    return cs


def step_windows(num_specials: int, steps, plan: str = "square",
                 block: int = 0) -> list:
    """每个采样步在 A 坐标（0=z_cls, 1..K=z_s）下的读窗口 `[(lo, hi), …]`。

    与主线 `model_v2.step_windows` **逐位一致**（自检 §8 对拍）:
      · `plan="square"`（默认）: k=⌊√t⌋, hi=min((k+1)²−1, K);
        非首步 lo=max(k²,1); 首步 lo=0（额外含 z_cls）。
      · `plan="fixed"`: k=t, hi=min(k·block, K); 非首步 lo=(k−1)·block+1。
      · `plan="cumulative"`（新增, 2026-10-19）: `steps` 直接是**每步累计读入的
        z_s 数** C_1<…<C_T=K（见 `scaled_square_cumsum`）; 首步窗口 [0,C_1]
        （额外含 z_cls）, 其余 [C_{i−1}+1, C_i]。用于「固定 T 步 + 总预算 K」
        的受控消融。⚠️ 只有本仓库实验版支持, 主线 model_v2 无此 plan。
    """
    assert plan in ("square", "fixed", "cumulative"), f"未知 plan={plan}"
    if plan == "fixed":
        assert block >= 1, f"plan=fixed 须 block ≥1, got {block}"
    if plan == "cumulative":
        cum = [int(x) for x in steps]
        assert len(cum) >= 1, "plan=cumulative 须给出非空累计步集"
        assert all(cum[i] < cum[i + 1] for i in range(len(cum) - 1)), \
            f"plan=cumulative 的 steps 须严格递增, got {cum}"
        # 末项 ≤ K: 允许「截断档」（只读前 C_T 个 z_s, 零训练复用 K=64 ckpt 评小预算）;
        # 训练脚本给的是 scaled_square_cumsum(K,T) ⇒ 末项恰好 = K。
        assert cum[0] >= 1 and cum[-1] <= num_specials, \
            f"plan=cumulative 须首项≥1 且末项≤K={num_specials}, got {cum}"
        return [(0 if i == 0 else cum[i - 1] + 1, c) for i, c in enumerate(cum)]
    out = []
    for i, t in enumerate(steps):
        if plan == "fixed":
            k = int(t)
            hi = min(k * block, num_specials)
            lo = 0 if i == 0 else (k - 1) * block + 1
        else:
            k = math.isqrt(int(t))
            hi = min((k + 1) ** 2 - 1, num_specials)
            lo = 0 if i == 0 else max(k * k, 1)
        assert lo <= hi, \
            f"步 {t} 的读窗口 [{lo},{hi}] 为空 (K={num_specials}, plan={plan})"
        out.append((lo, hi))
    return out


# ═══ E-B2 损失侧动态停机（P1 区域损失 / 软停机）═══
#   与主线 `model_v2.region_slices` 同式（doc/2026-09-07/DESIGN_v2_region_loss.md §2.1）:
#     region t = [⌊N·t/T⌋, ⌊N·(t+1)/T⌋)   t = 0..T−1
#   互不相交、连续覆盖 [0,N)、大小差 ≤1、N≥T 时每区非空。
#   全部「新增 + 默认关」: 默认 dh_mode=0 走原平权整图损失, 逐位不变。

def region_slices(num_patches: int, num_steps: int) -> List[Tuple[int, int]]:
    """把 N 个 patch 行按步数 T 均分成 T 个连续半开区间（整数除法, 无浮点误差）。"""
    assert num_steps >= 1, f"num_steps={num_steps} 须 ≥1"
    assert num_patches >= num_steps, \
        f"region_slices 要求 N≥T（否则有空区 ⇒ mean=NaN）: N={num_patches}, T={num_steps}"
    return [((num_patches * t) // num_steps, (num_patches * (t + 1)) // num_steps)
            for t in range(num_steps)]


def halt_keep_mask(err_prev: Tensor, quantile: float) -> Tensor:
    """按**上一步逐 patch 误差**的**每图**分位给出"继续监督"掩码（软停机, E-B2 臂 3/4）。

    `err_prev`: (B,N) 上一步的逐 patch 重建误差（调用方须已 detach）。
    语义: `quantile=q` ⇒ 每图取误差的 q 分位阈值为 τ, **保留 err ≥ τ** 的 patch
    （即"误差最大的 (1−q) 比例"继续参与监督; q=0.5 ⇒ 保留最大 50%）。
    q≤0 ⇒ 全保留（退化 = 不平权掩码）; q≥1 ⇒ 只保留每图最大误差的 patch。
    返回 (B,N) bool。分位按图算（不跨 batch 混）, 与"每图自适应"口径一致。
    """
    assert err_prev.dim() == 2, f"err_prev 须为 (B,N), got {tuple(err_prev.shape)}"
    q = float(min(max(float(quantile), 0.0), 1.0))
    if q <= 0.0:
        return torch.ones_like(err_prev, dtype=torch.bool)
    e = err_prev.detach().float()
    thr = torch.quantile(e, q, dim=1, keepdim=True)          # (B,1) 每图分位
    return e >= thr


def parse_loss_weights(spec) -> Tuple[float, ...]:
    """把 CLI/配置里的权重写法统一解析成 tuple：支持逗号或空格分隔的字符串/列表。

    空（None/""/[]）⇒ `()` = 平权（默认路径）; 例: ``"2.5,2,1.5,1.25,1,1,1,1"``。
    """
    if spec is None:
        return ()
    if isinstance(spec, (int, float)):
        return (float(spec),)
    if isinstance(spec, str):
        spec = spec.replace(",", " ").split()
    out: List[float] = []
    for v in spec:
        for tok in str(v).replace(",", " ").split():
            out.append(float(tok))
    return tuple(out)


class GrowthBlock(nn.Module):
    """E-B3 方案 a: **共享的生长块**（读侧生长, ALIT 式自适应记忆）。

    机制（每步新增 `num_grow` 个生长 token）::

        L_it = GrowthBlock([L_{i(t-1)} ; patch_feat])          # 共享权重, 每步调一次
        L_all = cat([L_1, …, L_it])                             # 累计
        解码器读集合 = [z_cls ; z_s ; L_1 … L_it]               # 逐步变长

    · `patch_feat` = 编码器**末层 LayerNorm 后**的 patch 段（N 个 token, 维度 enc_dim）,
      经 `patch_proj` 投到 refiner_dim;
    · `L_{i(t-1)}` = 之前已生成的生长 token（第一步为 None）⇒ 新 token 既读像素特征
      也读已有记忆; 每步用可学习的 `grow_queries` + `step_embed` 作 query;
    · `num_layers` 层 cross-attention（每层: cross-attn + FFN, pre-norm）+ 输出投影到 dec_dim。

    **参数量（d=256, 1 层）≈ 1.05 M; 2 层 ≈ 1.84 M**（见 __main__ §11 实测断言）。
    全部 key 只在本模块 ⇒ 旧 ckpt（refiner 关）strict 载入不受影响。
    """

    def __init__(self, dim: int = 256, heads: int = 8, mlp_ratio: float = 4.0,
                 patch_dim: int = 448, num_grow: int = 16, out_dim: int = 512,
                 num_layers: int = 1, max_steps: int = 32):
        super().__init__()
        assert dim % heads == 0, f"refiner_dim={dim} 须被 heads={heads} 整除"
        self.dim, self.num_grow, self.out_dim = dim, num_grow, out_dim
        self.patch_proj = nn.Linear(patch_dim, dim)
        self.grow_queries = nn.Parameter(torch.zeros(1, num_grow, dim))
        self.step_embed = nn.Parameter(torch.zeros(max_steps, dim))
        hidden = int(dim * mlp_ratio)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm_q": nn.LayerNorm(dim),
                "norm_kv": nn.LayerNorm(dim),
                "cross": nn.MultiheadAttention(dim, heads, batch_first=True,
                                               dropout=0.0),
                "norm_ff": nn.LayerNorm(dim),
                "ffn": nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                     nn.Linear(hidden, dim)),
            }) for _ in range(int(num_layers))])
        self.norm_out = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, out_dim)
        nn.init.trunc_normal_(self.grow_queries, std=0.02)

    def to_dec(self, hidden: Tensor) -> Tensor:
        """内部 refiner_dim 的生长 token → 解码器维度（读出集合用）。"""
        return self.out_proj(self.norm_out(hidden))

    def forward(self, latents: Optional[Tensor], patch_feats: Tensor,
                step_idx: int = 0) -> Tensor:
        """`latents` (B,M,dim) 或 None（第一步; **内部 refiner_dim**, 即上一步
        `forward` 的返回, 不是 `to_dec` 之后的）; `patch_feats` (B,N,patch_dim);
        返回本步新增的 (B, num_grow, **dim**) 生长 token（内部表示）。
        读出集合用的解码器维度表示请再调 `to_dec()`
        （见 `SRPhase1LinAttn._grow_tokens`）。"""
        pf = self.patch_proj(patch_feats)
        ctx = pf if latents is None else torch.cat([latents, pf], dim=1)
        si = min(int(step_idx), self.step_embed.shape[0] - 1)
        q = (self.grow_queries + self.step_embed[si]).expand(pf.shape[0], -1, -1)
        for layer in self.layers:
            h = q + layer["cross"](layer["norm_q"](q), layer["norm_kv"](ctx),
                                   layer["norm_kv"](ctx), need_weights=False)[0]
            q = h + layer["ffn"](layer["norm_ff"](h))
        return q


def _step_mem_with_extra(mem: Tensor, lo: int, hi: int, base_len: int,
                         mem_extra: Optional[Tensor], extra_per_step: int,
                         step_idx: int) -> Tensor:
    """循环解码器的单步 memory = `mem[lo:hi+1]` + 到本步为止已生成的生长 token。

    `extra_per_step>0` ⇒ 第 si 步读前 `extra_per_step·(si+1)` 个生长 token（累计生长）;
    `extra_per_step<=0` ⇒ 每步都读全量（用于非逐步对齐的调用）。默认 `mem_extra=None`
    ⇒ 逐位返回原 `mem[:, lo:hi+1]`（旧路径）。
    """
    step_mem = mem[:, lo:hi + 1]
    if mem_extra is None:
        return step_mem
    if int(extra_per_step) > 0:
        n_ex = min(int(extra_per_step) * (int(step_idx) + 1), mem_extra.shape[1])
    else:
        n_ex = mem_extra.shape[1]
    return torch.cat([step_mem, mem[:, base_len:base_len + n_ex]], dim=1)


class RecurrentOutputQueryDecoder(nn.Module):
    """主线口径的**循环读出**解码器（普通 softmax 注意力 stack 复用 T 次）。

    与 `StandardAttentionDecoder` **参数形状逐 key 一致**（同名子模块
    mem_proj/mem_norm/query_base/query_pos/stack/norm_out/pixel_head）
    ⇒ 可直接 `load_state_dict` 做 warm start; 额外只多一个**零初始化**的
    `mem_pos`（(1,K+1,dim)，给 memory 位置信息, 初始为恒等不改变行为）。

    机制（与 `model_v2.OutputQueryDecoder` 同构）:
        Y = query_base + query_pos                    ← step1 查询
        for 步 t（读窗口 lo..hi = 该步自己那块 z_s）:
            Y = stack(Y, mem[:, lo:hi+1])             ← 自注意力 + 交叉注意力到本块
            out_t = pixel_head(norm_out(Y))           ← 该步对**全部 N 个 patch** 的直接预测
            Y = query_base + Y                        ← carry（**BPTT, 不 detach**）
    返回 (B, T, N, patch_px)；训练损失 = 各步直接预测的**平权**像素 L1（主线同款）。

    与单步版的关系: T=1 时退化为单步版（只是多了一个零初始化 mem_pos）。
    """

    def __init__(self, enc_dim: int = 448, dim: int = 512, depth: int = 7,
                 heads: int = 8, mlp_ratio: float = 4.0, patch: int = 16,
                 num_patches: int = 196, num_specials: int = 64,
                 pixel_hidden: int = 1024, dropout: float = 0.0,
                 steps=None, step_plan: str = "square", block: int = 0):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.enc_dim, self.dim = enc_dim, dim
        self.num_patches, self.num_specials = num_patches, num_specials
        self.patch_px = 3 * patch * patch

        self.mem_proj = (nn.Identity() if enc_dim == dim
                         else nn.Linear(enc_dim, dim))
        self.mem_norm = nn.LayerNorm(dim)
        self.query_base = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.stack = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=dim, nhead=heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True),
            num_layers=depth)
        self.norm_out = nn.LayerNorm(dim)
        self.pixel_head = PixelHead(dim, self.patch_px, pixel_hidden)
        # memory 位置编码（零初始化 ⇒ 初始恒等, 不破坏 warm start）
        self.mem_pos = nn.Parameter(torch.zeros(1, num_specials + 1, dim))

        self.steps = ([int(x) for x in steps] if steps
                      else square_block_starts(num_specials))
        self.step_plan, self.block = step_plan, int(block)
        self.windows = step_windows(num_specials, self.steps, step_plan, self.block)
        self.last_windows = self.windows

    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5,
                mem_per_step: Optional[list] = None) -> Tensor:
        assert z_cls.dim() == 3 and z_s.dim() == 3, "z_cls/z_s 须为 (B,·,D)"
        assert z_cls.shape[1] == 1 and z_s.shape[1] == self.num_specials, \
            f"z_cls 应 1 列 / z_s 应 {self.num_specials} 列"
        if mem_per_step is not None:
            assert len(mem_per_step) == len(self.windows), \
                f"嵌套前缀数 {len(mem_per_step)} != 解码步数 {len(self.windows)}"
        mem = torch.cat([z_cls, z_s], dim=1)                # (B,1+K,D_enc)
        mem = self.mem_norm(self.mem_proj(mem)) + self.mem_pos
        base_len = mem.shape[1]
        if mem_extra is not None:
            assert mem_extra.dim() == 3 and mem_extra.shape[2] == self.dim, \
                f"mem_extra 须为 (B,M,{self.dim}), got {tuple(mem_extra.shape)}"
            mem = torch.cat([mem, mem_extra.to(mem.dtype)], dim=1)
        B = mem.shape[0]
        base = (self.query_base + self.query_pos).unsqueeze(0).expand(B, -1, -1)
        Y = base
        Ys, pixs, halt_masks = [], [], []
        for si, (lo, hi) in enumerate(self.windows):
            if mem_per_step is not None:
                # 嵌套臂: 第 si 步读**该步的前缀重建**整块 (B,1+K,D_enc)
                _m = mem_per_step[si]
                assert _m.dim() == 3 and _m.shape[0] == B \
                    and _m.shape[1] == self.num_specials + 1, \
                    f"mem_per_step[{si}] 形状 {tuple(_m.shape)} 须 (B,{self.num_specials + 1},·)"
                Y = self.stack(Y, self.mem_norm(self.mem_proj(_m)) + self.mem_pos)
            else:
                Y = self.stack(Y, _step_mem_with_extra(
                    mem, lo, hi, base_len, mem_extra, extra_per_step, si))  # 只读本步那块
            Ys.append(Y)
            if halt_target is not None:
                # E-B2 臂 4: 本步像素预测 → 逐 patch 误差 ⇒ "已完成" patch 的 carry 行
                # 做 **stop-gradient**（切断它们经自注意力/交叉注意力污染后步的梯度路径）
                pix_t = self.pixel_head(self.norm_out(Y))
                pixs.append(pix_t)
                keep = halt_keep_mask(
                    (pix_t - halt_target).abs().mean(-1).detach(), halt_quantile)
                halt_masks.append(keep)
            else:
                pix_t = None
            Y = self.query_base.unsqueeze(0) + Y            # carry = BPTT（不 detach）
            if halt_target is not None:
                Y = torch.where(halt_masks[-1].unsqueeze(-1), Y, Y.detach())
        self.last_Y_list = list(Ys)                         # 每步 carry 前的 Y（逐步分析/自检）
        Ys = torch.stack(Ys, dim=1)                         # (B,T,N,dim)
        self.last_Y = Ys
        self.last_halt_masks = halt_masks or None
        if halt_target is not None:
            self.last_pix_per_step = torch.stack(pixs, dim=1)
            return self.last_pix_per_step                   # (B,T,N,patch_px)
        return self.pixel_head(self.norm_out(Ys))           # (B,T,N,patch_px)


# ═══ 读出方式对照臂: **并行读出**（v9 口径: 无 carry, T 步一次前向）═══
#   2026-11-16 用户要求「在 in100 上与循环重建谁优谁劣」。两者共用同一份 encoder /
#   解码器层 / 像素头 / 初始化（参数逐 key 同名同形, 只多 (T,dim) 的 step_emb）,
#   唯一差别是**怎么读 memory**:
#     · 循环版 `RecurrentOutputQueryDecoder`: 逐步调 stack T 次, 第 t 步只读自己那块
#       z_s[lo:hi], 查询由上一步 carry（Y ← query_base + Y, BPTT 不 detach）。
#     · 并行版 `ParallelOutputQueryDecoder`: 把 T 步的查询折进 batch 维 (B·T, N, d),
#       **一次** stack 前向; 第 t 步的可见 key 由 `memory_key_padding_mask` 控制
#       （默认"前缀" = mem 行 0..hi（z_cls + 前 hi 个 z_s）, 另可选 "block"=只读本步块）, 步身份由
#       零初始化 `step_emb` 提供（初始 = 恒等, 不改变查询基行语义）。无 carry ⇒
#       无顺序依赖, 前向/反向都完全并行。
#   输出口径完全一致: (B,T,N,patch_px), 每步直接预测整图, 损失 = 平权逐步像素 L1。

class ParallelOutputQueryDecoder(RecurrentOutputQueryDecoder):
    """并行读出解码器: 与循环版同参数/同接口, 无 carry、所有步一次前向。

    参数对齐: 与 `RecurrentOutputQueryDecoder` 的 state_dict **逐 key 同名同形**
    （mem_proj/mem_norm/query_base/query_pos/stack/norm_out/pixel_head/mem_pos 全同），
    只多一个零初始化的 `step_emb`(1,T,1,dim) ⇒ 可 `load_state_dict(..., strict=False)`
    互换, 做"同一初始化、只换读出方式"的受控对照。`_key_pad` 是派生 buffer
    (persistent=False), 不进 state_dict。
    """

    def __init__(self, *args, read_mode: str = "prefix", **kwargs):
        super().__init__(*args, **kwargs)
        assert read_mode in ("prefix", "block"), \
            f"未知 read_mode={read_mode!r}; 合法值: ['prefix', 'block']"
        self.read_mode = str(read_mode)
        T = len(self.windows)
        assert T >= 1
        self.T = T
        S = self.num_specials + 1
        # 每步可见的 mem 行集合（行 0 = z_cls; 行 r≥1 ↔ z_s[r-1]；window 也是 mem 坐标）
        if self.read_mode == "prefix":
            # 无 carry 的自然对应: 可见 = 累计到本步窗口 hi 的**前缀** mem[0..hi]
            #   = z_cls + z_s[0 : hi]（= v9 的 limits = 1+hi 口径）
            visible = [set(range(0, hi + 1)) for (_lo, hi) in self.windows]
        else:
            # "block": z_cls 恒可见 + **只**本步那块 mem[lo..hi]（无 carry 的严格对照）
            visible = [({0} | set(range(lo, hi + 1))) for (lo, hi) in self.windows]
        self.limits = [max(rows) + 1 for rows in visible]      # 可见 mem 行数
        assert max(self.limits) <= S, (self.limits, S)
        assert all(lo <= hi for lo, hi in self.windows)
        self.step_emb = nn.Parameter(torch.zeros(1, T, 1, self.dim))
        pad = torch.ones(T, S, dtype=torch.bool)              # True = 屏蔽
        for t, rows in enumerate(visible):
            pad[t, sorted(rows)] = False
        self.register_buffer("_key_pad", pad, persistent=False)

    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5) -> Tensor:
        assert mem_extra is None, \
            "并行读出暂不支持 E-B3 生长 token（mem_extra）⇒ 请关掉 refiner"
        assert halt_target is None, \
            "并行读出暂不支持 E-B2 臂 4 的 halt stop-gradient（dh_mode=3）"
        assert z_cls.dim() == 3 and z_s.dim() == 3, "z_cls/z_s 须为 (B,·,D)"
        assert z_cls.shape[1] == 1 and z_s.shape[1] == self.num_specials, \
            f"z_cls 应 1 列 / z_s 应 {self.num_specials} 列, got " \
            f"{tuple(z_cls.shape)}/{tuple(z_s.shape)}"
        B = z_s.shape[0]
        T, N, d = self.T, self.num_patches, self.dim
        mem = torch.cat([z_cls, z_s], dim=1)                  # (B,1+K,D_enc)
        mem = self.mem_norm(self.mem_proj(mem)) + self.mem_pos
        S = mem.shape[1]
        assert S == self.num_specials + 1, S
        # 所有步的查询一次折进 batch 维: (B·T, N, d)
        q = (self.query_base + self.query_pos).unsqueeze(0).unsqueeze(0) + self.step_emb
        q = q.expand(B, T, N, d).reshape(B * T, N, d)
        memx = mem.unsqueeze(1).expand(B, T, S, d).reshape(B * T, S, d)
        pad = self._key_pad.unsqueeze(0).expand(B, T, S).reshape(B * T, S)
        Y = self.stack(q, memx, memory_key_padding_mask=pad)   # (B·T, N, dim)
        Y = Y.reshape(B, T, N, d)
        return self.pixel_head(self.norm_out(Y))               # (B,T,N,patch_px)


# ═══ 消融臂: **全线性** 解码器（编码器 + 解码器都用线性注意力, 配 BPTT）═══
#   2026-10-16 用户要求: 「BPTT 编码解码全线性」。上面已把**编码器**做成可切换的
#   线性/普通注意力; 本节把**解码器**也做成可切换的 —— 自注意力与交叉注意力都由
#   softmax 换成核形式 φ(x)=elu(x)+1 的线性注意力。
#
#   参数量天然对齐: 线性层 = 4D²(自注意力) + 4D²(交叉注意力) + 8D²(FFN) + 3·LayerNorm
#   = 16D² + 9,728 + 2×(4·head_dim)（QK-Norm）
#   ⇒ D=512 时每层 4,204,544 vs nn.TransformerDecoderLayer 的 4,204,032（**+512, +0.012%**）。
#
#   ⚠️ 数值稳定性: 与编码器侧同样的问题 —— elu+1 核形式**没有 softmax 的归一化**,
#   分子分母会随 qkv 权重无界增长, bf16 下会间歇性梯度爆炸（见 LinearAttention
#   docstring 的实测）。因此这里默认 `qk_norm=True`（把 φ 的输出钉住）+ 聚合段强制
#   fp32。解码器侧**不加** DWConv（查询基行没有 2-D 网格语义）。

class LinearCrossAttention(nn.Module):
    """线性注意力**交叉**注意力: query 来自解码器查询行, key/value 来自 memory。

        out_i = (φ(q_i)ᵀ Σ_j φ(k_j) v_jᵀ) / (φ(q_i)ᵀ Σ_j φ(k_j))

    memory 长度 M=1+K（K=64 ⇒ 65）, 查询行数 N=196 ⇒ 复杂度 O(N·M·d), 与 softmax
    交叉注意力的 O(N·M) 同阶（此处 M 很小, 省算力不是动机; 动机是"全线性"这个口径）。
    数值稳定性处理与 `LinearAttention` 一致: 每 head 的 QK LayerNorm + 聚合段 fp32。
    """

    def __init__(self, dim: int, heads: int = 8, qk_norm: bool = True):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        B, N, D = x.shape
        M = mem.shape[1]
        H, d = self.heads, self.head_dim
        q = self.q(x).reshape(B, N, H, d).transpose(1, 2)          # (B,H,N,d)
        k, v = self.kv(mem).chunk(2, dim=-1)
        k = k.reshape(B, M, H, d).transpose(1, 2)                  # (B,H,M,d)
        v = v.reshape(B, M, H, d).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        out_dtype = q.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            qf, kf, vf = phi(q.float()), phi(k.float()), v.float()
            kv = kf.transpose(-1, -2) @ vf                         # (B,H,d,d)
            zs = kf.sum(dim=-2)                                    # (B,H,d)
            out = qf @ kv / (qf @ zs.unsqueeze(-1) + 1e-6)         # (B,H,N,d)
        out = out.to(out_dtype).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class LinearDecoderLayer(nn.Module):
    """pre-norm: x + LinSelfAttn(LN(x)) → x + LinCrossAttn(LN(x), mem) → x + FFN(LN(x))。

    与 `nn.TransformerDecoderLayer(norm_first=True)` **逐项同构**（3 个 LayerNorm、
    GELU FFN、mlp_ratio=4）, 只把两处多头注意力换成线性注意力。
    """

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0,
                 qk_norm: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = LinearAttention(dim, heads, dwconv=False, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = LinearCrossAttention(dim, heads, qk_norm)
        self.norm3 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        x = x + self.self_attn(self.norm1(x))      # dwconv=False ⇒ h/w 不用给
        x = x + self.cross_attn(self.norm2(x), mem)
        x = x + self.ffn(self.norm3(x))
        return x


class LinearAttentionDecoder(nn.Module):
    """输出查询式 + **全线性注意力** stack 解码器（单步并行, T=1）。

    接口与 `StandardAttentionDecoder` 完全一致 `(z_cls, z_s) → (B,N,patch_px)`;
    与 `LinearRecurrentDecoder` **参数逐 key 同名同形** ⇒ 可从单步版热启动做 BPTT 微调。
    """

    def __init__(self, enc_dim: int = 448, dim: int = 512, depth: int = 7,
                 heads: int = 8, mlp_ratio: float = 4.0, patch: int = 16,
                 num_patches: int = 196, num_specials: int = 64,
                 pixel_hidden: int = 1024, dropout: float = 0.0,
                 qk_norm: bool = True, grad_ckpt: bool = False):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 须被 heads={heads} 整除"
        self.enc_dim, self.dim = enc_dim, dim
        self.num_patches, self.num_specials = num_patches, num_specials
        self.patch_px = 3 * patch * patch
        self.qk_norm = bool(qk_norm)
        self.grad_ckpt = bool(grad_ckpt)

        self.mem_proj = (nn.Identity() if enc_dim == dim
                         else nn.Linear(enc_dim, dim))
        self.mem_norm = nn.LayerNorm(dim)
        self.query_base = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        # ModuleList（不是 nn.TransformerDecoder）: 键名与循环版逐 key 对齐
        self.stack = nn.ModuleList([
            LinearDecoderLayer(dim, heads, mlp_ratio, qk_norm)
            for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim)
        self.pixel_head = PixelHead(dim, self.patch_px, pixel_hidden)
        nn.init.trunc_normal_(self.query_base, std=0.02)
        nn.init.trunc_normal_(self.query_pos, std=0.02)

    def _prep(self, z_cls: Tensor, z_s: Tensor) -> Tuple[Tensor, Tensor]:
        assert z_cls.dim() == 3 and z_s.dim() == 3, \
            f"z_cls/z_s 须为 (B,·,D), got {tuple(z_cls.shape)}/{tuple(z_s.shape)}"
        assert z_cls.shape[1] == 1, f"z_cls 应为 1 列, got {z_cls.shape[1]}"
        assert z_s.shape[1] == self.num_specials, \
            f"z_s 列数 {z_s.shape[1]} != num_specials={self.num_specials}"
        assert z_cls.shape[0] == z_s.shape[0], "batch 不一致"
        mem = torch.cat([z_cls, z_s], dim=1)
        return mem, self.mem_norm(self.mem_proj(mem))

    def _run(self, y: Tensor, mem: Tensor) -> Tensor:
        """逐层前向。`grad_ckpt=True` 时对每层做**梯度检查点**（反向重算激活）——
        数学完全等价, 但能把"线性注意力聚合段强制 fp32"产生的中间张量
        （每层每次调用 ~4 个 (B,H,N,d) fp32）从"跨 7 层 × T 步全部保留"变成
        "用完即弃、反向重算", 从而把 BPTT 的 bs=64 从 OOM 拉回可用。
        """
        for layer in self.stack:
            if self.grad_ckpt and self.training:
                y = checkpoint(layer, y, mem, use_reentrant=False)
            else:
                y = layer(y, mem)
        return y

    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5) -> Tensor:
        _, mem = self._prep(z_cls, z_s)
        if mem_extra is not None:
            # E-B3 生长 token（单步一次性读全量; halt_target 在单步下无 carry 可切, 忽略）
            assert mem_extra.dim() == 3 and mem_extra.shape[2] == self.dim, \
                f"mem_extra 须为 (B,M,{self.dim}), got {tuple(mem_extra.shape)}"
            mem = torch.cat([mem, mem_extra.to(mem.dtype)], dim=1)
        B = mem.shape[0]
        tgt = (self.query_base + self.query_pos).unsqueeze(0).expand(B, -1, -1)
        return self.pixel_head(self.norm_out(self._run(tgt, mem)))


class LinearRecurrentDecoder(LinearAttentionDecoder):
    """循环读出（**BPTT** carry）+ 全线性注意力解码器。

    机制与 `RecurrentOutputQueryDecoder` 逐位相同（平方块读窗口 / carry 不 detach /
    各步直接预测整图 / 平权 L1）, 只是 stack 换成线性注意力层。
    与 `LinearAttentionDecoder` 参数逐 key 同名同形, 仅多一个**零初始化** `mem_pos`
    ⇒ 可直接 `load_state_dict` 做阶段 1 → 阶段 2 的热启动。
    """

    def __init__(self, enc_dim: int = 448, dim: int = 512, depth: int = 7,
                 heads: int = 8, mlp_ratio: float = 4.0, patch: int = 16,
                 num_patches: int = 196, num_specials: int = 64,
                 pixel_hidden: int = 1024, dropout: float = 0.0,
                 qk_norm: bool = True, steps=None, step_plan: str = "square",
                 block: int = 0, grad_ckpt: bool = False):
        super().__init__(enc_dim=enc_dim, dim=dim, depth=depth, heads=heads,
                         mlp_ratio=mlp_ratio, patch=patch,
                         num_patches=num_patches, num_specials=num_specials,
                         pixel_hidden=pixel_hidden, dropout=dropout,
                         qk_norm=qk_norm, grad_ckpt=grad_ckpt)
        self.mem_pos = nn.Parameter(torch.zeros(1, num_specials + 1, dim))
        self.steps = ([int(x) for x in steps] if steps
                      else square_block_starts(num_specials))
        self.step_plan, self.block = step_plan, int(block)
        self.windows = step_windows(num_specials, self.steps, step_plan, self.block)
        self.last_windows = self.windows

    def forward(self, z_cls: Tensor, z_s: Tensor, mem_extra: Optional[Tensor] = None,
                extra_per_step: int = 0, halt_target: Optional[Tensor] = None,
                halt_quantile: float = 0.5) -> Tensor:
        _, mem = self._prep(z_cls, z_s)
        mem = mem + self.mem_pos
        base_len = mem.shape[1]
        if mem_extra is not None:
            assert mem_extra.dim() == 3 and mem_extra.shape[2] == self.dim, \
                f"mem_extra 须为 (B,M,{self.dim}), got {tuple(mem_extra.shape)}"
            mem = torch.cat([mem, mem_extra.to(mem.dtype)], dim=1)
        B = mem.shape[0]
        base = (self.query_base + self.query_pos).unsqueeze(0).expand(B, -1, -1)
        Y = base
        Ys, pixs, halt_masks = [], [], []
        for si, (lo, hi) in enumerate(self.windows):
            Y = self._run(Y, _step_mem_with_extra(
                mem, lo, hi, base_len, mem_extra, extra_per_step, si))
            Ys.append(Y)
            if halt_target is not None:
                # E-B2 臂 4（全线性臂）: 已完成 patch 的 carry 行 stop-gradient
                pix_t = self.pixel_head(self.norm_out(Y))
                pixs.append(pix_t)
                keep = halt_keep_mask(
                    (pix_t - halt_target).abs().mean(-1).detach(), halt_quantile)
                halt_masks.append(keep)
            Y = self.query_base.unsqueeze(0) + Y            # carry = BPTT（不 detach）
            if halt_target is not None:
                Y = torch.where(halt_masks[-1].unsqueeze(-1), Y, Y.detach())
        self.last_Y_list = list(Ys)                         # 每步 carry 前的 Y（逐步分析/自检）
        Ys = torch.stack(Ys, dim=1)                         # (B,T,N,dim)
        self.last_Y = Ys
        self.last_halt_masks = halt_masks or None
        if halt_target is not None:
            self.last_pix_per_step = torch.stack(pixs, dim=1)
            return self.last_pix_per_step                   # (B,T,N,patch_px)
        return self.pixel_head(self.norm_out(Ys))           # (B,T,N,patch_px)


def parse_fsq_levels(spec) -> List[int]:
    """`"8,8,8,5,5,5"` / `[8,8,8,5,5,5]` → List[int]。"""
    if isinstance(spec, (list, tuple)):
        out = [int(x) for x in spec]
    else:
        out = [int(x) for x in str(spec).replace(";", ",").split(",")
               if str(x).strip()]
    assert len(out) >= 2 and min(out) >= 2, f"FSQ levels 非法: {spec!r}"
    return out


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

    @torch.no_grad()
    def code_index(self, z: Tensor) -> Tensor:
        """(…, D) → (…) long 码下标（混合进制）, 供码本使用率/熵审计。"""
        u = self.down(z).float()
        digits = torch.round(self.bound(u)).long() \
            + ((self.levels_f - 1).long() / 2)
        idx = torch.zeros(digits.shape[:-1], dtype=torch.long,
                          device=digits.device)
        for i in range(self.codebook_dim):
            idx = idx * int(self.levels_f[i].item()) + digits[..., i]
        return idx

    @torch.no_grad()
    def stats(self, z: Tensor) -> dict:
        """量化审计: unique 码数 / 每维档位直方图 / 量化残差。"""
        ids = self.code_index(z)                              # (…,) long
        flat = ids.reshape(-1)
        n = int(flat.numel())
        uniq = int(torch.unique(flat).numel())
        u = self.down(z).float()
        zh = self.bound(u)
        q = self.quantize(zh) * self.half_w                   # 回到 ±half 单位
        res = (q - zh)                                        # 归一化单位残差
        hist = []
        for i in range(self.codebook_dim):
            d = torch.round(zh[..., i]).long() \
                + int((self.levels_f[i] - 1).item()) // 2
            c = torch.bincount(d.reshape(-1),
                               minlength=int(self.levels_f[i].item()))
            hist.append([int(v) for v in c.cpu()])
        return {
            "n_tokens": n, "n_codes": self.n_codes,
            "unique_codes": uniq,
            "code_entropy_bits": _entropy(flat),
            "bits_per_token": self.bits_per_token,
            "level_hist": hist,
            "abs_resid_mean": float(res.abs().mean()),
            "abs_resid_max": float(res.abs().max()),
            "sat_frac": float((u.abs() > 3.0).float().mean()),
        }


def _entropy(ids: Tensor) -> float:
    """整数 id 张量 → 经验熵（bit）。

    ★2026-12-01: 在 CPU/numpy 上算 —— MUSA 的 MUDNN `log2` 对 float64 会报
    "UnaryCall MUDNN failed in: Run Log2"（冒烟实测），换成 numpy 后与设备无关。
    """
    import numpy as np
    _, c = torch.unique(ids.detach().cpu(), return_counts=True)
    p = c.numpy().astype(np.float64)
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


# ═══ 配置 ═══

@dataclass
class LinAttnConfig:
    """默认值 = 实测编码器 31.8M / 解码器 31.1M 的配置（见 count_params）。"""
    img_size: int = 224
    patch: int = 16
    num_specials: int = 64          # K: z_s 压缩 token 数（N=196; K<N 即真压缩）
    #   specials 初始化标准差（默认 0.02 = 原行为逐位不变）。2026-10-22 诊断用:
    #   K≥128 的 A 相会落进「z_s 冗余坍缩」差盆地; 结构上 K 个 special 在序列里
    #   **没有位置编码、初始化又几乎相同**（排列对称）⇒ 调大 init std 是「打破对称」探针。
    special_init_std: float = 0.02
    # ── 编码器（线性注意力, 从零训练）──
    enc_dim: int = 448
    enc_depth: int = 13
    enc_heads: int = 8
    enc_mlp_ratio: float = 4.0
    enc_dwconv: bool = True
    enc_qk_norm: bool = True       # 线性注意力稳定性修复 1（见 LinearAttention）
    # ── 编码器注意力形式（消融开关; 2026-10-16）──
    #   "linear"（默认, 昨日臂）= 核形式线性注意力 + DWConv 局部混合;
    #   "std" = **普通 transformer** 的 softmax 缩放点积注意力（消融臂）。
    #   两者只差注意力形式, 参数量 31.909M vs 31.848M（−0.19%）。
    #   注意: enc_dwconv 只在 "linear" 下有意义; enc_qk_norm 只在 "linear" 下有意义。
    enc_attn: str = "linear"
    enc_std_qk_norm: bool = False  # "std" 编码器的 QK-Norm（默认关 = 普通 transformer 原貌）
    # ── 解码器（普通 softmax 注意力; dec_recurrent=True 时走循环读出）──
    dec_recurrent: bool = False   # 循环读出（主线口径; 单步版 = False）
    # 2026-11-16 并行读出（v9 口径移植）: T 步折进 batch 维**一次**前向, 无 carry,
    # 每步的可见 memory 用 key padding mask 控住（不再逐步调 stack T 次）。
    # 参数与 `RecurrentOutputQueryDecoder` 逐 key 同名同形, 只多 (T,dim) 的 step_emb
    # ⇒ 可 load_state_dict(strict=False) 互换, 做"同一初始化、只换读出方式"的对照。
    # dec_parallel=True 时 dec_attn 必须为 "std"（线性注意力版未移植）。
    dec_parallel: bool = False
    # dec_parallel 的可见性口径: "prefix"=z_cls + 前 hi 个 z_s（v9 read_plan="prefix",
    # 默认）; "block"=z_cls 恒可见 + 本步块 z_s[lo:hi+1]（无 carry 的严格对照臂）。
    dec_parallel_read: str = "prefix"
    dec_steps: str = ""           # 逗号分隔采样步; 空 = square_block_starts(K)
    # ── 固定步数 × token 预算消融（2026-10-19 K-sweep; 默认 square/0 = 原有行为）──
    #   dec_step_plan = "square"(默认) | "fixed" | "cumulative"
    #   cumulative: dec_steps 解释为**每步累计读入的 z_s 数**（首项≥1、严格递增、
    #               末项=K），用于「固定 T 步 + 总预算 K」的受控消融（K 与 T 解耦）。
    #               生成工具: `scaled_square_cumsum(K, T)`。
    dec_step_plan: str = "square"
    dec_block: int = 0            # 仅 plan="fixed" 时使用（每步读入的 z_s 数）
    #   K>N 的探针臂（2026-10-21「固定 8 步 × 每步均匀 n 个 z_s」消融的 K=256 臂）:
    #   N=196 时 K=192 仍 <N（1.02× 压缩, 擦边可行）, K=256>N 已不属于"压缩"
    #   （K/N=1.31>1, 预算超过 patch 数）⇒ 必须**显式**开启, 默认仍然拒绝。
    allow_k_gt_n: bool = False
    # ── 解码器注意力形式（消融开关; 2026-10-16 "全线性"臂）──
    #   "std"（默认, 昨日与普通编码器臂）= nn.TransformerDecoder 的 softmax 注意力;
    #   "linear" = 自注意力与交叉注意力都用核形式线性注意力（φ=elu+1）。
    #   每层参数量 4,204,032 vs 4,204,544（+0.012%）。
    dec_attn: str = "std"
    dec_linear_qk_norm: bool = True   # "linear" 解码器的 QK-Norm（稳定性修复, 默认开）
    dec_grad_ckpt: bool = False       # "linear"+BPTT 显存不够时开（数学等价, 反向重算）
    # ── 解码器（普通 softmax 注意力）──
    dec_dim: int = 512
    dec_depth: int = 7
    dec_heads: int = 8
    dec_mlp_ratio: float = 4.0
    pixel_hidden: int = 1024
    dropout: float = 0.0
    # ── E-B1 逐迭代损失权重（ALIT 配方; 空 = 平权, 默认路径逐位不变）──
    #   长度须 = T（循环步数）或 1（广播）; 例: ALIT 递减 "2.5,2,1.5,1.25,1,1,1,1"。
    #   loss = Σ_t w_t·L1_t / Σ_t w_t（加权平均, 保持与平权同量级 ⇒ lr 不用改）。
    loss_weights: Tuple[float, ...] = ()
    # ── E-B2 损失侧动态停机（0=关=现状）──
    #   1 = 硬区域掩码（第 t 步只监督 region_t = [(N·t)//T,(N·(t+1))//T) 行区）;
    #   2 = 软停机（按**上一步**逐 patch 误差的每图 dh_quantile 分位, 保留误差大的 patch）;
    #   3 = 2 + 已完成 patch 的 carry **stop-gradient**。
    #   dh_quantile: 0.5 = 保留误差最大的 50% patch 继续参与监督（仅 2/3 有效）。
    dh_mode: int = 0
    dh_quantile: float = 0.5
    # ── E-B4 随机预算采样: >0 时每步随机抽 2..sample_grad_iters 个迭代算 loss ──
    #   0 = 全步平权（现状）。其余步照常前向（BPTT 链不变）, 只是不进损失。
    sample_grad_iters: int = 0
    # ── E-B3 读侧生长（GrowthBlock; refiner_layers=0 即关 = 现状）──
    refiner_layers: int = 0        # 1–2 层 cross-attention（共享, 每步调一次）
    refiner_dim: int = 256         # GrowthBlock 内部维度（d=256 ⇒ 1 层≈1.05M, 2 层≈1.84M）
    refiner_heads: int = 8
    refiner_mlp_ratio: float = 4.0
    refiner_grow: int = 16         # 每步新增的生长 token 数
    refiner_steps: int = 0         # 0 = 跟随解码器步数 T

    # ── 编码器末端 FC 瓶颈（2026-10-26; 默认 0 = 关 ⇒ 旧路径逐位不变）──
    #   zs_dim>0 ⇒ 编码器最后一步加 `Linear(enc_dim → zs_dim)`，z_s（以及 z_cls）
    #   各压成 zs_dim 维 ⇒ 每个 token 的"存储值个数" = zs_dim。
    #   240M 档 enc_dim=1248、K=32、每步读 2 个 token:
    #     zs_dim=448 ⇒ 每步 2×448 = 896 个数（= 旧 63M 宽度 2×448），每图 32×448 = 14,336 个值。
    #   解码器 `mem_proj` 相应变为 Linear(zs_dim, dec_dim)。
    #   warm start（train_linattn.py `--init_from`）: 新 FC 初始化为"取前 zs_dim 维"的
    #   截断恒等，`mem_proj` 取旧权重前 zs_dim 列 ⇒ 初始行为 = 丢掉 z_s 的后 800 维。
    zs_dim: int = 0

    # ── 重建损失形式（2026-11-23）──
    #   "l1"（默认, 主线口径, 与改造前逐位相同）: 逐步 |pred−target| 平均;
    #   "l2" = MSE: 逐步 (pred−target)^2 平均（直接优化 PSNR）。
    #   监控量 `recon` 仍固定为 L1, 保证日志/跨实验口径可比。
    recon_loss: str = "l1"

    # ── 潜变量头 z_hat（2026-11-23 I1/I2; 默认 0 = 关 ⇒ 默认路径 state_dict 逐 key 不变）──
    #   `z_head=1` ⇒ 从**每步的像素预测**下采样出 teacher 的 latent:
    #     (B,T,N,pp) → `patches_to_image`（不反归一化）→ (B*T,3,H,W)
    #     → 3 个 stride-2 卷积（合计 8× 下采样, 与 SD-VAE 的 down=8 对齐）+ GELU
    #     → Conv2d(·, z_channels, 3, 1, 1) ⇒ (B*T,4,H/8,W/8)。
    #   参数 ≈ 0.30M（hidden=128）≪ 1M; 默认关 ⇒ `self.z_head is None`, 不注册参数,
    #   旧 ckpt 仍可 `load_state_dict(strict=True)`。
    z_head: int = 0
    z_channels: int = 4          # = SD-VAE 的 latent_channels（z_hat 通道数）
    z_head_hidden: int = 128     # 隐藏通道（0.30M 档; 加到 256 也才 1.2M, 不建议）

    # ── token 分类头（2026-11-26「阶段3-CE」臂; 默认 0 = 关 ⇒ 默认路径逐位不变）──
    #   token_ce=1 ⇒ 每个读出步把 `norm_out(Y_t)`（(B,N,dec_dim)）经 2 层 MLP 映射成
    #   **codebook logits**（(B,N,token_vocab)），损失 = 逐步交叉熵（对齐某个图像
    #   tokenizer 对**原图**输出的离散码）。像素头保留（权重来自阶段2 热启动）但
    #   不参与损失；读出循环/carry 与阶段2 完全一致。
    token_ce: int = 0
    token_vocab: int = 16384     # 码本大小（LlamaGen VQ-16 = 16384 / VQGAN f16-1024 = 1024）
    token_head_hidden: int = 1024  # 与像素头 hidden 同宽 ⇒ 第一层可热启动

    # ── FSQ 量化瓶颈（2026-11-30「阶段2 + FSQ」臂; 默认 0 = 关 ⇒ 默认路径逐位不变）──
    #   编码器输出 z_s（及可选 z_cls）→ Linear(·→d) → 逐维 tanh 压到 ±(L_i−1)/2 →
    #   取整到 L_i 个档位 → 直通估计器 → Linear(d→·) 投回原宽度 → 原 `mem_proj` 不变。
    #   **没有学习码本/没有 commitment loss**; 码数 = ∏L_i, 比特/token = log2(∏L_i)。
    #   默认 `fsq_levels="8,8,8,5,5,5"`（6 维, 64,000 码, 15.97 bit/token）=
    #   FlexTok 论文原配（arXiv:2502.13967 §4）; K=32 ⇒ 32×16 = 512 bit/图,
    #   对比阶段3-CE 臂 196×14 = 2,744 bit/图（紧 5.4×）。
    fsq: int = 0
    fsq_levels: str = "8,8,8,5,5,5"
    fsq_cls: int = 1             # 1 = z_cls 也量化（整个中间表示全离散, 528 bit/图）
    fsq_eps: float = 1e-3        # 与官方 FSQ 实现一致: 档位边界留 eps 防 tanh 饱和

    # ── 嵌套 FSQ（2026-12-02「与 FlexTok 每步信息量对齐」臂）──
    #   `fsq_groups=G>0` ⇒ 每 token 的 FSQ 码分成 G 组（`fsq_levels` 重复 G 次:
    #   G=8 + 6 维 = 48 维 = 8×15.97 = 127.7 bit/token）, 解码器第 t 步只读
    #   **前 t 组**（后面组置零, 用同一个 up 投影）⇒ 每步固定新增 K 个码。
    #   z_cls 用单独的单组 FSQ（`fsq_cls_mod`, 16 bit）常驻可见。
    #   默认 0 = 关 ⇒ 旧 FSQ 臂（fsq=1）逐位不变。
    fsq_groups: int = 0

    # ── REPA（2026-12-02「解码器先验」路线, 参照 REPA arXiv:2410.06940 / FlexTok 消融）──
    #   `repa=1` ⇒ 新增可训练投影 Linear(dec_dim→repa_dim), 并把解码器**像素头前**
    #   特征（norm_out(Y_t), t=1..T）与冻结语义教师的 patch 特征做 cosine 对齐:
    #       L_repa = mean_{t,N}(1 − cos(proj(·), teacher(x)_N))
    #   教师权重/前向都在训练脚本侧（模型 ckpt 不含教师）; 默认 0 = 关, 旧路径逐位不变。
    repa: int = 0
    repa_weight: float = 0.5
    repa_dim: int = 1024

    @property
    def num_patches(self) -> int:
        return (self.img_size // self.patch) ** 2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_patches"] = self.num_patches
        d["enc_patch_px"] = 3 * self.patch * self.patch
        return d


# ═══ 主模型 ═══

class SRPhase1LinAttn(nn.Module):
    """无预训练编码器的 AssocVTC Phase 1（实验版）。

    `forward(pixel_values)` → `{"loss","recon","F_hat","Y_pix","target_pix"}`
    · target_pix: (B,N,3*p*p) 归一化像素 patch（`image_to_patches` 布局）
    · Y_pix:      (B,1,N,3*p*p) 单步直接预测（|T|=1; 见文件头"刻意偏离"）
    · F_hat:      (B,N,3*p*p) = Y_pix[:, -1]（= 唯一那一步）
    · loss = recon = 像素 L1（归一化空间, 直接预测口径）
    · z_hat:      (B,T,4,H/8,W/8) 仅当 `cfg.z_head=1`（I1/I2 潜变量头; 默认为关 ⇒
                  该键**不出现**, 旧调用点逐位不变）
    """

    def __init__(self, config: Optional[LinAttnConfig] = None, **kwargs):
        super().__init__()
        cfg = config if config is not None else LinAttnConfig()
        if kwargs:
            # to_dict() 里含**派生键** num_patches / enc_patch_px（不是 dataclass
            # 字段）, 必须先过滤否则 LinAttnConfig(**...) 直接 TypeError
            # （2026-10-15 独立审查 finding 2）。
            merged = {**cfg.to_dict(), **kwargs}
            cfg = LinAttnConfig(**{k: v for k, v in merged.items()
                                   if k in LinAttnConfig.__dataclass_fields__})
        self.cfg = cfg
        self.img_size = cfg.img_size
        self.patch = cfg.patch
        self.num_patches = cfg.num_patches
        self.num_specials = cfg.num_specials
        assert cfg.num_specials >= 1, \
            f"num_specials(K)={cfg.num_specials} 须 ≥1"
        if cfg.num_specials > self.num_patches:
            assert cfg.allow_k_gt_n, (
                f"num_specials(K)={cfg.num_specials} > N={self.num_patches}: "
                "预算超过 patch 数 ⇒ 不再是压缩（K/N>1）; "
                "若确为「预算超过 N」的探针臂, 须显式 allow_k_gt_n=True")

        self.encoder = self._build_encoder(cfg)
        # ── 编码器末端 FC 瓶颈（zs_dim=0 时逐位不变）──
        self.zs_dim = int(cfg.zs_dim)
        assert 0 <= self.zs_dim < int(cfg.enc_dim), \
            f"zs_dim={self.zs_dim} 须满足 0 ≤ zs_dim < enc_dim={cfg.enc_dim}"
        code_dim = self.zs_dim if self.zs_dim > 0 else int(cfg.enc_dim)
        if self.zs_dim > 0:
            self.zs_proj = nn.Linear(cfg.enc_dim, self.zs_dim)
            self.zcls_proj = nn.Linear(cfg.enc_dim, self.zs_dim)
        else:
            self.zs_proj = None
            self.zcls_proj = None
        _dec_kw = dict(
            enc_dim=code_dim, dim=cfg.dec_dim, depth=cfg.dec_depth,
            heads=cfg.dec_heads, mlp_ratio=cfg.dec_mlp_ratio, patch=cfg.patch,
            num_patches=self.num_patches, num_specials=cfg.num_specials,
            pixel_hidden=cfg.pixel_hidden, dropout=cfg.dropout)
        self.recurrent = bool(cfg.dec_recurrent)
        self.parallel = bool(cfg.dec_parallel)
        if self.parallel:
            # 并行读出也是 **T 步语义**（每步直接预测整图、F_hat = 末步、损失 = 平权
            # 逐步 L1）⇒ 日志/损失/评测与循环版走同一条路径, 只把 decoder 换类。
            # 这里把 recurrent 置 True 只是复用"T 步"分支; 类型仍由 self.parallel 区分。
            self.recurrent = True
        self.dec_attn = str(cfg.dec_attn).lower()
        _steps = [int(x) for x in str(cfg.dec_steps).split(",") if x.strip()]
        _plan, _block = str(cfg.dec_step_plan), int(cfg.dec_block)
        if _plan == "cumulative":
            assert _steps, \
                "dec_step_plan='cumulative' 必须显式给 --dec_steps（每步累计 z_s 数）"
        if self.dec_attn == "std":
            if self.parallel:
                self.decoder = ParallelOutputQueryDecoder(
                    steps=_steps or None, step_plan=_plan, block=_block,
                    read_mode=str(cfg.dec_parallel_read), **_dec_kw)
            elif self.recurrent:
                self.decoder = RecurrentOutputQueryDecoder(
                    steps=_steps or None, step_plan=_plan, block=_block, **_dec_kw)
            else:
                self.decoder = StandardAttentionDecoder(**_dec_kw)
        elif self.dec_attn == "linear":
            assert not self.parallel, \
                "dec_parallel 只支持 dec_attn='std'（线性注意力版尚未移植并行读出）"
            _lin_kw = dict(qk_norm=bool(cfg.dec_linear_qk_norm),
                           grad_ckpt=bool(cfg.dec_grad_ckpt))
            if self.recurrent:
                self.decoder = LinearRecurrentDecoder(
                    steps=_steps or None, step_plan=_plan, block=_block,
                    **_dec_kw, **_lin_kw)
            else:
                self.decoder = LinearAttentionDecoder(**_dec_kw, **_lin_kw)
        else:
            raise AssertionError(
                f"未知 dec_attn={cfg.dec_attn!r}; 合法值: ['std', 'linear']")

        # ── 潜变量头 z_hat（I1/I2）: `z_head=0`（默认）⇒ None ⇒ 不进 state_dict ──
        self.z_channels = int(cfg.z_channels)
        self.z_head = self._build_z_head(cfg)
        # ── token 分类头（阶段3-CE）: `token_ce=0`（默认）⇒ None ⇒ 不进 state_dict ──
        self.token_head = self._build_token_head(cfg)
        # ── FSQ 量化瓶颈（阶段2+FSQ 臂）: `fsq=0`（默认）⇒ None ⇒ 不进 state_dict ──
        self.fsq = self._build_fsq(cfg)
        self.fsq_cls = int(getattr(cfg, "fsq_cls", 1))
        self.fsq_groups = int(getattr(cfg, "fsq_groups", 0))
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
        # ── REPA 投影头（repa=0 默认 ⇒ 不注册参数, 旧 ckpt 逐 key 不变）──
        self.repa = int(getattr(cfg, "repa", 0))
        self.repa_w = float(getattr(cfg, "repa_weight", 0.5))
        self.repa_proj = None
        if self.repa:
            self.repa_proj = nn.Linear(int(cfg.dec_dim),
                                       int(getattr(cfg, "repa_dim", 1024)))

        # ── E-B2 / E-B1 / E-B4 开关（全是普通 python 属性, **不进 state_dict**）──
        self.loss_weights = parse_loss_weights(cfg.loss_weights)
        self.dh_mode = int(cfg.dh_mode)
        assert self.dh_mode in (0, 1, 2, 3), \
            f"dh_mode={cfg.dh_mode} 越界（合法 0/1/2/3）"
        self.dh_quantile = float(cfg.dh_quantile)
        assert 0.0 <= self.dh_quantile <= 1.0, \
            f"dh_quantile={cfg.dh_quantile} 越界（须 ∈[0,1]）"
        self.sample_grad_iters = int(cfg.sample_grad_iters)
        assert self.sample_grad_iters >= 0, "sample_grad_iters 须 ≥0"
        self.refiner_grow = int(cfg.refiner_grow)
        self.refiner_steps = int(cfg.refiner_steps)          # 0 = 跟随 T
        self.refiner = self._build_refiner(cfg)               # None = 关（默认）
        if self.refiner is not None:
            assert not self.refiner_steps or self.refiner_steps >= 1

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

    @staticmethod
    def _build_z_head(cfg: "LinAttnConfig") -> Optional[nn.Module]:
        """I1/I2 潜变量头: 像素预测 → teacher latent（stride-8, 与 SD-VAE down=8 对齐）。

        `z_head=0`（默认）⇒ 返回 None ⇒ **不注册任何参数** ⇒ 默认路径 state_dict 逐 key
        不变、旧 ckpt `strict=True` 可载入。参数量 ≈ 0.30M（hidden=128）:
        3→128 (3.5k) + 128→128 ×2 (295k) + 128→4 (4.6k)。
        """
        kind = int(cfg.z_head)
        if kind <= 0:
            return None
        assert kind == 1, f"z_head={cfg.z_head} 只支持 0（关）/ 1（开）"
        h, zc = int(cfg.z_head_hidden), int(cfg.z_channels)
        assert h >= 8 and zc >= 1, f"z_head_hidden={h} z_channels={zc} 太小"
        return nn.Sequential(
            nn.Conv2d(3, h, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(h, h, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(h, h, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(h, zc, 3, stride=1, padding=1))

    @staticmethod
    def _build_token_head(cfg: "LinAttnConfig") -> Optional[nn.Module]:
        """阶段3-CE 的 token 分类头: `norm_out(Y_t)` (·,·,dec_dim) → (·,·,token_vocab)。

        `token_ce=0`（默认）⇒ 返回 None ⇒ **不注册任何参数** ⇒ 默认路径 state_dict
        逐 key 不变、旧 ckpt `strict=True` 可载入。结构与像素头同构（2 层 MLP + GELU,
        输出不加激活）: Linear(dec_dim,hidden)+GELU+Linear(hidden,token_vocab)。
        hidden 默认 = pixel_head hidden（1024）⇒ 第一层可从阶段2 的像素头逐位热启动。
        """
        if int(cfg.token_ce) <= 0:
            return None
        h = int(cfg.token_head_hidden)
        V = int(cfg.token_vocab)
        assert h >= 8 and V >= 2, f"token_head_hidden={h} token_vocab={V} 太小"
        return nn.Sequential(nn.Linear(int(cfg.dec_dim), h), nn.GELU(),
                             nn.Linear(h, V))

    @staticmethod
    def _build_refiner(cfg: "LinAttnConfig") -> Optional[nn.Module]:
        """E-B3: `refiner_layers=0`（默认）⇒ 返回 None ⇒ 默认路径逐位不变。"""
        n_layers = int(cfg.refiner_layers)
        if n_layers <= 0:
            return None
        assert n_layers in (1, 2), \
            f"refiner_layers={n_layers} 只支持 1–2 层（1–2M 预算, 见 PLAN §4 E-B3）"
        return GrowthBlock(dim=int(cfg.refiner_dim), heads=int(cfg.refiner_heads),
                           mlp_ratio=float(cfg.refiner_mlp_ratio),
                           patch_dim=int(cfg.enc_dim), num_grow=int(cfg.refiner_grow),
                           out_dim=int(cfg.dec_dim), num_layers=n_layers)

    @staticmethod
    def _build_encoder(cfg: "LinAttnConfig") -> nn.Module:
        """按 `cfg.enc_attn` 选编码器（消融开关; 默认 "linear" = 昨日臂, 行为不变）。"""
        kind = str(cfg.enc_attn).lower()
        assert kind in ENCODER_REGISTRY, \
            f"未知 enc_attn={cfg.enc_attn!r}; 合法值: {sorted(ENCODER_REGISTRY)}"
        if kind == "linear":
            return LinearAttentionEncoder(
                dim=cfg.enc_dim, depth=cfg.enc_depth, heads=cfg.enc_heads,
                mlp_ratio=cfg.enc_mlp_ratio, patch=cfg.patch, img_size=cfg.img_size,
                num_specials=cfg.num_specials, dwconv=cfg.enc_dwconv,
                qk_norm=cfg.enc_qk_norm, drop_rate=cfg.dropout,
                special_init_std=cfg.special_init_std)
        if kind == "std":
            return StandardAttentionEncoder(
                dim=cfg.enc_dim, depth=cfg.enc_depth, heads=cfg.enc_heads,
                mlp_ratio=cfg.enc_mlp_ratio, patch=cfg.patch, img_size=cfg.img_size,
                num_specials=cfg.num_specials, qk_norm=cfg.enc_std_qk_norm,
                drop_rate=cfg.dropout, special_init_std=cfg.special_init_std)
        raise AssertionError(f"未处理的 enc_attn={kind!r}")

    # ── encode / decode（训练与推理同一路径, 与主线同名同义）──
    def encode(self, pixel_values: Tensor) -> Tuple[Tensor, Tensor]:
        z_cls, z_s = self.encoder(pixel_values)
        z_cls, z_s = self.project_code(z_cls, z_s)
        return self.quantize_code(z_cls, z_s)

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

    def quant_prefixes(self, z_cls: Tensor, z_s: Tensor):
        """嵌套 FSQ: 返回 [(z_cls_q, z_s_t)], T = G × 循环数（`fsq_groups=G`; 循环数由
        `dec_steps` 条目数推断, 每组码连续循环 `_nest_repeat` 步, =1 时旧行为逐位不变）。

        第 t 个元素 = 把 48 维码字里**第 t 组之后**的组置零后经同一个 `up` 投影:
            u = down(z_s) → zh=half·tanh(u) → q=round(zh)/half → STE
            z_s_t = up(STE·mask_t)     (mask_t 只保留前 t 组)
        ⇒ 每步新增恰 K 个码（K=num_specials）, 末步 = 全量 48 维 FSQ 重建。
        `fsq_cls=1` ⇒ z_cls 用单独的单组 FSQ（16 bit）**常驻**可见。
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
        out = []
        for si in range(g * rep):
            t = min(si // rep + 1, g)      # 每组码连续重复 rep 步
            keep = ones.clone()
            keep[..., t * gs:] = 0.0
            out.append((zcq, self.fsq.up(q_st * keep)))
        return out

    def project_code(self, z_cls: Tensor, z_s: Tensor) -> Tuple[Tensor, Tensor]:
        """编码器末端 FC 瓶颈: (B,1,enc_dim)/(B,K,enc_dim) → (·,·,zs_dim)。

        `zs_dim=0`（默认）⇒ 原样返回, 逐位不变。
        """
        if self.zs_proj is None:
            return z_cls, z_s
        return self.zcls_proj(z_cls), self.zs_proj(z_s)

    # ── E-B3 生长 token 序列（共享 GrowthBlock, 每步新增 refiner_grow 个）──
    def _grow_tokens(self, patch_feats: Tensor, n_steps: int) -> Tensor:
        latents, outs = None, []
        for si in range(int(n_steps)):
            g = self.refiner(latents, patch_feats, si)          # (B,grow,dim) 内部表示
            latents = g if latents is None else torch.cat([latents, g], dim=1)
            outs.append(self.refiner.to_dec(g))                 # (B,grow,dec_dim) 读出集合
        return torch.cat(outs, dim=1)                            # (B,T*grow,dec_dim)

    # ── E-B2/E-B1 损失侧口径（全部默认关 ⇒ 走原式, 逐位不变）──
    def _weight_tensor(self, num_steps: int, ref: Tensor) -> Optional[Tensor]:
        """`loss_weights` → (T,) float 张量; 空 ⇒ None（平权）。长度 1 时广播到 T。"""
        lw = tuple(float(x) for x in self.loss_weights)
        if not lw:
            return None
        if len(lw) == 1:
            lw = lw * int(num_steps)
        assert len(lw) == int(num_steps), \
            f"loss_weights 长度 {len(lw)} != T={int(num_steps)}（可为 1 = 广播）"
        w = torch.tensor(lw, dtype=ref.dtype, device=ref.device)
        assert float(w.sum()) > 0, "loss_weights 全为 0 ⇒ 无法归一化"
        return w

    def _aggregate_loss(self, per_step: Tensor) -> Tensor:
        """把逐步 L1 聚合成标量: 默认 `mean`; 支持 loss_weights（加权平均）与
        E-B4 `sample_grad_iters`（每步随机抽 2..N 个迭代算 loss）。"""
        T = int(per_step.shape[0])
        idx = None
        if self.sample_grad_iters > 0 and T > 1:
            lo = min(2, self.sample_grad_iters)
            k = int(torch.randint(lo, self.sample_grad_iters + 1, (1,),
                                  device=per_step.device).item())
            k = min(max(k, 1), T)
            idx = torch.randperm(T, device=per_step.device)[:k]
        sel = per_step if idx is None else per_step[idx]
        w = self._weight_tensor(T, per_step)
        ws = None if w is None else (w if idx is None else w[idx])
        if ws is None:
            return sel.mean()
        return (sel * ws).sum() / ws.sum().clamp_min(1e-12)

    def _dh_step_loss(self, pix: Tensor, target_pix: Tensor) -> Tensor:
        """E-B2 分步损失（dh_mode≠0）。返回 (T,) 可微逐步损失。

        · 1 硬区域掩码: 第 t 步只在自己 region_t 行区上监督（P1 原设计）;
        · 2 软停机: 第 t≥1 步只监督**上一步误差** ≥ 每图 dh_quantile 分位的 patch
          （分位/掩码全部 detach）; 第 0 步全图;
        · 3 = 2（carry 的 stop-gradient 由解码器在循环内实现, 见 decoder.forward）。
        """
        B, T, N, pp = pix.shape
        per_patch = (pix - target_pix.unsqueeze(1)).abs().mean(dim=-1)   # (B,T,N)
        if self.dh_mode == 1:
            return torch.stack([
                per_patch[:, t, lo:hi].mean()
                for t, (lo, hi) in enumerate(region_slices(N, T))])
        losses = []
        for t in range(T):
            if t == 0:
                keep = torch.ones(B, N, dtype=per_patch.dtype, device=per_patch.device)
            else:
                keep = halt_keep_mask(per_patch[:, t - 1].detach(),
                                      self.dh_quantile).to(per_patch.dtype)
            losses.append((per_patch[:, t] * keep).sum() / keep.sum().clamp_min(1.0))
        return torch.stack(losses)

    # ── 阶段3-CE 输出路径: 每步「读出状态 → codebook logits → 交叉熵」──
    def _token_decode(self, target_ids: Optional[Tensor] = None) -> dict:
        """token 分类路径（像素头不参与损失; 读出循环/carry 与像素路径完全同一条）。

        feats = decoder.norm_out(decoder.last_Y)   # (B,T,N,dec_dim) 逐步读出状态
        logits_t = token_head(feats[:, t])         # (B,N,token_vocab)
        loss = mean_t CE(logits_t, target_ids)     # 逐步平权（与像素路径 mean_t L1 同构）

        逐 step 的 logits **不缓存**（V=16384 时 (B,T,N,V) 会爆显存）⇒ 一个 t 一个 t 算。
        """
        Ys = getattr(self.decoder, "last_Y", None)
        assert Ys is not None, (
            "token_ce 需要循环解码器的逐步状态（decoder.last_Y）; 请用 --dec_recurrent 1")
        feats = self.decoder.norm_out(Ys)                # (B,T,N,dec_dim)
        B, T, N, _ = feats.shape
        V = int(self.cfg.token_vocab)
        if target_ids is None:
            # 2026-11-30 E4 诊断: 环境变量 TOK_SAMPLE_TAU>0 ⇒ 按 softmax(logits/τ) 采样
            # 代替 argmax（众数）渲染; 默认 0 = 逐位不变（argmax）。
            tau = float(os.environ.get("TOK_SAMPLE_TAU", "0") or 0.0)
            if tau <= 0:
                ids = [self.token_head(feats[:, t]).argmax(dim=-1) for t in range(T)]
            else:
                gen = torch.Generator(device=feats.device).manual_seed(
                    int(os.environ.get("TOK_SAMPLE_SEED", "0") or 0))
                ids = []
                for t in range(T):
                    flat = (self.token_head(feats[:, t]).float() / tau).reshape(-1, V)
                    out = torch.empty(flat.shape[0], dtype=torch.long,
                                      device=flat.device)
                    for i0 in range(0, flat.shape[0], 4096):
                        p = torch.softmax(flat[i0:i0 + 4096], dim=-1)
                        out[i0:i0 + 4096] = torch.multinomial(
                            p, 1, generator=gen).squeeze(1)
                    ids.append(out.reshape(B, N))
            return {"tok_ids": torch.stack(ids, dim=1)}  # (B,T,N) long
        assert target_ids.dim() == 2 and tuple(target_ids.shape) == (B, N), \
            f"target_ids 须为 (B={B}, N={N}), got {tuple(target_ids.shape)}"
        ce_terms, acc_terms = [], []
        for t in range(T):
            lg = self.token_head(feats[:, t])            # (B,N,V)
            # CE 在 fp32 下算（16384 类 + bf16 logits 的 CE 不稳定; 只多一份 logits 副本）
            ce_terms.append(F.cross_entropy(lg.float().reshape(-1, V),
                                            target_ids.reshape(-1)))
            with torch.no_grad():
                acc_terms.append(
                    (lg.detach().argmax(dim=-1) == target_ids).float().mean())
        ce = torch.stack(ce_terms).mean()
        ce_ps = torch.stack([c.detach() for c in ce_terms])
        acc_ps = torch.stack(acc_terms)
        return {"loss": ce, "recon": ce.detach(), "tok_ce": ce.detach(),
                "tok_ce_per_step": ce_ps, "tok_acc": acc_ps.mean(),
                "tok_acc_per_step": acc_ps,
                "F_hat": None, "Y_pix": None, "target_pix": None,
                "step_l1": ce_ps}

    @torch.no_grad()
    def predict_tokens(self, pixel_values: Tensor) -> Tensor:
        """评测便捷接口: (B,3,H,W) 归一化输入 → (B,T,N) 每步 argmax token id。"""
        was_training = self.training
        self.eval()
        ids = self(pixel_values)["tok_ids"]
        if was_training:
            self.train()
        return ids

    def decode(self, z_cls: Tensor, z_s: Tensor, pixel_values: Tensor,
               patch_feats: Optional[Tensor] = None,
               target_ids: Optional[Tensor] = None,
               repa_feat: Optional[Tensor] = None) -> dict:
        """解码器 + 像素头 + 像素 L1（**各步直接预测平权**, 与主线同口径）。

        单步版（dec_recurrent=False）: `pix` = (B,N,pp) → 补 |T|=1 维,
        损失与改造前**逐位相同**（T=1 的平权 = 原来的单步 L1）。
        循环版: `pix` = (B,T,N,pp), 每步各自直接预测整图,
        `loss = mean_t L1(Y_t, target)`, `F_hat = Y_pix[:, -1]`（末步）。
        额外返回 `step_l1`(T,) = 每一步在**归一化空间**的 L1（逐步分析用）;
        默认路径（dh_mode=0 / loss_weights 空 / sample_grad_iters=0 / refiner 关）
        与改造前逐位相同。

        `target_ids`: (B,N) long, 图像 tokenizer 对**原图**输出的离散码（阶段3-CE 臂）。
        仅当模型带 `token_head`（cfg.token_ce=1）时生效: 此时**不走像素损失**,
        改为每个读出步对整幅 N 个位置算交叉熵（逐步平权）; 不传 target_ids 则只返回
        argmax 得到的 `tok_ids`（评测/渲染用）。

        `patch_feats`: 仅当 refiner 开时由 `forward` 传入（编码器末层 patch 段）;
        GrowthBlock 在**此处**生成生长 token ⇒ 解码器 memory = [z_cls; z_s; L_1..L_it]。
        """
        B, C, H, W = pixel_values.shape
        target_pix = image_to_patches(pixel_values, self.patch)
        # E-B3: 生长 token（共享 GrowthBlock, 每步新增 refiner_grow 个）
        mem_extra, extra_per_step = None, 0
        if self.refiner is not None:
            assert patch_feats is not None, \
                "refiner 已开但 decode() 未收到 patch_feats —— 请走 forward()（或显式传入）"
            T_dec = len(self.decoder.steps) if self.recurrent else 1
            n_steps = self.refiner_steps if self.refiner_steps > 0 else T_dec
            mem_extra = self._grow_tokens(patch_feats, n_steps)
            # 逐步骤增读取（累计到本步为止）; `refiner_steps < T` 时后续步饱和读全量
            extra_per_step = self.refiner_grow
        # E-B2 臂 4: stop-gradient 需要解码器在循环内看到每步像素误差
        halt_target = (target_pix.detach()
                       if (self.dh_mode == 3 and self.recurrent) else None)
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
        # ── 阶段3-CE: 用同一个读出状态算出每步 codebook logits + 交叉熵 ──
        #   读出循环/carry 与像素路径**逐位同一条**（同一 decoder 前向, 只是输出头不同）。
        if getattr(self, "token_head", None) is not None:
            # 阶段3-CE 在像素损失前早返回 ⇒ REPA 块不会被执行。此处显式报错，
            # 避免「--repa 1 与 --token_ce 1 同开时 REPA 被静默跳过」。
            if repa_feat is not None:
                raise RuntimeError(
                    "REPA 与阶段3-CE（token_head）不能同时开启：token 解码在像素损失前"
                    "早返回，REPA 会被静默跳过。请设 --repa 0 或 --token_ce 0。")
            return self._token_decode(target_ids)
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
        # ── REPA: 像素头前特征 ↔ 冻结语义教师 patch 特征（逐 step 平均 cosine）──
        if repa_feat is not None and getattr(self, "repa_proj", None) is not None:
            _Yf = getattr(self.decoder, "last_Y", None)
            assert _Yf is not None, "REPA 需要 decoder.last_Y（dec_recurrent 路径才有）"
            _sf = F.normalize(self.repa_proj(self.decoder.norm_out(_Yf)).float(),
                              dim=-1)                      # (B,T,N,C)
            _tf = F.normalize(repa_feat.float(), dim=-1).unsqueeze(1)  # (B,1,N,C)
            assert _tf.shape[-2] == _sf.shape[-2], \
                f"REPA 教师网格 {_tf.shape[-2]} != 学生 patch 数 {_sf.shape[-2]}"
            assert _tf.shape[-1] == _sf.shape[-1], \
                f"REPA 特征维度 {_tf.shape[-1]} != repa_proj 输出 {_sf.shape[-1]}（检查 --repa_cfg / --repa_dim）"
            _repa = (1.0 - (_sf * _tf).sum(-1)).mean()
            res["repa"] = _repa.detach()
            res["loss"] = res["loss"] + self.repa_w * _repa
        # ── I1/I2 潜变量头: `z_head=0`（默认）⇒ **不出现** "z_hat" 键（旧行为）──
        zh = getattr(self, "z_head", None)
        if zh is not None:
            Bp, Tp, Np, pp = pix.shape
            assert H % 8 == 0 and W % 8 == 0, \
                f"z_head 是三段 stride-2（8× 下采样）, H×W={H}×{W} 须被 8 整除"
            # 输入是**归一化空间**的像素预测 ⇒ 不反归一化（mean=std=None）, 也不截断
            _img = patches_to_image(pix.reshape(Bp * Tp, Np, pp), H, W, self.patch,
                                    None, None, clamp_255=False)
            res["z_hat"] = zh(_img).reshape(
                Bp, Tp, self.z_channels, H // 8, W // 8)
        return res

    def forward(self, pixel_values: Tensor,
                target_ids: Optional[Tensor] = None,
                repa_feat: Optional[Tensor] = None) -> dict:
        x = pixel_values
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"本实验版固定 {self.img_size}x{self.img_size} 输入, got {H}x{W}"
        if self.refiner is not None:
            # E-B3: 编码器额外回末层 patch 段给 GrowthBlock（默认关 ⇒ 走原两元组）
            z_cls, z_s, patch_feats = self.encoder(x, return_seq=True)
            z_cls, z_s = self.project_code(z_cls, z_s)
            z_cls, z_s = self.quantize_code(z_cls, z_s)
            return self.decode(z_cls, z_s, x, patch_feats=patch_feats,
                               target_ids=target_ids, repa_feat=repa_feat)
        z_cls, z_s = self.encode(x)
        return self.decode(z_cls, z_s, x, target_ids=target_ids,
                           repa_feat=repa_feat)

    # ── 参数统计（编码器/解码器/生长块分开, 用于"同等体量"核对）──
    def count_params(self) -> dict:
        def n(m):
            return 0 if m is None else sum(p.numel() for p in m.parameters())
        # 编码器末端 FC 瓶颈算进"编码器"（它是编码器的一部分）
        enc = n(self.encoder) + n(getattr(self, "zs_proj", None)) \
            + n(getattr(self, "zcls_proj", None)) + n(getattr(self, "fsq", None)) \
            + n(getattr(self, "fsq_cls_mod", None))
        dec = n(self.decoder) + n(getattr(self, "z_head", None)) \
            + n(getattr(self, "token_head", None)) \
            + n(getattr(self, "repa_proj", None))   # z_head/token 头/REPA 投影
        ref = n(self.refiner)
        fsq = getattr(self, "fsq", None)
        n_tok = int(self.num_specials) + (1 if getattr(self, "fsq_cls", 0) else 0)
        if fsq is not None and int(getattr(self, "fsq_groups", 0)) > 0:
            # 嵌套臂: K×G 个 16-bit 码（z_cls 单组 16 bit 常驻）
            _per = float(fsq.bits_per_token) / int(self.fsq_groups)
            bits_img = (int(self.num_specials) * int(self.fsq_groups) * _per
                        + (_per if int(self.fsq_cls) else 0.0))
        else:
            bits_img = (n_tok * fsq.bits_per_token) if fsq is not None else 0.0
        return {"encoder": enc, "decoder": dec, "refiner": ref,
                "enc_fc": n(getattr(self, "zs_proj", None))
                          + n(getattr(self, "zcls_proj", None)),
                "zs_dim": int(getattr(self, "zs_dim", 0)),
                "values_per_image": int(self.num_specials) * int(
                    getattr(self, "zs_dim", 0) or self.cfg.enc_dim),
                "fsq": bool(fsq is not None),
                "fsq_levels": (list(map(int, fsq.levels_f)) if fsq is not None
                               else []),
                "fsq_bits_per_token": (round(fsq.bits_per_token, 3)
                                       if fsq is not None else 0.0),
                "fsq_bits_per_image": round(bits_img, 2),
                "repa": bool(getattr(self, "repa_proj", None) is not None),
                "repa_weight": float(getattr(self, "repa_w", 0.0)),
                "fsq_groups": int(getattr(self, "fsq_groups", 0)),
                "fsq_codes_per_image": (
                    int(self.num_specials) * int(getattr(self, "fsq_groups", 0))
                    + (1 if (int(getattr(self, "fsq_groups", 0)) > 0
                             and int(getattr(self, "fsq_cls", 0))) else 0)
                    if fsq is not None else 0),
                "total": enc + dec + ref,
                "enc_M": round(enc / 1e6, 3), "dec_M": round(dec / 1e6, 3),
                "refiner_M": round(ref / 1e6, 3),
                "total_M": round((enc + dec + ref) / 1e6, 3),
                "enc_dec_ratio": round(dec / enc, 4)}

    @torch.no_grad()
    def reconstruct(self, pixel_values: Tensor, mean=IMAGENET_MEAN,
                    std=IMAGENET_STD) -> Tensor:
        """推理便捷接口: (B,3,H,W) 归一化输入 → (B,3,H,W) **[0,1]** 重建图。

        ⚠️ 单位契约: mean/std 是 **[0,1] 标度**（0.485/0.229）⇒ 反归一化结果
        本身就是 [0,1]（见 `patches_to_image` 的说明）, 不是 0-255。预测可能
        越界, 这里显式 clamp(0,1)（与指标路径口径一致; 2026-10-15 独立审查
        finding 4: 旧实现 docstring 写 0-255、实际返回 [0,1] 且不裁剪）。
        """
        was_training = self.training
        self.eval()
        out = self(pixel_values)
        img = patches_to_image(out["F_hat"], self.img_size, self.img_size,
                               self.patch, mean, std, clamp_255=False)
        img = img.clamp(0.0, 1.0)
        if was_training:
            self.train()
        return img


# ═══ 自检（python model_v2_linattn.py）═══
#   1. 参数量（编码器/解码器各自 30 几 M, 打印精确值）
#   2. 形状正确性（默认配置 + 小配置; 含 K=N 与 K<N 两种压缩口径）
#   3. 梯度流向（编码器 + 解码器全部可训参数都有梯度）
#   4. 像素布局往返（image_to_patches → patches_to_image == 原图, 逐位）
#   5. eval 同路径（train/eval 输出一致, dropout=0）

if __name__ == "__main__":
    torch.manual_seed(0)

    def _fmt(d):
        return (f"enc={d['enc_M']}M dec={d['dec_M']}M total={d['total_M']}M "
                f"(dec/enc={d['enc_dec_ratio']})")

    print("=" * 78)
    print("[1] 参数量（默认配置 LinAttnConfig()）")
    cfg = LinAttnConfig()
    model = SRPhase1LinAttn(cfg)
    pc = model.count_params()
    print("    cfg:", json.dumps(cfg.to_dict(), ensure_ascii=False))
    print("    params:", _fmt(pc))
    assert abs(pc["enc_dec_ratio"] - 1.0) < 0.15, \
        f"编码器/解码器体量差 >15%: {pc['enc_dec_ratio']}"
    for k in ("enc_M", "dec_M"):
        assert 25.0 <= pc[k] <= 42.0, f"{k}={pc[k]}M 不在 30 几 M 量级"
    print("    OK: 编码器/解码器同为 30 几 M 且体量相当")

    print("[2] 形状正确性（默认配置, batch=2, 224×224, 无梯度）")
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    N = cfg.num_patches
    pp = 3 * cfg.patch * cfg.patch
    assert out["F_hat"].shape == (2, N, pp), out["F_hat"].shape
    assert out["Y_pix"].shape == (2, 1, N, pp), out["Y_pix"].shape
    assert out["target_pix"].shape == (2, N, pp), out["target_pix"].shape
    assert out["loss"].shape == (), out["loss"].shape
    assert torch.isfinite(out["loss"]), "loss 非有限"
    print(f"    F_hat{tuple(out['F_hat'].shape)}  Y_pix{tuple(out['Y_pix'].shape)}"
          f"  target{tuple(out['target_pix'].shape)}  loss={out['loss'].item():.4f}")

    print("[3] 压缩口径 (K<N 与 K=N) + 小配置形状")
    for K in (cfg.num_specials, N):
        m = SRPhase1LinAttn(LinAttnConfig(num_specials=K))
        with torch.no_grad():
            o = m(x)
        assert o["F_hat"].shape == (2, N, pp)
        print(f"    K={K:>4d}: loss={o['loss'].item():.4f} "
              f"params={m.count_params()['total_M']}M")
    small = LinAttnConfig(img_size=64, patch=16, num_specials=8, enc_dim=64,
                          enc_depth=2, enc_heads=4, dec_dim=64, dec_depth=2,
                          dec_heads=4, pixel_hidden=128)
    ms = SRPhase1LinAttn(small)
    with torch.no_grad():
        os_ = ms(torch.randn(3, 3, 64, 64))
    assert os_["F_hat"].shape == (3, 16, 3 * 16 * 16)
    print(f"    小配置(64×64, N=16, K=8): F_hat{tuple(os_['F_hat'].shape)} OK")

    print("[4] 像素布局往返（image_to_patches ↔ patches_to_image 逐位相等）")
    xr = torch.rand(2, 3, 224, 224)
    rt = patches_to_image(image_to_patches(xr, 16), 224, 224, 16, clamp_255=False)
    md = (rt - xr).abs().max().item()
    assert md == 0.0, f"往返 max|diff|={md} (应为 0)"
    # ★ 用**数据管线真实产生的**归一化口径（[0,1] 图 + [0,1] 标度 mean/std）
    #   再验一次往返; 旧版这里用 (xr*255-mean)/std（管线永不产生的口径）,
    #   测试自洽但永远测不到真正的失败模式（2026-10-15 独立审查 finding 5）。
    m01 = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    s01 = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    xn = (xr - m01) / s01
    rt2 = patches_to_image(image_to_patches(xn, 16), 224, 224, 16,
                           IMAGENET_MEAN, IMAGENET_STD, clamp_255=False)
    md2 = (rt2 - xr).abs().max().item()
    assert md2 < 1e-5, f"真实归一化口径往返 max|diff|={md2}"
    print(f"    往返 max|diff|={md}（布局）; {md2:.2e}（管线真实归一化口径）")

    print("[5] 梯度流向（小配置, batch=2）")
    torch.manual_seed(0)
    mt = SRPhase1LinAttn(small)
    mt.train()
    ot = mt(torch.randn(2, 3, 64, 64))
    ot["loss"].backward()
    missing = [n_ for n_, p in mt.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not missing, f"无梯度/非有限梯度的参数: {missing[:5]} ... 共 {len(missing)}"
    gn = sum(p.grad.norm().item() for p in mt.parameters() if p.grad is not None)
    n_enc_g = sum(1 for n_, p in mt.encoder.named_parameters()
                  if p.grad is not None and p.grad.abs().sum() > 0)
    n_dec_g = sum(1 for n_, p in mt.decoder.named_parameters()
                  if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"    全部 {sum(1 for _ in mt.parameters())} 个参数张量均有有限梯度; "
          f"梯度总范数≈{gn:.3f}; 编码器有梯度张量 {n_enc_g}, 解码器 {n_dec_g}")
    assert n_enc_g > 0 and n_dec_g > 0

    print("[6] eval/train 同路径（dropout=0 ⇒ 两次 forward 逐位一致）")
    xg = torch.randn(2, 3, 64, 64)
    mt.eval()
    with torch.no_grad():
        e1 = mt(xg)["F_hat"]
        e2 = mt(xg)["F_hat"]
    assert torch.equal(e1, e2), "eval 两次前向不一致"
    img = mt.reconstruct(xg[:1])
    assert img.shape == (1, 3, 64, 64), img.shape
    assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0, \
        f"reconstruct 应返回 [0,1], got [{img.min()}, {img.max()}]"
    print(f"    eval 两次前向逐位一致; reconstruct() → {tuple(img.shape)} "
          f"范围 [{img.min():.3f}, {img.max():.3f}] ∈ [0,1]")

    print("[7] ★数值稳定性（QK-Norm 必须把 φ 的量级钉死）")
    # 2026-10-15: 不设 QK-Norm 时 φ(k) 随 qkv 权重**无界增长** ⇒ 分子/分母都到
    # 1e3+ 量级, bf16 尾数只有 ~3 位十进制 ⇒ 相对噪声经 13 层放大 ⇒ 梯度间歇
    # 爆炸（实测 grad_norm 0.6→26→338→1.2e6→3e8, val PSNR 19.6→11.8dB 不可恢复）。
    # 这里直接量 **Σ_j φ(k_j) 的量级**随 qkv 权重放大的增长倍数:
    #   关掉 QK-Norm → 随权重线性放大（分母爆掉）; 打开 → 被 LayerNorm 钉住。
    def _den_mag(qk_norm: bool, scale: float) -> float:
        torch.manual_seed(0)
        att = LinearAttention(dim=32, heads=4, dwconv=False, qk_norm=qk_norm)
        with torch.no_grad():
            att.qkv.weight.mul_(scale)
            if att.qkv.bias is not None:
                att.qkv.bias.mul_(scale)
        x = torch.randn(2, 32, 32) * 10.0
        B, N, D = x.shape
        H, d = att.heads, att.head_dim
        with torch.no_grad():
            _, k, _ = att.qkv(x).chunk(3, dim=-1)
            k = k.reshape(B, N, H, d).transpose(1, 2)
            if att.k_norm is not None:
                k = att.k_norm(k)
            return float(phi(k.float()).sum(dim=-2).abs().max())

    base_on, base_off = _den_mag(True, 1.0), _den_mag(False, 1.0)
    big_on, big_off = _den_mag(True, 20.0), _den_mag(False, 20.0)
    grow_on = big_on / max(base_on, 1e-9)
    grow_off = big_off / max(base_off, 1e-9)
    assert all(map(lambda v: v == v and v < 1e12,
                   (base_on, base_off, big_on, big_off))), "出现 NaN/Inf"
    assert grow_off > 10.0, f"未复现未归一化的分母爆炸 (×{grow_off:.1f})"
    assert grow_on < 2.0, f"QK-Norm 后分母仍被放大 (×{grow_on:.2f})"
    print(f"    qkv 权重 ×20: Σφ(k) 无 QK-Norm 放大 ×{grow_off:,.1f}（分母爆炸）; "
          f"有 QK-Norm ×{grow_on:.2f}（钉住）")
    # 端到端: 大幅扰动权重后, 开了 QK-Norm 的整模型输出仍须有限
    torch.manual_seed(0)
    mstab = SRPhase1LinAttn(LinAttnConfig(img_size=64, patch=16, num_specials=8,
                                          enc_dim=64, enc_depth=2, enc_heads=4,
                                          dec_dim=64, dec_depth=2, dec_heads=4,
                                          pixel_hidden=128))
    with torch.no_grad():
        for n_, prm in mstab.named_parameters():
            if "qkv.weight" in n_:
                prm.mul_(20.0)
        o = mstab(torch.randn(2, 3, 64, 64) * 3.0)
    assert torch.isfinite(o["loss"]), f"扰动后损失非有限: {o['loss']}"
    print(f"    端到端（qkv 权重 ×20 + 输入 ×3）: loss={o['loss'].item():.4f} 有限 OK")

    print("[8] 循环读出（与主线 model_v2 口径对拍 + 与单步版参数兼容）")
    # 8a. 读窗口/步集必须与主线 model_v2 **逐位一致**（两处口径漂移是最危险的静默错误）
    import model_v2 as _mv2
    for K in (1, 4, 7, 15, 64, 196):
        assert square_block_starts(K) == _mv2.square_block_starts(K), K
        st = square_block_starts(K)
        assert step_windows(K, st, "square", 0) == _mv2.step_windows(K, st, "square", 0), K
        for blk in (1, 3, 8):
            fst = _mv2.fixed_block_starts(K, blk)
            assert step_windows(K, fst, "fixed", blk) == \
                _mv2.step_windows(K, fst, "fixed", blk), (K, blk)
    print(f"    step_windows/square_block_starts 与 model_v2 逐位一致 "
          f"(K=64 → steps={square_block_starts(64)})")

    # 8b. 循环解码器与单步解码器**参数形状逐 key 一致**（warm start 的前提）
    rdec = RecurrentOutputQueryDecoder(num_specials=64)
    sdec = StandardAttentionDecoder(num_specials=64)
    rs, ss_ = rdec.state_dict(), sdec.state_dict()
    shared = set(rs) & set(ss_)
    assert all(rs[k].shape == ss_[k].shape for k in shared), "共享 key 形状不一致"
    assert set(ss_) <= set(rs), f"单步版有循环版缺的 key: {set(ss_) - set(rs)}"
    only = set(rs) - set(ss_)
    assert only == {"mem_pos"}, f"循环版多出的 key 应为 mem_pos, got {only}"
    missing, unexpected = rdec.load_state_dict(ss_, strict=False)
    assert set(missing) == {"mem_pos"} and not unexpected
    assert float(rdec.mem_pos.abs().max()) == 0.0, "mem_pos 应零初始化"
    print(f"    循环/单步解码器共享 {len(ss_)} 个 key 且形状全同; "
          f"循环版仅多零初始化 mem_pos ⇒ 可 warm start")

    # 8c. 单步 == "只跑一步且窗口覆盖全部 memory" 的循环版（同一权重逐位一致）
    #     注意: steps=[1] 的窗口是 [0,3]（首块）, **不是**全量 —— 所以要用
    #     steps=[K]（k=⌊√K⌋ ⇒ hi=min((k+1)²−1,K)=K）才等价于单步的"读全部"。
    small_rec = LinAttnConfig(img_size=64, patch=16, num_specials=8, enc_dim=64,
                              enc_depth=2, enc_heads=4, dec_dim=64, dec_depth=2,
                              dec_heads=4, pixel_hidden=128,
                              dec_recurrent=True, dec_steps="8")
    mrec = SRPhase1LinAttn(small_rec)
    msingle = SRPhase1LinAttn(LinAttnConfig(img_size=64, patch=16, num_specials=8,
                                            enc_dim=64, enc_depth=2, enc_heads=4,
                                            dec_dim=64, dec_depth=2, dec_heads=4,
                                            pixel_hidden=128))
    msingle.load_state_dict(mrec.state_dict(), strict=False)
    xr2 = torch.randn(2, 3, 64, 64)
    mrec.eval(); msingle.eval()
    with torch.no_grad():
        o1, o2 = mrec(xr2), msingle(xr2)
    assert o1["Y_pix"].shape[1] == 1 and o2["Y_pix"].shape[1] == 1
    assert mrec.decoder.windows[0] == (0, 8), mrec.decoder.windows  # [K] ⇒ 读全量
    assert torch.allclose(o1["F_hat"], o2["F_hat"], atol=1e-6), \
        f"T=1 循环版与单步版不一致: {(o1['F_hat'] - o2['F_hat']).abs().max()}"
    print(f"    T=1 循环版与单步版前向逐位一致 (max|diff|={float((o1['F_hat']-o2['F_hat']).abs().max()):.2e})")

    # 8d. K=64 循环版形状 + 逐步 L1
    m64 = SRPhase1LinAttn(LinAttnConfig(num_specials=64, dec_recurrent=True)).eval()
    with torch.no_grad():
        o64 = m64(torch.randn(1, 3, 224, 224))
    assert o64["Y_pix"].shape == (1, 8, 196, 768), o64["Y_pix"].shape
    assert o64["step_l1"].shape == (8,)
    # A 坐标: 0=z_cls, 1..K=z_s ⇒ 末步 hi=min((8+1)²−1, 64)=64 (含 z_s[63])
    assert m64.decoder.windows[0] == (0, 3), m64.decoder.windows
    assert m64.decoder.windows[-1][1] == 64, m64.decoder.windows
    print(f"    K=64: Y_pix{tuple(o64['Y_pix'].shape)} (T=8), "
          f"读窗口 {m64.decoder.windows[0]}…{m64.decoder.windows[-1]}, "
          f"decoder 参数 {m64.count_params()['dec_M']}M")

    # 8e. 「固定 T 步 × 总预算 K」cumulative plan（2026-10-19 K-sweep 消融）
    #     A 坐标窗口必须连续无缝覆盖 0..K; 每步至少 1 个 z_s; K=T² 时与原生的形状同族。
    for K in (8, 12, 16, 24, 32, 64):
        cum = scaled_square_cumsum(K, 8)
        win = step_windows(K, cum, "cumulative", 0)
        assert win[0][0] == 0 and win[-1][1] == K, (K, win)
        assert all(win[i][1] + 1 == win[i + 1][0]
                   for i in range(len(win) - 1)), (K, win)
        sizes = [hi - lo + 1 for lo, hi in win]
        assert all(s >= 1 for s in sizes) and sum(sizes) == K + 1, (K, sizes)
    mc = SRPhase1LinAttn(LinAttnConfig(num_specials=32, dec_recurrent=True,
                                       dec_steps=",".join(
                                           map(str, scaled_square_cumsum(32, 8))),
                                       dec_step_plan="cumulative")).eval()
    assert len(mc.decoder.steps) == 8 and mc.decoder.windows[-1][1] == 32
    with torch.no_grad():
        oc = mc(torch.randn(1, 3, 224, 224))
    assert oc["Y_pix"].shape == (1, 8, 196, 768), oc["Y_pix"].shape
    for K in (8, 12, 16, 24, 32):
        cs = scaled_square_cumsum(K, 8)
        print(f"    K={K:>2} × T=8 cumulative: steps={cs} "
              f"windows={step_windows(K, cs, 'cumulative')}")
    print("    cumulative plan: 8 步 × K∈{8,12,16,24,32} 覆盖 0..K 无缝, 形状同族 OK")

    # 8f. 「固定 8 步 × 每步均匀 n 个 z_s」fixed plan（2026-10-21 用户指定）
    #     与 8e 的 cumulative（递增分配）唯一差别 = 每步读入的 z_s 数是否相等:
    #     fixed 每步恰好 n=K/8 个（首步另含 z_cls）, 8 步读满全部 K 个。
    for K in (64, 96, 128, 192, 256):
        n = K // 8
        win = step_windows(K, list(range(1, 9)), "fixed", n)
        assert win[0] == (0, n) and win[-1][1] == K, (K, win)
        assert all(win[i][1] + 1 == win[i + 1][0] for i in range(7)), (K, win)
        sizes = [hi - lo + 1 for lo, hi in win]
        # 首步窗口含 z_cls ⇒ n+1 个条目; 其余步恰好 n 个 z_s
        assert sizes == [n + 1] + [n] * 7, (K, sizes)
        assert sum(sizes) == K + 1, (K, sizes)
        print(f"    K={K:>3} × T=8 fixed(n={n:>2}): windows={win}")
    # K=256 > N=196: 必须 allow_k_gt_n=True 才允许; 不加必须拒绝（语义护栏）
    m256 = SRPhase1LinAttn(LinAttnConfig(
        num_specials=256, allow_k_gt_n=True, dec_recurrent=True,
        dec_steps="1,2,3,4,5,6,7,8", dec_step_plan="fixed", dec_block=32)).eval()
    assert m256.num_specials == 256 and m256.decoder.windows[-1] == (225, 256)
    with torch.no_grad():
        o256 = m256(torch.randn(1, 3, 224, 224))
    assert o256["Y_pix"].shape == (1, 8, 196, 768), o256["Y_pix"].shape
    try:
        SRPhase1LinAttn(LinAttnConfig(num_specials=256))
    except AssertionError as e:
        assert "allow_k_gt_n" in str(e), str(e)
    else:
        raise AssertionError("K=256>N=196 未显式 allow_k_gt_n 却未被拒绝")
    print("    fixed plan: K∈{64,96,128,192,256} 每步均匀读 n=K/8 个 z_s, "
          "覆盖 0..K; K>N 需 allow_k_gt_n 显式开启 OK")

    # 9e. 普通 transformer 编码器的 13 层参数体量必须与线性臂对齐（消融可归因的前提）
    print("[9] ★消融臂: 普通 (softmax) 注意力编码器（enc_attn='std'）")
    # 9a-9d 见下; 先验"注意力确实是标准 softmax 缩放点积"（数值对拍手工实现）
    torch.manual_seed(0)
    att_s = StandardAttention(dim=32, heads=4)
    xs = torch.randn(2, 7, 32)
    with torch.no_grad():
        got = att_s(xs)
        Bs, Ns, Ds = xs.shape
        Hs, ds = att_s.heads, att_s.head_dim
        q_, k_, v_ = att_s.qkv(xs).chunk(3, dim=-1)
        q_ = q_.reshape(Bs, Ns, Hs, ds).transpose(1, 2)
        k_ = k_.reshape(Bs, Ns, Hs, ds).transpose(1, 2)
        v_ = v_.reshape(Bs, Ns, Hs, ds).transpose(1, 2)
        w = torch.softmax(q_ @ k_.transpose(-1, -2) / math.sqrt(ds), dim=-1)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5), \
            "softmax 注意力权重每行未归一（不是普通 transformer！）"
        want = att_s.proj((w @ v_).transpose(1, 2).reshape(Bs, Ns, Ds))
    dmax = float((got - want).abs().max())
    assert dmax < 1e-6, f"StandardAttention 与手工 softmax 实现不一致: {dmax}"
    print(f"    StandardAttention == softmax(QKᵀ/√d)V 手工实现 (max|diff|={dmax:.2e}); "
          f"注意力权重行和==1")

    # 9e. 普通 transformer 编码器的 13 层参数体量必须与线性臂对齐（消融可归因的前提）
    enc_lin = LinearAttentionEncoder(dim=448, depth=13, heads=8)
    enc_std = StandardAttentionEncoder(dim=448, depth=13, heads=8)
    n_lin = sum(p.numel() for p in enc_lin.parameters())
    n_std = sum(p.numel() for p in enc_std.parameters())
    rel = abs(n_std - n_lin) / n_lin
    assert rel < 0.01, f"编码器参数量差 {rel:.2%} 超过 1%（无法归因到注意力形式）"
    print(f"    编码器参数量: 线性 {n_lin:,} ({n_lin/1e6:.3f}M) vs "
          f"普通 {n_std:,} ({n_std/1e6:.3f}M)  相对差 {rel:.2%} OK")
    ms = SRPhase1LinAttn(LinAttnConfig(enc_attn="std"))
    ps = ms.count_params()
    assert type(ms.encoder).__name__ == "StandardAttentionEncoder", type(ms.encoder)
    assert 25.0 <= ps["enc_M"] <= 42.0 and 25.0 <= ps["dec_M"] <= 42.0
    print(f"    整机(enc_attn=std): {_fmt(ps)}")

    # 9f. 普通编码器端的形状/损失/梯度（单步 + BPTT 两种解码都要能跑通）
    xt = torch.randn(2, 3, 64, 64)
    for flag in (False, True):
        mc = SRPhase1LinAttn(LinAttnConfig(
            img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
            enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
            enc_attn="std", dec_recurrent=flag))
        T = len(mc.decoder.steps) if flag else 1
        mc.train()
        oc = mc(xt)
        assert oc["Y_pix"].shape[:2] == (2, T), oc["Y_pix"].shape
        assert torch.isfinite(oc["loss"])
        oc["loss"].backward()
        bad = [k for k, p in mc.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not bad, f"无梯度/非有限梯度: {bad[:5]}"
        nz = sum(1 for _, p in mc.named_parameters()
                 if p.grad is not None and p.grad.abs().sum() > 0)
        print(f"    enc_attn=std dec_recurrent={int(flag)} T={T}: "
              f"Y_pix{tuple(oc['Y_pix'].shape)} loss={oc['loss'].item():.4f} "
              f"有梯度张量 {nz}/{sum(1 for _ in mc.parameters())} OK")

    # 9g. 普通编码器在 bf16 autocast 下前向/反向必须有限（softmax 自带归一的护栏）
    mb = SRPhase1LinAttn(LinAttnConfig(
        img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
        enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
        enc_attn="std"))
    mb.train()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ob = mb(xt)
    assert torch.isfinite(ob["loss"]), f"bf16 下损失非有限: {ob['loss']}"
    ob["loss"].backward()
    gn = torch.nn.utils.clip_grad_norm_(list(mb.parameters()), 1e9)
    assert torch.isfinite(gn) and float(gn) < 1e4, f"bf16 梯度范数异常: {gn}"
    print(f"    enc_attn=std bf16 autocast: loss={ob['loss'].item():.4f} "
          f"grad_norm={float(gn):.3f} 有限 OK")

    # 9h. 默认路径不受影响（回归: 昨天的 linattn 臂必须逐位仍是原实现）
    cfg_def = LinAttnConfig()
    assert cfg_def.enc_attn == "linear" and cfg_def.enc_std_qk_norm is False
    mdl_def = SRPhase1LinAttn(cfg_def)
    assert type(mdl_def.encoder).__name__ == "LinearAttentionEncoder"
    assert mdl_def.count_params()["encoder"] == 31909024, \
        f"默认编码器参数量变了: {mdl_def.count_params()['encoder']} ≠ 31909024"
    assert type(mdl_def.decoder).__name__ == "StandardAttentionDecoder"
    print(f"    默认路径回归: enc_attn={cfg_def.enc_attn!r} → "
          f"{type(mdl_def.encoder).__name__} {mdl_def.count_params()['encoder']:,} 参数 不变 OK")

    # 9i. 昨天 ckpt 仍能 strict 载入（若本机有该文件; 远程/本地都可能没有 ⇒ 跳过）
    _ck = os.environ.get("LINATTN_CKPT", "")
    if _ck and os.path.exists(_ck):
        ck_old = torch.load(_ck, map_location="cpu", weights_only=False)
        cfg_old = LinAttnConfig(**{k: v for k, v in ck_old["cfg"].items()
                                   if k in LinAttnConfig.__dataclass_fields__})
        m_old = SRPhase1LinAttn(cfg_old)
        m_old.load_state_dict(ck_old["model"])       # strict=True
        print(f"    回归: 旧 ckpt strict 载入成功 ({os.path.basename(_ck)}) OK")
    else:
        print(f"    回归: 未提供 LINATTN_CKPT（跳过旧 ckpt strict 载入检查）")

    print("[10] ★消融臂: **全线性**（编码器 + 解码器都用线性注意力, 配 BPTT）")
    # 10a. 解码器的两处注意力必须真的是核形式线性注意力（与手工实现数值对拍）
    torch.manual_seed(0)
    ca = LinearCrossAttention(dim=32, heads=4)
    xq, xm = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    with torch.no_grad():
        got = ca(xq, xm)
        Bc, Nc, Dc = xq.shape
        Mc = xm.shape[1]
        Hc, dc = ca.heads, ca.head_dim
        q_ = ca.q_norm(ca.q(xq).reshape(Bc, Nc, Hc, dc).transpose(1, 2))
        k_, v_ = ca.kv(xm).chunk(2, dim=-1)
        k_ = ca.k_norm(k_.reshape(Bc, Mc, Hc, dc).transpose(1, 2))
        v_ = v_.reshape(Bc, Mc, Hc, dc).transpose(1, 2)
        # 手工核形式: (φ(Q) Σ φ(K)Vᵀ) / (φ(Q) Σ φ(K))
        phiq, phik = phi(q_), phi(k_)
        want = (phiq @ (phik.transpose(-1, -2) @ v_)) / \
               (phiq @ phik.sum(dim=-2).unsqueeze(-1) + 1e-6)
        want = ca.proj(want.transpose(1, 2).reshape(Bc, Nc, Dc))
    dcmax = float((got - want).abs().max())
    assert dcmax < 1e-5, f"LinearCrossAttention 与手工核形式不一致: {dcmax}"
    # 核形式的注意力权重**不**满足"每行和为 1"（这正是与 softmax 的区别）
    with torch.no_grad():
        w_kernel = phi(q_) @ phik.transpose(-1, -2)
        w_soft = torch.softmax(q_ @ k_.transpose(-1, -2) / math.sqrt(dc), dim=-1)
    assert not torch.allclose(w_kernel.sum(-1), torch.ones_like(w_kernel.sum(-1)),
                              atol=1e-3), "核形式不该是行归一化的（那说明写成了 softmax）"
    print(f"    LinearCrossAttention == 手工 φ(Q)(φ(K)ᵀV)/(φ(Q)Σφ(K)) "
          f"(max|diff|={dcmax:.2e}); φ 未行归一（与 softmax 的真正区别）; "
          f"softmax 行和=={float(w_soft.sum(-1).mean()):.4f}")

    # 10b. 参数量: 线性解码器层 vs nn.TransformerDecoderLayer（应几乎相同）
    lin_layer = LinearDecoderLayer(dim=512, heads=8)
    sm_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8,
                                          dim_feedforward=2048, dropout=0.0,
                                          activation="gelu", batch_first=True,
                                          norm_first=True)
    n_lin = sum(p.numel() for p in lin_layer.parameters())
    n_sm = sum(p.numel() for p in sm_layer.parameters())
    rel = abs(n_lin - n_sm) / n_sm
    assert rel < 0.01, f"解码器层参数量差 {rel:.3%} 超过 1%"
    print(f"    解码器每层参数: 线性 {n_lin:,} vs 普通 softmax {n_sm:,} "
          f"(Δ{n_lin - n_sm:+,}, {rel:.4%}) OK")
    m_all = SRPhase1LinAttn(LinAttnConfig(enc_attn="linear", dec_attn="linear",
                                          dec_recurrent=True))
    p_all = m_all.count_params()
    assert type(m_all.encoder).__name__ == "LinearAttentionEncoder"
    assert type(m_all.decoder).__name__ == "LinearRecurrentDecoder"
    print(f"    整机(全线性 + BPTT): {_fmt(p_all)}  "
          f"vs 全 softmax 臂 63.116M（BPTT）")

    # 10c. 单步版 ↔ 循环版参数逐 key 同名同形（阶段 1 → 阶段 2 热启动的前提）
    ls = LinearAttentionDecoder(num_specials=64)
    lr_ = LinearRecurrentDecoder(num_specials=64)
    ks, kr = ls.state_dict(), lr_.state_dict()
    shared = set(ks) & set(kr)
    assert all(ks[k].shape == kr[k].shape for k in shared), "共享 key 形状不一致"
    assert set(ks) <= set(kr), f"循环版缺 key: {set(ks) - set(kr)}"
    only = set(kr) - set(ks)
    assert only == {"mem_pos"}, f"循环版多出的 key 应只有 mem_pos, got {only}"
    missing, unexpected = lr_.load_state_dict(ks, strict=False)
    assert set(missing) == {"mem_pos"} and not unexpected
    assert float(lr_.mem_pos.abs().max()) == 0.0, "mem_pos 应零初始化"
    print(f"    单步/循环线性解码器共享 {len(ks)} 个 key 且形状全同; "
          f"循环版仅多零初始化 mem_pos ⇒ 可 warm start")

    # 10d. 形状/损失/梯度: 全线性 + 单步 与 全线性 + BPTT 都要跑通
    for flag in (False, True):
        mall = SRPhase1LinAttn(LinAttnConfig(
            img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
            enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
            enc_attn="linear", dec_attn="linear", dec_recurrent=flag))
        Tall = len(mall.decoder.steps) if flag else 1
        mall.train()
        oall = mall(torch.randn(2, 3, 64, 64))
        assert oall["Y_pix"].shape[:2] == (2, Tall), oall["Y_pix"].shape
        assert torch.isfinite(oall["loss"]), "全线性臂损失非有限"
        oall["loss"].backward()
        bad = [k for k, p in mall.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not bad, f"无梯度/非有限梯度: {bad[:5]}"
        print(f"    全线性 dec_recurrent={int(flag)} T={Tall}: "
              f"Y_pix{tuple(oall['Y_pix'].shape)} loss={oall['loss'].item():.4f} 梯度 OK")

    # 10e. 数值边界: 把线性解码器 qkv/kv 权重放大后, QK-Norm 必须把 φ 的分母钉住
    def _dec_den_mag(scale: float) -> float:
        torch.manual_seed(0)
        c = LinearCrossAttention(dim=32, heads=4, qk_norm=True)
        with torch.no_grad():
            c.kv.weight.mul_(scale)
            if c.kv.bias is not None:
                c.kv.bias.mul_(scale)
        m = torch.randn(2, 64, 32) * 10.0
        with torch.no_grad():
            k, _ = c.kv(m).chunk(2, dim=-1)
            k = c.k_norm(k.reshape(2, 64, 4, 8).transpose(1, 2))
            return float(phi(k.float()).sum(dim=-2).abs().max())

    g1, g20 = _dec_den_mag(1.0), _dec_den_mag(20.0)
    assert g20 / max(g1, 1e-9) < 2.0, f"交叉注意力分母未钉住 (×{g20 / g1:.2f})"
    print(f"    交叉注意力 kv 权重 ×20: Σφ(k) 放大 ×{g20 / max(g1, 1e-9):.2f}（QK-Norm 钉住）OK")

    # 10f. 梯度检查点必须**数学等价**（反向重算 ≠ 改数学）: 同权重下梯度应逐位接近
    def _grads(ckpt_flag: bool):
        torch.manual_seed(0)
        m = SRPhase1LinAttn(LinAttnConfig(
            img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
            enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
            enc_attn="linear", dec_attn="linear", dec_recurrent=True,
            dec_grad_ckpt=ckpt_flag))
        m.train()
        torch.manual_seed(1)
        xx = torch.randn(2, 3, 64, 64)
        m(xx)["loss"].backward()
        return {k: p.grad.detach().clone() for k, p in m.named_parameters()}

    ga, gb = _grads(False), _grads(True)
    assert set(ga) == set(gb)
    worst_k, worst_d = None, 0.0
    for k in ga:
        d = float((ga[k] - gb[k]).abs().max())
        ref = float(ga[k].abs().max()) + 1e-12
        if d / ref > worst_d:
            worst_k, worst_d = k, d / ref
    assert worst_d < 1e-5, f"梯度检查点与不检查点的梯度不一致: {worst_k} 相对差 {worst_d:.2e}"
    print(f"    梯度检查点数学等价: 全部 {len(ga)} 个参数梯度相对差 < {worst_d:.2e} "
          f"(worst: {worst_k}) OK")

    # 10g. 默认路径回归: dec_attn 默认 'std' ⇒ 昨日/普通臂行为不变
    assert LinAttnConfig().dec_attn == "std"
    m_def2 = SRPhase1LinAttn(LinAttnConfig())
    assert type(m_def2.decoder).__name__ == "StandardAttentionDecoder"
    assert m_def2.count_params()["decoder"] == 31173376, \
        f"默认解码器参数量变了: {m_def2.count_params()['decoder']}"
    m_def3 = SRPhase1LinAttn(LinAttnConfig(enc_attn="std"))
    assert m_def3.count_params()["decoder"] == 31173376
    print(f"    默认回归: dec_attn='std' → {type(m_def2.decoder).__name__} "
          f"{m_def2.count_params()['decoder']:,} 参数 不变 OK")

    print("[11] ★ALIT 自适应实验开关（E-B1 权重 / E-B2 停机 / E-B3 生长块 / E-B4 采样）")
    # 11a. 权重解析 + region_slices 性质（500 组随机 (N,T) 扫描）
    assert parse_loss_weights(None) == () and parse_loss_weights("") == ()
    assert parse_loss_weights("2.5,2,1.5") == (2.5, 2.0, 1.5)
    assert parse_loss_weights(["2.5 2", "1.5"]) == (2.5, 2.0, 1.5)
    import random as _rnd
    import itertools as _it
    _rnd.seed(0)
    for _ in range(500):
        Nn, Tt = _rnd.randint(1, 300), 0
        Tt = _rnd.randint(1, Nn)
        rs = region_slices(Nn, Tt)
        assert rs[0][0] == 0 and rs[-1][1] == Nn, (Nn, Tt, rs)
        assert all(rs[i][1] == rs[i + 1][0] for i in range(Tt - 1))
        assert all(b - a >= 1 for a, b in rs)
        assert max(b - a for a, b in rs) - min(b - a for a, b in rs) <= 1
    print("    parse_loss_weights + region_slices(500 组随机 N,T): 不相交/覆盖/非空/"
          "大小差≤1 全部成立 OK")

    _base = dict(img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
                 enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
                 dec_recurrent=True, dec_steps="1,4")
    xw = torch.randn(2, 3, 64, 64)

    # 11b. --loss_weights: 加权平均 == 手工值; 空 = 平权（默认路径逐位不变）
    ow = SRPhase1LinAttn(LinAttnConfig(**_base, loss_weights=(1.0, 3.0)))(xw)
    want_w = (ow["step_l1"][0] * 1.0 + ow["step_l1"][1] * 3.0) / 4.0
    assert torch.allclose(ow["loss"], want_w), (float(ow["loss"]), float(want_w))
    op = SRPhase1LinAttn(LinAttnConfig(**_base))(xw)
    assert torch.equal(op["loss"], op["step_l1"].mean()), "空 loss_weights 未走原平权路径"
    assert ow["loss"].shape == op["loss"].shape == (), "loss 形状应为标量"
    print(f"    loss_weights=(1,3): loss={float(ow['loss']):.6f} == 手工加权 "
          f"{float(want_w):.6f} OK; 空 ⇒ 平权 {float(op['loss']):.6f} 逐位一致 OK")

    # 11c. --dh_mode 四档: 前向/反向有限; 臂 1 == 手工区域行区均值
    for dm in (0, 1, 2, 3):
        md = SRPhase1LinAttn(LinAttnConfig(**_base, dh_mode=dm, dh_quantile=0.5))
        md.train()
        od = md(xw)
        assert od["Y_pix"].shape == (2, 2, 16, 768), od["Y_pix"].shape
        assert torch.isfinite(od["loss"])
        od["loss"].backward()
        bad = [k for k, p in md.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not bad, f"dh_mode={dm} 有参数无梯度/非有限: {bad[:5]}"
    od1 = SRPhase1LinAttn(LinAttnConfig(**_base, dh_mode=1))(xw)
    pp_err = (od1["Y_pix"] - od1["target_pix"].unsqueeze(1)).abs().mean(-1)
    for t, (lo, hi) in enumerate(region_slices(16, 2)):
        assert torch.allclose(od1["step_l1"][t], pp_err[:, t, lo:hi].mean().detach()), t
    print("    dh_mode 0/1/2/3 前向+反向全部有限 OK; 臂1(硬区域掩码) == "
          "region_slices 行区均值 OK")

    # 11c-2. 臂 3 的 stop-grad 结构: 已完成 patch 的 carry 行梯度**精确为 0**
    dec_h = RecurrentOutputQueryDecoder(
        enc_dim=32, dim=32, depth=2, heads=4, patch=8, num_patches=16,
        num_specials=8, pixel_hidden=32, steps=[1, 4])
    dec_h.train()
    ph = dec_h(torch.randn(2, 1, 32), torch.randn(2, 8, 32),
               halt_target=torch.randn(2, 16, 3 * 8 * 8), halt_quantile=0.5)
    keep0 = dec_h.last_halt_masks[0]
    assert keep0.shape == (2, 16) and ph.shape[1] == 2
    # 第 0 步 carry 行的 stop-grad 结构: 已完成 patch 的行 detach ⇒ 对第 1 步梯度精确 0
    g = torch.autograd.grad(dec_h.last_Y_list[1].sum(), dec_h.last_Y_list[0],
                            retain_graph=True)[0]
    done = ~keep0
    assert done.any() and keep0.any(), "halt 掩码退化（全保留或全丢弃）"
    assert float(g[done].abs().max()) == 0.0, "已完成 patch 的 carry 未 stop-grad"
    assert float(g[keep0].abs().max()) > 0.0, "保留 patch 的 carry 梯度为 0（异常）"
    assert 0.3 <= float(keep0.float().mean()) <= 0.7, float(keep0.float().mean())
    print("    dh_mode=3 stop-grad: 已完成 patch 的 carry 行对后步梯度精确 0、"
          "保留行 >0 OK; halt 掩码≈50% 保留 OK")

    # 11d. --sample_grad_iters: loss 必须等于"某个 2..N 迭代子集"的均值
    _base4 = dict(_base, num_specials=16, dec_steps="1,4,9,16")
    m_sg = SRPhase1LinAttn(LinAttnConfig(**_base4, sample_grad_iters=4))
    per_ref = m_sg(xw)["step_l1"]
    assert per_ref.shape == (4,), per_ref.shape
    cands = [float(per_ref[list(s)].mean()) for k in (2, 3, 4)
             for s in _it.combinations(range(4), k)]
    # 容差 1e-4: 子集 mean 的加法顺序与候选(升序)不同 ⇒ fp32 结合律差 ~1e-5
    hits = sum(any(abs(float(m_sg(xw)["loss"]) - c) < 1e-4 for c in cands)
               for _ in range(15))
    assert hits >= 10, f"sample_grad_iters 的 loss 不在子集均值集合内: {hits}/15"
    m_sg.sample_grad_iters = 0                                  # 关掉采样 ⇒ 逐步 L1 应不变
    assert torch.equal(m_sg(xw)["step_l1"], per_ref), "采样改变了逐步 L1（不应）"
    m_sg.sample_grad_iters = 4
    m_sg(xw)["loss"].backward()
    print(f"    sample_grad_iters=4: 15 次抽样 loss 均落在 2..4 迭代子集均值集合内 "
          f"({hits}/15) OK; 采样不改变逐步 L1 OK; 反向通 OK")

    # 11e. --refiner_*: GrowthBlock 参数量预算 + 读出集合形状 + 端到端反传
    n_gb = {}
    for L in (1, 2):
        gb = GrowthBlock(dim=256, heads=8, mlp_ratio=4.0, patch_dim=448,
                         num_grow=16, out_dim=512, num_layers=L)
        n_gb[L] = sum(p.numel() for p in gb.parameters())
        assert 1.0e6 <= n_gb[L] <= 2.0e6, f"refiner_layers={L} 参数量 {n_gb[L]} 不在 1–2M"
        pf = torch.randn(2, 16, 448)
        g0 = gb(None, pf, 0)
        assert g0.shape == (2, 16, 256), g0.shape          # 内部 refiner_dim
        g1 = gb(g0, pf, 1)                                 # 第二步读已有记忆
        assert g1.shape == (2, 16, 256)
        assert gb.to_dec(g0).shape == (2, 16, 512)         # 读出集合用 dec_dim
    mem_toy, extra_toy = torch.randn(2, 16, 8), torch.randn(2, 12, 8)
    for si in range(3):
        sm = _step_mem_with_extra(mem_toy, 0, 3, 4, extra_toy, 4, si)
        assert sm.shape[1] == 4 + 4 * (si + 1), sm.shape   # 累计读集合 4/8/12……
    assert _step_mem_with_extra(mem_toy, 0, 3, 4, None, 0, 0).shape[1] == 4
    # refiner_steps < T 时后续步**饱和**读全量（不越界）
    assert _step_mem_with_extra(mem_toy, 0, 3, 4, extra_toy[:, :4], 4, 5).shape[1] == 8
    for da, rec in (("std", True), ("linear", True), ("std", False),
                    ("linear", False)):
        mr = SRPhase1LinAttn(LinAttnConfig(
            img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
            enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4, pixel_hidden=128,
            dec_recurrent=rec, dec_attn=da, refiner_layers=1, refiner_dim=64,
            refiner_heads=4, refiner_grow=4))
        mr.train()
        orf = mr(xw)
        assert orf["Y_pix"].shape[:2] == (2, 2 if rec else 1), orf["Y_pix"].shape
        assert torch.isfinite(orf["loss"])
        orf["loss"].backward()
        bad = [k for k, p in mr.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert not bad, f"refiner {da}/{rec} 有参数无梯度/非有限: {bad[:5]}"
        assert mr.count_params()["refiner"] > 0
    print(f"    GrowthBlock(d=256): 1 层 {n_gb[1]:,} ({n_gb[1]/1e6:.2f}M) / "
          f"2 层 {n_gb[2]:,} ({n_gb[2]/1e6:.2f}M) ∈ [1,2]M OK; "
          f"每步输出 (B,16,256)内部 →(B,16,512)读出、累计读集合 +grow/步 OK")
    print("    refiner std/linear × 单步/循环: 前向+反向+全参数有限梯度 OK")

    # 11f. 旧 ckpt 语义 + 默认关回归
    m_off = SRPhase1LinAttn(LinAttnConfig(**_base))
    m_on = SRPhase1LinAttn(LinAttnConfig(**_base, refiner_layers=2, refiner_dim=64,
                                         refiner_heads=4, refiner_grow=4))
    missing2, unexpected2 = m_on.load_state_dict(m_off.state_dict(), strict=False)
    assert not unexpected2, unexpected2
    assert missing2 and all(k.startswith("refiner.") for k in missing2), missing2
    sd_keys = set(m_on.state_dict().keys())
    for pref in ("loss_weights", "dh_mode", "dh_quantile", "sample_grad_iters",
                 "refiner_layers", "refiner_dim", "refiner_heads", "refiner_grow",
                 "refiner_steps"):
        assert not any(k.startswith(pref) for k in sd_keys), pref
    c11 = LinAttnConfig()
    assert (c11.loss_weights == () and c11.dh_mode == 0
            and c11.sample_grad_iters == 0 and c11.refiner_layers == 0)
    m_def11 = SRPhase1LinAttn(c11)
    assert m_def11.refiner is None and m_def11.dh_mode == 0
    assert m_def11.count_params()["refiner"] == 0
    print(f"    refiner 关→开载入: unexpected=0, missing={len(missing2)} 全部 'refiner.*' "
          f"OK; 新开关均不进 state_dict OK; 默认全关 OK")

    # 12. 并行读出（v9 口径移植）: 参数对齐 + visible-key mask 正确（"不该看见的看不见"）
    print("[12] 并行读出解码器: 与循环版参数逐 key 对齐 + memory 可见性 mask 正确")
    rdec12 = RecurrentOutputQueryDecoder(num_specials=64)
    pdec12 = ParallelOutputQueryDecoder(num_specials=64)
    kr, kp = set(rdec12.state_dict()), set(pdec12.state_dict())
    assert kp - kr == {"step_emb"}, f"并行版多出的 key={kp - kr}"
    assert not (kr - kp), f"并行版缺 key={kr - kp}"
    for k in kr:
        assert rdec12.state_dict()[k].shape == pdec12.state_dict()[k].shape, k
    print(f"    共享 {len(kr)} 个 key 且形状全同（可直接 load_state_dict strict=False 互换）; "
          f"仅多 step_emb {tuple(pdec12.step_emb.shape)} = "
          f"{pdec12.step_emb.numel()} 参数（零初始化）; limits={pdec12.limits}")

    # mask 语义: 第 t 步对**不可见** z_s 行加噪声, 该步输出须逐位不变;
    # 对可见行加噪声, 输出须变 ⇒ 同时排除"mask 写反/全屏蔽"两类静默错误。
    torch.manual_seed(0)
    zc12, zs12 = torch.randn(2, 1, 128), torch.randn(2, 64, 128)
    for rm in ("prefix", "block"):
        pd = ParallelOutputQueryDecoder(
            enc_dim=128, dim=128, depth=2, heads=4, num_specials=64,
            pixel_hidden=128, read_mode=rm).eval()
        with torch.no_grad():
            y0 = pd(zc12, zs12)
            y0b = pd(zc12, zs12)
        assert y0.shape == (2, 8, 196, 768), y0.shape
        assert torch.equal(y0, y0b), f"{rm}: 确定性前向不逐位一致"
        for t, (lo, hi) in enumerate(pd.windows):
            rows = (set(range(0, hi + 1)) if rm == "prefix"
                    else ({0} | set(range(lo, hi + 1))))
            vis = [r - 1 for r in sorted(rows) if r >= 1]      # 可见 z_s 下标
            hid = [i for i in range(64) if (i + 1) not in rows]
            if hid:
                z2 = zs12.clone()
                z2[:, hid] += torch.randn(2, len(hid), 128) * 10.0
                with torch.no_grad():
                    y2 = pd(zc12, z2)
                dh = float((y2[:, t] - y0[:, t]).abs().max())
                assert dh == 0.0, \
                    f"{rm} 步{t}: 不可见 z_s 影响了输出 (max|d|={dh:.2e})"
            if vis:
                z3 = zs12.clone()
                z3[:, vis] += torch.randn(2, len(vis), 128) * 10.0
                with torch.no_grad():
                    y3 = pd(zc12, z3)
                dv = float((y3[:, t] - y0[:, t]).abs().max())
                assert dv > 1e-6, f"{rm} 步{t}: 可见 z_s 扰动后输出不变（mask 反了）"
        print(f"    {rm}: 8 步输出 (2,8,196,768); 每步只受自己可见 z_s 影响 OK "
              f"(limits={pd.limits})")

    # 整模型默认路径回归 + 并行臂端到端（小配置, CPU）
    cfg12 = LinAttnConfig(img_size=64, patch=16, num_specials=8, enc_dim=64,
                          enc_depth=2, enc_heads=4, dec_dim=64, dec_depth=2,
                          dec_heads=4, pixel_hidden=128)
    m_def12 = SRPhase1LinAttn(cfg12)
    assert type(m_def12.decoder).__name__ == "StandardAttentionDecoder", \
        type(m_def12.decoder).__name__
    assert not m_def12.parallel
    _base12 = {k: v for k, v in cfg12.to_dict().items()
               if k in LinAttnConfig.__dataclass_fields__}
    m_par12 = SRPhase1LinAttn(LinAttnConfig(**{**_base12,
                                              "dec_recurrent": True,
                                              "dec_parallel": True}))
    assert type(m_par12.decoder).__name__ == "ParallelOutputQueryDecoder", \
        type(m_par12.decoder).__name__
    assert m_par12.recurrent and m_par12.parallel
    m_par12.train()
    o12 = m_par12(torch.randn(2, 3, 64, 64))
    T12 = len(square_block_starts(8))
    assert o12["Y_pix"].shape == (2, T12, 16, 768), o12["Y_pix"].shape
    assert torch.isfinite(o12["loss"])
    o12["loss"].backward()
    bad12 = [k for k, p in m_par12.named_parameters()
             if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad12, f"并行臂有参数无梯度/非有限: {bad12[:5]}"
    print(f"    默认回归 → StandardAttentionDecoder OK; 并行臂端到端 T={T12} "
          f"Y_pix{tuple(o12['Y_pix'].shape)} 前向+反向+全参数有限梯度 OK")

    # 13. 潜变量头 z_head（I1/I2）: 默认关逐 key 不变 + 梯度能到 payload
    print("[13] 潜变量头 z_head: 默认关（state_dict 逐 key 不变）/ 开（z_hat 形状 + 梯度可达）")
    _zbase = dict(img_size=64, patch=16, num_specials=8, enc_dim=64, enc_depth=2,
                  enc_heads=4, dec_dim=64, dec_depth=2, dec_heads=4,
                  pixel_hidden=128, dec_recurrent=True, dec_steps="1,4,8",
                  zs_dim=12)
    xz = torch.randn(2, 3, 64, 64)

    # 13a. z_head=0 ⇒ forward 无 z_hat; state_dict 键与"不带该字段"完全相同、互载严格通过
    m_zh0 = SRPhase1LinAttn(LinAttnConfig(**_zbase, z_head=0))
    m_zhn = SRPhase1LinAttn(LinAttnConfig(**_zbase))          # 不写该字段（= 旧配置口径）
    k0, kn = set(m_zh0.state_dict()), set(m_zhn.state_dict())
    assert k0 == kn, (k0 ^ kn)
    assert not any(k.startswith("z_head") for k in k0)
    m_zhn.load_state_dict(m_zh0.state_dict(), strict=True)   # 旧 ckpt strict=True 可载入
    m_zh0.load_state_dict(m_zhn.state_dict(), strict=True)
    o_z0 = m_zh0(xz)
    want13 = {"loss", "recon", "F_hat", "Y_pix", "target_pix", "step_l1"}
    assert set(o_z0) == want13, set(o_z0) ^ want13
    assert m_zh0.z_head is None and m_zh0.count_params()["decoder"] == \
        SRPhase1LinAttn(LinAttnConfig(**_zbase)).count_params()["decoder"]
    print(f"    z_head=0: keys={len(k0)} 个 与不带该字段逐 key 同、strict=True 互载 OK; "
          f"forward 无 z_hat OK; 解码器参数量不变 OK")

    # 13b. z_head=1 ⇒ z_hat (B,T,4,H/8,W/8); MSE(z_hat, 随机 z_t) 反传后
    #      z_head / zs_proj / 编码器梯度全部非零（KD 梯度能到被传输的 payload）
    m_zh1 = SRPhase1LinAttn(LinAttnConfig(**_zbase, z_head=1))
    m_zh1.train()
    o_z1 = m_zh1(xz)
    assert o_z1["z_hat"].shape == (2, 3, 4, 8, 8), o_z1["z_hat"].shape
    n_zh = sum(p.numel() for p in m_zh1.z_head.parameters())
    assert n_zh < 1_000_000, f"z_head 参数 {n_zh:,} 应远小于 1M"
    torch.manual_seed(7)
    _z_t = torch.randn_like(o_z1["z_hat"])
    _zloss = F.mse_loss(o_z1["z_hat"], _z_t)   # 2026-11-24: 默认 scale=1.0
    _zloss.backward()

    def _gmax(mod):
        gs = [float(p.grad.abs().max()) for p in mod.parameters()
              if p.grad is not None]
        return max(gs) if gs else 0.0
    g_zh, g_zs, g_enc = _gmax(m_zh1.z_head), _gmax(m_zh1.zs_proj), _gmax(m_zh1.encoder)
    assert g_zh > 0 and g_zs > 0 and g_enc > 0, (g_zh, g_zs, g_enc)
    print(f"    z_head=1: z_hat{tuple(o_z1['z_hat'].shape)} z_head 参数 {n_zh:,} (<1M) OK; "
          f"反传后 max|g|: z_head={g_zh:.3e} zs_proj={g_zs:.3e} encoder={g_enc:.3e} "
          f"（全部 >0 ⇒ KD 梯度可达 payload）OK")

    # 13c. 尺寸泛化: H=64 ⇒ z 8×8（上面那条）; H=128 ⇒ z 16×16（同一 down=8 口径）
    for _H in (64, 128):
        m_h = SRPhase1LinAttn(LinAttnConfig(**{**_zbase, "img_size": _H,
                                               "z_head": 1, "dec_steps": "1,4,8"}))
        o_h = m_h(torch.randn(2, 3, _H, _H))
        assert o_h["z_hat"].shape == (2, 3, 4, _H // 8, _H // 8), o_h["z_hat"].shape
        # 只有 latent 损失才把梯度送到 z_head（重建损失不看 z_hat, 梯度应为 0）
        F.mse_loss(o_h["z_hat"], torch.zeros_like(o_h["z_hat"])).backward()
        assert _gmax(m_h.z_head) > 0
    print("    H=64 ⇒ z_hat (2,3,4,8,8) / H=128 ⇒ (2,3,4,16,16); 反传后 z_head 仍有梯度 OK")

    print("=" * 78)
    print("ALL CHECKS PASSED")
