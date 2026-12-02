"""REPA 语义教师：冻结 DINOv2-L/14 的 patch 特征（2026-12-02）。

路线（参照 REPA, arXiv:2410.06940，以及 FlexTok arXiv:2502.13967 的消融：
同 token 结构下 MSE 解码器 rFID 51.27 → +RF 23.28 → **+REPA(DINOv2-L) 5.98**）:
    训练时把**解码器像素头前**的逐步特征 norm_out(Y_t) (B,T,N,1440) 经一个可训练
    投影 Linear(1440→1024) 后，与冻结语义教师对**同一张 GT 图**的 patch 特征做
    cosine 对齐:
        L_repa = mean_{t=1..T, i=1..N} (1 − cos(proj(norm_out(Y_t))_i, f_teacher_i))
    教师特征插值到我们的 patch 网格（224/16=14×14=196），与像素头逐 patch 一一对应。

教师侧**完全冻结、不参与训练、不进 ckpt**；权重在训练脚本侧加载（本模块），
每个 rank 一份。输入 x 与训练同一归一化（ImageNet mean/std），与 DINOv2 官方预处理一致。
"""
import json
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══ 权重定位/加载 ═══

def _resolve_ckpt(path: str) -> Tuple[str, Optional[str]]:
    """目录 ⇒ (权重文件, config.json 或 None)；单文件 ⇒ (path, None)。"""
    if os.path.isdir(path):
        cfgp = os.path.join(path, "config.json")
        for name in ("model.safetensors", "pytorch_model.bin"):
            f = os.path.join(path, name)
            if os.path.exists(f):
                return f, (cfgp if os.path.exists(cfgp) else None)
        cands = sorted(f for f in os.listdir(path)
                       if f.endswith((".safetensors", ".bin")))
        assert cands, f"{path} 下没有权重文件"
        return os.path.join(path, cands[0]), (cfgp if os.path.exists(cfgp) else None)
    return path, None


def _load_sd(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return dict(load_file(path))
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "module"):
            if isinstance(sd.get(k), dict):
                sd = sd[k]
                break
    return dict(sd)


def _strip_model_prefix(sd: dict) -> dict:
    if sd and all(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    return sd


def _map_v4_keys(sd: dict) -> dict:
    """transformers 4.x 的 DINOv2 权重命名 → v5（Dinov2Model 结构相同）:
        attention.attention.{query,key,value} → attention.{q,k,v}_proj
        attention.output.dense               → attention.o_proj
    其余（embeddings.* / norm1 / norm2 / layer_scale / mlp / layernorm）逐 key 同名。
    """
    out = {}
    for k, v in sd.items():
        k2 = k.replace(".attention.attention.query.", ".attention.q_proj.")
        k2 = k2.replace(".attention.attention.key.", ".attention.k_proj.")
        k2 = k2.replace(".attention.attention.value.", ".attention.v_proj.")
        k2 = k2.replace(".attention.output.dense.", ".attention.o_proj.")
        out[k2] = v
    return out


def _map_legacy_keys(sd: dict) -> dict:
    """旧命名（layers.N.layernorm_before/after ...，无 encoder./layer_scale）→
    transformers v5 的 Dinov2Model 命名。仅用于兜底权重（如 hf/vitl_state.pt）。"""
    if not any(k.startswith("layers.") for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        if k.startswith("pooler."):
            continue                     # v5 基座模型无 pooler
        k2 = k.replace("layers.", "encoder.layer.", 1)
        k2 = k2.replace(".layernorm_before.", ".norm1.").replace(
            ".layernorm_after.", ".norm2.")
        out[k2] = v
    # 旧权重没有 layer_scale ⇒ 补恒等（1.0）
    idx = [int(k.split(".")[2]) for k in out if k.startswith("encoder.layer.")]
    if idx:
        n_lay = max(idx) + 1
        dim = int(out["encoder.layer.0.norm1.weight"].numel())
        for i in range(n_lay):
            for s in (1, 2):
                kk = f"encoder.layer.{i}.layer_scale{s}.lambda1"
                if kk not in out:
                    out[kk] = torch.ones(dim)
    return out


# ═══ 教师 ═══

class SemanticFeatureTeacher(nn.Module):
    """冻结语义教师（HF transformers Dinov2Model 结构）→ (B, out_grid², hidden)。

    支持:
      · 官方 DINOv2-L/14 目录（config.json + model.safetensors, image_size 518）:
        位置编码 bicubic 插值到 224/14=16×16，再把 patch 特征插值到 out_grid（14）。
      · 单文件 state dict（无 config）: 从权重反推 patch_size/网格。
    """

    def __init__(self, ckpt: str, cfg_json: str = "", out_grid: int = 14,
                 img_size: int = 224, verbose: bool = True):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        st, cfgp = _resolve_ckpt(ckpt)
        if cfgp is None and cfg_json and os.path.exists(cfg_json):
            cfgp = cfg_json
        sd = _strip_model_prefix(_load_sd(st))
        sd = _map_v4_keys(sd)
        sd = _map_legacy_keys(sd)

        if cfgp is not None:
            d = json.load(open(cfgp))
            for k in ("architectures", "model_type", "torch_dtype",
                      "transformers_version", "_name_or_path", "auto_map"):
                d.pop(k, None)
            cfg = Dinov2Config(**d)
        else:
            patch = int(sd["embeddings.patch_embeddings.projection.weight"].shape[-1])
            npos = int(sd["embeddings.position_embeddings"].shape[1])
            g = int(round(math.sqrt(npos - 1)))
            cfg = Dinov2Config(image_size=g * patch, patch_size=patch,
                               hidden_size=int(sd["embeddings.cls_token"].shape[-1]),
                               num_hidden_layers=24, num_attention_heads=16,
                               intermediate_size=4096, hidden_act="gelu",
                               layer_norm_eps=1e-6, use_swiglu_ffn=False,
                               qkv_bias=True, num_channels=3)

        self.patch = int(cfg.patch_size)
        self.grid_in = int(img_size) // self.patch
        cfg.image_size = int(img_size)          # 我们固定 224² 输入
        net = Dinov2Model(cfg)

        # 位置编码: ckpt 网格 → 224² 网格（bicubic, 同官方 interpolate_pos_encoding）
        pos_key = "embeddings.position_embeddings"
        pos = sd.get(pos_key)
        if pos is not None:
            g_ck = int(round(math.sqrt(int(pos.shape[1]) - 1)))
            if g_ck != self.grid_in:
                cls, grid = pos[:, :1], pos[:, 1:]
                C = int(grid.shape[-1])
                grid = grid.transpose(1, 2).reshape(1, C, g_ck, g_ck)
                grid = F.interpolate(grid, size=(self.grid_in, self.grid_in),
                                     mode="bicubic", align_corners=False)
                sd[pos_key] = torch.cat(
                    [cls, grid.reshape(1, C, -1).transpose(1, 2)], dim=1)
                if verbose:
                    print(f"[repa] teacher pos-emb {g_ck}x{g_ck} → "
                          f"{self.grid_in}x{self.grid_in}（bicubic 插值）", flush=True)

        miss, unexp = net.load_state_dict(sd, strict=False)
        if verbose:
            print(f"[repa] teacher={st} 结构= {type(net).__name__} "
                  f"hidden={int(cfg.hidden_size)} patch={self.patch} "
                  f"missing={list(miss)[:4]} unexpected={list(unexp)[:4]}", flush=True)
        # 掩码训练用的 mask_token 在部分旧权重/旧实现里不存在（我们不使用
        # bool_masked_pos ⇒ 安全忽略）; 其余一律视为载入失败。
        _miss = [k for k in miss if k != "embeddings.mask_token"]
        assert not _miss, f"REPA 教师载入缺参数: {_miss[:8]}"
        assert not unexp, f"REPA 教师有多余参数: {list(unexp)[:8]}"
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()

        self.net = net
        self.hidden = int(cfg.hidden_size)
        self.out_grid = int(out_grid)
        self.n_prefix = 1                        # cls
        if "embeddings.register_tokens" in sd:
            self.n_prefix += int(sd["embeddings.register_tokens"].shape[1])

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,224,224) 归一化输入 → (B, out_grid², hidden) float32（冻结）。

        教师强制在 **fp32** 下前向：训练循环整体套着 bf16 autocast，若教师跟着
        走 bf16，cosine 目标会带 ~0.4% 的量化噪声（实测 bf16 特征与 fp32 的
        cos 差在该量级）。这里显式关掉 autocast，教师输出恒为 fp32。
        """
        with torch.autocast(device_type=("cuda" if x.is_cuda else "cpu"),
                            enabled=False):
            out = self.net(x.float())
            f = out.last_hidden_state[:, self.n_prefix:]    # (B, L, C)
            B, L, C = f.shape
            g = int(round(math.sqrt(L)))
            f = f.transpose(1, 2).reshape(B, C, g, g)
            if g != self.out_grid:
                f = F.interpolate(f, size=(self.out_grid, self.out_grid),
                                  mode="bicubic", align_corners=False)
        return f.flatten(2).transpose(1, 2).float()


def build_teacher(ckpt: str, cfg_json: str = "", out_grid: int = 14,
                  img_size: int = 224, verbose: bool = True) -> SemanticFeatureTeacher:
    t = SemanticFeatureTeacher(ckpt, cfg_json, out_grid, img_size, verbose)
    t.eval()      # 内部 net 已 eval；让返回模块自身也处于 eval 模式
    return t
