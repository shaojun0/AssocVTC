"""DINOv2-L/14 直接当判别器（替换 PatchGAN NLayerDiscriminator），2026-12-09。

用户要求: 「把 NLayerDiscriminator 换成 facebook/dinov2-large」，且「要冷启动，保证一上来
就有一定的效果」。

结构
----
D = Dinov2Model(facebook/dinov2-large)  +  patch 头:
    pixel_values = (x01 - IMAGENET_MEAN) / IMAGENET_STD      # x01 为训练里 D 的 [0,1] 口径
    last_hidden_state (B,257,1024) → patch tokens h[:,1:] (B,256,1024, 16×16 网格)
    head: LayerNorm(1024) → Linear(1024→256) → GELU → Linear(256→1)
    → patch logits (B,256,1) → 每图标量 = patch 均值
→ **骨干 304M 全参数可训**（用户选项 3），另加 patch 头 ~0.26M。

损失（沿用 PatchGAN/VQGAN 的 hinge）
------------------------------------
D: 0.5·(relu(1-D(real)) + relu(1+D(fake)))；G: -D(fake)。
D 不走 DDP（与 patchgan.PatchGANTrainer 同思路：G/D 两次反向语义不干净），
梯度手动 allreduce + 平均；D 参数 304M ⇒ 每步 allreduce ≈1.2GB，实测在 S4000 上可接受
（主模型 472.9M 也走手动 allreduce）。

冷启动（GAN_D_ONLY_STEPS / GAN_D_COLD_HEAD_ONLY，由 trainer 控制）
------------------------------------------------------------------
前 N 步：G 冻结（不反传/不更新），D 只训 patch 头（骨干 requires_grad=False），
fakes 来自当前 G 前向（no_grad）⇒ D 在联合训练开始前就已能判真/假。
之后解冻骨干，进入正常联合训练。

⚠️ MUSA 注意: 与蒸馏不同，这里允许 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`
（训练脚本一直用它跑生成器 48h 稳定）；但 DINOv2 骨干前向若在该 allocator 下出现 NaN，
用 `GAN_D_AMP=0`（fp32）或去掉该 env 复测——2026-12-09 冷启动曾实测该 env 会让
DINOv2-L 前向 NaN（那时是 no_grad 前向；这里有梯度路径，先按训练脚本默认跑，出现 NaN 再切）。
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ─────────────────────────── D 模块 ─────────────────────────────────────────
class Dinov2PatchDiscriminator(nn.Module):
    """DINOv2-L/14 骨干（全参数可训）+ per-patch real/fake 头。"""

    def __init__(self, model_name: str = "facebook/dinov2-large",
                 head_hidden: int = 256):
        super().__init__()
        from transformers import Dinov2Model
        # eager: 避开 MUSA/transformers 的 SDPA 分支差异（与冷启动蒸馏保持一致）
        self.backbone = Dinov2Model.from_pretrained(model_name,
                                                   attn_implementation="eager")
        hid = int(self.backbone.config.hidden_size)          # 1024
        self.head = nn.Sequential(
            nn.LayerNorm(hid),
            nn.Linear(hid, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, 1),
        )
        self.register_buffer("_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        x = (x01 - self._mean) / self._std
        h = self.backbone(pixel_values=x).last_hidden_state   # (B,257,1024)
        tok = h[:, 1:]                                        # patch tokens 16×16
        logits = self.head(tok).mean(dim=1)                   # (B,1)
        return logits

    def set_backbone_trainable(self, flag: bool):
        for p in self.backbone.parameters():
            p.requires_grad_(bool(flag))


# ─────────────────────────── 训练器（API 与 PatchGANTrainer 兼容）───────────
class Dinov2GANTrainer:
    """包装 DINOv2 判别器 + 优化器；接口与 patchgan.PatchGANTrainer 一致。"""

    def __init__(self, lr: float = 5e-5, device=None, ddp: bool = False,
                 world: int = 1, rank: int = 0,
                 model_name: str = "facebook/dinov2-large",
                 amp: bool = True, cold_head_only: bool = False):
        self.device = device
        self.ddp = bool(ddp)
        self.world = int(world)
        self.rank = int(rank)
        self.amp = bool(amp)
        self.lr = float(lr)
        self.head_lr = float(lr) * 10.0        # 冷启动阶段头用 10×
        self.cold_head_only = bool(cold_head_only)
        self.D = Dinov2PatchDiscriminator(model_name).to(device)
        n_bb = sum(p.numel() for p in self.D.backbone.parameters())
        n_hd = sum(p.numel() for p in self.D.head.parameters())
        self.n_params = n_bb + n_hd
        if self.cold_head_only:
            self.D.set_backbone_trainable(False)
        self.opt = torch.optim.Adam(
            [{"params": list(self.D.backbone.parameters()), "lr": self.lr},
             {"params": list(self.D.head.parameters()), "lr": self.head_lr}],
            betas=(0.5, 0.9))
        self.last = {}
        print(f"[gan-dino] D = DINOv2-L/14 (backbone {n_bb/1e6:.1f}M + head "
              f"{n_hd/1e6:.3f}M = {self.n_params/1e6:.1f}M 参数), "
              f"lr={self.lr} head_lr={self.head_lr} amp={self.amp} "
              f"cold_head_only={self.cold_head_only}", flush=True)

    # ── 冷启动阶段结束 ⇒ 解冻骨干 + 头 lr 回到主 lr ─────────────────────
    def set_backbone_trainable(self, flag: bool):
        self.D.set_backbone_trainable(flag)
        if flag:
            for g in self.opt.param_groups:
                g["lr"] = self.lr
            print("[gan-dino] DINOv2 骨干已解冻 ⇒ 进入联合训练阶段", flush=True)

    # ── G 侧：对抗项（要求 fake 带梯度）────────────────────────────────
    def g_adv_loss(self, fake):
        # ★性能优化: G 侧只需要 ∂D/∂(fake)，不需要 D 参数梯度 ⇒ 该次前向临时冻结
        #   D 参数（省掉 304M 参数的梯度计算，约省 1/3 步时）。
        flags = []
        for prm in self.D.parameters():
            flags.append(prm.requires_grad)
            prm.requires_grad_(False)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = self.D(fake.float())
        finally:
            for prm, f in zip(self.D.parameters(), flags):
                prm.requires_grad_(f)
        return -out.mean()

    # ── D 侧：hinge 更新（含手动梯度 allreduce）────────────────────────
    def update_d(self, real, fake):
        import torch.distributed as dist
        self.D.train()
        rb = real.detach().float()
        fb = fake.detach().float()
        n = rb.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            # 拼一个 batch 只前向一次（real|fake），再拆开算 hinge
            out = self.D(torch.cat([rb, fb], dim=0))
            pr, pf = out[:n], out[n:]
            loss = 0.5 * (F.relu(1.0 - pr).mean() + F.relu(1.0 + pf).mean())
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.ddp:
            for p in self.D.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.mul_(1.0 / self.world)
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.D.parameters() if p.requires_grad], 1.0)
        self.opt.step()
        with torch.no_grad():
            self.last = {
                "d_loss": float(loss),
                "d_real": float(pr.mean()),
                "d_fake": float(pf.mean()),
                "acc_real": float((pr > 0).float().mean()),
                "acc_fake": float((pf > 0).float().mean()),
            }
        return self.last

    # ── 自适应 λ 用：末端输出层权重（与 PatchGANTrainer 同口径）────────
    @staticmethod
    def last_layer_weight(raw_model):
        dec = getattr(raw_model, "decoder", None)
        head = getattr(dec, "pixel_head", None) if dec is not None else None
        mod = head if head is not None else dec
        if mod is None:
            return None
        for m in reversed(list(mod.modules())):
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                return m.weight
        return None

    def grad_ratio(self, loss_rec, loss_adv, weight):
        if weight is None:
            return None
        g_rec = torch.autograd.grad(loss_rec, weight, retain_graph=True,
                                    allow_unused=True)[0]
        g_adv = torch.autograd.grad(loss_adv, weight, retain_graph=True,
                                    allow_unused=True)[0]
        if g_rec is None or g_adv is None:
            return None
        return float(g_rec.norm()) / (float(g_adv.norm()) + 1e-8)

    @staticmethod
    def lam_at(step: int, start_step: int, ramp_steps: int, target: float) -> float:
        if target <= 0.0 or step < start_step:
            return 0.0
        return target * min(1.0, (step - start_step + 1) / max(1, ramp_steps))
