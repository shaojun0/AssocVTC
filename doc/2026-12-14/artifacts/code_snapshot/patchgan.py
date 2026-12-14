"""PatchGAN 判别器 + 训练器（重建任务的对抗微调用, VQGAN 风格 hinge 损失）。

设计要点（针对本项目约束）:
- **Pix2pix 70×70 感受野的 PatchGAN**：只看局部 patch 真伪, 不要求全局一致性 ⇒ 对
  重建任务（结构由 L1 保证）只负责补高频纹理, 与判别器容量无关。
- **hinge 损失**（非饱和, 训练稳定）:  D: relu(1-D(real)) + relu(1+D(fake));
  G: -D(fake)。
- **D 不包 DDP**: 本仓库 MUSA 环境里 DDP 双 backward（G 一次 / D 一次）语义不干净,
  故 D 保持裸模块, 由外部手动 allreduce 梯度 + 初始 broadcast, 与 ManualDDP 同思路。
- **float32 跑 D**（autocast 关闭）: InstanceNorm/谱归一在 bf16 下不稳, D 只有 ~3M 参数,
  开 float32 的代价可忽略。
- 监控量: `d_real`/`d_fake`（判别器输出均值）、`acc_real`/`acc_fake`（>0 的比例）⇒
  用来判断 D 是否过强（此时应下调 --gan_weight 或放宽 D 的 lr）。

2026-12-10 新增 **整图单值判别器**（`GlobalDiscriminator`, trainer 参数 `global_head=1`）
------------------------------------------------------------------------------------
用户要求: 「我们不是分成块去预测真假吗？现在就改成一个，就预测一个值」⇒ 保留 PatchGAN 主干,
只把输出端从「逐 patch logit (B,1,26,26)」换成「整图 1 个分数 (B,1)」:
hinge 于是从「每个 patch 各自算再平均」变成「对整图那一个分数算」。
默认 `global_head=0` ⇒ 旧路径逐位不变。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NLayerDiscriminator(nn.Module):
    """Pix2pix 的 NLayerDiscriminator（默认 n_layers=3 ⇒ 70×70 感受野）。"""

    def __init__(self, in_ch: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_layers = int(n_layers)
        kw, padw = 4, 1

        def norm(c):
            # 判别器用小 batch 时 InstanceNorm 比 BatchNorm 稳（不跨 rank 统计）
            return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)

        seq = [nn.Conv2d(in_ch, ndf, kw, 2, padw), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, self.n_layers):
            prev, mult = mult, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 2, padw, bias=False),
                    norm(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** self.n_layers, 8)
        seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 1, padw, bias=False),
                norm(ndf * mult), nn.LeakyReLU(0.2, True)]
        seq += [nn.Conv2d(ndf * mult, 1, kw, 1, padw)]
        self.net = nn.Sequential(*seq)

    def forward(self, x):
        return self.net(x)


class GlobalDiscriminator(nn.Module):
    """整图只输出 **1 个真假值**（2026-12-10 用户要求）。

    与 NLayerDiscriminator 的主干、通道数、InstanceNorm **完全相同**（同容量），
    只改输出端:
        旧: conv 256→512 (s1) → conv 512→1 (s1)      ⇒ (B,1,26,26) 逐 patch logits
        新: conv 256→512 (s2) → (B,512,14,14) → GAP  ⇒ (B,512) → Linear(512→1) ⇒ (B,1)
    ⇒ 224 输入下 14×14=196 个「块」被全局平均成 **1 个分数**，hinge 只对这个分数算。
    """

    def __init__(self, in_ch: int = 3, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_layers = int(n_layers)
        kw, padw = 4, 1

        def norm(c):
            # 与 NLayerDiscriminator 一致：InstanceNorm（不跨 rank 统计）
            return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)

        seq = [nn.Conv2d(in_ch, ndf, kw, 2, padw), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, self.n_layers):
            prev, mult = mult, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 2, padw, bias=False),
                    norm(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** self.n_layers, 8)
        # ★唯一的结构差异: 最后一层 stride 1→2（26×26 → 14×14），再全局池化成 1 个值
        seq += [nn.Conv2d(ndf * prev, ndf * mult, kw, 2, padw, bias=False),
                norm(ndf * mult), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*seq)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ndf * mult, 1)

    def forward(self, x):
        f = self.net(x)                            # (B, 8*ndf, 14, 14) @ 224
        return self.fc(self.pool(f).flatten(1))    # (B, 1) ← 整图一个真假值


class ResBlock(nn.Module):
    """GAN 用残差块（无 BatchNorm / 无 InstanceNorm — StyleGAN2 D 口径）。

    LeakyReLU(0.2) → 3×3 conv → LeakyReLU(0.2) → 3×3 conv → + skip → LeakyReLU。
    stride≠1 或通道变化时 skip 用 1×1 conv 对齐。**不用逐样本归一化**，这样 D 可以
    利用全局统计（亮度/对比/噪声分布），而不是被 normalize 掉。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.act = nn.LeakyReLU(0.2, False)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = (nn.Conv2d(cin, cout, 1, stride, 0, bias=False)
                     if (cin != cout or stride != 1) else nn.Identity())

    def forward(self, x):
        h = self.c2(self.act(self.c1(x)))
        return self.act(h + self.skip(x))


class ResNetDiscriminator(nn.Module):
    """**几 M 的 ResNet 单分类判别器**（2026-12-10 用户要求: 「几M的resnet单分类」）。

    与 patch/global 两版的区别:
      · 主干换残差块（4 stage × blocks_per_stage），有 identity 通路 ⇒ 梯度不必连乘
      · **去掉 InstanceNorm**（旧 D 每个 stage 都做逐样本归一化 ⇒ 全局统计被抹掉）
      · 输出仍是**整图 1 个 logit**（GAP → Linear(1)）⇒ 与 global 版同为"单分类"
      · 可选 spectral_norm（`sn=True`，默认由 env GAN_D_SN 控制）

    形状: 224 →(stem s2) 112 →(stage1 s2) 56 →(stage2 s2) 28 →(stage3 s2) 14 → GAP → (B,1)。
    ndf=48, blocks=(2,2,2,2) ⇒ ~6.3M 参数（日志里会打精确值）。
    """

    def __init__(self, in_ch: int = 3, ndf: int = 48, blocks=(2, 2, 2, 2),
                 sn: bool = False):
        super().__init__()
        chs = [int(ndf), int(ndf) * 2, int(ndf) * 4, int(ndf) * 8]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, chs[0], 3, 2, 1), nn.LeakyReLU(0.2, False))
        stages, cin = [], chs[0]
        for si, (cout, nb) in enumerate(zip(chs, blocks)):
            for bi in range(int(nb)):
                stride = 2 if (bi == 0 and si > 0) else 1
                stages.append(ResBlock(cin, cout, stride))
                cin = cout
        self.body = nn.Sequential(*stages)
        self.act_out = nn.LeakyReLU(0.2, False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(chs[-1], 1)
        self.sn = bool(sn)
        if self.sn:
            from torch.nn.utils import spectral_norm as _sn
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    _sn(m)
            print("[gan-D] spectral_norm 已应用到 ResNet D 的所有 Conv/Linear", flush=True)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        f = self.body(self.stem(x))
        f = self.act_out(f)
        return self.fc(self.pool(f).flatten(1))      # (B,1) 整图一个 logit


class PatchGANTrainer:
    """包装判别器 + 优化器；提供 G 侧的对抗项和 D 侧的更新。

    D 变体（`variant`）:
      · "patch"  = NLayerDiscriminator 逐 patch logits（旧路径, 默认, 逐位不变）
      · "global" = GlobalDiscriminator 整图 1 个值（GAP, 保留 InstanceNorm）
      · "res"    = ResNetDiscriminator 整图 1 个 logit（残差块, 无 IN, ~6.3M）
    损失（`loss_type`）: "hinge"（默认, VQGAN 口径）/ "logistic"（BCE 单分类,
    永不为**精确 0** 的梯度, 缓解 hinge 死区）。
    `r1_gamma>0` ⇒ 每 `r1_every` 步加 lazy R1 惩罚 0.5·γ·E‖∇_x D(real)‖²
    （StyleGAN2-ADA 口径, 抑制 D 饱和成阶梯函数）。
    """

    def __init__(self, ndf: int = 64, n_layers: int = 3, lr: float = 1e-4,
                 device=None, ddp: bool = False, world: int = 1, rank: int = 0,
                 in_ch: int = 3, global_head: bool = False,
                 variant: str = "", res_ndf: int = 48,
                 res_blocks=(2, 2, 2, 2), spectral_norm: bool = False,
                 loss_type: str = "hinge", r1_gamma: float = 0.0,
                 r1_every: int = 16):
        self.device = device
        self.ddp = bool(ddp)
        self.world = int(world)
        self.rank = int(rank)
        # ★2026-12-10: 用户要求「块→1 个值」。global_head=0 ⇒ 与旧行为逐位相同。
        self.global_head = bool(global_head)
        _v = str(variant or "").strip().lower()
        if not _v:
            _v = "global" if self.global_head else "patch"
        assert _v in ("patch", "global", "res"), f"未知 D variant={variant!r}"
        self.variant = _v
        self.loss_type = str(loss_type or "hinge").strip().lower()
        assert self.loss_type in ("hinge", "logistic"), \
            f"未知 loss_type={loss_type!r}"
        if _v == "patch":
            self.D = NLayerDiscriminator(in_ch=in_ch, ndf=ndf,
                                         n_layers=n_layers).to(device)
        elif _v == "global":
            self.D = GlobalDiscriminator(in_ch=in_ch, ndf=ndf,
                                         n_layers=n_layers).to(device)
        else:
            self.D = ResNetDiscriminator(in_ch=in_ch, ndf=res_ndf,
                                         blocks=tuple(res_blocks),
                                         sn=bool(spectral_norm)).to(device)
        # 各 rank 起始参数必须一致（D 不走 DDP ⇒ 手动 broadcast）
        if self.ddp:
            import torch.distributed as dist
            for p in self.D.parameters():
                dist.broadcast(p.data, src=0)
        self.opt = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.9))
        self.last = {}          # 最近一次 D 更新的监控量
        self.r1_gamma = float(r1_gamma or 0.0)
        self.r1_every = max(1, int(r1_every))
        self.arch = {"patch": "patch", "global": "global1",
                     "res": "res-single"}[_v]
        self.n_params = sum(p.numel() for p in self.D.parameters())
        # ★2026-12-10: 显式打印输出语义，便于日志核对「是 1 个值还是逐块」
        print(f"[gan-D] arch={self.arch} ndf={ndf} layers={n_layers} "
              f"params={self.n_params/1e6:.3f}M "
              f"输出={'逐 patch logits (B,1,H,W)' if _v == 'patch' else '整图 1 个真假值 (B,1)'} "
              f"loss={self.loss_type} "
              f"R1={'γ=%.3g/每%d步' % (self.r1_gamma, self.r1_every) if self.r1_gamma > 0 else 'off'}",
              flush=True)

    # ── G 侧：对抗项（要求 fake 带梯度）────────────────────────────────
    def g_adv_loss(self, fake):
        # D 用 float32；.float() 可微 ⇒ 梯度能回到 bf16 的重建张量
        with torch.autocast("cuda", enabled=False):
            out = self.D(fake.float())
            if self.loss_type == "logistic":
                # 非饱和: 等效 -log σ(D(fake))；梯度 = -σ(-D)·∇D ≠ 0
                return F.softplus(-out).mean()
            return -out.mean()

    # ── D 侧：hinge / logistic 更新 ─────────────────────────────────────
    def update_d(self, real, fake, step=None):
        import torch.distributed as dist
        self.D.train()
        with torch.autocast("cuda", enabled=False):
            pr = self.D(real.detach().float())
            pf = self.D(fake.detach().float())
            if self.loss_type == "logistic":
                # BCEWithLogits: real=1, fake=0（"单分类"口径）
                loss = F.softplus(-pr).mean() + F.softplus(pf).mean()
            else:
                loss = 0.5 * (F.relu(1.0 - pr).mean() + F.relu(1.0 + pf).mean())
            if self.r1_gamma > 0.0 and step is not None \
                    and (int(step) % self.r1_every == 0):
                try:
                    r1_in = real.detach().float().requires_grad_(True)
                    pr1 = self.D(r1_in)
                    g1 = torch.autograd.grad(pr1.sum(), r1_in,
                                             create_graph=True)[0]
                    loss = loss + (0.5 * self.r1_gamma
                                   * g1.flatten(1).pow(2).sum(1).mean())
                except (RuntimeError, NotImplementedError) as e:
                    self.r1_gamma = 0.0
                    print(f"[gan-D] R1 不可用({e}) ⇒ 本次起关闭 R1", flush=True)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.ddp:
            for p in self.D.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.mul_(1.0 / self.world)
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

    # ── 自适应 λ 用：末端输出层的权重（叶子参数，VQGAN get_last_layer 同思路）──
    @staticmethod
    def last_layer_weight(raw_model):
        """返回解码器末端 pixel_head 的最后一个 Conv/Linear 权重。"""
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
        """‖∂L_rec/∂w‖ / ‖∂L_adv/∂w‖（w = 末端输出层权重，VQGAN 的 λ 自适应）。

        对**叶子参数**求导而不是对非叶子输出张量 —— MUSA 的 autograd 对非叶子
        input 会报 "differentiated Tensor not used in graph"，对叶子权重正常。
        """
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
        """对抗权重 ramp：start 之后线性升到 target，避免开局把已收敛的模型打乱。"""
        if target <= 0.0 or step < start_step:
            return 0.0
        return target * min(1.0, (step - start_step + 1) / max(1, ramp_steps))
