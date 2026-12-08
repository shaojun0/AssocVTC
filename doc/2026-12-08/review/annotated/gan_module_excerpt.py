# ═════════════════════════════════════════════════════════════════════════════
# gan_module_excerpt.py — PatchGAN 判别器与自适应 λ 逐字摘录
# 源文件：仓库根 patchgan.py（137 行，训练机逐位相同）
# 摘录方式：按行号切片，逐字节未改；生成后自动比对源文件。
# ⚠️ 本文件不能 import / 不能执行（保留原缩进）。
# ═════════════════════════════════════════════════════════════════════════════

# 目录：
#   01. patchgan.py L21-46  D 结构：Pix2pix NLayerDiscriminator（3 层 ⇒ 70×70 感受野）
#   02. patchgan.py L52-67  PatchGANTrainer 初始化：broadcast + Adam(0.5,0.9)
#   03. patchgan.py L69-100  g_adv_loss（G 侧）+ update_d（D 侧 hinge）
#   04. patchgan.py L102-137  自适应 λ 的三个零件：基准层 / 梯度比 / ramp

# ╔══ EXCERPT 01  patchgan.py L21-46 ══╗
# ▶ 在干什么（为什么）:
#   结构就是 PatchGAN 的经典款：4 层 stride-2/1 卷积，每层下采样 2×，最后一层输出 1 通道，
#   每个空间位置是一个「patch 真伪」logit（patch 级判别，不要求全局一致）。
#   归一化用 InstanceNorm(affine, track_running_stats=False) —— 不跨 rank 统计，
#   小 batch/多卡下比 BatchNorm 稳（这是本项目相对 taming 默认 BatchNorm 的偏离）。
# ── verbatim 开始 ──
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
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：(B,3,224,224) → (B,1,26,26)（n_layers=3, 224 输入）。
#   坑：D 的**感受野**决定了它能看见的最高频结构；3 层 ≈70×70 像素，
#         对「低频模糊的重建图」几乎一眼可分 —— 这是 D 饱和的结构性原因之一。

# ╔══ EXCERPT 02  patchgan.py L52-67 ══╗
# ▶ 在干什么（为什么）:
#   D 不包 DDP ⇒ 各 rank 必须从同一份参数出发：构造后逐个 `dist.broadcast(src=0)`。
#   Adam betas=(0.5,0.9) 是 GAN 的标准配置（β1 小 ⇒ 对 D 的噪声梯度不敏感）。
#   `self.last` 保存最近一次 D 更新的监控量，供 trainer 打日志。
# ── verbatim 开始 ──
    def __init__(self, ndf: int = 64, n_layers: int = 3, lr: float = 1e-4,
                 device=None, ddp: bool = False, world: int = 1, rank: int = 0,
                 in_ch: int = 3):
        self.device = device
        self.ddp = bool(ddp)
        self.world = int(world)
        self.rank = int(rank)
        self.D = NLayerDiscriminator(in_ch=in_ch, ndf=ndf,
                                     n_layers=n_layers).to(device)
        # 各 rank 起始参数必须一致（D 不走 DDP ⇒ 手动 broadcast）
        if self.ddp:
            import torch.distributed as dist
            for p in self.D.parameters():
                dist.broadcast(p.data, src=0)
        self.opt = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.9))
        self.last = {}          # 最近一次 D 更新的监控量
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑：D 的优化器**不在** trainer 的 lr 调度里 ⇒ d_lr 恒定（本实验 5e-5），
#         而 G 的 lr 走 cosine 衰减 ⇒ 训练后期 G 变慢、D 不变 ⇒ D 相对越来越强。

# ╔══ EXCERPT 03  patchgan.py L69-100 ══╗
# ▶ 在干什么（为什么）:
#   G 侧：`-mean(D(fake))`，外面套 `autocast(enabled=False)` 让 D 全程 fp32
#   （InstanceNorm + bf16 在 MUSA 上不稳；D 只有 ~3M 参数，fp32 的代价可忽略）。
#   D 侧：hinge = 0.5·(relu(1−D(real)) + relu(1+D(fake)))，对 real/fake 各取 mean。
#   DDP 下手动 allreduce 梯度（SUM 后 /world）⇒ 等价于 DDP 的梯度平均。
# ── verbatim 开始 ──
    # ── G 侧：对抗项（要求 fake 带梯度）────────────────────────────────
    def g_adv_loss(self, fake):
        # D 用 float32；.float() 可微 ⇒ 梯度能回到 bf16 的重建张量
        with torch.autocast("cuda", enabled=False):
            out = self.D(fake.float())
            return -out.mean()

    # ── D 侧：hinge 更新 ─────────────────────────────────────────────
    def update_d(self, real, fake):
        import torch.distributed as dist
        self.D.train()
        with torch.autocast("cuda", enabled=False):
            pr = self.D(real.detach().float())
            pf = self.D(fake.detach().float())
            loss = 0.5 * (F.relu(1.0 - pr).mean() + F.relu(1.0 + pf).mean())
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
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：pr/pf (B,1,26,26) → 标量 loss。
#   坑①：`0.5·(...)` 让梯度比 taming 的 hinge（不乘 0.5）小一半 ⇒ 等效 d_lr 减半。
#   坑②：hinge 一旦满足 margin，两个 relu 都输出 0 ⇒ **loss=0、梯度=0 ⇒ D 冻结**，
#         但 G 仍能拿到 −∂D/∂fake 的梯度 ⇒ 「D 停了」不等于「对抗项停了」。
#   坑③：`update_d` 里 zero_grad 在 backward 之前 ⇒ 会清掉 G 侧写进 D 的梯度（有意为之）。

# ╔══ EXCERPT 04  patchgan.py L102-137 ══╗
# ▶ 在干什么（为什么）:
#   `last_layer_weight`：从 decoder.pixel_head 里倒着找最后一个 Conv/Linear 的 weight，
#     作为 λ 的求导基准（VQGAN 的 get_last_layer 同思路）。
#   `grad_ratio`：λ 的核心 = ‖∂L_rec/∂w‖ / ‖∂L_adv/∂w‖，两次 autograd.grad(retain_graph=True)。
#   `lam_at`：start 之后线性升到 target，避免开局把已收敛的模型打乱。
#   ⚠️ 注释说「对叶子参数求导而不是非叶子输出张量」，所以**与「对末端重建张量求导」不等价**
# ── verbatim 开始 ──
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
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：w = pixel_head 最后一层 weight (768,1024)；ratio 是 python float。
#   坑①：w 的梯度是「所有空间位置/所有 patch 的 x⊗g 求和」，与「对输出张量求导」差一个
#         随激活尺度变化的因子 ⇒ 同一个 λ 在训练不同阶段平衡点会漂移（自适应本身能吸收）。
#   坑②：分母只 +1e-8 且**没有 clamp** ⇒ g_adv→0 时 λ 无界（taming 有 1e4 上界）。
#   坑③：`float(g_rec.norm())` 每步触发 GPU→CPU 同步（性能上小亏，可留）。

# ═════════════════════════════════════════════════════════════════════════════
# 摘录结束。共 4 段。
# ═════════════════════════════════════════════════════════════════════════════
