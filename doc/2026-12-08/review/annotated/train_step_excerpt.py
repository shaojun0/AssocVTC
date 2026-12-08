# ═════════════════════════════════════════════════════════════════════════════
# train_step_excerpt.py — v2.2 训练步逐字摘录（loss 组合 / GAN / D 更新 / 自适应 λ）
# 源文件：tools/v21_s9g48k/train_linattn_1_gan.py（1,845 行）
#   = 训练机 /root/AssocVTC_tok448/train_linattn_1_gan.py + 8 行注释头 + import 改 model_v2_2
# 摘录方式：按行号切片，逐字节未改；生成后自动比对源文件。
# ⚠️ 本文件不能 import / 不能执行（保留原缩进）。行号一律指上述仓库文件。
# ═════════════════════════════════════════════════════════════════════════════

# 目录：
#   01. tools/v21_s9g48k/train_linattn_1_gan.py L302-313  denorm01：归一化像素 patch → [0,1] 图像
#   02. tools/v21_s9g48k/train_linattn_1_gan.py L316-335  _parse_step_sel：把 'all/last/2,4' 变成 0-based 步索引
#   03. tools/v21_s9g48k/train_linattn_1_gan.py L1310-1325  GAN 初始化：D 只在 gan_weight>0 时构造
#   04. tools/v21_s9g48k/train_linattn_1_gan.py L1425-1441  主循环骨架：lr / 梯度累积边界 / D 监控量
#   05. tools/v21_s9g48k/train_linattn_1_gan.py L1466-1480  自适应 λ 的跨 micro-batch 共享
#   06. tools/v21_s9g48k/train_linattn_1_gan.py L1481-1510  一个 micro-batch：同步上下文 → autocast → forward → 四个开关
#   07. tools/v21_s9g48k/train_linattn_1_gan.py L1510-1543  逐解码步重建图 + 感知损失（全步平均）
#   08. tools/v21_s9g48k/train_linattn_1_gan.py L1577-1600  对抗项 + 自适应 λ（VQGAN 思路）
#   09. tools/v21_s9g48k/train_linattn_1_gan.py L1600-1624  反传 → 累积 → allreduce → 裁剪 → skip → opt.step
#   10. tools/v21_s9g48k/train_linattn_1_gan.py L1624-1641  判别器更新：fake 拼批 + hinge
#   11. tools/v21_s9g48k/train_linattn_1_gan.py L1698-1712  日志：λ / ratio / adv / D 的四个监控量

# ╔══ EXCERPT 01  tools/v21_s9g48k/train_linattn_1_gan.py L302-313 ══╗
# ▶ 在干什么（为什么）:
#   所有辅助损失（rFID / VGG / PatchGAN）都在 **[0,1] 像素空间**里算，
#   而模型内部是 ImageNet 归一化空间。denorm01 是唯一的换算口：
#   `patches_to_image(..., clamp_255=False)` 后**直接**就是 [0,1]（mean/std 是 [0,1] 标度），
#   再 clamp(0,1)。数值上预测越界会被截断 —— 对 PSNR 公平，对 GAN 相当于温柔裁剪。
# ── verbatim 开始 ──
def denorm01(pix: torch.Tensor, hw: int, patch: int) -> torch.Tensor:
    """(B,N,3pp) 归一化像素 patch → (B,3,hw,hw) **[0,1]**。

    ⚠️ 单位陷阱（踩过）: `IMAGENET_MEAN/STD` 是 **[0,1] 标度**（0.485/0.229），
    所以 `patches_to_image` 反归一化后直接就是 [0,1]，**不能再除以 255**。
    反之 `model_v2.patches_to_image` 的 mean/std 口径是 0-255 标度（所以那里
    才需要 /255）。本函数用 clamp_255=False 关掉 0-255 截断，改成显式
    clamp(0,1)（预测可能越界, 截断到有效像素范围后再算 PSNR/SSIM 才公平）。
    """
    img = patches_to_image(pix, hw, hw, patch, IMAGENET_MEAN, IMAGENET_STD,
                           clamp_255=False)
    return img.clamp(0.0, 1.0)
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：(B,N,768) → (B,3,224,224)。
#   坑：如果误按 0-255 标度再除以 255，会得到「L1=0.85 但 PSNR=61dB」的自相矛盾指标
#         （历史上真踩过，见 305-309 行注释与 model_v2_2.py:158-167）。

# ╔══ EXCERPT 02  tools/v21_s9g48k/train_linattn_1_gan.py L316-335 ══╗
# ▶ 在干什么（为什么）:
#   v2.2 把「哪些解码步参与感知/对抗」做成参数。这个函数是唯一解释器：
#     'all'/'' → [0..T-1]；'last'/'-1' → [T-1]；'2,4' → [1,3]（1-based 输入，0-based 输出）。
#   越界索引被**静默丢弃**，全丢光才抛 ValueError。
# ── verbatim 开始 ──
def _parse_step_sel(spec: str, T: int) -> list:
    """GAN 变体: 步选择说明 → 0-based 索引列表（去重保序）。

    'all'/'': [0..T-1] | 'last'/'-1': [T-1] | '2,4': [1,3]（1-based 输入）。
    """
    s = str(spec).strip().lower()
    if s in ("", "all"):
        return list(range(int(T)))
    if s in ("last", "-1"):
        return [int(T) - 1]
    out = []
    for v in s.replace(" ", "").split(","):
        if not v:
            continue
        i = int(v) - 1
        if 0 <= i < int(T) and i not in out:
            out.append(i)
    if not out:
        raise ValueError(f"空步选择: {spec!r} (T={T})")
    return out
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：list[int]，长度 1..T。
#   坑：'2,4' 在 T=2 时只剩 [1]（4 越界被丢）⇒ 不会报错，只是少了一步。
#         这类「静默丢弃」在换 T 的时候最危险（详见 05 清单第 2 项）。

# ╔══ EXCERPT 03  tools/v21_s9g48k/train_linattn_1_gan.py L1310-1325 ══╗
# ▶ 在干什么（为什么）:
#   D 是 PatchGANTrainer 里的裸模块，不包 DDP（MUSA 下双 backward 语义不干净），
#   靠构造时 broadcast + 每步手动 allreduce 梯度保持 4 卡一致。
#   `_gan_w` 是自适应 λ 的求导基准：解码器 pixel_head 的最后那个 Linear 的 **weight**。
# ── verbatim 开始 ──
    # ── PatchGAN 判别器（2026-11-22; --gan_weight 0 = 关 ⇒ 旧路径逐位不变）──
    gan = None
    if float(getattr(args, "gan_weight", 0.0)) > 0:
        from patchgan import PatchGANTrainer
        gan = PatchGANTrainer(ndf=int(args.gan_ndf), n_layers=int(args.gan_layers),
                              lr=float(args.gan_d_lr), device=_DEVICE,
                              ddp=ddp, world=world, rank=rank)
        _gan_w = gan.last_layer_weight(raw_model)
        _p(f"[gan] adaptive 基准层 = "
              f"{'pixel_head.last_weight' if _gan_w is not None else 'None(退回固定权重)'}",
              flush=True)
        _p(f"[gan] PatchGAN ndf={args.gan_ndf} layers={args.gan_layers} "
              f"weight={args.gan_weight} d_lr={args.gan_d_lr} "
              f"start_frac={args.gan_start_frac} ramp_frac={args.gan_ramp_frac} "
              f"adaptive={bool(int(args.gan_adaptive))} "
              f"（D {sum(p.numel() for p in gan.D.parameters())/1e6:.2f}M 参数, "
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：D 约 2.8M 参数（ndf=64, n_layers=3）；_gan_w 形状 (768,1024)。
#   坑：`_gan_w` 在训练开始时取一次并存下来 —— 若之后替换 pixel_head（不会发生）就会失效。

# ╔══ EXCERPT 04  tools/v21_s9g48k/train_linattn_1_gan.py L1425-1441 ══╗
# ▶ 在干什么（为什么）:
#   `bi % accum == 0` 是**优化步的边界**：zero_grad + 清空累计量 + 清 D 监控量。
#   lr 每个 micro-batch 都按 `step` 重算并写进 param_groups（cosine + warmup，283-288 行）。
#   `last_micro = ((bi+1) % accum == 0)` 决定「这次 micro 之后是否做优化步」。
# ── verbatim 开始 ──
    while step < total_steps and not stop:
        epoch += 1
        if ddp:
            tr_sampler.set_epoch(epoch)   # 每 epoch 换一份不重复的全局打乱划分
        for bi, (x, _) in enumerate(tr_loader):
            if step >= total_steps:
                stop = True
                break
            lr = lr_at(step, total_steps, warmup, args.lr, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x = x.to(_DEVICE, non_blocking=True)
            if bi % accum == 0:
                opt.zero_grad(set_to_none=True)
                loss_sum, rec_sum = 0.0, 0.0
                _dstat = None            # 本次优化步的判别器监控量（GAN 关闭时恒 None）
            last_micro = ((bi + 1) % accum == 0)
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑：`step` 只在优化步 `step += 1`（1641 行）⇒ 一个优化步内所有 micro 的 lr/λ 相同。

# ╔══ EXCERPT 05  tools/v21_s9g48k/train_linattn_1_gan.py L1466-1480 ══╗
# ▶ 在干什么（为什么）:
#   `gan_lam_state` 是「上一次优化步末算出的 λ」，同一优化步内所有 micro 复用它，
#   只有最后一次 micro 才重新算 —— 目的是让 accum 个 micro 用**同一个** λ。
#   第一次进入（state=None）时退回 `lam_at()` 的纯 ramp 值。
# ── verbatim 开始 ──
            # PatchGAN 对抗权重调度（ramp 避免开局把已收敛的模型打乱）
            adv_raw = None
            lam_ratio = None
            if gan is not None:
                # 自适应模式下同一优化步内所有 micro-batch 用同一个 λ（上一次算出的值），
                # 只有最后一次 micro 才重新按梯度比值更新它。
                if gan_lam_state is not None:
                    gan_lam = gan_lam_state
                else:
                    gan_lam = gan.lam_at(step,
                                         int(args.gan_start_frac * total_steps),
                                         int(args.gan_ramp_frac * total_steps),
                                         float(args.gan_weight))
            else:
                gan_lam = 0.0
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑①：state 从**上一步**带过来 ⇒ accum=2 时第 1 个 micro 用的是旧 λ、第 2 个是新 λ，
#         梯度平均后等效 λ = (λ_旧+λ_新)/2，与「用新 λ 做完整一步」不等价（偏差 ≤2×）。
#   坑②：state 是每个 rank 各自算的（grad_ratio 只用本卡 micro-batch）⇒ 4 卡的 λ 并不同步。

# ╔══ EXCERPT 06  tools/v21_s9g48k/train_linattn_1_gan.py L1481-1510 ══╗
# ▶ 在干什么（为什么）:
#   `sync_ctx`：非最后 micro 走 no_sync，避免每 micro 都 allreduce（MUSA 用 ManualDDP）。
#   autocast(bf16) 只包住 forward；损失里的辅助项各自显式关 autocast 走 fp32。
#   `base_loss = loss`（1502）在加任何辅助项**之前**抓下重建损失 —— 它是自适应 λ 的分子。
#   四个 `_need_*` 决定这一步要不要求 `_tgt01/_pred_steps`（少一次 768→图像的还原）。
# ── verbatim 开始 ──
            # DDP 梯度累积: 只有本优化步的最后一次 micro 才 allreduce, 其余 no_sync
            # （否则每个 micro 都同步一次, 通信量 ×accum 且语义不等价）。
            sync_ctx = (model.no_sync() if ddp and not last_micro
                        else contextlib.nullcontext())
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    _repa_feat = None
                    if repa_teacher is not None:
                        _repa_feat = repa_teacher(x)   # 冻结教师; forward 内部 no_grad
                    if vq is not None:
                        # 阶段3-CE: 目标 = tokenizer 对**同一增广视图**原图的离散码
                        # （tokenizer 冻结; ids 必须在 **fp32** 下算 —— no_grad 不关 autocast,
                        #  bf16 autocast 会让 conv 走 bf16 ⇒ 实测 ~5.8% 的 id 与 fp32 不同,
                        #  而 val 侧/P0 天花板都用 fp32 码 ⇒ 这里显式关掉 autocast）
                        with torch.no_grad(), torch.autocast("cuda", enabled=False):
                            _x01 = (x.float() * std01 + mean01).clamp(0.0, 1.0)
                            _tgt_ids = vq.encode_ids(_x01)
                        out = model(x, target_ids=_tgt_ids, repa_feat=_repa_feat)
                    else:
                        out = model(x, repa_feat=_repa_feat)
                    loss = out["loss"]
                    base_loss = loss
                    # 末步重建 F_hat vs target 的辅助项（rFID / 感知损失, 小权重）
                    _need_rfid = (rfid_fn is not None and rfid_lam > 0.0
                                  and step % max(1, int(args.rfid_every)) == 0)
                    _need_perc = perc_fn is not None and perc_lam > 0.0
                    _need_gan = gan is not None and gan_lam > 0.0
                    _need_kd = (kd_fn is not None and kd_lam > 0.0
                                and step % max(1, int(args.kd_every)) == 0)
                    if _need_rfid or _need_perc or _need_gan or _need_kd:
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：x (B,3,224,224)，micro_bs = batch_size/(accum*world) = 64/(2*4)=8。
#   坑：`_need_*` 一旦全为 False，后面 D 更新要用的 `_pred_steps` 就没定义；
#         这里靠 `_need_gan == (gan_lam>0)` 与 1625 行同一条件，才没有 NameError。

# ╔══ EXCERPT 07  tools/v21_s9g48k/train_linattn_1_gan.py L1510-1543 ══╗
# ▶ 在干什么（为什么）:
#   v2.2 的核心改动：把 `Y_pix (B,T,N,768)` 拆成 T 张 (B,3,224,224)，
#   让感知/对抗作用在**整条解码轨迹**上，而不是只有末步。
#   旧行为（只末步）在 2026-11-22 留下过负结果：rFID 86.5→153、逐步 PSNR 单调性反转。
#   感知项对选中步**取平均**（VGGPerceptualLoss 内部已按层权归一化）。
# ── verbatim 开始 ──
                    if _need_rfid or _need_perc or _need_gan or _need_kd:
                        _tgt01 = patches_to_image(
                            out["target_pix"], cfg.img_size, cfg.img_size, cfg.patch,
                            IMAGENET_MEAN, IMAGENET_STD,
                            clamp_255=False).clamp(0.0, 1.0)
                        # ★GAN 变体（2026-12-05）: 逐解码步重建图 (B,T,N,pp) → T 张
                        #   (B,3,H,W)，让对抗/感知作用在整条解码轨迹上。旧代码只用末步，
                        #   即 2026-11-22 "末步单点对抗" 负结果（rFID 86.5→153、逐步
                        #   PSNR 单调反转）的施加方式。
                        _yp = out.get("Y_pix") if isinstance(out, dict) else None
                        if _yp is not None and int(_yp.dim()) == 4:
                            _pred_steps = [
                                denorm01(_yp[:, _t], cfg.img_size, cfg.patch)
                                for _t in range(int(_yp.shape[1]))]
                            _pred01 = _pred_steps[-1]
                        else:
                            _pred01 = patches_to_image(
                                out["F_hat"], cfg.img_size, cfg.img_size, cfg.patch,
                                IMAGENET_MEAN, IMAGENET_STD,
                                clamp_255=False).clamp(0.0, 1.0)
                            _pred_steps = [_pred01]
                    if _need_rfid:
                        _r = rfid_fn(_pred01, _tgt01)
                        loss = loss + rfid_lam * _r["loss"]
                        rfid_raw = float(_r["raw"].detach())
                    if _need_perc:
                        _perc_sel = _parse_step_sel(args.perc_steps, len(_pred_steps))
                        with torch.autocast("cuda", enabled=False):
                            _pv = sum(
                                perc_fn(_pred_steps[_t].float(), _tgt01.float())
                                for _t in _perc_sel) / len(_perc_sel)
                        loss = loss + perc_lam * _pv
                        perc_raw = float(_pv.detach())
                    if _need_kd:
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：_pred_steps = T×[(B,3,224,224)]；_pred01 = _pred_steps[-1]（末步）。
#   坑：`sum(...)/len(_perc_sel)` ⇒ 选 1 步与选 2 步的**总权重相同**（都是 perc_lam），
#         只是梯度被分摊到更多步 ⇒ 换 --perc_steps 时 λ 不用改，这点与直觉相反。

# ╔══ EXCERPT 08  tools/v21_s9g48k/train_linattn_1_gan.py L1577-1600 ══╗
# ▶ 在干什么（为什么）:
#   G 侧对抗项：对选中步求 `-mean(D(fake_t))` 再平均（hinge 的 G 侧标准形式）。
#   自适应 λ = gan_weight × ‖∂L_rec/∂w‖ / ‖∂L_adv/∂w‖ × ramp，w = pixel_head 末层 weight。
#   思路：让对抗项在**末端输出层**产生的梯度与重建项同量级，否则 L1 收敛后对抗项要么无效要么炸。
#   注意 1599 行用的是**刚算出**的 `gan_lam`（而不是 `_need_gan` 判定时那个），与 taming 一致。
# ── verbatim 开始 ──
                    if _need_gan:
                        _gan_sel = _parse_step_sel(args.gan_steps, len(_pred_steps))
                        _adv = sum(
                            gan.g_adv_loss(_pred_steps[_t])
                            for _t in _gan_sel) / len(_gan_sel)
                        # VQGAN 自适应权重: 让对抗项对**末端重建张量**的梯度范数与
                        # 重建损失同量级（否则 L1 已收敛时对抗项要么无效要么炸掉模型）。
                        # autograd.grad 只从 loss 反传到 pred（图很小）⇒ 开销可忽略。
                        if bool(int(args.gan_adaptive)) and last_micro:
                            try:
                                _r = gan.grad_ratio(base_loss, _adv, _gan_w)
                                if _r is None:
                                    raise RuntimeError("grad_ratio=None")
                                gan_lam = gan.lam_at(
                                    step, int(args.gan_start_frac * total_steps),
                                    int(args.gan_ramp_frac * total_steps),
                                    float(args.gan_weight) * _r)
                                gan_lam_state = gan_lam
                                lam_ratio = _r
                            except RuntimeError as e:
                                _p(f"[gan] adaptive λ 失败({e}), 用固定权重", flush=True)
                        adv_raw = float(_adv.detach())
                        loss = loss + gan_lam * _adv
                (loss / accum).backward()      # accum=1 时与原行为逐位相同
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑①：`grad_ratio` 用 `base_loss`（本 micro 的重建损失）当分子，但反传的是 accum 个 micro 的
#         平均 ⇒ 分子分母的尺度口径略有错配（影响小，但解释了 λ 的抖动）。
#   坑②：λ **没有上界**（taming 有 clamp）⇒ D 一旦崩到梯度≈0，λ 可以涨到 1e8 量级。
#   坑③：只在 last_micro 算；4 卡各自算 ⇒ λ 不同步，梯度平均后等效 λ 是各卡均值。

# ╔══ EXCERPT 09  tools/v21_s9g48k/train_linattn_1_gan.py L1600-1624 ══╗
# ▶ 在干什么（为什么）:
#   `(loss/accum).backward()`：先除 accum 再反传 ⇒ 与「先累积再除」等价。
#   非最后 micro 直接 continue（1603-1604），不做优化步。
#   `--skip_grad 50`：clip 前的 grad_norm 超过 50 就丢掉这一步更新（历史事故护栏：
#     不设时 grad_norm 能冲到 3e8，一步把 PSNR 从 19.6 打到 11.8 且不可恢复）。
#   顺序是 **clip → 判 skip → opt.step**（先裁剪再判，所以 gn 是裁剪前的原始范数）。
# ── verbatim 开始 ──
                (loss / accum).backward()      # accum=1 时与原行为逐位相同
            loss_sum += float(base_loss.item())
            rec_sum += float(out["recon"].item())
            if not last_micro:
                continue                    # 累积未满 ⇒ 不做优化步
            if use_manual_ddp:               # MUSA: 梯度平均（等价 DDP 的 allreduce）
                model.allreduce_gradients()
            if _DIAG_GRAD and _IS_MAIN:
                _p(f"[gdiag] step {step} {_grad_group_norms(raw_model)}",
                   flush=True)
            if args.grad_clip > 0:
                gn = torch.nn.utils.clip_grad_norm_(
                    [prm for prm in raw_model.parameters() if prm.requires_grad],
                    args.grad_clip)
            else:
                gn = torch.tensor(0.0)
            # ★梯度爆炸跳步护栏（线性注意力稳定性修复 3）: 前向产出巨大 activation
            #   时参数本身还完好, 只要**不做这一步更新**就不会被毁（实测不设护栏时
            #   grad_norm 冲到 3e8, 一步就把 PSNR 从 19.6dB 打到 11.8dB 且不可恢复）。
            if args.skip_grad > 0 and float(gn) > args.skip_grad:
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            # 判别器更新（G 步之后；G 的对抗项会把梯度写进 D, 这里 zero_grad 后重算）
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑①：skip 时只 `opt.zero_grad()`，**没有**撤销 D 的更新 —— 见下一段 1625 行。
#   坑②：bf16 autocast 不需要 GradScaler，所以这里没有「AMP 溢出跳步」这回事，
#         唯一的跳步机制就是 --skip_grad。

# ╔══ EXCERPT 10  tools/v21_s9g48k/train_linattn_1_gan.py L1624-1641 ══╗
# ▶ 在干什么（为什么）:
#   D 在 G 的 opt.step 之后更新一次（每优化步 1:1，不随 accum 放大）。
#   `--gan_d_fake all` 时把 T 步的 fake **拼成一个大 batch**，real 用 `repeat(T)` 对齐，
#   于是 hinge 的 mean 里 real/fake 各占一半、且实图被重复 T 次（均值等价于不重复）。
#   `update_d` 内部先 zero_grad 再 backward ⇒ G 侧写进 D 参数的梯度被丢弃，不会污染 D。
# ── verbatim 开始 ──
            # 判别器更新（G 步之后；G 的对抗项会把梯度写进 D, 这里 zero_grad 后重算）
            if gan is not None and gan_lam > 0.0:
                # ★GAN 变体: D 的 fake 默认喂**全部解码步**（拼批），避免 D 只认末步分布。
                _gdf = str(args.gan_d_fake).lower()
                if _gdf == "random":
                    import random as _rnd
                    _fakes = [_pred_steps[_rnd.randrange(len(_pred_steps))]]
                else:
                    _fakes = [_pred_steps[_t] for _t in
                              _parse_step_sel(_gdf, len(_pred_steps))]
                if len(_fakes) == 1:
                    _d = gan.update_d(_tgt01, _fakes[0])
                else:
                    _d = gan.update_d(
                        _tgt01.repeat(len(_fakes), 1, 1, 1),
                        torch.cat(_fakes, dim=0))
                _dstat = _d
            step += 1
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   形状：real (T*B,3,224,224)、fake cat (T*B,3,224,224)；B=8, T=2 ⇒ 16+16。
#   坑①：D 吃的 fake 来自 **opt.step 之前**的前向（正确口径，别改成 step 后重算）。
#   坑②：把中间步（更模糊）也喂给 D ⇒ D 更容易分辨 ⇒ **加剧** D 过强；
#         对本轮而言 --gan_d_fake last 反而更难（与注释里「避免 D 只认末步」的动机相冲突）。

# ╔══ EXCERPT 11  tools/v21_s9g48k/train_linattn_1_gan.py L1698-1712 ══╗
# ▶ 在干什么（为什么）:
#   `acc_real/acc_fake` 的阈值是 **0**（`pr>0`），而 hinge 的 margin 是 **±1**：
#   acc=1.0/0.0 只说明「全过 0」，d_real=5~7.8、d_fake=−6~−7.7 才说明「远超 margin」。
#   这正是本轮 D 饱和的指纹：d_loss→0 ⇒ hinge 的两项 relu 全被截断 ⇒ D 的梯度恒 0。
# ── verbatim 开始 ──
                if gan is not None:
                    rec["gan_lam"] = round(gan_lam, 6)
                    if adv_raw is not None:
                        rec["adv"] = round(adv_raw, 4)
                    if lam_ratio is not None:
                        rec["lam_ratio"] = round(lam_ratio, 3)
                    if _dstat:
                        rec["d"] = {k: round(v, 3) for k, v in _dstat.items()}
                        _rfid_txt += (f" gan(λ={gan_lam:.4f}"
                                      f" r={lam_ratio if lam_ratio is None else round(lam_ratio,2)}"
                                      f" adv={adv_raw:.3f}"
                                      f" d_real={_dstat['d_real']:.2f}"
                                      f" d_fake={_dstat['d_fake']:.2f}"
                                      f" acc_f={_dstat['acc_fake']:.2f})")
                if "repa" in out:
# ── verbatim 结束 ──
# ◀ 形状 & 坑:
#   坑：acc_* 用 0 当阈值过于宽松，建议改用 margin 口径（pr>1 / pf<−1 的比例）更灵敏。

# ═════════════════════════════════════════════════════════════════════════════
# 摘录结束。共 11 段。
# ═════════════════════════════════════════════════════════════════════════════
