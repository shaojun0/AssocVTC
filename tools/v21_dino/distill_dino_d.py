"""DINOv2-L/14 → PatchGAN 判别器冷启动（一次性特征蒸馏）。

为什么做
--------
s9g48k2（48h, T=2, IN-1K）里 PatchGAN D 在 ~4h 内把 acc_f 打到 0.00 并维持到最后：
随机初始化的 3 层小卷积 D 只会学「模糊/高频缺失」这种低级统计量，对 G 的梯度
很快失效。本脚本先让 D 的卷积骨干在**冻结的 DINOv2-L/14 特征空间**里学到语义，
再把骨干权重作为 GAN_D_INIT 交给 train_linattn_1_gan.py 做 24h 对抗微调。

学生-教师对齐
--------------
D 的 4 个 block 输出（net 索引 1/4/7/10 = 64@112², 128@56², 256@28², 512@28²）
  → 每个接临时 1×1 conv 投影到 1024 维
  → bilinear 插值到 16×16（= 224/14，DINOv2-L/14 的 patch 网格）
  → L2 normalize → 与 teacher 对应层 patch token 做 cosine 对齐（1 - cos 均值）。
层号深度对齐：D block1↔teacher layer 6, block2↔12, block3↔18, block4↔24。
另加：block4 全局平均 → Linear(512→1024) 对齐 teacher 最后一层 CLS token（权重 0.2）。
投影头/CLS 头只为蒸馏临时存在，**最后丢弃**，只保存 D 的卷积骨干。

数据口径（与训练里 D 看到的完全一致）
------------------------------------
学生输入 = [0,1] 224×224（= 训练里 denorm01(...).clamp(0,1) 之后喂给 D 的口径）。
教师输入 = 同一张图按 ImageNet mean/std 归一化 —— 恰好等于 data_linattn_gan
数据集输出的张量本身（本仓库 IMAGENET_MEAN/STD 就是 0-1 标度的 0.485/0.229）。
⇒ 只做一次几何增强（train: RandomResizedCrop+flip）两路共用，不做二次缩放。

产出
----
$OUT/d_patchgan_dino.pt = {"d": <NLayerDiscriminator state_dict>, "meta": {...}}
训练脚本用环境变量加载：GAN_D_INIT=$OUT/d_patchgan_dino.pt

用法（4 卡）: 见 dino_coldstart.sh；单机 CPU 冒烟: CPU_ONLY=1 torchrun ... --steps 2
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from patchgan import NLayerDiscriminator
from data_linattn_gan import build_datasets

# 与训练同口径的归一化常数（0-1 标度; 见 model_v2_1_gan.IMAGENET_MEAN/STD）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)



# ─────────────────────────── 分布式小工具（不用 DDP）────────────────────────
def ddp_env():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    return world, rank, local


def allreduce_grads(params, world):
    """手动梯度平均（D 只有 ~3.8M 参数, 比包 DDP 稳, 避开 MUSA DDP 的怪癖）。"""
    for p in params:
        if p.grad is None:
            continue
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.mul_(1.0 / world)


# ─────────────────────────── 学生：D 骨干 + 临时投影头 ──────────────────────
class StudentD(nn.Module):
    """NLayerDiscriminator(ndf=64, n_layers=3) + 4 个临时 1×1 投影 + CLS 头。

    n_layers=3 时 net 的索引固定为:
      [0]Conv(3→64,s2) [1]LReLU        → block1 64@112²
      [2]Conv(64→128,s2) [3]IN [4]LReLU → block2 128@56²
      [5]Conv(128→256,s2) [6]IN [7]LReLU→ block3 256@28²
      [8]Conv(256→512,s1) [9]IN [10]LReLU→ block4 512@28²（kw4 ⇒ logit 27×27）
      [11]Conv(512→1,s1)                → logit 27×27
    """

    TAP_IDX = (1, 4, 7, 10)
    TAP_CH = (64, 128, 256, 512)

    def __init__(self, ndf=64, n_layers=3, proj_dim=1024):
        super().__init__()
        assert int(n_layers) == 3, "本脚本只按 n_layers=3 的索引实现"
        self.d = NLayerDiscriminator(ndf=ndf, n_layers=n_layers)
        self.projs = nn.ModuleList(
            [nn.Conv2d(c, proj_dim, 1, bias=False) for c in self.TAP_CH])
        self.cls_head = nn.Linear(self.TAP_CH[-1], proj_dim)

    def forward(self, x01):
        h = x01
        feats = []
        for i, m in enumerate(self.d.net):
            h = m(h)
            if i in self.TAP_IDX:
                feats.append(h)
        return feats


# ─────────────────────────── 教师：DINOv2-L/14（冻结）──────────────────────
def load_teacher(name, device, cpu_only):
    from transformers import Dinov2Model
    # ★MUSA 上显式用 eager attention: 训练脚本全局 SDPA_BACKEND=math 是给
    #   生成器打的, 教师模型不读该环境变量 ⇒ 用 eager 避免 MUSA SDPA 的不确定性。
    t = Dinov2Model.from_pretrained(name, attn_implementation="eager")
    t.eval().to(device)
    for p in t.parameters():
        p.requires_grad_(False)
    return t


# ─────────────────────────── 蒸馏核心 ───────────────────────────────────────
def distill_losses(student, teacher, x_norm, teacher_layers, grid, tap_w, cls_w):
    """x_norm: 数据集张量（ImageNet 归一化, 教师直接吃）。

    返回 (loss, 每 tap 的 cosine 均值 list, cls cosine, 学生 4 个 tap 特征)。
    """
    std = torch.tensor(IMAGENET_STD, device=x_norm.device).view(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=x_norm.device).view(1, 3, 1, 1)
    x01 = (x_norm * std + mean).clamp(0.0, 1.0)      # 学生=训练里 D 的输入口径
    feats = student(x01)

    with torch.no_grad():
        out = teacher(pixel_values=x_norm, output_hidden_states=True)
        hs = out.hidden_states
        t_tokens = [hs[int(l)][:, 1:] for l in teacher_layers]   # (B, grid², 1024)
        t_cls = hs[-1][:, 0]                                     # (B, 1024)

    B = x_norm.shape[0]
    loss = x_norm.new_zeros(())
    coss = []
    for i, (f, tt) in enumerate(zip(feats, t_tokens)):
        s = F.interpolate(student.projs[i](f), size=(grid, grid),
                          mode="bilinear", align_corners=False)
        s = F.normalize(s, dim=1)
        t = F.normalize(tt, dim=2).permute(0, 2, 1).reshape(B, -1, grid, grid)
        cos = (s * t).sum(1).mean()
        coss.append(float(cos.detach()))
        loss = loss + float(tap_w[i]) * (1.0 - cos)

    g = student.cls_head(feats[-1].mean(dim=(2, 3)))
    cos_cls = (F.normalize(g, dim=1) * F.normalize(t_cls, dim=1)).sum(1).mean()
    loss = loss + float(cls_w) * (1.0 - cos_cls)
    return loss, coss, float(cos_cls.detach()), feats


@torch.no_grad()
def evaluate_cos(student, teacher, loader, device, teacher_layers, grid, tap_w,
                 cls_w, max_batches):
    """rank0 用: 在官方 val 上算各 tap / CLS 的 cosine 均值（不参与训练）。"""
    per_tap = [0.0] * len(teacher_layers)
    cls_acc = 0.0
    n = 0
    for bi, (x, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x = x.to(device, non_blocking=True).float()
        _, coss, c_cls, _ = distill_losses(
            student, teacher, x, teacher_layers, grid, tap_w, cls_w)
        for i in range(len(coss)):
            per_tap[i] += coss[i]
        cls_acc += c_cls
        n += 1
    n = max(1, n)
    return {"cos_taps": [v / n for v in per_tap], "cos_cls": cls_acc / n, "batches": n}


# ─────────────────────────── 主流程 ─────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/root/autodl-tmp/datasets/imagenet1k_256/train")
    ap.add_argument("--val_dir", default="/root/autodl-tmp/datasets/imagenet1k_256/val")
    ap.add_argument("--out", default="/root/autodl-tmp/v20_224/dino_coldstart")
    ap.add_argument("--teacher", default="facebook/dinov2-large")
    ap.add_argument("--teacher_layers", default="6,12,18,24")
    ap.add_argument("--tap_w", default="0.20,0.25,0.25,0.30")
    ap.add_argument("--cls_w", type=float, default=0.2)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16, help="每 rank 批大小")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--val_per_class", type=int, default=5)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--calib_steps", type=int, default=600,
                    help="只训最后 1×1 conv, 让 real logit≈1（D 冷启动的 'believe real'）")
    ap.add_argument("--calib_lr", type=float, default=3e-4)
    ap.add_argument("--calib_batch", type=int, default=64)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--time_budget_h", type=float, default=1.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张图（冒烟用）")
    ap.add_argument("--cpu_only", action="store_true",
                    help="纯 CPU 冒烟（不碰 GPU, 配合 gloo）")
    args = ap.parse_args()

    cpu_only = bool(args.cpu_only or os.environ.get("CPU_ONLY", "0") == "1")
    world, rank, local_rank = ddp_env()
    is_main = rank == 0
    if world > 1:
        dist.init_process_group(
            backend="gloo" if cpu_only else os.environ.get("DDP_BACKEND", "nccl"))
    if cpu_only:
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda", local_rank % max(1, torch.cuda.device_count()))
        torch.cuda.set_device(dev)

    torch.manual_seed(args.seed)
    if not cpu_only:
        torch.cuda.manual_seed_all(args.seed)

    teacher_layers = [int(v) for v in args.teacher_layers.split(",")]
    tap_w = [float(v) for v in args.tap_w.split(",")]
    cls_w = float(args.cls_w)
    assert len(teacher_layers) == 4 and len(tap_w) == 4
    grid = args.img_size // 14                      # DINOv2 ViT-L/14 的 patch 网格
    assert args.img_size % 14 == 0, "img_size 必须能被 14 整除（DINOv2 patch=14）"

    if is_main:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "coldstart_args.json"), "w") as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=1)

    # ── 数据 ──
    tr_ds, va_ds = build_datasets(args.data_dir, args.img_size,
                                  args.val_per_class, val_dir=args.val_dir)
    if args.limit:
        from torch.utils.data import Subset
        tr_ds = Subset(tr_ds, list(range(min(args.limit, len(tr_ds)))))
    if world > 1:
        tr_sampler = DistributedSampler(tr_ds, num_replicas=world, rank=rank,
                                        shuffle=True, drop_last=True,
                                        seed=args.seed)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch, sampler=tr_sampler,
                               num_workers=args.num_workers, pin_memory=not cpu_only,
                               persistent_workers=args.num_workers > 0,
                               prefetch_factor=4 if args.num_workers > 0 else None,
                               drop_last=True)
    else:
        tr_sampler = None
        tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                               num_workers=args.num_workers, pin_memory=not cpu_only,
                               persistent_workers=args.num_workers > 0,
                               prefetch_factor=4 if args.num_workers > 0 else None,
                               drop_last=True)
    if is_main and args.eval_batches > 0:
        va_loader = DataLoader(va_ds, batch_size=16, shuffle=False,
                               num_workers=max(2, args.num_workers // 2),
                               pin_memory=not cpu_only, drop_last=False)
    else:
        va_loader = None

    # ── 学生 + 教师 ──
    student = StudentD(ndf=64, n_layers=3).to(dev)
    if is_main:
        nD = sum(p.numel() for p in student.d.parameters())
        nP = sum(p.numel() for p in student.parameters()) - nD
        print(f"[coldstart] world={world} students: D={nD/1e6:.2f}M + "
              f"临时投影头={nP/1e6:.3f}M（最后丢弃）; grid={grid}x{grid}", flush=True)
    teacher = load_teacher(args.teacher, dev, cpu_only)
    assert max(teacher_layers) <= int(teacher.config.num_hidden_layers), \
        f"teacher_layers={teacher_layers} 超出 num_hidden_layers=" \
        f"{teacher.config.num_hidden_layers}"
    if is_main:
        print(f"[coldstart] teacher={args.teacher} "
              f"params={sum(p.numel() for p in teacher.parameters())/1e6:.1f}M "
              f"layers={teacher_layers}", flush=True)
    # 各 rank 初始参数必须一致（手动 allreduce 前提）。同 seed 构造 ⇒ 本就一致,
    # broadcast 冗余 ⇒ 默认跳过（BROADCAST_INIT=1 可强制开启）。
    # ★2026-12-09 排障记录: 曾怀疑 mccl broadcast 导致 NaN, 后证实根因是
    #   PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True 让教师前向 NaN（见 README）。
    if world > 1 and os.environ.get("BROADCAST_INIT", "0") == "1":
        for p in student.parameters():
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    min_lr = args.lr * args.min_lr_ratio

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, t)))

    # ── 训练前 cosine（随机投影头; 作为对照基线）──
    cos_init = None
    if is_main and va_loader is not None:
        cos_init = evaluate_cos(student, teacher, va_loader, dev, teacher_layers,
                                grid, tap_w, cls_w, min(10, args.eval_batches))
        print(f"[coldstart] cos@step0 (随机投影头): taps="
              f"{[round(v, 3) for v in cos_init['cos_taps']]} "
              f"cls={cos_init['cos_cls']:.3f}", flush=True)

    t0 = time.time()
    deadline = t0 + args.time_budget_h * 3600.0
    step = 0
    ep = 0
    running = {"loss": 0.0, "cos": [0.0] * 4, "cls": 0.0, "n": 0}
    n_bad = 0
    recent = []
    stop = False
    while not stop:
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        for x, _ in tr_loader:
            x = x.to(dev, non_blocking=not cpu_only).float()
            loss, coss, c_cls, _ = distill_losses(
                student, teacher, x, teacher_layers, grid, tap_w, cls_w)
            # ★排障护栏（2026-12-09, MUSA/mccl 偶发 NaN）: 非有限就跳过该步,
            #   不把 NaN 写进权重（此时 loss/cos 仍在日志里可见, 不会静默变坏）。
            _bad = not bool(torch.isfinite(loss))
            if not _bad:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if world > 1:
                    allreduce_grads(student.parameters(), world)
                _bad = any(p.grad is not None and not bool(torch.isfinite(p.grad).all())
                           for p in student.parameters())
            if _bad:
                n_bad += 1
                opt.zero_grad(set_to_none=True)
                if is_main and n_bad <= 5:
                    print(f"[coldstart] ⚠ step {step} loss/grad 非有限 => 跳过", flush=True)
            else:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(),
                                                   args.grad_clip)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                opt.step()

            running["loss"] += float(loss.detach())
            for i, v in enumerate(coss):
                running["cos"][i] += v
            running["cls"] += c_cls
            running["n"] += 1
            recent.append(time.time())

            step += 1
            if step % args.log_every == 0 and is_main:
                n = running["n"]
                now = time.time()
                ips = args.batch * world * n / max(1e-9, now - recent[0])
                print(f"[coldstart] step {step}/{args.steps} ep{ep} "
                      f"loss={running['loss']/n:.4f} "
                      f"cos={[round(v/n,3) for v in running['cos']]} "
                      f"cls={running['cls']/n:.3f} lr={lr_at(step):.2e} "
                      f"{ips:.0f}img/s bad={n_bad} elapsed={(now-t0)/60:.1f}m",
                      flush=True)
                running = {"loss": 0.0, "cos": [0.0] * 4, "cls": 0.0, "n": 0}
                recent = [now]
            if step >= args.steps or time.time() > deadline:
                stop = True
                break
        ep += 1
        if ep > 100:
            break

    # ── 训练后 cosine ──
    cos_final = None
    if is_main and va_loader is not None:
        cos_final = evaluate_cos(student, teacher, va_loader, dev, teacher_layers,
                                 grid, tap_w, cls_w, args.eval_batches)
        print(f"[coldstart] cos@final: taps="
              f"{[round(v, 3) for v in cos_final['cos_taps']]} "
              f"cls={cos_final['cos_cls']:.3f} "
              f"(baseline taps={[round(v, 3) for v in cos_init['cos_taps']]})",
              flush=True)

    # ── 校准最后一个 1×1 conv：real 图 logit ≈ +1 ──
    calib_before = calib_after = None
    if args.calib_steps > 0:
        for p in student.d.parameters():
            p.requires_grad_(False)
        for p in student.d.net[-1].parameters():
            p.requires_grad_(True)
        copt = torch.optim.Adam(student.d.net[-1].parameters(), lr=args.calib_lr)
        calib_loader = DataLoader(tr_ds, batch_size=args.calib_batch, shuffle=True,
                                  num_workers=args.num_workers,
                                  pin_memory=not cpu_only, drop_last=True)
        got_before = got_after = 0.0
        nstep = 0
        for x, _ in calib_loader:
            x = x.to(dev, non_blocking=not cpu_only).float()
            std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
            mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
            x01 = (x * std + mean).clamp(0.0, 1.0)
            logit = student.d(x01)
            if nstep == 0:
                got_before = float(logit.mean())
            loss = ((logit - 1.0) ** 2).mean()
            copt.zero_grad(set_to_none=True)
            loss.backward()
            copt.step()
            nstep += 1
            if nstep >= args.calib_steps:
                with torch.no_grad():
                    got_after = float(student.d(x01).mean())
                break
        if is_main:
            print(f"[coldstart] 校准 {nstep} 步: real logit mean "
                  f"{got_before:.3f} → {got_after:.3f}", flush=True)
        calib_before, calib_after = got_before, got_after

    # ── 保存（只存 D 骨干; 投影头丢弃）──
    if is_main:
        meta = {
            "teacher": args.teacher,
            "teacher_layers": teacher_layers,
            "teacher_patch_grid": [grid, grid],
            "student": "NLayerDiscriminator(ndf=64, n_layers=3)",
            "student_d_params": sum(p.numel() for p in student.d.parameters()),
            "img_size": args.img_size,
            "steps_done": step,
            "epochs_seen": ep,
            "batch_per_rank": args.batch,
            "world": world,
            "lr": args.lr,
            "time_budget_h": args.time_budget_h,
            "wall_min": round((time.time() - t0) / 60.0, 1),
            "nan_steps_skipped": n_bad,
            "cos_init": cos_init,
            "cos_final": cos_final,
            "calib_real_logit_before": calib_before,
            "calib_real_logit_after": calib_after,
            "note": "学生输入=[0,1] 图像（训练里 D 的口径）; 教师输入=ImageNet 归一化",
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        ckpt = {"d": student.d.state_dict(), "meta": meta}
        path = os.path.join(args.out, "d_patchgan_dino.pt")
        torch.save(ckpt, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(os.path.join(args.out, "coldstart_summary.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"[coldstart] saved {path} "
              f"(steps={step}, wall={meta['wall_min']}m)", flush=True)

    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
