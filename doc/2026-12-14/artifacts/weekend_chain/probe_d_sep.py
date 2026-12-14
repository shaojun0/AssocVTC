#!/usr/bin/env python
"""probe_d_sep.py — 为什么"对抗不再起作用"？离线测 D 的可分性。

问题：训练日志里 acc_real = P(D(real)>0) ≈ 0.5（判别器认不出真图），
      acc_fake = P(D(recon)>0) ≈ 0.25-0.35（能识别 65-75% 重建为假）。
假设：R1(γ=10，lazy per16) 把 D 在 real 上的梯度压到 0 ⇒ real 侧 logit 贴 0，
      D 退化成"伪影探测器"，而不是"真实分布模型" ⇒ 对抗信号只教 G 减伪影，
      减去到一定程度就饱和，再加强(GW 4×)只会让 G 学高频纹理骗 D ⇒ FID 变差。

本脚本：
  1) 用 ckpt 重建固定 N 张 val 图的重建（最后一 step），uint8 量化（与 FID 同口径）
  2) 训练全新 ResNetDiscriminator(ndf=48) 做 real-vs-recon 二分类，两种配置：
       (a) R1=off   (b) R1=10 每 16 步（训练配方同款）
     报告 train/test 准确率、real/fake 平均 logit、AUC
  3) 像素高频能量（Laplacian 方差）real vs recon，量化"纹理差距"

输出 JSON：ckpt、N、每配置 metrics、HF 统计
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/torchvision/build/lib.linux-x86_64-cpython-310")
sys.path.insert(0, "/root/AssocVTC_tok448")

from data_linattn_gan import build_datasets                     # noqa: E402
from model_v2_1_gan import (IMAGENET_MEAN, IMAGENET_STD,        # noqa: E402
                            LinAttnConfig, SRPhase1LinAttn,
                            patches_to_image)
from patchgan import ResNetDiscriminator                        # noqa: E402


def auc_score(real_logits, fake_logits):
    """P(real > fake) via rank counting (no sklearn)."""
    r = np.asarray(real_logits, dtype=np.float64)
    f = np.asarray(fake_logits, dtype=np.float64)
    # rank-based AUC with ties handled by average ranks
    allv = np.concatenate([r, f])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            m = (ranks[order[i:j + 1]]).mean()
            ranks[order[i:j + 1]] = m
        i = j + 1
    nr = len(r)
    return float((ranks[:nr].sum() - nr * (nr + 1) / 2.0) / (nr * len(f)))


def laplacian_var(x):
    """x: (B,3,H,W) in [0,1] -> per-image HF energy (mean over channels)."""
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    k = k.repeat(3, 1, 1, 1)
    y = F.conv2d(x, k, padding=1, groups=3)
    return (y ** 2).mean(dim=(1, 2, 3)).float().cpu()


def collect_images(ckpt, data_dir, img_size, n, bs, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = LinAttnConfig(**{k: v for k, v in ck["cfg"].items()
                           if k in LinAttnConfig.__dataclass_fields__})
    model = SRPhase1LinAttn(cfg).to(dev)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not miss and not unexp, (list(miss)[:8], list(unexp)[:8])
    model.eval()
    recurrent = getattr(model, "recurrent", False)
    T = len(model.decoder.steps) if recurrent else 1
    print(f"[probe] T={T} img_size={cfg.img_size} n={n}", flush=True)

    _, va_ds = build_datasets(data_dir, img_size, 5)
    va = torch.utils.data.Subset(va_ds, list(range(min(n, len(va_ds)))))
    dl = torch.utils.data.DataLoader(va, batch_size=bs, shuffle=False,
                                     drop_last=False, num_workers=4)
    reals, fakes = [], []
    with torch.no_grad():
        for bi, (x, _) in enumerate(dl):
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                out = model(x)
            B = x.shape[0]
            pix = out["Y_pix"].float()
            tgt = out["target_pix"].float()
            rec01 = patches_to_image(pix.reshape(B * T, cfg.num_patches, -1),
                                     cfg.img_size, cfg.img_size, cfg.patch,
                                     IMAGENET_MEAN, IMAGENET_STD,
                                     clamp_255=False).reshape(
                B, T, 3, cfg.img_size, cfg.img_size).clamp(0.0, 1.0)
            tgt01 = patches_to_image(tgt, cfg.img_size, cfg.img_size, cfg.patch,
                                     IMAGENET_MEAN, IMAGENET_STD,
                                     clamp_255=False).clamp(0.0, 1.0)
            # uint8 量化（FID 口径）
            fakes.append(((rec01[:, T - 1] * 255.0).round() / 255.0).cpu())
            reals.append(((tgt01 * 255.0).round() / 255.0).cpu())
            if bi % 4 == 0:
                print(f"[probe] recon {min((bi + 1) * bs, n)}/{n}", flush=True)
    return torch.cat(reals), torch.cat(fakes)


def train_d(real, fake, dev, steps, bs, lr, r1_gamma, r1_every, seed, tag):
    torch.manual_seed(seed)
    N = min(len(real), len(fake))
    n_tr = int(N * 0.75)
    rt, ft = real[:n_tr].to(dev), fake[:n_tr].to(dev)
    rv, fv = real[n_tr:N].to(dev), fake[n_tr:N].to(dev)
    D_ = ResNetDiscriminator(ndf=48).to(dev)
    opt = torch.optim.Adam(D_.parameters(), lr=lr, betas=(0.5, 0.999))
    for step in range(steps):
        ri = torch.randint(0, rt.shape[0], (bs,), device=dev)
        fi = torch.randint(0, ft.shape[0], (bs,), device=dev)
        xr, xf = rt[ri], ft[fi]
        pr = D_(xr)
        pf = D_(xf)
        loss = (F.binary_cross_entropy_with_logits(pr, torch.ones_like(pr)) +
                F.binary_cross_entropy_with_logits(pf, torch.zeros_like(pf))) * 0.5
        if r1_gamma > 0 and (step % r1_every == 0):
            xg = xr.detach().clone().requires_grad_(True)
            pr2 = D_(xg)
            g = torch.autograd.grad(pr2.sum(), xg, create_graph=True)[0]
            loss = loss + 0.5 * r1_gamma * g.flatten(1).pow(2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    D_.eval()
    with torch.no_grad():
        prt = D_(rt).float().cpu().numpy().ravel()
        pft = D_(ft).float().cpu().numpy().ravel()
        prv = D_(rv).float().cpu().numpy().ravel()
        pfv = D_(fv).float().cpu().numpy().ravel()
    acc = lambda p, lab: float(((p > 0).astype(np.float32) == lab).mean())
    res = {
        "tag": tag, "steps": steps, "lr": lr, "r1_gamma": r1_gamma, "r1_every": r1_every,
        "n_train": int(n_tr), "n_test": int(N - n_tr),
        "train_acc_real": acc(prt, 1), "train_acc_fake": acc(pft, 0),
        "test_acc_real": acc(prv, 1), "test_acc_fake": acc(pfv, 0),
        "test_acc_balanced": 0.5 * (acc(prv, 1) + acc(pfv, 0)),
        "test_auc": auc_score(prv, pfv),
        "mean_logit_real": float(prv.mean()), "mean_logit_fake": float(pfv.mean()),
        "gap": float(prv.mean() - pfv.mean()),
    }
    print("[probe] " + json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data_dir", default="/root/autodl-tmp/datasets/imagenet1k_256/val")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--d_steps", type=int, default=400)
    ap.add_argument("--d_lr", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = "cuda"

    real, fake = collect_images(args.ckpt, args.data_dir, args.img_size,
                                args.n, args.bs, dev)
    lv_r = laplacian_var(real)
    lv_f = laplacian_var(fake)
    l1 = (real - fake).abs().mean(dim=(1, 2, 3))
    hf = {
        "n": int(real.shape[0]),
        "lap_var_real_mean": float(lv_r.mean()), "lap_var_fake_mean": float(lv_f.mean()),
        "lap_var_ratio_fake_over_real": float(lv_f.mean() / lv_r.mean()),
        "l1_255_real_vs_recon_mean": float(l1.mean() * 255.0),
    }
    print("[probe] hf " + json.dumps(hf), flush=True)

    out = {"ckpt": args.ckpt, "tag": args.tag, "hf": hf, "runs": []}
    out["runs"].append(train_d(real, fake, dev, args.d_steps, 64, args.d_lr,
                               0.0, 16, 0, "R1off"))
    out["runs"].append(train_d(real, fake, dev, args.d_steps, 64, args.d_lr,
                               10.0, 16, 0, "R1on_g10"))
    # 更长训练看是否只是欠训
    out["runs"].append(train_d(real, fake, dev, args.d_steps * 3, 64, args.d_lr,
                               0.0, 16, 0, "R1off_3x"))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("[probe] wrote " + args.out, flush=True)


if __name__ == "__main__":
    main()
