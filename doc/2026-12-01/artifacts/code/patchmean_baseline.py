"""PSNR/L1/rFID 对照基线: "把每个 16×16 patch 换成其均值"（= patchDC 基线）。

用途: s4-FSQ 臂（527 bit/图）实测 PSNR 18.47 ≈ patchDC 基线 18.45，需知道
"退化到 patch 均值" 的图像在 rFID 上到底多差，才能判断 177.9 是"瓶颈导致只剩
低频"还是"渲染另有问题"。口径与 fast_rfid.py 完全一致（InceptionV3 pool3,
resize299, uint8 量化, 5000 张确定性 val 子集）。
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/torchvision/build/lib.linux-x86_64-cpython-310")
sys.path.insert(0, "/root/AssocVTC_tok448")

import scipy.linalg as _sl
if not getattr(_sl.sqrtm, "_fid_compat", False):
    _orig_sqrtm = _sl.sqrtm

    def _sqrtm(A, disp=True, **kw):
        r = _orig_sqrtm(A, **kw)
        return (r, 0.0) if disp is False else r

    _sqrtm._fid_compat = True
    _sl.sqrtm = _sqrtm

from pytorch_fid.fid_score import calculate_frechet_distance  # noqa: E402
from pytorch_fid.inception import InceptionV3                # noqa: E402

from data_linattn import build_datasets                      # noqa: E402
from metrics_linattn import psnr                             # noqa: E402
from model_v2_linattn import IMAGENET_MEAN, IMAGENET_STD     # noqa: E402

D = 2048


def add_feats(acc, f):
    acc["n"] += f.shape[0]
    acc["s"] += f.sum(0)
    acc["ss"] += f.T @ f


def stats(acc):
    n = acc["n"]
    mu = acc["s"] / n
    cov = (acc["ss"] - n * np.outer(mu, mu)) / (n - 1)
    return mu, cov


def patchmean01(x01, p):
    B, C, H, W = x01.shape
    g = x01.reshape(B, C, H // p, p, W // p, p).mean(dim=(3, 5))
    return g.repeat_interleave(p, 2).repeat_interleave(p, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/v20_224/eval/patchmean_baseline.json")
    ap.add_argument("--data_dir", default="/root/autodl-tmp/datasets/imagenet100")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--val_per_class", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    _, va = build_datasets(args.data_dir, args.img_size, args.val_per_class)
    if args.limit:
        va = torch.utils.data.Subset(va, list(range(min(args.limit, len(va)))))
    dl = torch.utils.data.DataLoader(va, batch_size=args.batch_size, shuffle=False,
                                     drop_last=False, num_workers=args.num_workers)
    inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[D]]).to(dev).eval()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(dev)

    gt_acc = {"n": 0, "s": np.zeros(D, np.float64), "ss": np.zeros((D, D), np.float64)}
    pm_acc = {"n": 0, "s": np.zeros(D, np.float64), "ss": np.zeros((D, D), np.float64)}
    ps, l1, seen = 0.0, 0.0, 0
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(dev, torch.float32)
            x01 = (x * std + mean).clamp_(0.0, 1.0)
            rec = patchmean01(x01, args.patch).clamp_(0.0, 1.0)
            gtq = (x01 * 255.0).round() / 255.0
            pmq = (rec * 255.0).round() / 255.0
            add_feats(gt_acc, inc(gtq)[0].flatten(1).float().cpu().numpy().astype(np.float64))
            add_feats(pm_acc, inc(pmq)[0].flatten(1).float().cpu().numpy().astype(np.float64))
            ps += float(psnr(rec, x01).sum())
            l1 += float((rec - x01).abs().mean(dim=(1, 2, 3)).sum())
            seen += x.shape[0]
            if seen % 640 == 0:
                print(f"[pm] {seen} …", flush=True)
    mu_g, sig_g = stats(gt_acc)
    mu_r, sig_r = stats(pm_acc)
    rfid = float(calculate_frechet_distance(mu_r, sig_r, mu_g, sig_g, eps=1e-6))
    res = {"name": "patchmean16", "n": seen, "psnr": ps / seen, "l1_255": l1 / seen * 255.0,
           "rfid": rfid,
           "rfid_protocol": "FID-InceptionV3 pool3 2048d, resize299, [0,1]->[-1,1], uint8"}
    print(f"[pm] n={seen} PSNR={res['psnr']:.3f} L1={res['l1_255']:.3f} rFID={rfid:.3f}",
          flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"[pm] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
