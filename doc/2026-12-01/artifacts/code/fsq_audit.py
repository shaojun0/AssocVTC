"""s4-FSQ 量化审计 + "量化代价 vs 瓶颈代价" 消融（同一 ckpt, 只改前向, 不重训）。

三档前向模式（`model.fsq.quant_mode`）:
  0 = 正常（tanh 有界 + 取整 + 直通）           ← 部署口径
  1 = 去取整（tanh 连续值直通, 无 round）        ← 分离"取整"的代价
  2 = 纯秩-d 线性投影（tanh 和 round 都去掉）    ← 分离"6 维瓶颈"的代价
同一 ckpt 下三档 PSNR/L1 的差 = 各自代价, 用来回答:
  "FSQ 臂差, 是量化把信息弄没了, 还是 6 维瓶颈本身装不下?"

另报码本使用率: 全 val 集 unique 码数/熵/每维档位直方图/每 token 位置 unique 数
（码本塌缩 → unique 远小于 64,000; 位置塌缩 → 某些位置 unique 极少）。

用法:
  SDPA_BACKEND=math MUSA_VISIBLE_DEVICES=0 python3 fsq_audit.py \
     --ckpt /root/autodl-tmp/v20_224/s4fsq/ckpt_best.pt --n 1000 \
     --out /root/autodl-tmp/v20_224/eval/s4fsq_audit.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/torchvision/build/lib.linux-x86_64-cpython-310")
sys.path.insert(0, "/root/AssocVTC_tok448")

from data_linattn import build_datasets                          # noqa: E402
from metrics_linattn import psnr                                # noqa: E402
from model_v2_linattn import (IMAGENET_MEAN, IMAGENET_STD,      # noqa: E402
                              LinAttnConfig, SRPhase1LinAttn,
                              patches_to_image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="/root/autodl-tmp/v20_224/eval/s4fsq_audit.json")
    ap.add_argument("--data_dir", default="/root/autodl-tmp/datasets/imagenet100")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--val_per_class", type=int, default=50)
    ap.add_argument("--modes", default="0,1,2")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = LinAttnConfig(**{k: v for k, v in ck["cfg"].items()
                           if k in LinAttnConfig.__dataclass_fields__})
    assert int(getattr(cfg, "fsq", 0)) > 0, "不是 FSQ 臂的 ckpt"
    model = SRPhase1LinAttn(cfg).to(dev)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not miss and not unexp, (list(miss)[:5], list(unexp)[:5])
    model.eval()
    pc = model.count_params()
    print(f"[audit] ckpt={args.ckpt}\n[audit] fsq={pc['fsq_levels']} "
          f"bit/token={pc['fsq_bits_per_token']} bit/图={pc['fsq_bits_per_image']} "
          f"| enc {pc['enc_M']}M dec {pc['dec_M']}M", flush=True)

    _, va = build_datasets(args.data_dir, cfg.img_size, args.val_per_class)
    n = min(args.n, len(va))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(va, list(range(n))), batch_size=args.batch_size,
        shuffle=False, drop_last=False, num_workers=args.num_workers,
        pin_memory=False)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(dev)

    modes = [int(x) for x in str(args.modes).split(",") if x.strip()]
    res = {"ckpt": args.ckpt, "n": n, "bits_per_image": pc["fsq_bits_per_image"],
           "bits_per_token": pc["fsq_bits_per_token"], "levels": pc["fsq_levels"],
           "modes": {}}
    codes_s, n_tok = [], 0
    for mode in modes:
        model.fsq.quant_mode = mode
        ps, l1, seen = 0.0, 0.0, 0
        for x, _ in loader:
            x = x.to(dev, torch.float32)
            x01 = (x * std + mean).clamp_(0.0, 1.0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            rec = patches_to_image(out["F_hat"], cfg.img_size, cfg.img_size,
                                   cfg.patch, IMAGENET_MEAN, IMAGENET_STD,
                                   clamp_255=False).reshape(
                x.shape[0], 3, cfg.img_size, cfg.img_size).clamp_(0.0, 1.0)
            ps += float(psnr(rec, x01).sum())
            l1 += float((rec - x01).abs().mean(dim=(1, 2, 3)).sum())
            if mode == 0:                                  # 只审计部署口径的码
                with torch.no_grad():
                    zc, zs = model.encoder(x)
                    zs = model.project_code(zc, zs)[1]
                    codes_s.append(model.fsq.code_index(zs).reshape(-1).cpu())
                    n_tok += zs.shape[0] * zs.shape[1]
            seen += x.shape[0]
        d = max(1, seen)
        res["modes"][str(mode)] = {"n": seen, "psnr": ps / d, "l1_255": l1 / d * 255.0,
                                   "sec": round(time.time() - t0, 1)}
        print(f"[audit] mode={mode} n={seen} PSNR={ps/d:6.3f}dB "
              f"L1={l1/d*255.0:6.3f}", flush=True)

    if codes_s:
        allc = torch.cat(codes_s)
        uniq = int(torch.unique(allc).numel())
        K = int(cfg.num_specials)
        per_pos = [int(torch.unique(allc[i::K]).numel()) for i in range(K)]
        _cnt = torch.unique(allc, return_counts=True)[1].numpy().astype(np.float64)
        _p = _cnt / _cnt.sum()
        res["codes"] = {
            "n_tokens": int(allc.numel()), "n_codes": int(model.fsq.n_codes),
            "unique_codes": uniq, "entropy_bits": float(-(_p * np.log2(_p)).sum()),
            "bits_per_token": model.fsq.bits_per_token,
            "per_position_unique": per_pos,
            "resid_mean": None, "level_hist": None,
        }
        # 残差/档位直方图（一次小 batch 采样即可代表）
        x, _ = next(iter(loader))
        x = x.to(dev, torch.float32)
        with torch.no_grad():
            zc, zs = model.encoder(x)
            zs = model.project_code(zc, zs)[1]
            st = model.fsq.stats(zs)
        res["codes"]["resid_mean"] = st["abs_resid_mean"]
        res["codes"]["resid_max"] = st["abs_resid_max"]
        res["codes"]["sat_frac"] = st["sat_frac"]
        res["codes"]["level_hist"] = st["level_hist"]
        print(f"[audit] 码本: unique={uniq:,}/{model.fsq.n_codes:,} "
              f"熵={res['codes']['entropy_bits']:.2f} bit/token "
              f"(上限 {model.fsq.bits_per_token:.2f}); "
              f"位置 unique min/median/max="
              f"{min(per_pos)}/{int(np.median(per_pos))}/{max(per_pos)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"[audit] -> {args.out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
