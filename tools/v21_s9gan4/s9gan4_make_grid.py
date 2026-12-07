#!/usr/bin/env python
"""s9gan4 视觉对照图: 同一批 8 张 val 图上
   row0 = GT / row1 = s9 baseline (T=4, 即 s9 ckpt 的第 4 步) / row2 = s9gan4 final (T=4)
用 model_v2_1_gan（flat 臂允许 T=4）+ 同一套 patches_to_image 反归一化。
"""
import sys
sys.path.insert(0, "/home/torchvision/build/lib.linux-x86_64-cpython-310")
sys.path.insert(0, "/root/AssocVTC_tok448")

import torch
from torchvision.utils import make_grid, save_image

from model_v2_1_gan import (IMAGENET_MEAN, IMAGENET_STD, LinAttnConfig,
                            SRPhase1LinAttn, patches_to_image)
from data_linattn import build_datasets

DATA = "/root/autodl-tmp/datasets/imagenet100"
BASE = "/root/autodl-tmp/v20_224"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/s9gan4_grid.png"
N = 8


def build(ckpt_path, t_steps="1,2,3,4"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fields = set(LinAttnConfig.__dataclass_fields__)
    kw = {k: v for k, v in ck["cfg"].items() if k in fields}
    kw["dec_steps"] = t_steps
    cfg = LinAttnConfig(**kw)
    m = SRPhase1LinAttn(cfg).to(torch.device("cuda")).eval()
    m.load_state_dict(ck["model"], strict=True)
    return m


def render(m, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        out = m(x)
    yp = out["Y_pix"]                       # (B,T,N,pp)
    rec = patches_to_image(yp[:, -1].float(), 224, 224, 16,
                           IMAGENET_MEAN, IMAGENET_STD, clamp_255=False).clamp(0, 1)
    tgt = patches_to_image(out["target_pix"].float(), 224, 224, 16,
                           IMAGENET_MEAN, IMAGENET_STD, clamp_255=False).clamp(0, 1)
    return rec, tgt


def main():
    _tr, va = build_datasets(DATA, 224, 50)
    imgs, _lbls = [], []
    for i in range(N):
        x, y = va[i]
        imgs.append(x)
    x = torch.stack(imgs, 0).to(torch.device("cuda"))

    m_b = build(f"{BASE}/v21_s9/ckpt_best.pt")
    rec_b, tgt = render(m_b, x)
    del m_b
    torch.cuda.empty_cache()
    m_f = build(f"{BASE}/v21_s9gan4/ckpt_last.pt")
    rec_f, _ = render(m_f, x)

    rows = torch.cat([tgt.cpu(), rec_b.cpu(), rec_f.cpu()], dim=0)
    grid = make_grid(rows, nrow=N, padding=2, value_range=(0, 1))
    save_image(grid, OUT)
    print("[grid] saved", OUT, "shape", tuple(grid.shape),
          "| baseline-vs-final same images")


if __name__ == "__main__":
    main()
