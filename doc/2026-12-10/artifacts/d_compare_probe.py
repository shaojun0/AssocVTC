"""D 变体「饱和速度 / 梯度存活」对比 (CPU)。用于选 8h 臂的 D 配置。

用法: DCOMPARE_IMAGES=<含类别子目录的图片根> [DCOMPARE_PATCHGAN_DIR=<含 patchgan.py 的目录>] \
      python3 d_compare_probe.py [NSTEP]
"""
import glob, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import numpy as np

sys.path.insert(0, os.environ.get("DCOMPARE_PATCHGAN_DIR", "/root/AssocVTC_tok448"))
import patchgan as P

torch.manual_seed(0)
NSTEP = int(sys.argv[1]) if len(sys.argv) > 1 else 400
IMAGES = os.environ.get("DCOMPARE_IMAGES", "/root/autodl-tmp/datasets/imagenet1k_256/val")
fs = sorted(glob.glob(os.path.join(IMAGES, "*", "*")))[:8]
real = torch.stack([torch.from_numpy(np.asarray(
    Image.open(f).convert("RGB").resize((224, 224), Image.BICUBIC))).float()
    .permute(2, 0, 1) / 255.0 for f in fs])
fake = (F.interpolate(F.avg_pool2d(real, 4), size=(224, 224), mode="bicubic",
                      align_corners=False) + 0.03 * torch.randn_like(real)).clamp(0, 1)
print(f"[data] {real.shape}  (真图 [0,1]; 假图=糊+噪声代理)")

CFGS = [("patch/hinge", dict(variant="patch")),
        ("global/hinge", dict(variant="global")),
        ("res/hinge", dict(variant="res")),
        ("res/logistic", dict(variant="res", loss_type="logistic")),
        ("res/logistic+R1", dict(variant="res", loss_type="logistic",
                                 r1_gamma=10.0, r1_every=16))]

for name, kw in CFGS:
    torch.manual_seed(1)
    t = P.PatchGANTrainer(ndf=64, n_layers=3, lr=5e-5, device="cpu", **kw)
    D, opt = t.D, t.opt
    t0 = time.time()
    ckpts = [50, 100, 200, NSTEP]
    print("=" * 96); print(f"{name}  params={t.n_params/1e6:.2f}M loss={t.loss_type}")
    for it in range(1, NSTEP + 1):
        st = t.update_d(real, fake, step=it)
        if it in ckpts:
            with torch.no_grad():
                pr, pf = D(real), D(fake)
            if t.loss_type == "hinge":
                alive = float(((pr < 1).float().mean() + (pf > -1).float().mean()) / 2)
            else:
                # logistic: 等价「D 是否还有梯度」= mean σ(-|D|) 量级
                alive = float(((torch.sigmoid(-pr) + torch.sigmoid(pf)) / 2).mean())
            gn = sum(float(p.grad.norm() ** 2) for p in D.parameters()
                     if p.grad is not None) ** 0.5
            xin = fake.clone().requires_grad_(True)
            D(xin).mean().backward()
            dx = float(xin.grad.abs().mean())
            D.zero_grad(set_to_none=True)
            print(f"  step {it:4d}: d_real={float(pr.mean()):+7.3f} d_fake={float(pf.mean()):+7.3f} "
                  f"d_loss={st['d_loss']:.4f}  梯度存活={alive:.3f}  |∂L_D/∂θ|={gn:.3e}  "
                  f"|∂D/∂x|={dx:.2e}")
    print(f"  [{name}] {NSTEP} 步 {time.time()-t0:.0f}s")
