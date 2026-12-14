# v2.1 (2026-12-03) — 由 v2.0 派生，见 CONTRACT_v21.md
"""Fast per-step rFID (in-memory, no PNG dump) — ALIT/FID protocol.

Same feature extractor as tools/eval_rfid.py: official FID InceptionV3 pool3
(2048-d, resize 299, [0,1]→[-1,1]).  Instead of dumping PNG dirs and calling
`calculate_fid_given_paths`, we accumulate the Inception feature mean/covariance
in memory for each decoding step (and for GT) and call pytorch-fid's exact
`calculate_frechet_distance`.  Reconstructions are quantized to the uint8 grid
(round(x*255)/255) to match the PNG path; sole deviation is the 448→299 resize
(F.interpolate vs PIL), which is sub-0.1 FID.

2026-11-23 I2: `--render sdvae` 把每步的图换成**冻结 teacher decoder 渲染**的
`decode(z_hat[:,t])`（需要 ckpt 里 `cfg.z_head=1`）; 其余口径
（uint8 量化 / Inception 特征 / per-step 统计 / JSON 字段）不变。默认 `pixel` ⇒
与提交前逐位一致（含 `--vae_roundtrip` 那一臂）。

2026-11-24 修: `z_hat` 是**未缩放** latent（`MSE(z_hat·s, z_t·s)` 的最优解是
`z_hat = z_t`，`s` 只改损失尺度）⇒ 渲染**不能**再 `/ kd_latent_scale`。
`--kd_latent_scale` 默认改为 1.0（旧 ckpt 仍需显式传 0.18215，但注意那只影响
"训练时 λ 被暗乘 s²"这一历史事实，不影响本脚本渲染）。

GAN 变体（2026-12-05）: 只换模块 import（model_v2_1_gan; token6 flat 允许 T=4）并在日志/JSON 里记录
`pe_type` / `fsq_layout` —— cfg 重建仍按 v2.0 的 dataclass-field 过滤写法
（新 cfg 字段自动带上），评测口径（InceptionV3 pool3 / uint8 量化 / per-step）不变。
"""
import argparse
import json
import os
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

from data_linattn_gan import build_datasets, build_transform   # IN-1K 1000 类      # noqa: E402
from metrics_linattn import psnr                             # noqa: E402
from model_v2_1_gan import (IMAGENET_MEAN, IMAGENET_STD,          # noqa: E402
                        LinAttnConfig, SRPhase1LinAttn,
                        patches_to_image)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data_dir", default="/root/autodl-tmp/datasets/imagenet100")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--val_per_class", type=int, default=50)
    ap.add_argument("--split", default="val", choices=["val", "train"],
                    help="val=确定性 val（默认, 逐位不变）| train=从训练划分抽样"
                         "（每类前 val_per_class 张, 用 val 变换评测, 与 val 同口径）")
    ap.add_argument("--num_images", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--amp", type=int, default=1)
    # P0-d 决策门（2026-11-23）：把重建图塞回 SD-VAE 流形 D(E(recon)) 再算一遍
    # ⇒ 量"latent 路线"的天花板代理（见 doc/2026-11-23/NOTES_kd_vs_alit_code_20261123.md §3-P0-d）。
    # 默认 0 ⇒ 本脚本行为与提交前逐位相同。
    ap.add_argument("--vae_roundtrip", type=int, default=0,
                    help="1=额外评测 D(E(recon)) 这一臂（慢 ~1.6×，建议配 --num_images 2000）")
    ap.add_argument("--teacher_vae", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--teacher_local_only", type=int, default=1)
    # I2 投放路径（2026-11-23）: 出图 = 冻结 teacher decoder 渲染 z_hat。
    # 默认 pixel ⇒ 本脚本与提交前逐位一致（含 --vae_roundtrip 那一臂）。
    ap.add_argument("--render", default="pixel",
                    choices=["pixel", "sdvae", "vq"],
                    help="pixel=自身像素头（默认, 逐位不变）| sdvae=z_hat→teacher.decode(z_hat), "
                         "需 ckpt 里 cfg.z_head=1 | vq=阶段3-CE: 每步 argmax 离散码 → "
                         "图像 tokenizer decoder 解码, 需 ckpt 里 cfg.token_ce=1")
    ap.add_argument("--vq_ckpt", default="/root/autodl-tmp/vq/llamagen_vq16_c2i.pt",
                    help="--render vq 用的图像 tokenizer 权重（LlamaGen VQ-16）")
    ap.add_argument("--vq_codebook_size", type=int, default=16384)
    ap.add_argument("--vq_embed_dim", type=int, default=8)
    ap.add_argument("--kd_latent_scale", type=float, default=1.0,
                    help="**已不再用于渲染**（z_hat 就是未缩放 latent）。默认 1.0; 仅回填进 "
                         "JSON 以便与训练 args 对齐（0.18215 = kd2-#1 的历史值）")
    # 2026-11-30 E2 诊断: 用 token_ce 臂 ckpt 里**保留但未训练**的像素头渲染
    # （cfg.token_ce 置 0 ⇒ 不建 token_head、走像素路径；token_head.* 权重被忽略）
    ap.add_argument("--force_pixel_from_token", type=int, default=0,
                    help="1=允许对 cfg.token_ce=1 的 ckpt 跑 --render pixel"
                         "（像素头权重仍在 ckpt 里, 用于诊断 latent 是否被 CE 训坏）")
    args = ap.parse_args()
    assert args.render in ("pixel", "sdvae", "vq")
    dev = "cuda"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = LinAttnConfig(**{k: v for k, v in ck["cfg"].items()
                           if k in LinAttnConfig.__dataclass_fields__})
    _was_token_ce = int(getattr(cfg, "token_ce", 0)) == 1
    _force_pixel = bool(_was_token_ce and args.render == "pixel")
    if _force_pixel:
        assert args.force_pixel_from_token == 1, \
            "ckpt 是 token_ce 臂: --render pixel 需显式加 --force_pixel_from_token 1"
        cfg.token_ce = 0
        print("[fast] force-pixel: cfg.token_ce 1→0（token_head 不建, 权重忽略; "
              "像素头权重来自 s2 热启动、s3 未训）", flush=True)
    model = SRPhase1LinAttn(cfg).to(dev)
    _sd = ck["model"]
    # ★2026-12-01 FIX: 只有 force-pixel（cfg.token_ce 已置 0、模型无 token_head）时才
    #   摘掉 token_head.*; **--render vq 必须完整载入 token_head**, 否则用随机头预测码
    #   ⇒ 渲染成随机图（实测 rFID 236 / PSNR 10.9 的假结果就是这么来的）。
    if _force_pixel:
        _sd = {k: v for k, v in _sd.items() if not k.startswith("token_head.")}
    _miss, _unexp = model.load_state_dict(_sd, strict=False)
    assert not _miss and not _unexp, \
        f"ckpt 载入不完整 missing={list(_miss)[:8]} unexpected={list(_unexp)[:8]}"
    model.eval()
    if args.render == "sdvae":       # 早失败: 没有潜变量头就没有 z_hat 可渲染
        assert int(getattr(cfg, "z_head", 0)) == 1, \
            "--render sdvae 需要 cfg.z_head=1 的 ckpt（当前 cfg.z_head=" \
            f"{getattr(cfg, 'z_head', 0)}）"
    vq = None
    if args.render == "vq":          # 阶段3-CE: 离散码 → tokenizer decoder 解码
        assert int(getattr(cfg, "token_ce", 0)) == 1, \
            "--render vq 需要 cfg.token_ce=1 的 ckpt（当前 cfg.token_ce=" \
            f"{getattr(cfg, 'token_ce', 0)}）"
        from vq_tokenizer import LlamaGenVQ16
        vq = LlamaGenVQ16(ckpt=str(args.vq_ckpt), device=dev)
        assert int(vq.n_embed) == int(getattr(cfg, "token_vocab",
                                               args.vq_codebook_size)), \
            f"tokenizer 码本 {vq.n_embed} ≠ ckpt cfg.token_vocab " \
            f"{getattr(cfg, 'token_vocab', None)}"
    _mean01 = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(dev)
    _std01 = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(dev)
    recurrent = getattr(model, "recurrent", False)
    T = len(model.decoder.steps) if recurrent else 1
    windows = model.decoder.windows if recurrent else [(0, cfg.num_specials)]
    cum_z = [int(hi) for (lo, hi) in windows]
    # ── 嵌套 FSQ 臂（2026-12-02）: 每步读前 t 组码 ⇒ 码数/比特随步增长 ──
    nested_g = int(getattr(cfg, "fsq_groups", 0))
    per_code_bits, cls_bits = 0.0, 0.0
    codes_cum, bits_cum = [], []
    _flat = int(getattr(cfg, "fsq_flat", 0)) > 0
    if nested_g > 0 and getattr(model, "fsq", None) is not None:
        per_code_bits = float(model.fsq.bits_per_token) / nested_g
        cls_bits = per_code_bits if int(getattr(cfg, "fsq_cls", 1)) else 0.0
        # 每组码循环次数（2026-12-03）: T = G × 循环数, 组号 = t//rep + 1
        _rep = max(1, T // nested_g)
        # ★GAN 变体（2026-12-05）: flat 单步臂每步读满全部码 ⇒ T 不必 = G×循环数（本臂 T=4）
        if not _flat:
            assert T == nested_g * _rep, (T, nested_g)
        if _flat:
            # 单步臂（2026-12-03）: 每步都读满全部 G 组, 步间不新增信息（纯迭代）
            _grp = [nested_g] * T
        else:
            _grp = [min(t // _rep + 1, nested_g) for t in range(T)]
        codes_cum = [gg * int(cfg.num_specials)
                     + (1 if int(getattr(cfg, "fsq_cls", 1)) else 0) for gg in _grp]
        bits_cum = [c * per_code_bits + (0.0 if int(getattr(cfg, "fsq_cls", 1)) else 0.0)
                    for c in codes_cum]
        cum_z = [gg * int(cfg.num_specials) for gg in _grp]
        if _flat:
            print(f"[fast] FSQ 单步臂 flat=1: 每步读满 {nested_g} 组 "
                  f"codes={codes_cum[0]} bits={bits_cum[0]:.1f} 常驻, T={T} 步纯迭代 "
                  f"(步间不新增信息; z_cls {'量化' if cls_bits else '不量化'})", flush=True)
        else:
            print(f"[fast] 嵌套 FSQ: groups={nested_g} 循环×{_rep} 每步+{cfg.num_specials}码 "
                  f"codes={codes_cum} bits={[round(b,1) for b in bits_cum]} "
                  f"(z_cls {'量化' if cls_bits else '不量化'})", flush=True)
    print(f"[fast] ckpt={args.ckpt}\n  recurrent={recurrent} T={T} cum_z_s={cum_z} "
          f"K={cfg.num_specials} zs_dim={getattr(cfg,'zs_dim',0)} "
          f"pe_type={getattr(cfg, 'pe_type', 'n/a')} "
          f"fsq_layout={getattr(cfg, 'fsq_layout', 'n/a')}", flush=True)

    tr_ds, va_ds = build_datasets(args.data_dir, args.img_size, args.val_per_class)
    if args.split == "train":
        # 训练划分抽样（每类前 val_per_class 张, 确定性）; 用 val 变换 ⇒ 与 val 臂
        # 同评测口径, 唯一差别是"图像身份"(train vs val)
        tr_ds.transform = build_transform(args.img_size, False)
        _cnt, _idx = {}, []
        for _i, (_p, _c) in enumerate(tr_ds.items):
            if _cnt.get(_c, 0) < args.val_per_class:
                _idx.append(_i)
                _cnt[_c] = _cnt.get(_c, 0) + 1
        va = torch.utils.data.Subset(tr_ds, _idx)
    else:
        va = va_ds
    if args.num_images > 0:
        va = torch.utils.data.Subset(va, list(range(min(args.num_images, len(va)))))
    dl = torch.utils.data.DataLoader(va, batch_size=args.batch_size, shuffle=False,
                                     drop_last=False, num_workers=args.num_workers,
                                     pin_memory=False)
    print(f"[fast] {args.split} images = {len(va)}", flush=True)

    inc = InceptionV3([3], resize_input=True, normalize_input=True).to(dev).eval()
    for p in inc.parameters():
        p.requires_grad_(False)

    rec_acc = [{"n": 0, "s": np.zeros(D, np.float64),
                "ss": np.zeros((D, D), np.float64)} for _ in range(T)]
    gt_acc = {"n": 0, "s": np.zeros(D, np.float64),
              "ss": np.zeros((D, D), np.float64)}
    psnr_sum = [0.0] * T
    l1_sum = [0.0] * T
    vae = None
    if args.vae_roundtrip or args.render == "sdvae":
        from diffusers import AutoencoderKL     # 惰性 import: pixel 默认路径不碰 diffusers
        vae = AutoencoderKL.from_pretrained(
            args.teacher_vae,
            local_files_only=bool(args.teacher_local_only)).to(dev).eval()
        for p in vae.parameters():
            p.requires_grad_(False)
    if args.vae_roundtrip:
        rt_acc = [{"n": 0, "s": np.zeros(D, np.float64),
                   "ss": np.zeros((D, D), np.float64)} for _ in range(T)]
        rt_psnr, rt_l1 = [0.0] * T, [0.0] * T
        print(f"[fast] P0-d vae_roundtrip=on teacher={args.teacher_vae}", flush=True)
    if args.render == "sdvae":
        print(f"[fast] render=sdvae: 每步图 = teacher.decode(z_hat[:,t])（z_hat 未缩放, "
              f"不除 scale）teacher={args.teacher_vae}", flush=True)
    seen = 0

    with torch.no_grad():
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                out = model(x)
            B = x.shape[0]
            if args.render == "vq":
                # ── 阶段3-CE 投放路径: 每步 argmax 出离散码 → tokenizer 解码 ──
                ids = out["tok_ids"]                     # (B,T,N) long
                tgt01 = (x.float() * _std01 + _mean01).clamp(0.0, 1.0)
                rec01 = None
            else:
                pix = out["Y_pix"].float()
                tgt = out["target_pix"].float()
                if args.render == "sdvae":
                    # ── I2 投放路径: z_hat → 冻结 teacher decoder（像素头不参与）──
                    # ⚠️ 2026-11-24 修: z_hat 是**未缩放** latent（MSE(z_hat·s, z_t·s) 的
                    #    最优解是 z_hat=z_t, s 只改损失尺度）⇒ 直接 decode, 不除 scale
                    #    （除 scale 会把 latent 放大 1/s≈5.5 倍 ⇒ 出图趋近均值图）。
                    zs = out["z_hat"].float()
                    rec01 = torch.stack([
                        ((vae.decode(zs[:, t]).sample.float() + 1.0) * 0.5
                         ).clamp(0.0, 1.0) for t in range(T)], dim=1)
                else:
                    rec01 = patches_to_image(
                        pix.reshape(B * T, cfg.num_patches, -1), cfg.img_size, cfg.img_size,
                        cfg.patch, IMAGENET_MEAN, IMAGENET_STD, clamp_255=False
                    ).reshape(B, T, 3, cfg.img_size, cfg.img_size).clamp(0.0, 1.0)
                tgt01 = patches_to_image(
                    tgt, cfg.img_size, cfg.img_size, cfg.patch,
                    IMAGENET_MEAN, IMAGENET_STD, clamp_255=False
                ).reshape(B, 3, cfg.img_size, cfg.img_size).clamp(0.0, 1.0)
            tgtq = (tgt01 * 255.0).round() / 255.0
            # GT features (once)
            fg = inc(tgtq)[0].flatten(1).float().cpu().numpy().astype(np.float64)
            add_feats(gt_acc, fg)
            for t in range(T):
                if args.render == "vq":
                    rec_t = vq.decode_ids(ids[:, t]).to(dev).float()  # (B,3,H,W) ∈[0,1]
                else:
                    rec_t = rec01[:, t]
                rq_t = (rec_t * 255.0).round() / 255.0
                fr = inc(rq_t)[0].flatten(1).float().cpu().numpy().astype(np.float64)
                add_feats(rec_acc[t], fr)
                ps = psnr(rec_t, tgt01)
                psnr_sum[t] += float(ps.sum())
                l1_sum[t] += float((rec_t - tgt01).abs().mean(dim=(1, 2, 3)).sum())
                if args.vae_roundtrip:
                    with torch.autocast("cuda", enabled=False):
                        z = vae.encode(rec_t.float() * 2.0 - 1.0).latent_dist.mode()
                        y = vae.decode(z).sample
                    r01 = ((y.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                    rq = (r01 * 255.0).round() / 255.0
                    frt = inc(rq)[0].flatten(1).float().cpu().numpy().astype(np.float64)
                    add_feats(rt_acc[t], frt)
                    rt_psnr[t] += float(psnr(r01, tgt01).sum())
                    rt_l1[t] += float((r01 - tgt01).abs().mean(dim=(1, 2, 3)).sum())
            seen += B
            if seen % 640 == 0:
                print(f"[fast] {seen}/{len(va)} …", flush=True)

    assert seen == len(va), (seen, len(va))
    n = seen
    mu_gt, sig_gt = stats(gt_acc)
    per_step = {}
    for t in range(T):
        mu_r, sig_r = stats(rec_acc[t])
        fid = float(calculate_frechet_distance(mu_r, sig_r, mu_gt, sig_gt, eps=1e-6))
        per_step[t + 1] = {
            "step": t + 1,
            "cum_z_s": cum_z[t],
            "values": cum_z[t] * int(getattr(cfg, "zs_dim", 0) or cfg.enc_dim),
            "psnr": psnr_sum[t] / n,
            "l1_255": l1_sum[t] / n * 255.0,
            "rfid": fid,
        }
        if nested_g > 0:
            per_step[t + 1].update({"codes": codes_cum[t],
                                    "bits": round(bits_cum[t], 2)})
        line = (f"[fast] step{t+1} cum_z={cum_z[t]:3d} "
                f"PSNR={psnr_sum[t]/n:.3f} L1_255={l1_sum[t]/n*255:.3f} rFID={fid:.3f}")
        if args.vae_roundtrip:
            mu_t, sig_t = stats(rt_acc[t])
            fidt = float(calculate_frechet_distance(mu_t, sig_t, mu_gt, sig_gt, eps=1e-6))
            per_step[t + 1].update({
                "psnr_vae_rt": rt_psnr[t] / n,
                "l1_255_vae_rt": rt_l1[t] / n * 255.0,
                "rfid_vae_rt": fidt,
            })
            line += (f" | D(E(·)): PSNR={rt_psnr[t]/n:.3f} "
                     f"L1_255={rt_l1[t]/n*255:.3f} rFID={fidt:.3f}")
        print(line, flush=True)

    res = {
        "ckpt": args.ckpt, "tag": args.tag, "split": args.split, "n_images": n,
        "K": cfg.num_specials, "zs_dim": int(getattr(cfg, "zs_dim", 0) or cfg.enc_dim),
        "recurrent": bool(recurrent), "T": T, "cum_z_s": cum_z,
        "img_size": int(cfg.img_size), "patch": int(cfg.patch),
        # v2.1 增量键（旧字段/结构不变）
        "model_ver": ck.get("model_ver"), "pe_type": str(getattr(cfg, "pe_type", "learned")),
        "fsq_layout": str(getattr(cfg, "fsq_layout", "groups48")),
        "rfid_protocol": "FID-InceptionV3 pool3 2048d, resize299, [0,1]->[-1,1], "
                         "uint8-quantized in-memory (pytorch-fid equivalent)",
        "vae_roundtrip": bool(args.vae_roundtrip),
        "teacher_vae": (str(args.teacher_vae) if args.vae_roundtrip else None),
        "per_step": {str(k): v for k, v in per_step.items()},
    }
    if nested_g > 0:
        res["fsq_groups"] = nested_g
        res["codes_cum"] = codes_cum
        res["bits_cum"] = [round(b, 2) for b in bits_cum]
        res["fsq_flat"] = bool(_flat)
    if args.render == "sdvae":
        # 只在 sdvae 臂加这两个键 ⇒ 默认 pixel 臂的 JSON 结构与提交前**逐 key 相同**
        res["render"] = "sdvae"
        res["kd_latent_scale"] = float(args.kd_latent_scale)
        res["teacher_vae"] = str(args.teacher_vae)
    if args.render == "vq":
        # 阶段3-CE 臂: 出图 = tokenizer.decode(argmax(logits)) ⇒ 额外记录 tokenizer 信息
        res["render"] = "vq"
        res["vq_ckpt"] = str(args.vq_ckpt)
        res["vq_vocab"] = int(vq.n_embed)
        res["vq_grid"] = [int(v) for v in vq.grid(int(cfg.img_size))]
        res["token_ce"] = True
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"[fast] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
