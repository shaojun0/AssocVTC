"""s6-nested vs FlexTok: 比特-质量曲线对比（2026-12-02）。

输入: fast_rfid.py 的 JSON（--render pixel, T=8 nested FSQ, n=5000）
输出: PNG（rFID vs bits / PSNR vs bits）+ markdown 表

FlexTok 参考数值来自论文 arXiv:2502.13967v2 Table 8
（FlexTok d18-d28, ImageNet-1k val, 256×256, 64,000 码词表 ⇒ 15.966 bit/token）:
    #tokens:  1    2    4    8    16   32    64    128   256
    rFID  :  4.01 3.09 2.43 1.90 1.61 1.45  1.37  1.20  1.08
    PSNR  :  9.35 10.25 11.51 11.90 13.05 13.96 14.34 15.90 17.70
注意: FlexTok 是 256², 我们是 224²; 其 rFID 用 ImageNet-1k val 全量, 我们用 5,000 张确定性 val。
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLEXTOK = {  # tokens: (rFID, PSNR)
    1: (4.01, 9.35), 2: (3.09, 10.25), 4: (2.43, 11.51), 8: (1.90, 11.90),
    16: (1.61, 13.05), 32: (1.45, 13.96), 64: (1.37, 14.34), 128: (1.20, 15.90),
    256: (1.08, 17.70),
}
BPT = 15.966   # bit/token（64,000 码）
PATCH_MEAN_RFID = 280.523   # s4 报告同口径 patch-mean 基线


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--out_md", default="")
    ap.add_argument("--patch_mean", type=float, default=PATCH_MEAN_RFID)
    args = ap.parse_args()

    r = json.load(open(args.json))
    ps = r["per_step"]
    steps = sorted(ps, key=lambda k: int(k))
    ours_bits = [ps[s]["bits"] for s in steps]
    ours_rfid = [ps[s]["rfid"] for s in steps]
    ours_psnr = [ps[s]["psnr"] for s in steps]

    ft_tok = sorted(FLEXTOK)
    ft_bits = [t * BPT for t in ft_tok]
    ft_rfid = [FLEXTOK[t][0] for t in ft_tok]
    ft_psnr = [FLEXTOK[t][1] for t in ft_tok]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, ys, ftys, ylabel, title in (
            (axes[0], ours_rfid, ft_rfid, "rFID $\\downarrow$", "reconstruction FID vs bit budget"),
            (axes[1], ours_psnr, ft_psnr, "PSNR (dB) $\\uparrow$", "PSNR vs bit budget")):
        ax.plot(ft_bits, ftys, "o-", color="#1f77b4", label="FlexTok d18-d28 (paper Tab.8, 256^2)")
        ax.plot(ours_bits, ys, "s-", color="#d62728", label="ours s6-nested (224^2, L1 decoder)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits / image")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].axhline(args.patch_mean, ls="--", color="gray", lw=1,
                    label="patch-mean baseline")
    axes[0].legend(fontsize=8)
    if ours_rfid and max(ours_rfid) / max(ft_rfid) > 5:
        axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    print(f"[plot] -> {args.out_png}")

    # markdown 表
    lines = ["| 步 | 码数 | 比特/图 | rFID | PSNR | FlexTok 同比特 rFID* |",
             "|---|---|---|---|---|---|"]
    for k, s in enumerate(steps):
        t = k + 1
        bits = ps[s]["bits"]
        # FlexTok 在 bits/15.966 tokens 处线性插值
        tok = bits / BPT
        lo = max([x for x in ft_tok if x <= tok], default=ft_tok[0])
        hi = min([x for x in ft_tok if x >= tok], default=ft_tok[-1])
        if lo == hi:
            ft = FLEXTOK[lo][0]
        else:
            w = (tok - lo) / (hi - lo)
            ft = FLEXTOK[lo][0] * (1 - w) + FLEXTOK[hi][0] * w
        lines.append(f"| {t} | {ps[s].get('codes', '-')} | {bits:.1f} | "
                     f"{ps[s]['rfid']:.3f} | {ps[s]['psnr']:.3f} | {ft:.2f} |")
    md = "\n".join(lines)
    print(md)
    if args.out_md:
        open(args.out_md, "w").write(md + "\n")
        print(f"[plot] -> {args.out_md}")


if __name__ == "__main__":
    main()
