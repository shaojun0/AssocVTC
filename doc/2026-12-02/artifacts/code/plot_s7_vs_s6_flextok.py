"""s7-repa vs s6-nested vs FlexTok: 比特-质量曲线（2026-12-02）。

输入:
  --json  s7repa 的 fast_rfid JSON（必需）
  --ref   s6nested 的 fast_rfid JSON（可选，画同图与逐档 delta 表）
输出:
  PNG（rFID vs bits / PSNR vs bits，log2 x）
  Markdown 表（每步：码数/比特/rFID/PSNR + s6 对照 + delta）

FlexTok 参考 = arXiv:2502.13967v2 Table 8（d18-d28, IN-1k val, 256², 15.966 bit/token）。
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLEXTOK = {
    1: (4.01, 9.35), 2: (3.09, 10.25), 4: (2.43, 11.51), 8: (1.90, 11.90),
    16: (1.61, 13.05), 32: (1.45, 13.96), 64: (1.37, 14.34), 128: (1.20, 15.90),
    256: (1.08, 17.70),
}
BPT = 15.966


def load(path):
    r = json.load(open(path))
    ps = r["per_step"]
    steps = sorted(ps, key=lambda k: int(k))
    return {
        "bits": [ps[s]["bits"] for s in steps],
        "rfid": [ps[s]["rfid"] for s in steps],
        "psnr": [ps[s]["psnr"] for s in steps],
        "codes": [ps[s].get("codes") for s in steps],
        "l1": [ps[s].get("l1") for s in steps],
        "n": r.get("num_images"),
    }


def interp_ft(bits):
    tok = bits / BPT
    ks = sorted(FLEXTOK)
    lo = max([x for x in ks if x <= tok], default=ks[0])
    hi = min([x for x in ks if x >= tok], default=ks[-1])
    if lo == hi:
        return FLEXTOK[lo][0]
    w = (tok - lo) / (hi - lo)
    return FLEXTOK[lo][0] * (1 - w) + FLEXTOK[hi][0] * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--out_md", default="")
    ap.add_argument("--label", default="s7-repa (REPA DINOv2-L, λ=0.5)")
    ap.add_argument("--ref_label", default="s6-nested (L1 only)")
    args = ap.parse_args()

    a = load(args.json)
    b = load(args.ref) if args.ref else None

    ft_tok = sorted(FLEXTOK)
    ft_bits = [t * BPT for t in ft_tok]
    ft_rfid = [FLEXTOK[t][0] for t in ft_tok]
    ft_psnr = [FLEXTOK[t][1] for t in ft_tok]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax, key, ftys, ylabel, title, logy in (
            (axes[0], "rfid", ft_rfid, "rFID $\\downarrow$",
             "reconstruction FID vs bit budget", True),
            (axes[1], "psnr", ft_psnr, "PSNR (dB) $\\uparrow$",
             "PSNR vs bit budget", False)):
        ax.plot(ft_bits, ftys, "o-", color="#1f77b4", label="FlexTok d18-d28 (paper Tab.8, 256$^2$)")
        if b is not None:
            ax.plot(b["bits"], b[key], "s--", color="#7f7f7f", ms=5, label=args.ref_label)
        ax.plot(a["bits"], a[key], "D-", color="#d62728", ms=5, label=args.label)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("bits / image")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    print(f"[plot] -> {args.out_png}")

    hdr = ("| 步 t | 累计码数 | 比特/图 | rFID | PSNR | L1/255 |"
           + (" s6 rFID | ΔrFID | s6 PSNR | ΔPSNR |" if b is not None else "")
           + " FlexTok 同比特 rFID* |")
    sep = ("|---|---|---|---|---|---|"
           + ("---|---|---|---|---|" if b is not None else "")
           + "---|")
    lines = [hdr, sep]
    rows = []
    for i in range(len(a["bits"])):
        codes = a["codes"][i] if a["codes"][i] is not None else "-"
        l1 = f"{a['l1'][i]:.3f}" if a["l1"][i] is not None else "-"
        row = (f"| {i+1} | {codes} | {a['bits'][i]:.1f} | {a['rfid'][i]:.3f} | "
               f"{a['psnr'][i]:.3f} | {l1}")
        if b is not None and i < len(b["bits"]):
            dr = a["rfid"][i] - b["rfid"][i]
            dp = a["psnr"][i] - b["psnr"][i]
            row += (f" | {b['rfid'][i]:.3f} | {dr:+.3f} | {b['psnr'][i]:.3f} | {dp:+.3f}")
        row += f" | {interp_ft(a['bits'][i]):.2f} |"
        lines.append(row)
        rows.append((a["rfid"][i], b["rfid"][i] if b else None,
                     a["psnr"][i], b["psnr"][i] if b else None))
    md = "\n".join(lines)
    print(md)
    if b is not None:
        r7, r6 = a["rfid"], b["rfid"]
        print(f"\n[summary] step1 rFID {r7[0]:.3f} (s6 {r6[0]:.3f}, {r6[0]/r7[0]:.2f}x better)")
        print(f"[summary] step8 rFID {r7[-1]:.3f} (s6 {r6[-1]:.3f}, {r6[-1]/r7[-1]:.2f}x better)")
        print(f"[summary] step8 PSNR {a['psnr'][-1]:.3f} (s6 {b['psnr'][-1]:.3f}, "
              f"{a['psnr'][-1]-b['psnr'][-1]:+.3f} dB)")
        print(f"[summary] rFID ratio vs FlexTok@step8: ours {r7[-1]:.2f} / 1.08 = {r7[-1]/1.08:.1f}x")
        print(f"[summary] PSNR gap vs FlexTok@step8: {a['psnr'][-1]-17.70:+.2f} dB")
    if args.out_md:
        open(args.out_md, "w").write(md + "\n")
        print(f"[plot] -> {args.out_md}")


if __name__ == "__main__":
    main()
