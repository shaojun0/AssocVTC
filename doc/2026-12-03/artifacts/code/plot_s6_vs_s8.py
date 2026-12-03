"""s6-nested (T=8) vs s8-nested16 (T=16, 每组 32 码循环 2 次) 对比图（2026-12-03）。

输入: 两个 fast_rfid.py JSON（--render pixel, n=5000）:
  s6: T=8,  码 33..257（8 个点）
  s8: T=16, 码 33,33,65,65,...,257,257（16 个点, 每组码第 2 次 = refinement 后）
输出: 4 面板 PNG（rFID/PSNR vs #codes; rFID/PSNR vs step index）+ markdown 表。
FlexTok 参考: arXiv:2502.13967v2 Table 8（256², IN-1k）; 每个 token = 6 维 64,000 码
⇒ 15.966 bit/token, 与我们每个 FSQ 码 bit 宽度相同 ⇒ 可直接按 token 数对齐。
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
BPC = 15.966


def load(path):
    r = json.load(open(path))
    ps = r["per_step"]
    steps = sorted(ps, key=lambda k: int(k))
    return {
        "T": int(r.get("T", len(steps))),
        "steps": steps,
        "codes": [ps[s].get("codes", s) for s in steps],
        "bits": [ps[s].get("bits", ps[s].get("codes", 0) * BPC) for s in steps],
        "rfid": [ps[s]["rfid"] for s in steps],
        "psnr": [ps[s]["psnr"] for s in steps],
        "raw": r,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s6", required=True)
    ap.add_argument("--s8", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--out_md", default="")
    ap.add_argument("--flex", type=int, default=1)
    args = ap.parse_args()

    s6, s8 = load(args.s6), load(args.s8)
    G = len(s6["steps"])
    ft_tok = sorted(FLEXTOK)
    ft_bits = [t * BPC for t in ft_tok]
    ft_rfid = [FLEXTOK[t][0] for t in ft_tok]
    ft_psnr = [FLEXTOK[t][1] for t in ft_tok]

    # s8 的两个访问: 奇数步 = 第 1 次, 偶数步 = 第 2 次（1-based step 索引）
    s8_first = [i for i in range(len(s8["steps"])) if i % 2 == 0]
    s8_second = [i for i in range(len(s8["steps"])) if i % 2 == 1]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    ax = axes[0][0]
    if args.flex:
        ax.plot(ft_bits, ft_rfid, "o--", color="#1f77b4", ms=4,
                label="FlexTok d18-d28 (paper Tab.8)")
    ax.plot(s6["bits"], s6["rfid"], "s-", color="#d62728", label="s6 T=8 (1 visit/code group)")
    ax.plot([s8["bits"][i] for i in s8_first], [s8["rfid"][i] for i in s8_first],
            "^:", color="#ff7f0e", label="s8 T=16 first visit (step 2i-1)")
    ax.plot([s8["bits"][i] for i in s8_second],
            [s8["rfid"][i] for i in s8_second], "v-", color="#9467bd",
            label="s8 T=16 second visit (step 2i, refinement)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("bits / image (≈ #FSQ codes × 15.966)")
    ax.set_ylabel("rFID ↓ (log)")
    ax.set_title("reconstruction FID vs bit budget")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[0][1]
    if args.flex:
        ax.plot(ft_bits, ft_psnr, "o--", color="#1f77b4", ms=4, label="FlexTok (Tab.8)")
    ax.plot(s6["bits"], s6["psnr"], "s-", color="#d62728", label="s6 T=8")
    ax.plot([s8["bits"][i] for i in s8_second],
            [s8["psnr"][i] for i in s8_second], "v-", color="#9467bd",
            label="s8 T=16 (second visit)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("bits / image")
    ax.set_ylabel("PSNR (dB) ↑")
    ax.set_title("PSNR vs bit budget")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[1][0]
    gx = list(range(1, G + 1))
    ax.plot(gx, s6["rfid"], "s-", color="#d62728", label="s6 T=8 (1 visit/group)")
    ax.plot([g - 0.15 for g in gx], [s8["rfid"][i] for i in s8_first],
            "^:", color="#ff7f0e", label="s8 first visit")
    ax.plot([g + 0.15 for g in gx], [s8["rfid"][i] for i in s8_second],
            "v-", color="#9467bd", label="s8 second visit (refinement)")
    ax.set_xlabel("code groups consumed g (= 32·g codes)")
    ax.set_ylabel("rFID ↓ (log)")
    ax.set_yscale("log")
    ax.set_title("rFID at same code count: effect of 2nd visit")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1][1]
    ax.plot(gx, s6["psnr"], "s-", color="#d62728", label="s6 T=8")
    ax.plot([g - 0.15 for g in gx], [s8["psnr"][i] for i in s8_first],
            "^:", color="#ff7f0e", label="s8 first visit")
    ax.plot([g + 0.15 for g in gx], [s8["psnr"][i] for i in s8_second],
            "v-", color="#9467bd", label="s8 second visit")
    ax.set_xlabel("code groups consumed g (= 32·g codes)")
    ax.set_ylabel("PSNR (dB) ↑")
    ax.set_title("PSNR at same code count: effect of 2nd visit")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    print(f"[plot] -> {args.out_png}")

    # ── markdown 表 ──
    L = ["| 组 g | 码数 | 比特/图 | s6 T=8 rFID | s6 PSNR | "
         "s8 第2i-1步 rFID | s8 第2i步 rFID | s8 第2i步 PSNR |",
         "|---|---|---|---|---|---|---|---|"]
    for g in range(G):
        i1, i2 = s8_first[g], s8_second[g]
        L.append(f"| {g+1} | {s6['codes'][g]} | {s6['bits'][g]:.1f} | "
                 f"{s6['rfid'][g]:.3f} | {s6['psnr'][g]:.3f} | "
                 f"{s8['rfid'][i1]:.3f} | {s8['rfid'][i2]:.3f} | "
                 f"{s8['psnr'][i2]:.3f} |")
    # 末步汇总
    d_rf = s8["rfid"][-1] - s6["rfid"][-1]
    d_ps = s8["psnr"][-1] - s6["psnr"][-1]
    L.append(f"| **末步** | {s6['codes'][-1]} | {s6['bits'][-1]:.1f} | "
             f"{s6['rfid'][-1]:.3f} | {s6['psnr'][-1]:.3f} | "
             f"{s8['rfid'][-2]:.3f} | {s8['rfid'][-1]:.3f} | {s8['psnr'][-1]:.3f} |")
    L.append("")
    L.append(f"末步: rFID {s6['rfid'][-1]:.3f} → {s8['rfid'][-1]:.3f} "
             f"({d_rf:+.3f}, {d_rf / s6['rfid'][-1] * 100:+.1f}%); "
             f"PSNR {s6['psnr'][-1]:.3f} → {s8['psnr'][-1]:.3f} dB ({d_ps:+.3f} dB)")
    # 同一码数下, 第 2 次 vs 第 1 次 的增益
    L.append(f"第 2 次 vs 第 1 次同前缀: 末组 rFID "
             f"{s8['rfid'][-2]:.3f} → {s8['rfid'][-1]:.3f}, PSNR "
             f"{s8['psnr'][-2]:.3f} → {s8['psnr'][-1]:.3f}")
    md = "\n".join(L)
    print(md)
    if args.out_md:
        open(args.out_md, "w").write(md + "\n")
        print(f"[plot] -> {args.out_md}")


if __name__ == "__main__":
    main()
