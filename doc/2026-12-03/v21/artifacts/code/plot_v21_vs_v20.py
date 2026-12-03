#!/usr/bin/env python3
"""v2.1 vs v2.0 位置编码/布局 对比图（2026-12-03 夜起，第二天用）。

对比对象（同 4,103.2 bit/图、同 8 步信息调度 = 每步给满的纯迭代）:
  · s9-flat8（v2.0, learned PE + 33 行 memory）
  · v21_s9   （v2.1, 2D RoPE + (256,6) token6 = 257 行 memory）
  · v21_s9_g48（v2.1, 2D RoPE + groups48 = 33 行 memory）← 分离"布局 vs PE"的对照臂
另附同码率历史臂 s6（嵌套 8 步）/ s8（嵌套 16 步）作参照。

图:
  A) rFID vs 迭代步 t
  B) PSNR vs 迭代步 t
  C) 末步横向柱状（rFID/PSNR）
  D) 相对第 1 步的 rFID 改善（"迭代本身带来多少"）

用法:
  python3 plot_v21_vs_v20.py --s9_v20 ... --s9_v21 ... [--s9_v21_g48 ...] \
      [--s6 ...] [--s8 ...] --out_png ... --out_md ...
缺失文件自动跳过（只画给出的部分）。
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(p):
    with open(p) as f:
        return json.load(f)


def series(d):
    ps = d["per_step"]
    ks = sorted(ps, key=lambda k: int(k))
    return ([int(k) for k in ks],
            [ps[k]["rfid"] for k in ks],
            [ps[k]["psnr"] for k in ks])


def maybe(p):
    if p and os.path.exists(p):
        return load(p)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s9_v20", default="")
    ap.add_argument("--s9_v21", default="")
    ap.add_argument("--s9_v21_g48", default="")
    ap.add_argument("--s6", default="")
    ap.add_argument("--s8", default="")
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    arms = []                     # (label, color, marker, data)
    if maybe(args.s6) is not None:
        arms.append(("s6 nested8 (33->257 codes)", "#2b6cb0", "o", load(args.s6)))
    if maybe(args.s8) is not None:
        arms.append(("s8 nested16 (2nd visit/group)", "#dd6b20", "s", load(args.s8)))
    if maybe(args.s9_v20) is not None:
        arms.append(("s9-flat8 v2.0: learned PE, 33 rows", "#718096", "D",
                     load(args.s9_v20)))
    if maybe(args.s9_v21_g48) is not None:
        arms.append(("v21_s9_g48: RoPE, groups48, 33 rows", "#38a169", "P",
                     load(args.s9_v21_g48)))
    if maybe(args.s9_v21) is not None:
        arms.append(("v21_s9: RoPE, (256,6) 257 rows", "#c53030", "^",
                     load(args.s9_v21)))
    if not arms:
        raise SystemExit("没有任何输入文件存在，无法画图")

    fig, ax = plt.subplots(2, 2, figsize=(15.5, 10.5))

    a = ax[0, 0]
    for lab, c, m, d in arms:
        t, r, _ = series(d)
        a.plot(t, r, m + "-", color=c, lw=2.2 if "v21_s9:" in lab else 1.6,
               label=f"{lab}  final {r[-1]:.2f}")
    a.set_xlabel("iteration step t")
    a.set_ylabel("rFID lower is better (InceptionV3 pool3, n=5000)")
    a.set_title("A) rFID vs iteration step (same 4,103.2 bit/img)")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

    b = ax[0, 1]
    for lab, c, m, d in arms:
        t, _, p = series(d)
        b.plot(t, p, m + "-", color=c, lw=2.2 if "v21_s9:" in lab else 1.6,
               label=f"{lab}  final {p[-1]:.2f} dB")
    b.set_xlabel("iteration step t")
    b.set_ylabel("PSNR ↑ (dB)")
    b.set_title("B) PSNR vs iteration step")
    b.grid(alpha=0.3)
    b.legend(fontsize=8)

    c = ax[1, 0]
    labs = [lab.split(":")[0].replace("s9-flat8 v2.0", "s9-flat8\nv2.0")
            .replace("(256,6) 257 rows", "(256,6)\n257 rows")
            .replace("groups48, 33 rows", "groups48\n33 rows") for lab, _, _, _ in arms]
    rf = [series(d)[1][-1] for _, _, _, d in arms]
    ps = [series(d)[2][-1] for _, _, _, d in arms]
    xs = np.arange(len(arms))
    c.bar(xs - 0.2, rf, width=0.38, color="#c53030", alpha=0.85, label="rFID ↓")
    c2 = c.twinx()
    c2.bar(xs + 0.2, ps, width=0.38, color="#2b6cb0", alpha=0.85, label="PSNR ↑")
    c.set_xticks(xs)
    c.set_xticklabels(labs, fontsize=8)
    c.set_ylabel("rFID (lower better)")
    c2.set_ylabel("PSNR higher better (dB)")
    c.set_title("C) final step (same-bit arms)")
    for i, (v1, v2) in enumerate(zip(rf, ps)):
        c.text(i - 0.2, v1 + 0.5, f"{v1:.2f}", ha="center", fontsize=8)
        c2.text(i + 0.2, v2 + 0.1, f"{v2:.2f}", ha="center", fontsize=8)
    c.grid(alpha=0.2, axis="y")

    d = ax[1, 1]
    for lab, cc, m, dd in arms:
        t, r, _ = series(dd)
        d.plot(t, [x - r[0] for x in r], m + "-", color=cc,
               lw=2.2 if "v21_s9:" in lab else 1.6,
               label=f"{lab}  Δfinal {r[-1]-r[0]:+.2f}")
    d.axhline(0, color="k", lw=0.8)
    d.set_xlabel("iteration step t")
    d.set_ylabel("rFID(t) - rFID(t=1), lower better")
    d.set_title("D) gain from iteration alone (info fixed)")
    d.grid(alpha=0.3)
    d.legend(fontsize=8)

    fig.suptitle("v2.1 (2D RoPE extrapolatable PE) vs v2.0 (learned PE); (256,6) row layout",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)
    print("[plot] saved", args.out_png)

    rows = ["| arm | T | final rFID (lower better) | final PSNR (dB) | dRFID vs t=1 |", "|---|---|---|---|---|"]
    for lab, _, _, dd in arms:
        t, r, p = series(dd)
        rows.append(f"| {lab} | {len(t)} | {r[-1]:.3f} | {p[-1]:.3f} | {r[-1]-r[0]:+.3f} |")
    md = "\n".join(rows) + "\n"
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("# v2.1 vs v2.0: positional encoding / FSQ layout comparison (auto)\n\n" + md)
        f.write(f"\n![fig]({os.path.basename(args.out_png)})\n")
    print("[plot] saved", args.out_md)


if __name__ == "__main__":
    main()
