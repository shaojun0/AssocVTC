"""计算"对抗梯度/重建梯度"有效比 (share = min(gan_weight, cap/λ_ratio))，
用于 2026-12-09 cap 对账：cap=0.05 中位 0.30×，cap=0.25 中位 0.80×。
在远端跑: python3 - < adv_share.py   (默认读 v21_s24dinod/train_log.jsonl)
"""
import json, statistics as st
p='/root/autodl-tmp/v20_224/v21_s24dinod/train_log.jsonl'
rows=[json.loads(l) for l in open(p) if '"d"' in l]
rows=[r for r in rows if r.get("gan_lam",0)>0 and r.get("lam_ratio") is not None]
print("n(lambda>0)=",len(rows))
for cap in (0.05,0.10,0.25,0.80):
    shares=sorted(min(0.8, cap/max(r["lam_ratio"],1e-9)) for r in rows)
    print("cap=%.2f share med=%.2f p10=%.2f p90=%.2f full(>=0.79)=%.2f"
          % (cap, st.median(shares), shares[int(.1*len(shares))], shares[int(.9*len(shares))],
             sum(1 for s in shares if s>=0.79)/len(shares)))
