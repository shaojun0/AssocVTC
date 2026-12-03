#!/bin/bash
# v2.1 状态汇总（明早/白天一键看进度）: bash v21_status_report.sh
#   输出: night_v21.log 尾部 / chain_v21_status / 每阶段 train log 尾 + eval_val.json /
#         DONE|FAILED 标记 / rFID 结果 / SUMMARY_v21.md
set -u
R=/home/linaro/dsh/v20_work/rsh
ST=/root/autodl-tmp/v20_224
rq(){ local t=$1; shift; timeout "$t" $R "$*" < /dev/null 2>&1; }

echo "================ $(date -Is) v2.1 状态汇总 ================"
echo "── 夜间编排日志（本地）──────────────────────────────────"
tail -20 /home/linaro/dsh/v20_work/night_v21.log 2>/dev/null
echo
echo "── 远端 chain_v21_status ────────────────────────────────"
rq 40 "tail -12 $ST/chain_v21_status 2>/dev/null || echo '(还没起链)'"
echo
echo "── 标记文件 ────────────────────────────────────────────"
rq 40 "for f in $ST/status_s9flat8 $ST/PREFLIGHT_OK_v21 $ST/PREFLIGHT_FAILED_v21 $ST/DONE_v21 $ST/FAILED_v21; do \
  [ -f \$f ] && { echo \"== \$f\"; tail -3 \$f; }; done; \
  [ -f $ST/v21_s2_accum ] && echo \"v21_s2_accum=\$(cat $ST/v21_s2_accum)\"; \
  [ -f $ST/v21_s9_accum ] && echo \"v21_s9_accum=\$(cat $ST/v21_s9_accum)\""
echo
echo "── 各阶段训练进度 ─────────────────────────────────────"
rq 40 "for s in s9flat8 v21_s1 v21_s2 v21_s9 v21_s9_g48; do \
  l=\$(grep -aoE 'step [0-9]+/[0-9]+ ep[0-9]+ .*eta=[0-9.]+h' $ST/\$s.log 2>/dev/null | tail -1); \
  v=\$(grep -aoE '\[val\] .*psnr=[0-9.]+dB' $ST/\$s.log 2>/dev/null | tail -1); \
  c=\$(ls -la --time-style=+%H:%M $ST/\$s/ckpt_best.pt 2>/dev/null | awk '{print \$6}'); \
  echo \"[\$s] \${l:-无日志} | best(psnr@\$c) \${v:-无val}\"; done"
echo
echo "── rFID 结果（eval/*.json 的末步/逐步）──────────────────"
rq 120 "python - <<'PY'
import json, glob, os
for p in sorted(glob.glob('/root/autodl-tmp/v20_224/eval/*_rfid.json')):
    try:
        d = json.load(open(p))
    except Exception as e:
        print(os.path.basename(p), '读取失败', e); continue
    ps = d.get('per_step') or {}
    keys = sorted(ps, key=lambda k: int(k)) if ps else []
    last = ps[keys[-1]] if keys else d
    print(os.path.basename(p), '| T=', d.get('T'), '| last-step:', 
          {k: last.get(k) for k in ('rfid','psnr','l1','bit') if k in last})
PY"
echo
echo "── 方差分解 ────────────────────────────────────────────"
rq 40 "ls -la --time-style=+%H:%M $ST/eval/decomp_*.md $ST/eval/decomp_*.json 2>/dev/null | awk '{print \$6,\$9}'"
echo
echo "── SUMMARY_v21.md（有则显示）────────────────────────────"
rq 40 "cat $ST/eval/SUMMARY_v21.md 2>/dev/null | head -60"
echo "================ 完 ================"
