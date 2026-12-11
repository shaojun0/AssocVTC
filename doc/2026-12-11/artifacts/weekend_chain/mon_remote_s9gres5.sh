#!/bin/bash
# 远端一行式健康快照 — 周末 chain（s9gres5a/5b/...，截止 2026-12-14 09:00）
cd /root/autodl-tmp/v20_224 || exit 1
NOW=$(date +%s)
echo "TS=$(date +%H:%M:%S)  DISK=$(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"
echo "BEST=$(cat chain/best.txt 2>/dev/null)  CURRENT=$(cat chain/current_tag 2>/dev/null)"
[ -f chain/chain_failed ] && echo "CHAIN_FAILED=$(cat chain/chain_failed)"
[ -f DONE_chain ] && echo STATE=DONE_chain
tail -3 chain/chain.log 2>/dev/null | cut -c1-190
TAG=$(cat chain/current_tag 2>/dev/null)
if [ -n "${TAG:-}" ] && [ -d "v21_$TAG" ]; then
  for f in DONE_$TAG FAILED_$TAG; do [ -f "$f" ] && echo "STATE=$f"; done
  echo "STATUS: $(tail -2 status_$TAG 2>/dev/null | tr '\n' ' | ')"
  AGE=$(( (NOW - $(stat -c %Y v21_$TAG/train_log.jsonl 2>/dev/null || echo $NOW)) / 60 ))
  echo "TRAIN_LOG_AGE_MIN=$AGE"
  tail -1 v21_$TAG/train_log.jsonl 2>/dev/null | cut -c1-300
  AGE2=$(( (NOW - $(stat -c %Y v21_$TAG/final_eval.log 2>/dev/null || echo $NOW)) / 60 ))
  [ -f v21_$TAG/final_eval.log ] && echo "EVAL_LOG_AGE_MIN=$AGE2"
  python3 - "v21_$TAG/train_log.jsonl" <<'PY' 2>/dev/null
import json,sys,statistics as st
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows=[r for r in rows if 'step' in r and 'lr' in r]
sel=rows[-150:]
print("PROG: step=%d lr=%.2e last_step_lr=%.2e"%(sel[-1]['step'],sel[-1]['lr'],sel[-1]['lr']))
d=[r for r in sel if 'd' in r]
if d:
    print("D: n=%d d_loss=%.3f d_real=%+.2f d_fake=%+.2f acc_r=%.2f acc_f=%.2f"%(len(d),
        st.mean(r['d']['d_loss'] for r in d),st.mean(r['d']['d_real'] for r in d),
        st.mean(r['d']['d_fake'] for r in d),st.mean(r['d']['acc_real'] for r in d),
        st.mean(r['d']['acc_fake'] for r in d)))
lam=[r.get('gan_lam',0) for r in sel]
print("LAM: mean=%.4f max=%.3f cap=%d  init_epoch_skip=%s"%(st.mean(lam),max(lam),
    sum(1 for r in sel if r.get('gan_lam',0)>=0.2499), max(r.get('skipped',0) for r in rows)))
PY
fi
echo "EVAL_JSONS:"; ls chain/eval_*.json 2>/dev/null | tail -4
