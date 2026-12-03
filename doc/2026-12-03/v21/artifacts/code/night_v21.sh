#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# 夜间总编排 v2.1（2026-12-03 19:30 起）—— 替代 v2.0 的 night_chain.sh
#
# 用户 19:11 指令: 编码器+解码器都换可外推位置编码; s9bidir 采用 (256,6);
#   代码作为 model_v2_1.py 提交, 明天审核。
#
#   1) 等旧架构 s9-flat8 训练结束（status_s9flat8 出现 rc=0）
#   2) 逐迭代 rFID（8 档, n=5000）→ $ST/eval/s9flat8_rfid.json   （v2.0 代码, 不变）
#   3) 方差分解 s2/s6/s9（GPU0）→ $ST/eval/decomp_{s2,s6,s9}.{json,md} （v2.0 代码）
#   4) 远端 preflight_v21.sh（v2.1 独立文件不换 canonical; 三段 20 步 smoke
#      s1 T=1 / s2 T=16 热启动 / s9 T=8 token6 flat）
#   5) 通过则后台启 v20_224_chain_v21.sh：
#      v21_s1(45ep, T=1) → v21_s2(6ep, T=16) → v21_s9(3ep, (256,6) T=8)
#      → 三档 rFID(fast_rfid_1.py) → SUMMARY_v21.md
#   6) 之后每 15 min 记一行进度, 直到 DONE_v21 / FAILED_v21
#
# 与 v2.0 夜间链的唯一差别: 第 4/5 步换成 v2.1 的 preflight/chain（v2.1 不覆盖
#   canonical 文件, 旧 v2.0 ckpt/脚本原样保留 ⇒ 随时可回滚）。
# ═══════════════════════════════════════════════════════════════════════════════
set -u
R=/home/linaro/dsh/v20_work/rsh
ST=/root/autodl-tmp/v20_224
LOG=/home/linaro/dsh/v20_work/night_v21.log
say(){ echo "[night-v21 $(date -Is)] $*" | tee -a "$LOG"; }
fail(){ say "FAILED: $*"; echo "$(date -Is) $*" >> "$LOG"; exit 1; }
rq(){ local t=$1; shift; timeout "$t" $R "$*" < /dev/null 2>&1; }
rqr(){ local t=$1; shift; local out=""; for i in 1 2 3 4; do out=$(rq "$t" "$*"); [ -n "$out" ] && { printf '%s' "$out"; return 0; }; sleep 15; done; printf '%s' "$out"; return 1; }

: >> "$LOG"
say "night-v21 orchestrator start (pid $$)"

# ── 1) 等旧 s9 训练结束 ─────────────────────────────────────────────────────
RC=""
for i in $(seq 1 300); do
  # ★只认 wrapper 的**终局行** `[s9flat8] rc=...`; 中间重试行 "attempt N rc=..." 不算
  #   （旧 v2.0 编排用任意 rc= 会被中间重试行骗到, 2026-12-03 已踩过一次）
  RC=$(rqr 40 "grep -aE '^\\[s9flat8\\] rc=' $ST/status_s9flat8 2>/dev/null | tail -1 | grep -oE 'rc=[0-9]+'" | tail -1)
  [ -n "$RC" ] && break
  say "waiting: old s9-flat8 training (${i}min)"
  sleep 60
done
[ -n "$RC" ] || fail "等 s9flat8 训练超时(5h)"
say "old s9-flat8 training finished: $RC"
[ "$RC" = "rc=0" ] || fail "s9flat8 training $RC（看 $ST/s9flat8.log tail）"
[ -n "$(rqr 40 "ls $ST/s9flat8/ckpt_best.pt 2>/dev/null")" ] || fail "缺 s9flat8/ckpt_best.pt"
say "s9flat8 best: $(rq 40 "head -c 400 $ST/s9flat8/eval_val.json 2>/dev/null")"

# ── 2) 逐迭代 rFID（8 档, v2.0 代码）────────────────────────────────────────
say "fast_rfid s9flat8 (8 档) start"
rq 2400 "cd /root/AssocVTC_tok448 && export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310 PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 SDPA_BACKEND=math && MUSA_VISIBLE_DEVICES=0 python fast_rfid.py --ckpt $ST/s9flat8/ckpt_best.pt --out $ST/eval/s9flat8_rfid.json --tag s9flat8_full --img_size 224 --batch_size 64 --amp 1 --val_per_class 50 > $ST/eval/s9flat8_rfid.log 2>&1; echo RFID_RC=\$?" > /dev/null
[ -n "$(rqr 40 "ls $ST/eval/s9flat8_rfid.json 2>/dev/null")" ] || fail "缺 s9flat8_rfid.json（看 $ST/eval/s9flat8_rfid.log）"
say "s9flat8 rFID done: $(rqr 60 "grep -aE '^\[rfid\]' $ST/eval/s9flat8_rfid.log 2>/dev/null | tail -3")"

# ── 3) 方差分解 s2/s6/s9（GPU0, v2.0 代码）─────────────────────────────────
say "variance decomposition start (s2/s6/s9)"
for pair in "s2 s2/ckpt_best.pt s2_639kbit" "s6 s6nested/ckpt_best.pt s6_4103bit" "s9 s9flat8/ckpt_best.pt s9_4103bit"; do
  set -- $pair; tag=$1; ck=$2; tg=$3
  say "decomp $tag ..."
  rq 2400 "cd /root/AssocVTC_tok448 && export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310 PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 SDPA_BACKEND=math && MUSA_VISIBLE_DEVICES=0 python variance_gap_decomp.py --ckpt $ST/$ck --tag $tg --n_images 5000 --out_json $ST/eval/decomp_$tag.json --out_md $ST/eval/decomp_$tag.md > $ST/eval/decomp_$tag.log 2>&1; echo DECOMP_RC=\$?" > /dev/null
  if [ -n "$(rqr 40 "ls $ST/eval/decomp_$tag.json 2>/dev/null")" ]; then
    say "decomp $tag OK"
  else
    say "⚠ decomp $tag 失败（不阻塞后续链, 看 $ST/eval/decomp_$tag.log）"
  fi
done

# ── 4) v2.1 preflight（独立文件名, 不换 canonical; 三段 20 步 smoke）────────
say "v2.1 preflight start"
rq 3600 "bash /root/autodl-tmp/preflight_v21.sh" | tail -40 | tee -a "$LOG"
if [ -z "$(rqr 40 "ls $ST/PREFLIGHT_OK_v21 2>/dev/null")" ]; then
  say "preflight 失败：$(rqr 40 "cat $ST/PREFLIGHT_FAILED_v21 2>/dev/null")"
  say "preflight 日志尾部："
  rq 60 "tail -60 $ST/preflight_v21.log" | tail -60 | tee -a "$LOG"
  fail "v2.1 preflight 未通过 ⇒ 不启链（旧 s9 结果与 decomp 已出, 见 $ST/eval/）"
fi
say "preflight PASS: $(rqr 60 "grep -aE 'PREFLIGHT PASS|smoke PASS' $ST/preflight_v21.log | tail -5")"

# ── 5) 启 v2.1 三阶段链 ─────────────────────────────────────────────────────
say "launch chain_v21"
rq 120 "cd /root/AssocVTC_tok448 && setsid nohup bash /root/autodl-tmp/v20_224_chain_v21.sh > $ST/chain_v21.out 2>&1 < /dev/null & sleep 3; echo LAUNCHED"
sleep 60
say "chain head: $(rq 60 "tail -3 $ST/chain_v21_status 2>/dev/null")"
[ -n "$(rqr 40 "cat $ST/chain_v21_status 2>/dev/null")" ] || fail "链没起来（看 $ST/chain_v21.out）"

# ── 6) 进度巡检（每 15 min 一行; 到 DONE/FAILED 为止）──────────────────────
for i in $(seq 1 400); do
  sleep 900
  STAGE=$(rqr 40 "tail -1 $ST/chain_v21_status 2>/dev/null" | tr '\n' ' ')
  PROG=$(rqr 40 "for s in v21_s1 v21_s2 v21_s9; do l=\$(grep -aoE 'step [0-9]+/[0-9]+ .*eta=[0-9.]+h' $ST/\$s.log 2>/dev/null | tail -1); [ -n \"\$l\" ] && echo \"\$s: \$l\"; done" | tr '\n' ' ')
  say "progress | $STAGE | $PROG"
  if [ -n "$(rq 40 "ls $ST/DONE_v21 2>/dev/null")" ]; then
    say "CHAIN DONE: $(rqr 60 "cat $ST/eval/SUMMARY_v21.md 2>/dev/null")"
    break
  fi
  if [ -n "$(rq 40 "ls $ST/FAILED_v21 2>/dev/null")" ]; then
    say "CHAIN FAILED: $(rqr 40 "cat $ST/FAILED_v21")"
    say "chain status tail: $(rq 60 "tail -8 $ST/chain_v21_status" | tr '\n' ' ')"
    say "最近阶段日志 tail: $(rq 60 "tail -25 $ST/v21_s1.log $ST/v21_s2.log $ST/v21_s9.log 2>/dev/null | tail -30" | tr '\n' ' ')"
    break
  fi
done
say "night-v21 orchestrator exit"
