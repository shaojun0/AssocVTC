#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# v2.1 夜间总编排 —— **远端自治版**（2026-12-03 21:15）
#   背景: 用户要换装工控机硬盘 ⇒ 本地(工控机)稍后断电。为不中断训练, 把原来在本机跑的
#   编排搬进远端, 用 setsid nohup 脱离 SSH 会话运行; 本机断电后它照常工作。
#
#   1) 等旧 s9-flat8 wrapper 写出终局 rc（本文件启动前已人工标记 rc=0:
#      ep3 末的 5703 步 val 再次 MUSA/MCCL 挂死, 但 ckpt_best 已由 step5501 的
#      val 更新为 23.00dB ⇒ 用该 ckpt 评测, 不再重跑最后的 val）
#   2) 旧 v2.0 s9-flat8 的 rFID（8 档, n=5000）
#   3) 方差分解 s2/s6/s9（GPU0）
#   4) v2.1 preflight（3 段 20 步 smoke, 不换 canonical; 含 s2/s9 OOM accum 兜底）
#   5) 起 v2.1 链: v21_s1(45ep) → v21_s2(6ep) → v21_s9(3ep, (256,6)) → 三档 rFID → SUMMARY
#   6) 每 10 min 记一行进度到 $ST/night_v21_remote.log, 直到 DONE_v21/FAILED_v21
#   日志: $ST/night_v21_remote.log   停止: pkill -f v21_night_remote.sh（链已独立 setsid）
# ═══════════════════════════════════════════════════════════════════════════════
set -u
cd /root/AssocVTC_tok448 || exit 1
ST=/root/autodl-tmp/v20_224
LOG=$ST/night_v21_remote.log
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
export MUSA_VISIBLE_DEVICES=0
say(){ echo "[remote-night $(date -Is)] $*" >> "$LOG"; }
fail(){ say "FAILED: $*"; echo "$(date -Is) $*" > "$ST/FAILED_v21_remote"; exit 1; }
rq_ok(){ [ -f "$1" ]; }

: >> "$LOG"
say "remote-night orchestrator start (pid $$) — 本地工控机可断电"

# ── 0) 等旧 s9 wrapper 终局 rc（已人工标记则立刻过）────────────────────────
RC=""
for i in $(seq 1 60); do
  RC=$(grep -aE '^\[s9flat8\] rc=' "$ST/status_s9flat8" 2>/dev/null | tail -1 | grep -oE 'rc=[0-9]+')
  [ -n "$RC" ] && break
  sleep 60
done
[ "$RC" = "rc=0" ] || fail "s9flat8 $RC"
[ -f "$ST/s9flat8/ckpt_best.pt" ] || fail "缺 s9flat8/ckpt_best.pt"
say "s9-flat8 done ($RC); eval: $(head -c 200 "$ST/s9flat8/eval_val.json" 2>/dev/null)"

# ── 1) 旧 v2.0 s9 的逐迭代 rFID（8 档, 含一次重试）─────────────────────────
say "rFID s9flat8 start"
for att in 1 2; do
  timeout 3600 python fast_rfid.py --ckpt "$ST/s9flat8/ckpt_best.pt" \
    --out "$ST/eval/s9flat8_rfid.json" --tag s9flat8_full \
    --img_size 224 --batch_size 64 --amp 1 --val_per_class 50 \
    > "$ST/eval/s9flat8_rfid.log" 2>&1
  [ -f "$ST/eval/s9flat8_rfid.json" ] && break
  say "rFID attempt $att 失败, 30s 后重试"
  sleep 30
done
[ -f "$ST/eval/s9flat8_rfid.json" ] || fail "缺 s9flat8_rfid.json（看 eval/s9flat8_rfid.log）"
say "s9flat8 rFID OK: $(grep -aE '^\[rfid\]' "$ST/eval/s9flat8_rfid.log" | tail -2 | tr '\n' ' ')"

# ── 2) 方差分解 s2/s6/s9（单个失败不阻塞）──────────────────────────────────
for pair in "s2 s2/ckpt_best.pt s2_639kbit" "s6 s6nested/ckpt_best.pt s6_4103bit" "s9 s9flat8/ckpt_best.pt s9_4103bit"; do
  set -- $pair; tag=$1; ck=$2; tg=$3
  say "decomp $tag ..."
  timeout 3600 python variance_gap_decomp.py --ckpt "$ST/$ck" --tag "$tg" \
    --n_images 5000 --out_json "$ST/eval/decomp_$tag.json" \
    --out_md "$ST/eval/decomp_$tag.md" > "$ST/eval/decomp_$tag.log" 2>&1
  if [ -f "$ST/eval/decomp_$tag.json" ]; then say "decomp $tag OK";
  else say "⚠ decomp $tag 失败（不阻塞）"; fi
done

# ── 3) v2.1 preflight（3 段 20 步 smoke）──────────────────────────────────
say "v2.1 preflight start"
timeout 7200 bash /root/autodl-tmp/preflight_v21.sh >> "$LOG" 2>&1
if [ ! -f "$ST/PREFLIGHT_OK_v21" ]; then
  say "preflight 失败: $(cat "$ST/PREFLIGHT_FAILED_v21" 2>/dev/null)"
  say "preflight 日志尾: $(tail -40 "$ST/preflight_v21.log" 2>/dev/null | tr '\n' ' ')"
  fail "v2.1 preflight 未通过（旧 s9 rFID/decomp 已出, 见 $ST/eval/）"
fi
say "preflight PASS: $(grep -aE 'PREFLIGHT PASS|smoke PASS' "$ST/preflight_v21.log" | tail -4 | tr '\n' ' ')"

# ── 4) 起 v2.1 三阶段链（独立 setsid, 与编排解耦）─────────────────────────
say "launch chain_v21"
setsid nohup bash /root/autodl-tmp/v20_224_chain_v21.sh > "$ST/chain_v21.out" 2>&1 < /dev/null &
sleep 90
[ -s "$ST/chain_v21_status" ] || fail "链没起来（看 chain_v21.out）"
say "chain head: $(tail -3 "$ST/chain_v21_status" | tr '\n' ' ')"

# ── 5) 巡检（每 10 min 一行）──────────────────────────────────────────────
for i in $(seq 1 400); do
  sleep 600
  STAGE=$(tail -1 "$ST/chain_v21_status" 2>/dev/null | tr '\n' ' ')
  PROG=$(for s in v21_s1 v21_s2 v21_s9; do
    l=$(grep -aoE 'step [0-9]+/[0-9]+ .*eta=[0-9.]+h' "$ST/$s.log" 2>/dev/null | tail -1)
    [ -n "$l" ] && echo "$s: $l"; done | tr '\n' ' ')
  say "progress | $STAGE | $PROG"
  if [ -f "$ST/DONE_v21" ]; then
    say "CHAIN DONE: $(head -c 2000 "$ST/eval/SUMMARY_v21.md" 2>/dev/null | tr '\n' ' ')"
    break
  fi
  if [ -f "$ST/FAILED_v21" ]; then
    say "CHAIN FAILED: $(cat "$ST/FAILED_v21")"
    say "chain status tail: $(tail -8 "$ST/chain_v21_status" | tr '\n' ' ')"
    break
  fi
done
say "remote-night orchestrator exit"
