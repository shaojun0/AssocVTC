#!/bin/bash
# v2.1 (2026-12-03) — 由 v2.0 派生，见 CONTRACT_v21.md
# ═══════════════════════════════════════════════════════════════════════════════
# v2.1 三阶段链（可外推位置编码 + (256,6) FSQ 布局）· 由 v2.0 chain_bidir.sh 派生
#   前置: preflight_v21.sh 已通过（$ST/PREFLIGHT_OK_v21 存在）
#   ★2026-12-04 18:xx 重启版（s1 已完成; s2 原 run 因 grad_ckpt 梯度爆炸被废弃）
#   v21_s1: 已完成（45 ep, val PSNR 32.36 dB）—— 本脚本跳过
#        ──→ v21_s2: T=16 fixed/block2, 6 ep, 从 v21_s1/ckpt_best.pt 热启动（--dec_grad_ckpt 0）
#        ──→ v21_s9: FSQ (256,6) token6 一步给满 × 8 次循环, 3 ep,
#                    从 v21_s2/ckpt_best.pt 热启动
#        ──→ 三档 rFID/PSNR（n=5,000, 与 v2.0 臂同协议）
#        ──→ SUMMARY_v21.md
#   任何一步失败即写 $ST/FAILED_v21 并退出（不留半训产物进下一阶段）。
#   每个 stage 的 wrapper 自带 ≤5 次崩溃自动 resume。
#   状态: $ST/chain_v21_status; 完成: $ST/DONE_v21
# ═══════════════════════════════════════════════════════════════════════════════
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
LOG=$ST/chain_v21_status
SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$ST/eval"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
DATA=/root/autodl-tmp/datasets/imagenet100
say(){ echo "[chain-v21 $(date -Is)] $*" >> "$LOG"; }
fail(){ say "FAILED: $*"; echo "$(date -Is) $*" > "$ST/FAILED_v21"; exit 1; }

# ── 0) 前置检查 ──────────────────────────────────────────────────────────────
[ -f "$ST/PREFLIGHT_OK_v21" ] || fail "preflight 未通过（缺 PREFLIGHT_OK_v21）"
grep -q "pe_type" model_v2_1.py || fail "model_v2_1.py 不是 v2.1（缺 pe_type）"
grep -q "rope_base" train_linattn_1.py || fail "train_linattn_1.py 不是 v2.1 驱动（缺 rope_base）"
grep -q "fsq_layout" train_linattn_1.py || fail "train_linattn_1.py 缺 fsq_layout"
[ -f fast_rfid_1.py ] || fail "缺 fast_rfid_1.py"
say "chain start (code md5: model=$(md5sum model_v2_1.py | cut -d' ' -f1) \
train=$(md5sum train_linattn_1.py | cut -d' ' -f1) \
fast_rfid=$(md5sum fast_rfid_1.py | cut -d' ' -f1))"

run_stage(){   # $1 = 名字（v21_s1/v21_s2/v21_s9）; $2 = wrapper 脚本
  local name=$1 script=$2
  [ -f "$script" ] || fail "$name wrapper 不存在: $script"
  say "$name start ($(date +%H:%M))"
  bash "$script"
  local RC=$(grep -o "rc=[0-9]*" "$ST/status_$name" | tail -1 | cut -d= -f2)
  say "$name rc=$RC"
  [ "$RC" = "0" ] || fail "$name rc=$RC"
  [ -f "$ST/$name/ckpt_best.pt" ] || fail "缺 $name/ckpt_best.pt"
  say "$name best: $(python -c "import json;d=json.load(open('$ST/$name/eval_val.json'));\
print('psnr=%.3f l1=%.4f ssim=%.4f'%(d['psnr'],d['l1_norm'],d['ssim']))" 2>/dev/null)"
}

# ── 2/3) 两阶段（s2 6ep → s9 3ep）; s1 已完成, 跳过 ─────────────────────────
run_stage v21_s2 "$SELF_DIR/v20_224_run_s2_v21.sh"
run_stage v21_s9 "$SELF_DIR/v20_224_run_s9_v21.sh"

# ── 评测: 三档 rFID/PSNR（n=5,000）──────────────────────────────────────────
say "rFID eval start"
for stage in v21_s1 v21_s2 v21_s9; do
  python fast_rfid_1.py --ckpt "$ST/$stage/ckpt_best.pt" \
    --out "$ST/eval/${stage}_rfid.json" --tag "${stage}_best" \
    --data_dir "$DATA" --img_size 224 --batch_size 64 --amp 1 \
    --val_per_class 50 > "$ST/eval/${stage}_rfid.log" 2>&1 \
    || fail "fast_rfid_1 $stage"
  say "$stage rFID: $(python -c "
import json;d=json.load(open('$ST/eval/${stage}_rfid.json'))
ps=d.get('per_step') or {}
last=ps[max(ps,key=lambda k:int(k))] if ps else d
print('T=%s'%d.get('T'), 'last:', last)" 2>/dev/null | head -c 500)"
done

# ── SUMMARY_v21.md ───────────────────────────────────────────────────────────
say "write summary"
ST="$ST" python - >> "$LOG" 2>&1 <<'PY'
import json, os
ST = os.environ["ST"]
stages = ("v21_s1", "v21_s2", "v21_s9")

def last_step(d):
    """fast_rfid 的逐步结果在 per_step（key "1".."T"）; 兼容旧的 steps 列表。"""
    ps = d.get("per_step") or {}
    if isinstance(ps, dict) and ps:
        return ps[sorted(ps, key=lambda k: int(k))[-1]]
    st = d.get("steps") or []
    return st[-1] if st else d

rows = []
for st in stages:
    p = f"{ST}/eval/{st}_rfid.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    last = last_step(d)
    val = {}
    vp = f"{ST}/{st}/eval_val.json"
    if os.path.exists(vp):
        try:
            val = json.load(open(vp))
        except Exception:
            val = {}
    rows.append({
        "stage": st, "T": d.get("T"),
        "pe_type": d.get("pe_type", "-"), "fsq_layout": d.get("fsq_layout", "-"),
        "rfid": last.get("rfid"), "psnr": last.get("psnr"),
        "l1_255": last.get("l1_255"),
        "codes": last.get("codes"), "bits": last.get("bits"),
        "val_psnr": val.get("psnr"), "val_ssim": val.get("ssim"),
    })

lp = f"{ST}/eval/SUMMARY_v21.md"
with open(lp, "w") as f:
    f.write("# v2.1（可外推位置编码 + (256,6) FSQ 布局）三阶段链结果\n\n")
    f.write("协议同 v2.0：n=5,000 val（100 类 × 50），rFID = FID-InceptionV3 pool3 "
            "2048d / resize299 / uint8 量化；PSNR/L1 见逐步 JSON。\n\n")
    f.write("| 阶段 | T | pe_type | fsq_layout | rFID(末步) | PSNR(末步) | "
            "L1/255(末步) | codes(末步) | bits(末步) | val PSNR | val SSIM |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        def g(k):
            v = r.get(k)
            return "-" if v is None else v
        f.write(f"| {r['stage']} | {g('T')} | {g('pe_type')} | {g('fsq_layout')} | "
                f"{g('rfid')} | {g('psnr')} | {g('l1_255')} | {g('codes')} | "
                f"{g('bits')} | {g('val_psnr')} | {g('val_ssim')} |\n")
    f.write("\n> 注: s9 为 FSQ token6 臂，PSNR/rFID 为像素重建口径；"
            "rFID 越低越好。逐步数据见 `$ST/eval/<stage>_rfid.json` 的 `per_step`。\n")
print(open(lp).read())
PY

say "CHAIN DONE"
echo "$(date -Is) DONE" > "$ST/DONE_v21"
