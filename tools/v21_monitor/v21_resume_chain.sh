#!/bin/bash
# v21_resume_chain.sh — 断点续跑 v2.1 链: v21_s2 → v21_s9 → 三档 rFID → SUMMARY_v21
#   设计: 幂等。已 rc=0 且 ckpt_best 存在的阶段跳过; DONE_v21 存在直接退出;
#        训练进程存在时拒绝启动（防重复训练）; flock 防并发。
#   用法: setsid nohup bash /root/autodl-tmp/v21_resume_chain.sh >> $ST/resume_v21.log 2>&1 &
set -u
cd /root/AssocVTC_tok448 || exit 1
ST=${ST:-/root/autodl-tmp/v20_224}
LOG=$ST/chain_v21_status
DATA=/root/autodl-tmp/datasets/imagenet100
mkdir -p "$ST/eval"
exec 9>"$ST/.resume_v21.lock"; flock -n 9 || { echo "resume already running"; exit 3; }

export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
say(){ echo "[resume-v21 $(date -Is)] $*" >> "$LOG"; }
fail(){ echo "$(date -Is) $*" > "$ST/FAILED_v21"; say "FAILED: $*"; exit 1; }

[ -f "$ST/DONE_v21" ] && { say "DONE_v21 已存在, 退出"; exit 0; }
[ -f "$ST/PREFLIGHT_OK_v21" ] || fail "缺 PREFLIGHT_OK_v21"
grep -q "pe_type" model_v2_1.py || fail "model_v2_1.py 不是 v2.1"
grep -q "rope_base" train_linattn_1.py || fail "train_linattn_1.py 不是 v2.1"
[ -f fast_rfid_1.py ] || fail "缺 fast_rfid_1.py"

stage_done(){ local n=$1; [ -f "$ST/status_$n" ] && grep -q "rc=0" "$ST/status_$n" && [ -f "$ST/$n/ckpt_best.pt" ]; }
# ── DRY=1: 只打印决策, 不动手（用于本地巡检自检）───────────────────────────
if [ "${DRY:-0}" = "1" ]; then
  for p in "v21_s2:/root/autodl-tmp/v20_224_run_s2_v21.sh" "v21_s9:/root/autodl-tmp/v20_224_run_s9_v21.sh"; do
    n=${p%%:*}
    if stage_done "$n"; then echo "DRY $n: skip (rc=0)"; else echo "DRY $n: RUN wrapper"; fi
  done
  for st in v21_s1 v21_s2 v21_s9; do
    out="$ST/eval/${st}_rfid.json"
    if [ -f "$out" ] && [ ! "$ST/$st/ckpt_best.pt" -nt "$out" ]; then echo "DRY $st rFID: skip"; else echo "DRY $st rFID: RUN"; fi
  done
  echo "DRY done"; exit 0
fi

if pgrep -f "train_linattn_1.py" >/dev/null 2>&1; then
  say "resume 检查: 训练进程已存在, 拒绝重复启动"; exit 0
fi
say "resume invoked (pid $$)"
if [ -f "$ST/FAILED_v21" ]; then
  cp -f "$ST/FAILED_v21" "$ST/FAILED_v21.bak_$(date +%Y%m%d_%H%M)"
  say "清除旧 FAILED_v21: $(head -1 "$ST/FAILED_v21")"
  rm -f "$ST/FAILED_v21"
fi

run_stage(){
  local name=$1 script=$2
  if stage_done "$name"; then say "$name 已完成(rc=0), 跳过"; return 0; fi
  [ -f "$script" ] || fail "$name wrapper 不存在: $script"
  say "$name resume start ($(date +%H:%M))"
  bash "$script"
  local RC=$(grep -o "rc=[0-9]*" "$ST/status_$name" | tail -1 | cut -d= -f2)
  say "$name rc=${RC:-none}"
  [ "${RC:-none}" = "0" ] || fail "$name rc=${RC:-none}"
  [ -f "$ST/$name/ckpt_best.pt" ] || fail "缺 $name/ckpt_best.pt"
}
run_stage v21_s2 /root/autodl-tmp/v20_224_run_s2_v21.sh
run_stage v21_s9 /root/autodl-tmp/v20_224_run_s9_v21.sh

# ── 评测: 三档 rFID/PSNR（n=5,000）; 缺文件或比 ckpt 旧则重跑 ────────────────
say "rFID eval start"
for stage in v21_s1 v21_s2 v21_s9; do
  out="$ST/eval/${stage}_rfid.json"
  if [ -f "$out" ] && [ ! "$ST/$stage/ckpt_best.pt" -nt "$out" ]; then
    say "$stage rFID 已最新, 跳过"; continue
  fi
  python fast_rfid_1.py --ckpt "$ST/$stage/ckpt_best.pt" \
    --out "$out" --tag "${stage}_best" \
    --data_dir "$DATA" --img_size 224 --batch_size 64 --amp 1 \
    --val_per_class 50 > "$ST/eval/${stage}_rfid.log" 2>&1 \
    || fail "fast_rfid_1 $stage"
  say "$stage rFID done: $(python -c "
import json;d=json.load(open('$out'))
ps=d.get('per_step') or {}
last=ps[max(ps,key=lambda k:int(k))] if ps else d
print('T=%s rfid=%s psnr=%s'%(d.get('T'),last.get('rfid'),last.get('psnr')))" 2>/dev/null | head -c 200)"
done

# ── SUMMARY_v21.md（与 chain 脚本同一份生成逻辑）────────────────────────────
say "write summary"
ST="$ST" python - >> "$LOG" 2>&1 <<'PY'
import json, os
ST = os.environ["ST"]
stages = ("v21_s1", "v21_s2", "v21_s9")

def last_step(d):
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

say "CHAIN DONE (resume)"
echo "$(date -Is) DONE (resume)" > "$ST/DONE_v21"
exit 0
