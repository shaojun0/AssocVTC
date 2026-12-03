#!/bin/bash
# v2.1 (2026-12-03) — 由 v2.0 派生，见 CONTRACT_v21.md
# ── v2.1 链开机前检查（旧 s9 训练结束、GPU 空出后跑）: 静态检查 + 三段 20 步实测 smoke ──
#   v2.1 是**独立文件名**（model_v2_1.py / train_linattn_1.py / fast_rfid_1.py）,
#   ⇒ 本脚本**不换 canonical 文件、不做备份/覆盖**（v2.0 代码原样保留, 旧链不受影响）。
#   1) py_compile: model_v2_1.py / train_linattn_1.py / fast_rfid_1.py + 检查
#      LinAttnConfig 具备 v2.1 新字段（pe_type/rope_base/rope_dim/band_width/max_steps/fsq_layout）
#   2) s1 20 步（T=1, bs128/accum1）→ 落 ckpt 供 s2 smoke init_from;
#      并校验 ckpt 里 model_ver="v2.1"、cfg.pe_type="rope2d"、max_steps=64
#   3) s2 20 步（T=16, bs64/accum2, grad ckpt, 从 s1 smoke ckpt 热启动）→ 验证
#      --init_from 路径; 若 OOM 自动 accum 2→4 重试, 并把 run 脚本改成 accum 4,
#      结果写入 $ST/v21_s2_accum
#   4) s9 20 步（T=8, FSQ 8组×6维 + --fsq_layout token6 + --fsq_flat 1）→ 验证
#      [fsq-flat] 行与 v2.1 ckpt 的 fsq_layout="token6"; token6 memory=257 行,
#      若 OOM 自动 accum 2→4 重试（port 30922）并把 run 脚本改成 accum 4,
#      结果写 $ST/v21_s9_accum; accum4 仍 OOM ⇒ fail 并在 FAILED 文件写明 s9 token6 OOM
#   任何一步失败 → 写 $ST/PREFLIGHT_FAILED_v21 并退出（不启链）
#   通过 → 写 $ST/PREFLIGHT_OK_v21（由外部启动 v20_224_chain_v21.sh）
#   smoke 用独立目录 $ST/v21_smoke_*（跑完清理）、端口 309xx; 日志 $ST/preflight_v21.log
set -u
cd /root/AssocVTC_tok448
ST=${ST:-/root/autodl-tmp/v20_224}
SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOG=$ST/preflight_v21.log
: > "$LOG"
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export SDPA_BACKEND=math
DATA=/root/autodl-tmp/datasets/imagenet100
ARCH=(--img_size 224 --patch 16 --num_specials 32
  --enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16
  --dec_arch bidir --dec_attn std --dec_dim 1440 --dec_depth 9 --dec_heads 16
  --pixel_hidden 1024
  --pe_type rope2d --rope_base 100 --rope_dim 0 --max_steps 64)
OPT=(--lr 2e-4 --min_lr 1e-6 --weight_decay 0.05 --warmup_frac 0.08 --grad_clip 1.0
  --amp 1 --seed 0 --val_per_class 50 --save_opt 0 --num_workers 8
  --sample_interval 0 --save_every_epochs 0 --save_epoch_ckpts 0)
say(){ echo "[preflight-v21 $(date -Is)] $*" | tee -a "$LOG"; }
fail(){ say "FAILED: $*"; echo "$(date -Is) $*" > "$ST/PREFLIGHT_FAILED_v21"; exit 1; }
rm -f "$ST/PREFLIGHT_OK_v21" "$ST/PREFLIGHT_FAILED_v21" "$ST/v21_s2_accum" "$ST/v21_s9_accum"

# ── 0) 静态检查（v2.1 独立命名 ⇒ 不备份/不覆盖 v2.0 canonical 文件）──────────────
say "py_compile: model_v2_1.py train_linattn_1.py fast_rfid_1.py ..."
python -m py_compile model_v2_1.py train_linattn_1.py fast_rfid_1.py \
  || fail "py_compile 失败"
grep -q "from model_v2_1 import" train_linattn_1.py \
  || fail "train_linattn_1.py 未 import model_v2_1"
grep -q "from model_v2_1 import" fast_rfid_1.py \
  || fail "fast_rfid_1.py 未 import model_v2_1"
python - <<'PY' || fail "model_v2_1.LinAttnConfig 缺 v2.1 字段"
import sys
sys.path.insert(0, "/root/AssocVTC_tok448")
from model_v2_1 import LinAttnConfig
need = ["pe_type", "rope_base", "rope_dim", "band_width", "max_steps", "fsq_layout"]
missing = [k for k in need if k not in LinAttnConfig.__dataclass_fields__]
assert not missing, f"LinAttnConfig 缺字段: {missing}"
print(f"[preflight] LinAttnConfig v2.1 字段 OK: {need}")
PY
say "py_compile PASS (model md5=$(md5sum model_v2_1.py | cut -d' ' -f1) \
train md5=$(md5sum train_linattn_1.py | cut -d' ' -f1) \
fast_rfid md5=$(md5sum fast_rfid_1.py | cut -d' ' -f1))"

# ── smoke 公共 runner ─────────────────────────────────────────────────────────
run_smoke(){   # $1=name $2=master_port $3=stop_steps $4...=额外参数
  local name=$1 port=$2 stop=$3; shift 3
  local SM=$ST/v21_smoke_$name
  rm -rf "$SM"; mkdir -p "$SM"
  SDPA_BACKEND=math MUSA_VISIBLE_DEVICES=0,1,2,3 DDP_BACKEND=mccl DDP_IMPL=patched \
    timeout 3000 torchrun --nproc_per_node=4 --master_port="$port" train_linattn_1.py \
      --data_dir "$DATA" --output_dir "$SM" "${ARCH[@]}" "${OPT[@]}" "$@" \
      --stop_at_step "$stop" > "$ST/v21_smoke_${name}.log" 2>&1
  local rc=$?
  echo "$rc"
}

# ── 1) s1（T=1）─────────────────────────────────────────────────────────────
say "smoke s1 (20 步, T=1, bs128/accum1) ..."
RC=$(run_smoke s1 30901 20 \
  --dec_recurrent 1 --step_plan cumulative --dec_steps "32" --dec_grad_ckpt 0 \
  --epochs 1 --batch_size 128 --accum_steps 1 --val_batches 1 --log_interval 5 \
  --save_every_steps 10)
if [ "$RC" != "0" ] || grep -qiE "out of memory|Traceback|nan" "$ST/v21_smoke_s1.log"; then
  tail -30 "$ST/v21_smoke_s1.log" | tee -a "$LOG"; fail "s1 smoke rc=$RC"
fi
grep -q "\[decode\]" "$ST/v21_smoke_s1.log" || fail "s1 smoke 缺 [decode] 行"
[ -f "$ST/v21_smoke_s1/ckpt_last.pt" ] || fail "s1 smoke 未落 ckpt_last"
python - "$ST/v21_smoke_s1/ckpt_last.pt" <<'PY' || fail "s1 smoke ckpt 不是 v2.1 口径"
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ck.get("model_ver") == "v2.1", f"model_ver={ck.get('model_ver')!r}（应为 'v2.1'）"
cfg = ck["cfg"]
assert cfg.get("pe_type") == "rope2d", f"cfg.pe_type={cfg.get('pe_type')!r}"
assert int(cfg.get("rope_dim", -1)) == 0, f"cfg.rope_dim={cfg.get('rope_dim')!r}"
assert int(cfg.get("max_steps", -1)) == 64, f"cfg.max_steps={cfg.get('max_steps')!r}"
assert float(cfg.get("rope_base", -1)) == 100.0, f"cfg.rope_base={cfg.get('rope_base')!r}（应为 100.0）"
assert int(cfg.get("band_width", -1)) == 16, f"cfg.band_width={cfg.get('band_width')!r}（应为 16）"
assert cfg.get("fsq_layout", "groups48") == "groups48", f"cfg.fsq_layout={cfg.get('fsq_layout')!r}"
print("[preflight] s1 ckpt OK: model_ver=v2.1 pe_type=rope2d rope_dim=0 rope_base=100.0 "
      "band_width=16 max_steps=64 fsq_layout=groups48")
PY
say "s1 smoke PASS: $(grep -oE 'step [0-9]+/[0-9]+ .*vram=[0-9.]+G' "$ST/v21_smoke_s1.log" | tail -1)"
grep -E "^\[params\]|^\[decode\]|^\[cfg\]" "$ST/v21_smoke_s1.log" | tail -3 | tee -a "$LOG"

# ── 2) s2（T=16, 从 s1 smoke ckpt 热启动; OOM ⇒ accum 2→4 重试）──────────────
say "smoke s2 (20 步, T=16, bs64/accum2, grad_ckpt, init_from s1 smoke) ..."
S2ACC=2
RC=$(run_smoke s2 30911 20 \
  --dec_recurrent 1 --step_plan fixed --block 2 --dec_specials_carry 0 \
  --dec_steps "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16" --dec_grad_ckpt 1 \
  --init_from "$ST/v21_smoke_s1/ckpt_last.pt" \
  --epochs 1 --batch_size 64 --accum_steps 2 --val_batches 1 --log_interval 5 \
  --save_every_steps 10)
if [ "$RC" != "0" ] || grep -qiE "out of memory|Traceback|nan" "$ST/v21_smoke_s2.log"; then
  if grep -qi "out of memory" "$ST/v21_smoke_s2.log"; then
    say "s2 smoke OOM(accum=2) ⇒ accum 4 重试"
    S2ACC=4
    RC=$(run_smoke s2 30912 20 \
      --dec_recurrent 1 --step_plan fixed --block 2 --dec_specials_carry 0 \
      --dec_steps "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16" --dec_grad_ckpt 1 \
      --init_from "$ST/v21_smoke_s1/ckpt_last.pt" \
      --epochs 1 --batch_size 64 --accum_steps 4 --val_batches 1 --log_interval 5 \
      --save_every_steps 10)
    [ "$RC" = "0" ] || { tail -30 "$ST/v21_smoke_s2.log" | tee -a "$LOG"; \
                         fail "s2 smoke(accum4) rc=$RC"; }
  else
    tail -30 "$ST/v21_smoke_s2.log" | tee -a "$LOG"; fail "s2 smoke rc=$RC"
  fi
fi
grep -q "\[init_from\]" "$ST/v21_smoke_s2.log" || fail "s2 smoke 缺 [init_from] 行"
grep -q "missing=\[\]" "$ST/v21_smoke_s2.log" \
  || say "⚠ s2 smoke init_from missing 非空（检查是否预期: v2.1 s1→s2 应整份载入）"
[ -f "$ST/v21_smoke_s2/ckpt_last.pt" ] || fail "s2 smoke 未落 ckpt_last"
if [ "$S2ACC" = "4" ]; then
  RUN_S2=$SELF_DIR/v20_224_run_s2_v21.sh
  if [ -f "$RUN_S2" ]; then
    sed -i 's/--accum_steps 2/--accum_steps 4/' "$RUN_S2"
    S2ACC=$(grep -oE "\-\-accum_steps [0-9]+" "$RUN_S2" | tail -1 | awk '{print $2}')
    say "run 脚本已改: $(basename "$RUN_S2") --accum_steps=$S2ACC"
  else
    say "⚠ 找不到 run 脚本 $RUN_S2 ⇒ 只写 v21_s2_accum=$S2ACC, 需人工改 accum"
  fi
fi
echo "$S2ACC" > "$ST/v21_s2_accum"
say "s2 smoke PASS: $(grep -oE 'step [0-9]+/[0-9]+ .*vram=[0-9.]+G' "$ST/v21_smoke_s2.log" | tail -1) accum=$S2ACC"
grep -E "^\[init_from\]|^\[decode\]" "$ST/v21_smoke_s2.log" | tail -3 | tee -a "$LOG"

# ── 3) s9（T=8, FSQ (256,6) token6 + flat, 从 s2 smoke ckpt 热启动; OOM ⇒ accum 4）──
say "smoke s9 (20 步, T=8, FSQ 8组×6维, fsq_layout=token6, fsq_flat=1) ..."
S9ACC=2
RC=$(run_smoke s9 30921 20 \
  --dec_recurrent 1 --step_plan fixed --block 4 --dec_specials_carry 1 \
  --dec_steps "1,2,3,4,5,6,7,8" --dec_grad_ckpt 1 \
  --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1 \
  --fsq_layout token6 \
  --init_from "$ST/v21_smoke_s2/ckpt_last.pt" \
  --epochs 1 --batch_size 64 --accum_steps 2 --val_batches 1 --log_interval 2 \
  --save_every_steps 4)
if [ "$RC" != "0" ] || grep -qiE "out of memory|Traceback|nan" "$ST/v21_smoke_s9.log"; then
  if grep -qi "out of memory" "$ST/v21_smoke_s9.log"; then
    # token6 ⇒ memory 257 行（v2.0 是 33 行）, 注意力/激活约 2× ⇒ micro8 可能 OOM。
    # 与 s2 同款兜底: accum 2→4 重试, 成功后把 run 脚本也改成 accum 4（写 v21_s9_accum）。
    say "s9 smoke OOM(accum=2, token6 257 行 memory) ⇒ accum 4 重试（port 30922）"
    S9ACC=4
    RC=$(run_smoke s9 30922 20 \
      --dec_recurrent 1 --step_plan fixed --block 4 --dec_specials_carry 1 \
      --dec_steps "1,2,3,4,5,6,7,8" --dec_grad_ckpt 1 \
      --fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1 \
      --fsq_layout token6 \
      --init_from "$ST/v21_smoke_s2/ckpt_last.pt" \
      --epochs 1 --batch_size 64 --accum_steps 4 --val_batches 1 --log_interval 2 \
      --save_every_steps 4)
    if [ "$RC" != "0" ] || grep -qiE "out of memory|Traceback|nan" "$ST/v21_smoke_s9.log"; then
      tail -30 "$ST/v21_smoke_s9.log" | tee -a "$LOG"
      fail "s9 smoke token6 OOM（accum=2 与 accum=4 均 OOM/失败）rc=$RC" \
           "—— token6 memory=257 行, 需人工降低显存（或减 bs/减 T）"
    fi
  else
    tail -30 "$ST/v21_smoke_s9.log" | tee -a "$LOG"; fail "s9 smoke rc=$RC"
  fi
fi
grep -q "\[fsq-flat\]" "$ST/v21_smoke_s9.log" || fail "s9 smoke 缺 [fsq-flat] 行"
[ -f "$ST/v21_smoke_s9/ckpt_last.pt" ] || fail "s9 smoke 未落 ckpt_last"
if [ "$S9ACC" = "4" ]; then
  RUN_S9=$SELF_DIR/v20_224_run_s9_v21.sh
  if [ -f "$RUN_S9" ]; then
    sed -i 's/--accum_steps 2/--accum_steps 4/' "$RUN_S9"
    S9ACC=$(grep -oE "\-\-accum_steps [0-9]+" "$RUN_S9" | tail -1 | awk '{print $2}')
    say "run 脚本已改: $(basename "$RUN_S9") --accum_steps=$S9ACC"
  else
    say "⚠ 找不到 run 脚本 $RUN_S9 ⇒ 只写 v21_s9_accum=$S9ACC, 需人工改 accum"
  fi
fi
echo "$S9ACC" > "$ST/v21_s9_accum"
python - "$ST/v21_smoke_s9/ckpt_last.pt" <<'PY' || fail "s9 smoke ckpt 不是 token6 口径"
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ck.get("model_ver") == "v2.1", f"model_ver={ck.get('model_ver')!r}"
cfg = ck["cfg"]
assert cfg.get("fsq_layout") == "token6", f"cfg.fsq_layout={cfg.get('fsq_layout')!r}"
assert int(cfg.get("fsq", 0)) == 1 and int(cfg.get("fsq_groups", 0)) == 8, \
    f"fsq={cfg.get('fsq')!r} fsq_groups={cfg.get('fsq_groups')!r}"
assert cfg.get("pe_type") == "rope2d", f"cfg.pe_type={cfg.get('pe_type')!r}"
assert float(cfg.get("rope_base", -1)) == 100.0, f"cfg.rope_base={cfg.get('rope_base')!r}（应为 100.0）"
assert int(cfg.get("band_width", -1)) == 16, f"cfg.band_width={cfg.get('band_width')!r}（应为 16）"
print("[preflight] s9 ckpt OK: model_ver=v2.1 fsq_layout=token6 "
      "fsq_groups=8 pe_type=rope2d rope_base=100.0 band_width=16")
PY
say "s9 smoke PASS: $(grep -oE 'step [0-9]+/[0-9]+ .*vram=[0-9.]+G' "$ST/v21_smoke_s9.log" | tail -1) accum=$S9ACC"
grep -E "^\[fsq\]|^\[fsq-flat\]|^\[init_from\]" "$ST/v21_smoke_s9.log" | tail -4 | tee -a "$LOG"

# ── 4) 清理 smoke 目录（日志保留）+ 通过标记 ─────────────────────────────────
rm -rf "$ST/v21_smoke_s1" "$ST/v21_smoke_s2" "$ST/v21_smoke_s9"
say "PREFLIGHT PASS —— 可以启链（v21_s2_accum=$(cat "$ST/v21_s2_accum" 2>/dev/null || echo ?), v21_s9_accum=$(cat "$ST/v21_s9_accum" 2>/dev/null || echo ?)）"
echo "$(date -Is) OK" > "$ST/PREFLIGHT_OK_v21"
