#!/bin/bash
# ── chain_s9gres.sh: 周末连续跑「8h 激进 lr 余弦退火」臂，直到 2026-12-14 09:00 ──
# 用户 12-11 18:57 决策：「好！这次训到周一9点，同样每2小时监控。」
# 每周期 = 已验证的 s9gres4 配方（唯一变量 lr：7.5e-5 → 7.5e-6, warmup 0.03, full anneal）:
#   D=res-single 6.28M single-logit logistic + lazy R1(γ=10/每16步), SN=0, gw 2.0, cap 0.25, d_lr 5e-5
#   GAN 从 frac 0.15 起 ramp；每周期独立 --init_from（只载 G 权重 ⇒ D 重建，与 s9gres4 相同）
# 周期衔接策略: 下一周期从「迄今 5k rFID 最好」的权重起跑（回退保护，不回滚漂移）
# 中间周期只跑 5k 评估（~5min），最后一个周期跑 5k+10k；每周期做完即删旧 arm 目录，只留 best.pt
set -u
ST=/root/autodl-tmp/v20_224
SELF=/root/AssocVTC_tok448
CH=$ST/chain
LOG=$CH/chain.log
DEADLINE_S=${DEADLINE_S:-$(date -d '2026-12-14 09:00:00' +%s)}
CYCLE_STEPS=${CYCLE_STEPS:-13500}
CYCLE_TB=${CYCLE_TB:-8.15}
CYCLE_TB_S=${CYCLE_TB_S:-29340}   # 8.15h in seconds（bash $(( )) 不支持浮点）
LR=${LR:-7.5e-5}; MINLR=${MINLR:-7.5e-6}; WUFRAC=${WUFRAC:-0.03}
GW=${GW:-2.0}; CAP=${GAN_LAM_CAP:-0.25}; GSF=${GSF:-0.15}; GRF=${GRF:-0.15}; DLR=${DLR:-5e-5}
mkdir -p "$CH"
log(){ echo "[chain] $(date -Is) $*" >> "$LOG"; }

# ── 起点/最优记录 ──
BEST_CKPT=${BEST_CKPT:-$ST/v21_s9gres4/ckpt_last.pt}
BEST_RFID=${BEST_RFID:-45.7279}
BEST_TAG=${BEST_TAG:-s9gres4}
[ -f "$CH/best.txt" ] && read -r BEST_RFID BEST_TAG < "$CH/best.txt"
[ -f "$CH/best.pt" ] || { cp "$BEST_CKPT" "$CH/best.pt" || { log "FATAL 无法建立 best.pt"; exit 1; }; }
[ -f "$CH/best.txt" ] || echo "$BEST_RFID $BEST_TAG" > "$CH/best.txt"
log "== chain start: best=$BEST_TAG rfid=$BEST_RFID deadline=$(date -d @$DEADLINE_S '+%F %T') cycle=${CYCLE_STEPS}steps/${CYCLE_TB}h"
if [ "${DRY:-0}" = "1" ]; then
  now=$(date +%s); remain=$((DEADLINE_S-now))
  log "DRY: 剩余 $((remain/3600))h$((remain%3600/60))min; 整周期=${CYCLE_STEPS}步; 首周期 TB=${CYCLE_TB}h"
  echo "DRY OK remain_h=$((remain/3600))"; exit 0
fi

letters=(a b c d e f g h i j k l m n o p)
PFX=${PFX:-s9gres5}
GAN_D_NDF=${GAN_D_NDF:-48}   # ResNet D 宽度 (s9gres4 配方=48)
SEED_BASE=${SEED_BASE:-0}        # 每周期 seed = SEED_BASE + n - 1（同 seed ⇒ 确定复现）
n=0
while :; do
  now=$(date +%s); remain=$((DEADLINE_S-now))
  [ "$remain" -lt 4200 ] && { log "剩余 ${remain}s < 70min ⇒ 收工，不再起新周期"; break; }
  n=$((n+1)); TAG="${PFX}${letters[$((n-1))]}"
  OUT=$ST/v21_$TAG
  # 单周期步数/预算：整周期 or 末周期按剩余时间缩短
  if [ "$remain" -lt "$(( CYCLE_TB_S + 2700 ))" ]; then
    TRAIN_S=$(( remain - 3300 ))   # 55min 留给末评+收尾
    [ "$TRAIN_S" -lt 3600 ] && { log "剩余 $((remain/60))min 不够再起一周期（<1h）⇒ 收工"; break; }
    SP=${SP_EST:-2.13}
    NSTEPS=$(python3 -c "print(max(600,int($TRAIN_S/$SP)))")
    TB=$(python3 -c "print(round($TRAIN_S/3600+0.15,2))")
    FINAL_CYCLE=1
  else
    NSTEPS=$CYCLE_STEPS; TB=$CYCLE_TB; FINAL_CYCLE=0
  fi
  # 磁盘护栏
  FREE_G=$(df -Pk /root/autodl-tmp | awk 'NR==2{printf "%d", $4/1048576}')
  [ "$FREE_G" -lt 6 ] && { log "FATAL 磁盘只剩 ${FREE_G}G (<6G) ⇒ 停"; break; }
  # 清场（不该有残留，防御性）
  pkill -f "[t]rain_linattn_1_gan.py" 2>/dev/null; sleep 3
  pkill -9 -f "[t]rain_linattn_1_gan.py" 2>/dev/null
  pkill -f "[f]ast_rfid_1_gan.py" 2>/dev/null; sleep 2
  [ -f "$OUT/ckpt_last.pt" ] && { log "FATAL $OUT/ckpt_last.pt 已存在，拒绝覆盖"; break; }
  mkdir -p "$OUT"
  echo "$TAG" > "$CH/current_tag"
  SEED=$((SEED_BASE + n - 1))
  log "=== cycle $n TAG=$TAG START $(date -Is) src=best.pt(best=$BEST_TAG/$BEST_RFID) steps=$NSTEPS TB=${TB}h final_cycle=$FINAL_CYCLE seed=$SEED"
  nohup env TAG="$TAG" OUT="$OUT" LOG="$ST/$TAG.log" START_CKPT="$CH/best.pt" TB_H="$TB" EP=2 \
    PROBE_S=86400 SKIP_FINAL=1 GW="$GW" GAN_LAM_CAP="$CAP" GSF="$GSF" GRF="$GRF" \
    LR="$LR" MINLR="$MINLR" WUFRAC="$WUFRAC" MAXTRAIN="$NSTEPS" DLR="$DLR" SEED="$SEED" \
    GAN_D_RES=1 GAN_D_RES_NDF="$GAN_D_NDF" GAN_D_LOSS=logistic GAN_D_R1=10 GAN_D_R1_EVERY=16 GAN_D_SN=0 \
    bash "$ST/v20_224_run_s48h_in1k.sh" > "$ST/${TAG}_wrapper.out" 2>&1 &
  WPID=$!
  log "wrapper pid=$WPID"
  # 等本周期（最多 12h）
  t0=$(date +%s); STATE=""
  while :; do
    sleep 60
    [ -f "$ST/DONE_$TAG" ] && { STATE=done; break; }
    [ -f "$ST/FAILED_$TAG" ] && { STATE=failed; break; }
    kill -0 "$WPID" 2>/dev/null || { STATE=wrapper_exit; sleep 45; [ -f "$ST/DONE_$TAG" ] && STATE=done; break; }
    [ $(( $(date +%s)-t0 )) -gt 43200 ] && { STATE=timeout; break; }
  done
  if [ "$STATE" != "done" ]; then
    log "cycle $n $TAG ABORT state=$STATE; tails:"; tail -3 "$ST/status_$TAG" >> "$LOG" 2>/dev/null
    tail -6 "$ST/$TAG.log" | cut -c1-220 >> "$LOG" 2>/dev/null
    echo "FAILED" > "$CH/chain_failed"
    break
  fi
  last=$(tail -1 "$OUT/train_log.jsonl" 2>/dev/null)
  REAL_STEP=$(echo "$last" | python3 -c "import sys,json;print(json.loads(sys.stdin.read()).get('step',0))" 2>/dev/null || echo 0)
  REAL_LR=$(echo "$last" | python3 -c "import sys,json;print('%.2e'%json.loads(sys.stdin.read()).get('lr',0))" 2>/dev/null || echo '?')
  SP_EST=$(python3 - "$OUT/train_log.jsonl" <<'PY' 2>/dev/null
import sys,json
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows=[r for r in rows if 'step' in r and 'elapsed_min' in r]
print("%.3f"%(rows[-1]['elapsed_min']*60/rows[-1]['step']))
PY
)
  log "cycle $n $TAG TRAIN_DONE step=$REAL_STEP lr=$REAL_LR s/step=$SP_EST $(date -Is)"
  # 5k 评估（最终周期再补 10k）
  cd "$SELF" || true
  export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310 HF_HUB_OFFLINE=1 SDPA_BACKEND=math HF_HOME=/root/autodl-tmp/hf_cache
  ck=$OUT/ckpt_last.pt; ok=0
  for i in 1 2 3; do
    MUSA_VISIBLE_DEVICES=0 timeout 1800 python fast_rfid_1_gan.py --ckpt "$ck" \
      --out "$CH/eval_${TAG}_5k.json" --tag "${TAG}_5k" \
      --data_dir /root/autodl-tmp/datasets/imagenet1k_256/val --img_size 224 --batch_size 16 \
      --amp 1 --num_workers 4 --val_per_class 5 >> "$CH/eval.log" 2>&1 && { ok=1; break; }
    sleep 20
  done
  RFID=""
  [ "$ok" = 1 ] && RFID=$(python3 - "$CH/eval_${TAG}_5k.json" <<'PY' 2>/dev/null
import sys,json
d=json.load(open(sys.argv[1]));print("%.4f"%d['per_step']['2']['rfid'])
PY
)
  if [ -z "$RFID" ]; then
    log "cycle $n $TAG EVAL5k_FAILED ⇒ 停止（保留 ckpt 在 $OUT，需人工处理）"
    echo "EVALFAIL" > "$CH/chain_failed"; break
  fi
  cmp=$(python3 -c "print('NEW' if $RFID < $BEST_RFID else 'worse')")
  log "cycle $n $TAG 5k_rFID=$RFID (best=$BEST_RFID/$BEST_TAG) ⇒ $cmp"
  if [ "$FINAL_CYCLE" = "1" ]; then
    MUSA_VISIBLE_DEVICES=0 timeout 3000 python fast_rfid_1_gan.py --ckpt "$ck" \
      --out "$CH/eval_${TAG}_10k.json" --tag "${TAG}_10k" \
      --data_dir /root/autodl-tmp/datasets/imagenet1k_256/val --img_size 224 --batch_size 16 \
      --amp 1 --num_workers 4 --val_per_class 10 >> "$CH/eval.log" 2>&1
    log "cycle $n $TAG 10k_eval_done rc=$?"
  fi
  # 更新 best（复制后再删旧目录）
  if [ "$cmp" = "NEW" ]; then
    if cp "$ck" "$CH/best.pt"; then
      BEST_RFID=$RFID; BEST_TAG=$TAG
      echo "$BEST_RFID $BEST_TAG" > "$CH/best.txt"
      log "best updated ⇒ $BEST_TAG rfid=$BEST_RFID"
    else
      log "FATAL best.pt 复制失败，保留目录 $OUT"; echo "CPFAIL" > "$CH/chain_failed"; break
    fi
  fi
  cp "$OUT/train_log.jsonl" "$CH/train_${TAG}.jsonl" 2>/dev/null
  cp "$OUT/args.json" "$CH/args_${TAG}.json" 2>/dev/null
  rm -rf "$OUT"
  log "cycle $n $TAG cleaned ($OUT 已删；best=$BEST_TAG/$BEST_RFID)"
  if [ "$FINAL_CYCLE" = "1" ]; then log "末周期完成 ⇒ chain done"; break; fi
done
echo "$(date -Is) chain exit best=$BEST_TAG/$BEST_RFID" >> "$LOG"
[ -f "$CH/best.txt" ] && cp "$CH/best.txt" "$CH/final.txt"
