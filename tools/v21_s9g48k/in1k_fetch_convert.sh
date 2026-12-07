#!/bin/bash
# ── 2026-12-07: 把 evanarlian/imagenet_1k_resized_256 (hf-mirror) 落成 ImageFolder ──
# 目的: 48h 对抗训练改用完整 ImageNet-1K (1000 类, 1.28M train / 50k val) 而不是 IN-100。
# 磁盘: 镜像共 25.1GB parquet; 转换后 25GB JPEG; 峰值 ~25GB (逐 shard 转换后即删)。
# 布局: $OUT/train/<label:03d>/<idx:06d>.jpg  + $OUT/val/<label:03d>/<idx:06d>.jpg
#       类目录按 label int 命名 ⇒ sorted(dir) 顺序 = label 顺序, 与 data_linattn 的
#       "类按名字排序" 约定一致 (索引 = int(name))。
# 幂等: 已存在且非空的 shard/文件均跳过; 转换阶段用 marker 记录进度。
set -u
BASE=/root/autodl-tmp/datasets
PQ=$BASE/_in1k
OUT=$BASE/imagenet1k_256
LOG=$PQ/progress.log
FAST=https://hf-mirror.com/datasets/evanarlian/imagenet_1k_resized_256/resolve/main
PAR=${PAR:-6}

mkdir -p "$PQ" "$OUT/train" "$OUT/val"
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# ── 0. 文件清单 ──────────────────────────────────────────────────────────────
if [ ! -s "$PQ/files.txt" ]; then
  say "FATAL: $PQ/files.txt 缺失 (应含 58 个 data/*.parquet 相对路径)"
  exit 1
fi
NTRAIN=$(grep -c '/train-' "$PQ/files.txt")
NVAL=$(grep -c '/test-' "$PQ/files.txt")
say "plan: $NTRAIN train shards, $NVAL val shards, parallel=$PAR"

# ── 1. 下载 (断点续传, 跳过已完成) ───────────────────────────────────────────
dl_one(){
  f="$1"
  dst="$PQ/$(basename "$f")"
  if [ -s "$dst" ]; then echo "skip $(basename "$f")"; return 0; fi
  curl -sL --retry 3 --retry-delay 5 -C - -o "$dst.part" "$FAST/$f" || { echo "FAIL $f"; return 1; }
  mv -f "$dst.part" "$dst"
  echo "ok $(basename "$f") $(du -m "$dst" | cut -f1)MB"
}
export -f dl_one
export PQ FAST
say "download start"
cat "$PQ/files.txt" | xargs -P "$PAR" -I{} bash -c 'dl_one "$@"' _ {} >> "$PQ/dl.log" 2>&1
NOK=$(ls "$PQ"/train-*.parquet 2>/dev/null | wc -l)
NVALOK=$(ls "$PQ"/test-*.parquet 2>/dev/null | wc -l)
say "download finished: train_shards=$NOK/$NTRAIN val_shards=$NVALOK/$NVAL"
if [ "$NOK" -lt "$NTRAIN" ] || [ "$NVALOK" -lt "$NVAL" ]; then
  say "FATAL: 下载不完整 (见 dl.log), 不进入转换"
  exit 3
fi
du -sh "$PQ" | tee -a "$LOG"

# ── 2. 转换 parquet → ImageFolder (逐 shard, 转完即删 parquet) ────────────────
cat > "$PQ/convert.py" <<'PYEOF'
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from io import BytesIO
from PIL import Image

PQ = '/root/autodl-tmp/datasets/_in1k'
OUT = '/root/autodl-tmp/datasets/imagenet1k_256'

def do_split(split, prefix):
    files = sorted(f for f in os.listdir(PQ) if f.startswith(prefix) and f.endswith('.parquet'))
    files = [os.path.join(PQ, f) for f in files]
    outdir = os.path.join(OUT, split)
    for d in range(1000):
        os.makedirs(os.path.join(outdir, f'{d:03d}'), exist_ok=True)
    nxt = [0] * 1000
    bad = 0; n = 0; t0 = time.time()
    for si, fn in enumerate(files):
        t = pq.read_table(fn, columns=['image', 'label'])
        img = t['image'].combine_chunks()
        try:
            blobs = img.field('bytes')
        except Exception:
            blobs = img.flatten()[0]
        blobs = blobs.to_pylist()
        labs = t['label'].to_pylist()
        tasks = []
        for b, lab in zip(blobs, labs):
            if not b or len(b) < 256 or b[:2] != b'\xff\xd8':
                bad += 1; continue
            lab = int(lab)
            if not (0 <= lab < 1000):
                bad += 1; continue
            p = os.path.join(outdir, f'{lab:03d}', f'{nxt[lab]:06d}.jpg')
            nxt[lab] += 1
            tasks.append((p, b))
        def w(task):
            p, b = task
            with open(p, 'wb') as f:
                f.write(b)
        with ThreadPoolExecutor(24) as ex:
            list(ex.map(w, tasks))
        n += len(tasks)
        el = time.time() - t0
        print(f'[{split}] shard {si+1}/{len(files)} imgs={n} bad={bad} '
              f'{n/max(el,1e-9):.0f} img/s elapsed={el:.0f}s', flush=True)
        os.remove(fn)
        print(f'[{split}] removed {os.path.basename(fn)}', flush=True)
    print(f'[{split}] DONE imgs={n} bad={bad} per_class_min={min(nxt)} '
          f'per_class_max={max(nxt)} wall={time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('train', 'both'):
        do_split('train', 'train-')
    if which in ('val', 'both'):
        do_split('val', 'test-')
PYEOF

say "convert train"
python "$PQ/convert.py" train 2>&1 | tee -a "$LOG"
say "convert val"
python "$PQ/convert.py" val 2>&1 | tee -a "$LOG"

# ── 3. 验收 ─────────────────────────────────────────────────────────────────
NTR=$(find "$OUT/train" -type f -name '*.jpg' | wc -l)
NVA=$(find "$OUT/val" -type f -name '*.jpg' | wc -l)
DTR=$(ls -d "$OUT"/train/*/ | wc -l)
DVA=$(ls -d "$OUT"/val/*/ | wc -l)
say "VERIFY train imgs=$NTR dirs=$DTR | val imgs=$NVA dirs=$DVA"
df -h /root/autodl-tmp | tail -1 | tee -a "$LOG"
if [ "$NTR" -gt 1200000 ] && [ "$NVA" -gt 48000 ] && [ "$DTR" -eq 1000 ] && [ "$DVA" -eq 1000 ]; then
  say "ALL DONE"; echo "ALL DONE" > "$PQ/DONE"
else
  say "FAILED counts"; echo "FAILED" > "$PQ/FAILED"
fi
