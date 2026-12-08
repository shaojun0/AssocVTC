# annotated/ 摘录规则

本目录三个 `.py` 是**逐字摘录**，不是可运行代码。

## 规则

1. 每段以一行标记开头：`# ╔══ EXCERPT NN  <源文件> L<a>-<b> ══╗`，`<源文件>` 是相对仓库根的路径。
2. 标记下方是 `# ▶ 在干什么（为什么）` 注释块（**不是源码**）。
3. 然后 `# ── verbatim 开始 ──` / `# ── verbatim 结束 ──` 之间就是源文件 `L<a>`–`L<b>` 的**原始行**，
   一字未改（包括缩进、空行、原注释）。
4. 结束标记之后是 `# ◀ 形状 & 坑` 注释块（**不是源码**）。
5. 摘要**全部由脚本生成**：`open(src).readlines()[a-1:b]` 切片，写出后再读回、与源文件逐行比对，
   不一致则生成失败。禁止手工抄写或补写任何一行源码。

## 为什么不能 import

摘录保留了原始缩进（片段多来自函数体内部），因此文件不是合法模块；
请把它当「带注释的代码切片」读，需要跑代码请用仓库根的原文件。

## 行号映射（重要）

| 摘录取自 | 行号基准 | 与训练机文件的关系 |
|---|---|---|
| `model_v2_2.py` | 仓库根 `model_v2_2.py`（2,866 行） | = 训练机 `model_v2_1_gan.py` 正文逐位相同，仅多 18 行注释头 ⇒ **训练机行号 = 本文件行号 − 18** |
| `tools/v21_s9g48k/train_linattn_1_gan.py` | 仓库内该文件（1,845 行） | = 训练机同名文件 + 8 行注释头 + import 改为 `model_v2_2` ⇒ 训练机行号 ≈ 本文件行号 − 8 |
| `patchgan.py` | 仓库根（137 行） | 与训练机逐位相同 |

`model_v2_1.py`（2,839 行）**没有**额外注释头，所以「v2.1 行号 = v2.2 行号 − 头部行数差」不成立，
需要对照时请直接用 `diff/model_v2_2_vs_v2_1.patch` 的 hunk 头（`@@ -a,b +c,d @@`）。

## 自查命令（任何人可重跑，纯标准库）

```bash
cd /home/linaro/dsh/AssocVTC_push
python3 - <<'PY'
import re, os
root = "."
files = ["model_fsq_decode_excerpt.py", "train_step_excerpt.py", "gan_module_excerpt.py"]
base = "doc/2026-12-08/review/annotated"
tot = 0
for f in files:
    L = open(os.path.join(base, f), encoding="utf-8").read().splitlines()
    i = n = 0
    while i < len(L):
        m = re.match(r"# ╔══ EXCERPT (\d+)  (\S+) L(\d+)-(\d+) ══╗", L[i])
        if not m:
            i += 1; continue
        src, a, b = m.group(2), int(m.group(3)), int(m.group(4))
        k = L.index("# ── verbatim 开始 ──", i)
        body = L[k + 1:k + 1 + (b - a + 1)]
        assert L[k + 1 + (b - a + 1)] == "# ── verbatim 结束 ──", (f, i)
        ref = open(os.path.join(root, src), encoding="utf-8").read().splitlines()[a - 1:b]
        assert body == ref, ("MISMATCH", f, src, a, b)
        print(f"  [OK] {f} #{m.group(1)} {src} L{a}-{b} ({len(body)} 行)")
        n += 1; i = k
    print(f"{f}: {n} 段全部逐行一致"); tot += n
print("总段数 =", tot)
PY
```

期望输出：`model_fsq_decode_excerpt.py: 12 段` / `train_step_excerpt.py: 11 段` /
`gan_module_excerpt.py: 4 段` / `总段数 = 27`。

## 段目录

- `model_fsq_decode_excerpt.py`（12 段）：FSQ 数学 / `_build_fsq` / `__init__` 开关与 `_flat_steps` /
  `quantize_code` / `quant_prefixes`（flat 分支）/ 解码器循环三段 / `decode` 的 mem_per_step 与逐步 L1 /
  码率与审计键。
- `train_step_excerpt.py`（11 段）：`denorm01` / `_parse_step_sel` / GAN 初始化 / lr 与累积边界 /
  λ 跨 micro 共享 / forward 与四个开关 / 逐解码步图像与感知 / 对抗项与自适应 λ / 反传–clip–skip–step /
  D 更新 / 日志字段。
- `gan_module_excerpt.py`（4 段）：D 结构 / D 初始化与 broadcast / `g_adv_loss` + `update_d` （hinge）/
  `last_layer_weight` + `grad_ratio` + `lam_at`。
