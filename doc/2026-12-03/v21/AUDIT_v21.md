# AUDIT_v21.md — v2.1（可外推位置编码 + s9bidir (256,6)）独立审计

审计员: **v21-verify**（对抗性, 不采信作者自测）
审计时间: 2026-12-03 19:16–19:34（Asia/Shanghai）
被审计对象: `/home/linaro/dsh/v20_work/v21/model_v2_1.py`
基线: `/home/linaro/dsh/v20_work/bidir/model_v2_linattn.py`（v2.0 bidir, 未改动）
合同: `v21/CONTRACT_v21.md`（19:26 修订: 删 `rope_specials`、`rope_base` 默认 100、
新增 `band_width=16` 常量）
驱动: `v21/train_linattn_1.py`（19:23 修复 `allowed_unexpected`）

> **本报告已对最终模型指纹 `md5 = 1365a42a458249f9f814bc8666343c0d`（size 160239,
> mtime 19:31:49）全量复测**；此前 `5a069382…` 版本抓到的 `band_width` 分叉已修复并复测关闭。
> 若模型再改，按 §8 命令重跑。

---

## 0. 结论摘要

| 套件 | 命令 | 结果 |
|---|---|---|
| 强回归 v2.1 learned ↔ v2.0 bidir | `python3 v21/regress_v21_vs_v20.py` | **PASS 29 / FAIL 0** |
| 独立测试（从合同出发, 101 项） | `python3 v21/verify_v21_independent.py` | **PASS 101 / FAIL 0** |
| 作者自检（用户审核第 1 步, 交叉参考） | `python3 v21/model_v2_1.py` | `[v2.1 self-test] 全部 PASS ✅` |
| 审计发现 bug | — | **2 个, 均已修复并在最终 md5 上复测关闭** |

> **一句话**: v2.1 的核心承诺全部独立验证通过 —— learned 口径与 v2.0 **逐位等价**（loss/Y_pix
> maxdiff=0.0）; RoPE 相对性质/78→76·90→88 自动维数/非旋转维原样; 33→257 行旧行坐标与 RoPE
> logits **逐元素不变**; token6 257 行 + 加性分解 `Σ_组 行 == up(48)` ≤1e-6; T/K/N 结构性外推;
> step_emb T 可外推; ckpt 往返与两条 `load_init_from` 热启动路径; 全部可训参数有梯度。
> 参数量与本审计解析重算、作者远端实测三方一致。

---

## 1. 方法与环境纪律

- 全部 **CPU + tiny 配置**（本机 ~7 G 内存, 合同明令禁止本地实例化真尺寸 474M）:
  `img_size=32, patch=8 → N=16`; `enc_dim=64, enc_depth=2, enc_heads=4`;
  `dec_dim=48, dec_depth=2, dec_heads=6 (head_dim=8)`; `K=4`; `T=3`; `max_steps=8`。
- 回归脚本只走公开接口（`LinAttnConfig/SRPhase1LinAttn/state_dict/forward/count_params`），
  不依赖 v2.1 内部实现 ⇒ 能抓"不该动的部分被动了"。
- 独立测试从**合同条款**反推断言（不照抄作者 `__main__` 自测）；真尺寸 head_dim 的 RoPE
  维数（78→76 / 90→88）与 33→257 行 logits 不变性用纯函数/小算子核对，不实例化大模型。
- 真尺寸参数量用解析式独立重算，与作者远端 CPU 实测**逐项一致**。
- GPU 未使用（合同禁令）、未写远端、未改模型/训练文件。

复现命令（`cd /home/linaro/dsh/v20_work/v21`）：

```bash
md5sum model_v2_1.py        # 期望 1365a42a458249f9f814bc8666343c0d
python3 regress_v21_vs_v20.py          # 期望 PASS 29 / FAIL 0
python3 verify_v21_independent.py      # 期望 PASS 101 / FAIL 0
python3 model_v2_1.py                  # 作者自检（仅交叉参考）
```

---

## 2. 强回归: v2.1 `pe_type="learned"` ↔ v2.0 bidir（29/29 PASS）

做法: 同一 tiny 配置分别实例化 v2.0 / v2.1(learned)；**不同随机种子**实例化后把 v2.0 的
`state_dict` 灌进 v2.1（唯一允许差异 `decoder.step_emb` `(1,3,1,48)`→`(1,8,1,48)`，补零），
`strict=True` 载入；同一输入比较 forward。

| # | 检查 | 证据（md5=1365a42a 上重跑） |
|---|---|---|
| A1/A2 | 两边都是 `BidirectionalLoopDecoder` | PASS |
| A3/A4 | T=3 一致; windows 一致 | `[(0,1),(2,2),(3,3)]` 两边相同 |
| B0 | state_dict key 集合相同 | 69 = 69, 无单边 key |
| B1 | 唯一形状差 = `decoder.step_emb` | `(1,3,1,48)` → `(1,8,1,48)` |
| B2 | step_emb 形状 = `(1,max_steps,1,dec_dim)` | `(1,8,1,48)` |
| C1/C2 | step_emb 补零后 `strict=True` 载入成功; 置零生效 | max=0.0 |
| C3 | 其余 68 个参数逐位相同 | 不同键 = `[]` |
| **D2** | **loss / recon 逐位一致** | `exact=True, maxdiff=0.000e+00` |
| **D3** | **Y_pix / F_hat / target_pix 逐位一致** | `exact=True, maxdiff=0.000e+00` |
| D4 | step_l1 逐位一致 | `maxdiff=0.000e+00` |
| E1 | 编码器参数量相同 | 113,792 = 113,792 |
| E2 | 解码器去掉 step_emb 后参数量相同 | 69,536 = 69,536 |
| E3/E4 | 解码器/总参数差 == `(max_steps−T)*dec_dim`（设计预期） | Δ=240 = (8−3)×48 |
| F1/F2 | train 模式 forward+backward: loss=0.806682 有限; 无零梯度参数 | `零梯度=[]` |

**结论**: "不该动的部分一点没动" 独立复现；参数 +240 完全可解释（step_emb 表变长）。

---

## 3. 独立测试明细（**101 PASS / 0 FAIL**, md5=1365a42a）

### 3.1 合同接口面 + band_width（8/8 PASS）
| # | 检查 | 结果/证据 |
|---|---|---|
| 0.1 | `PE_TYPES == ('rope2d','sincos2d','learned')` | PASS |
| 0.2 | `FSQ_LAYOUTS == ('groups48','token6')` | PASS |
| 0.3 | cfg 字段 `pe_type/rope_base/rope_dim/band_width/max_steps/fsq_layout` | 全存在 |
| 0.4 | 默认值 = rope2d / 64 / 100.0 / 0 / **16** / groups48 | PASS |
| 0.5 | `cfg.rope_base` 传到 encoder/decoder 的 `RoPE2D`（非写死） | 777 ⇒ 两侧 `.base==777.0` |
| **0.6** | **`band_width=6`（非默认）两侧一致**（修复前为 8/16 分叉 = BUG-2） | encoder=6, decoder=6 |
| **0.7** | **band_width=6 端到端 forward 有限 + 两侧坐标同源** | loss=0.8177, 坐标 `torch.equal=True` |
| **0.8** | `cfg.to_dict()`→重建（ckpt cfg 重建口径）保留 band_width 且两侧一致 | (6,6,6) PASS |

### 3.2 RoPE（14/14 PASS）
| # | 检查 | 证据 |
|---|---|---|
| 1.1–1.3 | `rope_dim_auto`: 78→**76**, 90→**88**, 16→16, 6→4, 4→4, 2→0; `RoPE2D(78/90).rope_dim=76/88` | PASS |
| 1.4 | RoPE 零可学习参数; `inv_freq` 不持久化 | PASS |
| **1.5** | **相对性质**: 全体 (i,j) q·k 在坐标同平移 (7,5)/只 y+11/只 x+13 下不变 | `5.56e-07 / 1.98e-07 / 4.76e-07`（相对） |
| 1.6 | 反例: 只改一个 token 相对位移 ⇒ q·k 必变 | `2.72e-01` |
| 1.7 | 非旋转尾维逐位原样（78→76, 后 2 维） | `torch.equal=True` |
| 1.8 | 轴分解: y 全同 ⇒ 前 d_axis 维一致; x 不同 ⇒ 后 d_axis 维不同 | `0.0` / `2.45` |
| 1.9/1.10 | tiny 模型 enc/dec rope_dim=16/8; learned 无 rope | PASS |
| 1.11–1.13 | `sincos2d`: (1,L,64)、手算公式逐值一致、轴分离 | `1.86e-09` |

### 3.3 坐标（11/11 PASS）
`position_coords(n_prefix, h, w, w_band=16)`:
- 2.1–2.6: 行数 = n_prefix+h·w（21）; band = `(h+i//16, i%16)`; **cls=0 行=(h,0)**;
  patch = `(j//w, j%w)`; band/patch 不重叠; 行内无重复（续接）。
- 2.7–2.8: token6 的 13 行 band：`position_coords(13,4,4)` 行数 29, 行 = `(4+i//16, i%16)`。
- **2.10 干净外推**: `position_coords(33,14,14)[:33] == position_coords(257,14,14)[:33]`
  **逐位 True**（33→257 行旧行坐标不变）。
- 2.11: 257 行末端: 第 255 行=(29,15), 第 256 行=(30,0)。2.9: long。

### 3.4 外推（10 PASS + 1 设计性说明）
| # | 检查 | 证据 |
|---|---|---|
| 3.1 | **同一构造** encoder forward N=16→64 与 16→4（rope2d） | `(2,1,64)/(2,4,64)` 有限 |
| 3.2 | sincos2d encoder 同构造 N=16→64 | PASS |
| 3.3 | 全模型同构造 forward 不同 N | 被 v2.0 `assert H==img_size` 拒绝; **设计约束**, 见 NOTE-1（非 v2.1 回归） |
| 3.4 | 同一份权重迁 N=64/N=4：唯一缺 `decoder.query_base`（身份表），其余全迁移，forward 有限 | missing=`['decoder.query_base']`; Y_pix (1,3,64,192)/(1,3,4,192) |
| 3.5/3.6 | **T 外推**: T=3↔T=5 同一权重 `strict=True` 双向互换 | T5 Y_pix=(1,5,16,192) |
| 3.7 | **不同 K**: K=4→6 唯一缺 `encoder.special_tokens`, forward 正常 | loss=0.8251 |
| **3.8** | **token6 真结构**: tiny 维数复刻 K=32,G=8,T=8 ⇒ memory 行数 **257** | prefix zs (1,256,64); last_spec_in (1,257,48); Y_pix (1,8,16,192) |
| 3.9/3.10 | `mem_rows_full=257 / coded_rows_per_image=256`; bits=**4103.21** | PASS |
| **3.11** | **干净外推（位置编码核心）**: 33→257 行时, 旧 33 行 + patch 的 **RoPE q·k logits 逐元素不变**（真尺寸 head_dim=90） | `max|Δ| = 0.00e+00` |

### 3.5 token6 语义（9/9 PASS）
| # | 检查 | 证据 |
|---|---|---|
| **4.1** | `Σ_g up_grouped(codes)_g == up(48 维码字)`（同一份 up 权重, 无 bias） | `max|Δ| = 9.54e-07 ≤ 1e-6` |
| **4.2** | 模型层: token6 每 token 的 8 行求和 == groups48 `fsq.up(48)` | `max|Δ| = 4.77e-07` |
| 4.3 | token6 z_cls 行 == `fsq_cls_mod(z_cls)` | PASS |
| **4.4** | flat=1: 8 步的 (z_cls, 257 行) **逐位一致** | `torch.equal` 全 True |
| **4.5** | nested(flat=0): 第 t 步**未披露 group 的码行 == 0**（已披露行非全 0） | 8 步全 PASS |
| 4.6 | nested 末步（全披露）按 token 求和 == up(48) | `4.77e-07` |
| 4.7 | nested 每步 memory 行数仍 = 257 | PASS |
| 4.8/4.9 | groups48 与 token6 **参数量相同**(190,438/190,438)；token6→groups48 `strict=True` 可载入 | PASS |

### 3.6 step_emb（5/5 PASS）
`(1,8,1,48)` 零初始化（learned 同）；T=3 时把第 3..7 行随机化 forward **逐位不变**（未用行不用）；
T=5 forward 正常。

### 3.7 参数 / 合同 §3 公式（12/12 PASS）
- 6.1 新审计 key `pe_type / fsq_layout / mem_rows_full / coded_rows_per_image` 均存在。
- 6.2 groups48: `mem_rows_full=1+K=5`, `coded_rows=K=4`；6.3 learned `pe_type='learned'`。
- **6.4 learned − rope = N·enc_dim + N·dec_dim + (K+1)·dec_dim = 2,032**（tiny 精确）。
- **6.5 v2.0→rope 编码器少 N·enc_dim = 1,024**（去 pos_embed）。
- **6.6 v2.0→rope 解码器差 = 768**（按公式含 `(max_steps−T)` 项）。
- 6.7–6.11 **真尺寸解析独立重算 == 作者远端 CPU 实测**:
  - s9(token6,T=8): enc **244,319,766** / dec **228,558,784** / total **472,878,550**；
  - rope T=16(s2): enc 244,184,928 / dec 228,558,784 / total 472,743,712；
  - learned(max_steps=16) == v2.0: 244,429,536 / 228,819,424 / 473,248,960；
  - rope 比 learned 少 260,640 = query_pos 282,240 + mem_pos 47,520 − step 表 69,120。
- 6.12 token6 与 groups48 `count_params` 除审计键外全同。

### 3.8 ckpt / 热启动（6/6 PASS, 最终 md5 复测）
| # | 检查 | 证据 |
|---|---|---|
| 7.1 | rope2d ckpt roundtrip `strict=True` 后 forward 逐位相同 | PASS |
| 7.2 | token6(257 行) ckpt roundtrip `strict=True` 后 forward 逐位相同 | PASS |
| 7.3 | `train_linattn_1.py` 静态 allowed 含 4 个位置 key | 4/4 命中 |
| **7.4** | **v2.1 learned ckpt → rope 模型**: 3 张 learned 位置表走 `allowed_unexpected` 成功载入 | unexpected=3 位置 key, missing=[] |
| **7.5** | **v2.0 ckpt → v2.1 rope(token6) 模型**: unexpected 仅 3 张位置表; missing 仅 step_emb+fsq.*（形状差走 mism 重初始化） | 成功载入 |
| 7.6 | v2.1 groups48 → token6（真实 s2→s9 热启动口径）: 无 missing/unexpected | `[] / [] / []` |

### 3.9 梯度（6/6 PASS）
rope2d / sincos2d / learned / token6(flat) / token6(nested, K=4,G=3) /
token6 真结构(K=32,G=8,T=8 nested)：一次 forward+backward 后
**全部可训参数**（含 `fsq.down/up`、`fsq_cls_mod`、`step_emb`、每层 qkv）有非零有限梯度；
真结构 BPTT 8 步 × 257 行反传无 None/NaN。

---

## 4. Bug / 问题清单（含行号与状态）

### BUG-1（**CLOSED — 已修复并复测**）`load_init_from` 的 unexpected 语义写反
- 文件: `v21/train_linattn_1.py`（非模型文件）。
- 旧实现: `load_state_dict` 后先 `assert not unexpected`, 而 allowed 集合只作用于 `missing`
  ⇒ **learned ckpt 里 3 张长度绑定位置表对 rope 目标是 unexpected（ckpt 多出），不是 missing**,
  于是 v2.0/learned→rope 热启动直接 `AssertionError: ckpt 有多余 key`。
- 复现（修复前）: `missing=[] unexpected=['encoder.pos_embed','decoder.mem_pos','decoder.query_pos']`
  → 崩。影响: 计划三臂（s1 from scratch、s2/s9 均 v2.1→v2.1 rope/token6）**不经过该路径,
  不阻塞训练**; 但作者文档声称支持的方向当时不可用。
- 修复: v21-train 19:23 `:952 allowed_unexpected=...` + `:953 assert set(unexpected) <= ...`,
  docstring 同步改正。**本审计 19:24 动态复测 7.4/7.5/7.6 全 PASS** → **CLOSED**。

### BUG-2（**CLOSED — 已修复并复测**）`cfg.band_width` 只传 encoder、未传 decoder（静默分叉）
- 文件/行号: `model_v2_1.py:2028-2031` `_pe_kw` 缺 `band_width`（旧 `5a069382` 版）;
  对照 `_build_encoder` 已传 ⇒ `band_width≠16` 时两序列 band 坐标口径不同, forward 静默不报错。
- 复现（修复前）: `band_width=8` → cfg=8, encoder=8, **decoder=16**。
- 影响: 三臂用默认 16 **不受影响**；但 CLI 已暴露 `--band_width`（`train_linattn_1.py:499`）,
  非默认值会踩。属静默错误（比崩更危险）。
- 修复: `_pe_kw` 增加 `band_width=int(getattr(cfg,"band_width",16))`（并顺手把死兜底
  `10000.0→100.0`）。**本审计在最终 md5=1365a42a 上复测 0.6/0.7/0.8 全 PASS**:
  `band_width=6` 时 encoder=6/decoder=6、端到端 forward loss=0.8177、cfg 重建 (6,6,6)
  → **CLOSED**。

### DOC-1（**CLOSED — 已修**）CONTRACT 坐标段落与模型头部注释已改 `band_width`
- Lead 在 `1365a42a` 版修复: `CONTRACT_v21.md:28/:30` 与 `model_v2_1.py:383` 的
  `i//w`/`idx//w` 已统一为 `band_width`；实现/字段表本来就正确。
- 本审计在最终 md5 上 grep 确认已无 `i//w`/`idx//w` 残留 → **CLOSED**。

### DOC-2（**已修**）`_pe_kw` 死兜底 `rope_base=10000.0` 与 cfg 默认 100.0 不一致 → 已改 100.0。

### DOC-3（**基本 CLOSED — 合同已改；模型 :415 注释仍留旧措辞, 纯注释非功能**）
- 实际 band 行: row 0 是 z_cls（坐标 `(h,0)`），256 个码行是 row 1..256 ⇒ 跨 y=h..h+16
  共 17 条 band 线（**不是** 18 条；本审计 19:31 复核后修正了自己的计数）。
- Lead 已把 `CONTRACT_v21.md:24` 改为精确表述（"cls=第 0 行，码行 1..256，跨 y=h..h+16
  共 17 条 band 线"）✓；但 `model_v2_1.py:415` 的 docstring 仍保留"256 个码行 = 16×16 整块"
  旧措辞（纯注释, 不影响任何行为/测试; Lead 声明 1365a42a 后不再改模型 ⇒ 本审计接受现状,
  不因此判 FAIL）。
- 不影响已验证性质（"行坐标只由行下标决定 / 33→257 前 33 行不变"逐位成立, 见 2.10/3.11）。

### NOTE-1（设计约束, 非 bug）全模型"同构造换 N"
- `forward` 沿用 v2.0 `assert H==img_size`；且 `decoder.query_base (196,1440)` 按合同是
  **身份表**（非位置表）⇒ 换 N 必须新建 query 行。**位置编码**可外推成立
  （3.1/3.2/3.4/3.11 已证），**整模型换分辨率**不成立。作者报告 §5.2 已如实说明。

---

## 5. 本地无法验证 / 未覆盖（诚实清单）

1. **真尺寸(474M)实例化与 GPU 前向**：受 7 G 内存/合同禁令限制未本地跑；真尺寸仅做
   **解析参数核对**（与作者远端 CPU 逐项一致）。
2. **真尺寸 learned↔v2.0 逐位等价**：只在 tiny 证明；真尺寸 244M 编码器需远端一次前向对拍。
3. **分布式/DDP、bf16 autocast**：本审计 fp32 CPU, 未覆盖 bf16 数值与 DDP 行为。
4. **训练收敛/质量**：不属本审计；`rope_base=100 / band_width=16` 是新默认, 无消融。
5. **s9 token6 GPU 显存/吞吐**：未测（禁 GPU）；明天首跑最大不确定性（风险 1）。
6. 作者自检 `python3 model_v2_1.py` 在最终 md5 上跑通（交叉参考）；其 `[4]` 处有一行
   `float(tensor)` 的 Python UserWarning（不影响结果, 仅自测代码卫生）。

---

## 6. 用户明天审核时最该盯的 3 个风险点

1. **s9 token6 (257 行 × T=8) 的 GPU 可行性与成本 —— 链末失败代价最高。**
   每步序列 257+196=453 tokens × depth 9 × 8 步 BPTT（+grad checkpoint），比 v2.0 s9
   （33+196 行）明显更重，报告估 s9 ≈ 8h。若 OOM 只能靠 preflight 的 accum 2→4 兜底
   （会改变有效 batch/学习率口径）。**明天先看** `preflight_v21.sh` s9 smoke 的峰值显存/步速,
   以及 `$ST/v21_s9.log` 前 100 步 step/s, 再决定是否放行 3 ep。
2. **3 个新 PE 默认值（rope_base=100 / band_width=16 / partial RoPE 76、88）没有消融对照,
   且"可外推"是结构性、不是分布性。** 数学性质本审计已证；但 base=100 与 v2.0/主流 10000
   差异大, 直接影响 13 层编码器从零训练的动力学；且没有随机化 N/行数/T 的训练,
   模型没见过 448² 或 512 行；解码器 query 数仍写死 196。**建议**把 s1 前 1–2k 步 loss 与
   v2.0 s1 同量级对拍作门禁；异常时第一嫌疑是 `rope_base`/partial 维数。
3. **真尺寸与热启动链只在 tiny 上端到端证明过。** 逐位等价、257 行语义、s2→s9 载入均为
   tiny 证据；真尺寸仅参数解析一致。**建议**远端补 3 条一次性检查：
   (a) 真尺寸 v2.1 learned ckpt 与 v2.0 同一 batch 1 步 forward `Y_pix` 对拍；
   (b) 用真实 `v21_s2/ckpt_best.pt` 跑一次 `load_init_from` 到 token6 模型；
   (c) 真尺寸 `count_params()`/`mem_rows_full` 与 §3.7 数字对拍。

---

## 7. 提交前 checklist

- [x] BUG-2（`_pe_kw` 加 `band_width`）**已修, 最终 md5 复测通过**。
- [x] BUG-1（`allowed_unexpected`）**已修, 复测通过**。
- [x] DOC-1: `CONTRACT_v21.md:28/:30` 与 `model_v2_1.py:383` 的 `w` → `band_width`（已修）。
- [x] DOC-3: 合同已改精确表述；`model_v2_1.py:415` docstring 仍留旧措辞（纯注释, 不阻塞）。
- [ ] 确认 s9 token6 preflight smoke 的显存/步速（风险 1）。
- [ ] （建议）远端补真尺寸 learned↔v2.0 一步对拍 + 真实 s2 ckpt 的 token6 热启动（风险 3）。
- [ ] 若要干净分离 (256,6) 布局效应: 加跑 groups48-rope2d 对照臂（作者报告 §6 已提议）。

---

## 8. 模型若再变更后的复测命令

```bash
cd /home/linaro/dsh/v20_work/v21
md5sum model_v2_1.py train_linattn_1.py CONTRACT_v21.md
python3 regress_v21_vs_v20.py          # 期望 PASS 29 / FAIL 0
python3 verify_v21_independent.py      # 期望 PASS 101 / FAIL 0
```

*本报告所有 PASS/FAIL 均由上述两个脚本的可复现输出支撑（当前模型 md5=1365a42a）;
作者 `__main__` 自测仅作交叉参考, 不作为本审计证据。*
