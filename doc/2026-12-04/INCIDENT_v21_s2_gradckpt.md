# 事故记录：v21_s2 梯度爆炸（dec_grad_ckpt 重算路径）与修复

- 时间：2026-12-04 15:19 启动 → 17:57 人工 kill → 18:21 修复后重启
- 涉及：`v21_s2`（v2.1 链第二阶段）；`v21_s9` 同风险，一并改
- 结论：**v2.1 下 `--dec_grad_ckpt 1` 不可用**（MUSA/bf16 + 热启动，checkpoint 重算
  路径反向把梯度放大到 1e18~inf，`--skip_grad 50` 护栏把 100% 优化步全部跳过）。
  修复 = 关掉梯度重算（`--dec_grad_ckpt 0`），显存仍够（29.4G/49G）。

## 1. 症状

12-04 15:19 启动的 v21_s2（`--init_from v21_s1/ckpt_best.pt`、T=16 fixed/block2、
`--dec_specials_carry 0`、**`--dec_grad_ckpt 1`**）从第 1 步起：

| 指标 | 实测 |
|---|---|
| `n_skipped` | step1 起每一步都跳过 → step1480 时 **1480/1480** |
| `grad_norm` | 1.1e15 → 5e13 → … → 3e17（clip 前的值） |
| `loss` | 恒在 0.85–0.96 之间抖动，**从不下降**（权重一步没更新） |
| 速度 | 10 img/s，ETA 17.2h（若跑完也是废模型） |

即：不是"学得慢"，是**优化器一步都没走**。17:57 kill 原 run + 原 chain，
原目录保留为 `v21_s2_broken_gradckpt_20261204/` 作证据。

## 2. 定位（单卡 2 步探针，`DIAG_GRAD=1`，lr=1e-12 只测梯度）

| 组 | 配置 | grad_norm | 分组范数（enc / dec_mem / stack / head） |
|---|---|---|---|
| A | init_from s1 + T=16 + **grad_ckpt=1** | **4.3e18 → inf** | 9e17 / 1.8e18 / 1.2e18 / **0.57** |
| B | init_from s1 + T=16 + **grad_ckpt=0** | **1.37** | 0.26 / 0.24 / 0.63 / 0.57 |
| C | 从 0 + T=16 + grad_ckpt=1 | 1265 | 71 / 87 / 436 / 0.20 |
| D | init_from s1 + T=1 + grad_ckpt=0 | 0.10 | 0.03 / 0.02 / 0.02 / 0.08 |

关键证据：**A 与 B 的 forward 逐位相同**（同 step loss = 0.7996 / 0.8117），
**只有 backward 差 1e18**；且只有 `dec_head`（像素头）梯度正常，从 decoder 主体
往编码器方向逐级放大——说明问题出在**反向重算**，不是前向数值爆炸。

- v2.0 s2 用同样的 `--dec_grad_ckpt 1` 从 0 训练，`skipped` 全程 0（458 min/6ep 正常）；
- 区别在调用形式：v2.0 是 `checkpoint(layer, y, mem)`（`model_v2_linattn.py:1112`），
  v2.1 改成闭包 `checkpoint(lambda s, _c=coords: blk(s, coords=_c), seq, use_reentrant=False)`
  （`model_v2_1.py:_blocks_forward`，RoPE 需要把 `coords` 带进重算）；
- 在当前 torch-MUSA 构建上，**该闭包形式的重算路径反向不可用**（未进一步二分到
  torch 层；已用对照实验证明"关掉即正常"，先按工程修复走）。

## 3. 修复与验证

改动（仅两行 + 注释）：

- `v20_224_run_s2_v21.sh`：`--dec_grad_ckpt 1` → **`--dec_grad_ckpt 0`**
- `v20_224_run_s9_v21.sh`：同上（s9 T=8 同风险，一并关）
- 其余全部不动（s2 仍按 CONTRACT §5 从 `v21_s1/ckpt_best.pt` 热启动）

验证 1（s2 正式配置，4 卡 40 步，18:09）：`gn=0.22–0.80`、**skip=0**、
loss 0.90→0.51、vram 29.4G/49G、13 img/s → 通过。
验证 2（s9 token6 257 行，4 卡 3 步，18:18）：`gn=3.0→0.27`、skip=0、
vram 32.4G、8 img/s；`init_from` 只缺 FSQ 新参数（`fsq.down/up`、`fsq_cls_mod.*`，
共 134,838 参数，符合预期）→ 通过。

修复后 s2 于 **18:21 重启**（新链 `v20_224_chain_v21_restart_s2.sh`，跳过已完成的 s1，
s2 → s9 → 三档 rFID → SUMMARY）。18:24 抽查 step1–40：gn 1.2–1.7、loss 0.95→0.65、
vram 29.4G，正常。

## 4. 新时间线（按实测速度）

| 阶段 | 状态 | 速度 | ETA |
|---|---|---|---|
| v21_s1 | ✅ 完成（12-04 15:19） | 87 img/s | 45ep/17.5h，val **32.36 dB** |
| v21_s2 | 🔄 18:21 重启 | 13 img/s | 6ep ≈ 15–16h → **12-05 09:40–10:40** |
| v21_s9 | 待 | 8 img/s | 3ep ≈ 12–13h → **12-05 22:00–23:30** |
| rFID×3 + SUMMARY | 待 | — | **12-06 00:00–01:00** |

原计划（12-05 07:30–10:30 出 s9）因本次事故 + 速度比预期慢约 1.6×（RoPE + 关重算）
推迟约 1 天。

## 5. 口径影响（诚实标注）

- s2/s9 的**优化目标与 CONTRACT 完全一致**；关掉的只是梯度重算（数学等价，仅省显存的
  实现手段），不影响"学什么"；与 v2.0 的对比仍是 RoPE / token6 两个自变量。
- 速度慢的约 1.6× 尚未归因到 RoPE 还是"关重算"，若要追平 v2.0 的 8.2h，需要后
  续做一次"修好的重算路径 / 关重算 / learned-PE"三方速度对照（不阻塞当前链）。
- 本事故不涉及数据、评测协议与比特口径（s9 仍是 4,103.2 bit/图、257 行）。

## 6. 证据位置

- 原 s2 日志：`/root/autodl-tmp/v20_224/v21_s2_broken_gradckpt_20261204/`（含 ckpt_last）
- 探针：`/root/autodl-tmp/v20_224/probe_s2/{A_init_T16_ckpt1,B_init_T16_ckpt0,`
  `C_noinit_T16_ckpt1,D_init_T1_ckpt0}/`、`probe_s2_grad.out`、`gpu4_40step/`、`s9_gckpt0_3step/`
- 改后脚本：本目录 `../2026-12-03/v21/artifacts/code/`（s2/s9 wrapper + restart chain）
