# HANDOFF — v2.1（可外推位置编码 + s9bidir (256,6)）· 2026-12-03 19:25

> 用户 19:11 下班留言：编码器+解码器都换可外推位置编码；先调研主流方案；s9bidir 采用 (256,6)；
> 代码作为 `model_v2_1.py` 提交；明天审核。
> **本文件给明早的自己和用户看：东西在哪、在跑什么、出问题怎么回滚/修。**

## 1. 一句话状态
- 代码定稿并已上传远端；自检/回归/远端 CPU 全 PASS；**夜间编排已启动**（`night_v21.sh`，job 在跑），
  会等旧 v2.0 s9 训完 → rFID → 方差分解 → v2.1 preflight（3 段 20 步 GPU smoke）→ 自动起
  **v21_s1(45ep) → v21_s2(6ep) → v21_s9(3ep, (256,6))** 链 → 三档 rFID → `SUMMARY_v21.md`。
- 用户审核入口：`v21/REPORT_v21_pending_review.md`（说明+偏离清单+建议动作）、
  `v21/POS_ENC_SURVEY.md`（调研）、`v21/model_v2_1.py`（代码，自带 `python3 model_v2_1.py` 自检）。

## 2. 文件与 md5（本地 `/home/linaro/dsh/v20_work/v21/` = 远端同 md5）

| 文件 | md5 | 远端位置 |
|---|---|---|
| model_v2_1.py | `1365a42a458249f9f814bc8666343c0d`（含 band_width→decoder 修复） | `/root/AssocVTC_tok448/` |
| train_linattn_1.py | `5276fef4a159a8a5f57267dfe303e649` | `/root/AssocVTC_tok448/` |
| fast_rfid_1.py | `e681b562f0a4a7ad41bd9084dd88fa1b` | `/root/AssocVTC_tok448/` |
| preflight_v21.sh | `dcd904f26dd2b653e8807e2279f696ff` | `/root/autodl-tmp/` |
| v20_224_chain_v21.sh | `f81e6a87ffc4ef881dc7ac4c910b8b24` | `/root/autodl-tmp/` |
| v20_224_run_s{1,2,9}_v21.sh | `3f91f615…` / `3f8b1f37…` / `e6346d72…` | `/root/autodl-tmp/` |
| night_v21.sh | — | 本地 `/home/linaro/dsh/v20_work/`（后台 job 在跑） |

**v2.0 canonical 文件与旧 run 目录一个字节都没动**（v2.1 独立文件名，preflight 不换名/不备份）。

## 3. 关键设计（审核对照用；详见 REPORT §1–§2、CONTRACT §1–§2）
- `pe_type="rope2d"`：编码器（patch q/k）+ 解码器（整条序列 q/k）2D 轴向 RoPE；
  head_dim 78→**76**（38+38）、90→**88**（44+44），余 2 维不转（partial RoPE）。
- `rope_base=100.0`（不是 10000：网格 14×14、band 坐标 ≤~30，base 太大后一半频率对不转）。
- band 坐标 `(H+i//16, i%16)`，`band_width=16` **常量** ⇒ 33 行→257 行时旧行坐标逐位不变。
- `max_steps=64`：`step_emb (1,64,1,D)` 零初始化 ⇒ T 自由；s2(T=16→s9(T=8) 复用前 8 行。
- `fsq_layout="token6"`：(256,6) 行式 memory = **257 行**；`up` 按组切片，`Σ_g 行 == up(48)`（1.2e-7）；
  FSQ 参数形状与 v2.0 完全相同。`fsq_flat=1` ⇒ 8 步纯迭代（与旧 s9 同信息调度/同 4,103.2 bit）。
- 参数量：v2.1 s2 = 472,743,712（v2.0 = 473,248,960，少 50.5 万）；
  v2.1 s9(token6) = 472,878,550，与 groups48 同形可 strict 互换。

## 4. 验证记录（跑过的命令，出问题先复跑这些）
```bash
# 本地（tiny CPU，2 分钟）
python3 /home/linaro/dsh/v20_work/v21/model_v2_1.py          # 5 组自检全 PASS
python3 /tmp/regress_quick.py                                # learned 口径 vs v2.0：maxdiff=0.0
# 远端（CPU）
python /root/AssocVTC_tok448/model_v2_1.py                   # 同 self-test, py3.10 通过
python /root/AssocVTC_tok448/param_check_v21.py              # 真尺寸参数表
```
独立验证（另一名 agent）：`v21/verify_v21_independent.py`、`v21/regress_v21_vs_v20.py`、
审计报告 `v21/AUDIT_v21.md`（含 PASS/FAIL 与遗留问题清单）。

## 5. 正在跑什么 / 明早看哪
| 时间点（预计） | 事件 | 文件 |
|---|---|---|
| 20:3x | 旧 v2.0 s9-flat8 训完（3ep, 22.09dB ep1） | `$ST/status_s9flat8` rc=0 |
| 20:4x | s9 rFID 8 档（n=5000） | `$ST/eval/s9flat8_rfid.json` |
| 21:0x–22:0x | 方差分解 s2/s6/s9（GPU0） | `$ST/eval/decomp_{s2,s6,s9}.{json,md}` |
| 22:0x | v2.1 preflight（3 段 20 步 smoke，含 OOM 兜底） | `$ST/PREFLIGHT_OK_v21` / `preflight_v21.log` |
| 22:1x | 起链 v21_s1（45ep, T=1） | `$ST/chain_v21_status`、`$ST/v21_s1.log` |
| 12-04 傍晚 | v21_s2（6ep, T=16） | `$ST/v21_s2.log` |
| 12-05 下午 | v21_s9（3ep, (256,6) T=8）→ 三档 rFID → SUMMARY | `$ST/DONE_v21`、`$ST/eval/SUMMARY_v21.md` |

**总进度只看两处**：本地 `/home/linaro/dsh/v20_work/night_v21.log`（每 15 min 一行）+
远端 `$ST/chain_v21_status`。

## 6. 失败排查 / 回滚（failure playbook）
1. **preflight 失败**（`PREFLIGHT_FAILED_v21`）：看 `$ST/preflight_v21.log`；若是 s9 token6 OOM，
   preflight 已自动 accum 2→4 重试并改 run 脚本（`$ST/v21_s9_accum`）。若仍失败 ⇒ 链不会起，
   旧 v2.0 结果已出（eval/ 里）。修复后手动 `bash /root/autodl-tmp/preflight_v21.sh` 再起链。
2. **链中某段 rc≠0**：看 `$ST/v21_sN.log` 尾部；run 脚本自带 ≤5 次从 `ckpt_last.pt` 自动 resume。
   手动续训：`bash /root/autodl-tmp/v20_224_run_sN_v21.sh`（有 ckpt_last 就续）。
3. **完全回滚到 v2.0**：什么都不用做——v2.0 文件/ckpt 未被触碰。停止 v2.1 链：
   `pkill -f 'v20_224_chain_v21'` + `pkill -f train_linattn_1`。
4. **改代码后重训**：v2.1 是独立文件；改完重跑 preflight；已有 ckpt 里存了完整 cfg，
   代码改动不会污染。但注意若改了模型结构 ⇒ 旧 ckpt 需从更早阶段重跑（看 ckpt cfg）。
5. **绝不并发 GPU 任务**（incidents.md 有先例）：rFID / decomp / preflight / 链 都是串行设计的。
6. **已加挂死看门狗（2026-12-03 19:30）**：三个 v2.1 run 脚本在 torchrun 后台作业外各加一个
   60s 轮询的 watchdog——训练日志 `WATCHDOG_STALE_S`（默认 1200s=20min）没更新就 kill 训练，
   由外层 attempt 循环从 `ckpt_last.pt` 自动 resume（≤5 次）。原因见下面的"事故记录"。
   阈值可用环境变量改：`WATCHDOG_STALE_S=1800 bash v20_224_run_s2_v21.sh`。

### 6.1 事故记录：旧 v2.0 s9 在 ep2 边界挂死（2026-12-03 19:10–19:26）
- 现象：step 3800（19:10:46）后日志停 15 min，但 4 张卡都 99%、每个 rank CPU 237% 且 CPU time
  持续增长；ep1 同一边界 val 只花 ~16 s ⇒ 判定为 MUSA/MCCL **挂死**（busy-poll），不是慢 val。
- 处置：kill 训练进程 → run wrapper 按设计写 `attempt 1 rc=1` 并 **自动 attempt 2 --resume ckpt_last**
  （step 3600，损失约 200 步 ≈ 8 min）。19:26:31 恢复训练。
- 连带修复：夜间编排的 RC 判定原先用"任意 rc="，会被中间 `attempt N rc=...` 骗到而 fail；
  已改为只认 wrapper 终局行 `^[s9flat8] rc=`。
- 若明早 s9-flat8 的 `ckpt_best.pt` 仍是 ep1（22.09dB）：说明 ep2/ep3 的 epoch 末 val 又挂过，
  watchdog 已让它 resume；最终 ckpt_last（ep3）可单独用 `fast_rfid.py --ckpt .../ckpt_last.pt`
  评测，不必等 val。
- v2.1 链同样有这个风险（s2 的 T=16 val 3-5 min、s9 的 T=8），watchdog 已就位。

## 7. 明天审核后可能的三件事（按用户决定）
1. `--rope_base` 拍板（现 100；备选 32/64/256）——改一个 flag 重跑即可。
2. 加跑 **s9-v21-groups48 对照臂**（同 v21_s2 起点、同 rope2d，只换 `--fsq_layout groups48`）：
   能干净分离"布局 (256,6)"与"位置编码"两个自变量。约 3ep/8h，等主链跑完 GPU 空出来即可。
3. 偏离清单（REPORT §5）：编码器 special 是否该旋转；步条件是否换成连续进度 u=(t+0.5)/T；
   query 身份是否换成 Fourier 坐标 MLP（影响 N 外推）。
