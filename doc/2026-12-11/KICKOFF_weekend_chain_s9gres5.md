# KICKOFF：周末自动接力 chain（s9gres5a…）—— 8h 激进 lr 退火臂 × N，训到周一 09:00

> 用户 2026-12-11 18:57：「好！这次训到周一9点，同样每2小时监控。」
> （承接 s9gres4 结果：5k 45.728 / 10k 39.861，相对上轮 −7.9% / −9.7%，已发布 commit `1d099b0`）

## 1. 设计

把**已验证的 s9gres4 配方**（唯一变量 = lr 7.5e-5 → 7.5e-6，full anneal，D/GAN 逐项不变）
做成**自动接力**，一直跑到 **2026-12-14 09:00**：

| 项 | 值 |
|---|---|
| 每周期步数 | 13,500（cosine 总步数 = 停点；`--max_train_steps`） |
| 每周期时间预算 | 8.15h（保险；实测 33 img/s ⇒ 13,500 步 ≈ 7.3h，由步数先收尾） |
| lr | 7.5e-5 → 7.5e-6，warmup 405 步（frac 0.03） |
| D/GAN | res-single 6.28M single-logit logistic + lazy R1(γ=10/每16步)、SN=0、gw 2.0、cap 0.25、d_lr 5e-5；GAN 从 frac 0.15 起 ramp |
| 起跑 | `--init_from chain/best.pt`（只载 G 权重 ⇒ D 每周期重建，与 s9gres4 相同） |
| 中途探针 | **禁**（PROBE_S=86400），避免 16:08 的 eval/训练 MCCL 并发事故 |
| 每周期评估 | 中间周期只跑 5k（~5min）；**末周期跑 5k+10k** |
| 周期间策略 | **从迄今 5k rFID 最好的权重起跑**（`chain/best.pt` + `chain/best.txt`）：某周期变差也不会漂移，下一周期回到 best 再热 |
| 磁盘 | 周期结束把权重收进 `chain/best.pt` 后**删掉旧 arm 目录**；已先删 s9gres4/ckpt_best（1.9G）与 s9gres2/s9gres 旧臂（8.9G）⇒ 余量 22G |

### 截止时间的处理
- `remain > 8.15h + 45min` ⇒ 起整周期（13,500 步）
- 否则进入**末周期**：预留 55min 给末评+收尾，按实际 `s/step` 反算步数（`MAXTRAIN`）与预算，cosine 照样退到 7.5e-6

## 2. 预期节奏（按 33 img/s、周期 ~7.5h 估）

| 周期 | 预计训练区间（Asia/Shanghai） | 备注 |
|---|---|---|
| s9gres5a | 12-11 19:01 → 12-12 ~02:25 | 起点 = s9gres4 |
| s9gres5b | 12-12 ~02:30 → ~09:55 | 只有 NEW 才更新 best |
| s9gres5c | 12-12 ~10:00 → ~17:25 | |
| s9gres5d | 12-12 ~17:30 → 12-13 ~00:55 | |
| s9gres5e | 12-13 ~01:00 → ~08:25 | |
| s9gres5f | 12-13 ~08:30 → ~15:55 | |
| s9gres5g | 12-13 ~16:00 → ~23:25 | |
| s9gres5h | 12-13 ~23:30 → 12-14 ~06:55 | |
| s9gres5i（末，短） | 12-14 ~07:00 → ~08:10 + 5k/10k 末评 | 截止前收尾，~08:35 全完 |

实际节拍随吞吐（30–33 img/s）浮动 ±5%；周期数大约 8–9 个。

## 3. 判据与风险

- **唯一成功标准**：周一 best.pt 的 5k rFID **< 45.728**（s9gres4）。若多个周期都是 worse，最终可能仍是 s9gres4 权重 —— 这也是可接受的"负结果"：说明 8h 退火循环已饱和。
- **已知开销**：`--init_from` 不载 D ⇒ 每周期 D 从随机初始化、由 λ ramp 过渡（约 2–4k 步瞬态）。这是 s9gres4 验证过的设置，接受它换取"每周期都完整退火"。
- **风险 1（已处理）**：chain v1 里 `$(( (CYCLE_TB+0.75)*3600 ))` 用了浮点 ⇒ bash 直接退出（19:01 前那次 4 秒退出）。已改成整数 `CYCLE_TB_S`，重启后 cycle 1 正常。
- **风险 2**：预算到点 MCCL 收尾偶发卡死（s9gres2 事故）。本链每周期由 wrapper 自带 watchdog/重试；即使某周期卡死，chain 会记录 `cycle N ABORT` 并停住等人工，不会静默继续。
- **风险 3**：磁盘。每周期结束即删旧目录，护栏 6G；巡检脚本会报 DISK。

## 4. 巡检

- 调度任务（每 2h）：`schedule-e33b0570…`，标题「AssocVTC 周末 chain 巡检（至周一 9:00）」；每 2h 只报 1–2 行（CURRENT/step+lr/新周期结果/告警）
- 远端一行式快照：`bash /root/autodl-tmp/v20_224/mon_remote_s9gres5.sh`
- 本地 10min 日志：`/tmp/mon_s9gres5.log`（训练 log 30min 不动且无 eval ⇒ WARN_STALL）
- 关键产物：`/root/autodl-tmp/v20_224/chain/{chain.log,best.txt,eval_*_5k.json,train_*.jsonl,chain_failed}`

## 5. 复现

```bash
cd /root/autodl-tmp/v20_224
DRY=1 bash chain_s9gres.sh              # 预检（打印剩余时间/周期参数，不启动）
nohup bash chain_s9gres.sh > chain.out 2>&1 < /dev/null &
tail -f chain/chain.log
bash mon_remote_s9gres5.sh
```

脚本见 `artifacts/weekend_chain/`（`chain_s9gres.sh`、`mon_remote_s9gres5.sh`、`mon_s9gres5.sh`）。
