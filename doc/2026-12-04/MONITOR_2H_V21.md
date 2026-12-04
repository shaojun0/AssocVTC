# 远端 v2.1 训练链 · 每 2 小时自动巡检（2026-12-04）

## 动机

12-04 白天 s2 第一轮 run（15:19 起）因 `--dec_grad_ckpt 1` 在 MUSA/bf16 + 热启动下
梯度爆到 1e18~inf、全臂 `skip=100%`，整轮训练等于白跑（见 `INCIDENT_v21_s2_gradckpt.md`），
而且是**人肉翻日志才发现的**；当晚 19:47、20:12 两次重启期间也没有任何巡检。
用户要求：后面不再随意重启，改为**每 2 小时自动巡检远端**，避免再次"白跑几小时无人知"。

## 组成（三件套）

| 位置 | 文件 | 作用 |
|---|---|---|
| 工控机本地 | `~/dsh/v20_work/mon_v21.sh` | 巡检入口：调 rsh → 解析 → 打印一行状态 + `JUDGE=`；`--fix` 时自动续跑 |
| 工控机本地 | `~/dsh/v20_work/rsh` | SSH 封装：`-p 17677 root@connect.sha1.seetacloud.com` |
| AutoDL 远端 | `/root/autodl-tmp/v21_check.sh` | **只读**巡检：进程/进度/日志新鲜度/GPU/磁盘/skip/nan，输出 `KEY=VALUE` + `VERDICT=` |
| AutoDL 远端 | `/root/autodl-tmp/v21_resume_chain.sh` | 阶段感知、幂等续跑：s2 → s9 → 三档 rFID → `SUMMARY_v21.md`；`flock` 防并发 |

仓库内同步了一份：`tools/v21_monitor/`。

## 判定规则（`v21_check.sh` → `VERDICT=`）

| 判定 | 条件 | 处置 |
|---|---|---|
| `DONE` | `$ST/DONE_v21` 存在 | 拉回 SUMMARY/JSON，删定时任务 |
| `FAILED` | `$ST/FAILED_v21` 存在（chain 任一步 rc≠0） | `--fix` 续跑（先备份 FAILED 再清标记） |
| `DEAD` | chain 与 resume 进程都不在 | `--fix` 续跑 |
| `STALL` | 训练进程在但日志 >1500s 不动（wrapper 看门狗 1200s 会先自愈）；或 chain 活着但 >1200s 无任何新日志 | chain 已死→`--fix`；chain 活着→只报告 |
| `BAD` | 近 20 行里 `skip=100%` ≥10 行，或近 50 行 `loss=nan/inf` | **不自动重启**，只报告+建议（改参/停训是人的决定） |
| `OK` | 训练进程在且日志新鲜 | 无动作 |
| `SSH_FAIL` | SSH 重试后仍不通 | 只报告，不动实例（平台层问题自动重启无意义） |

`LOG_AGE_S` 取当前阶段 log、`train_log.jsonl`、`eval/*.log` 中最新 mtime 的年龄，
避免把 eval 阶段误判成 STALL。GPU 用 `mthreads-gmi` 解析（4×MTT S4000，`%GPU` 与最高温）。

## 续跑脚本设计要点

- **阶段完成判据**：`status_v21_s2`/`status_v21_s9` 含 `rc=0` **且** `ckpt_best.pt` 存在 → 该阶段跳过。
  所以 s2 训练中崩掉只会从 `ckpt_last.pt` 续 s2，不会重跑 s1；s2 完成后重启也只跑 s9。
- **eval 重跑判据**：`eval/<stage>_rfid.json` 缺失，或比该阶段 `ckpt_best.pt` 旧 → 重跑；
  否则跳过（避免白烧 3×5000 样本的评测时间）。
- **幂等**：`DONE_v21` 存在 → 直接退出；`flock` 单实例；训练进程存在时拒绝启动（防重复训练）。
- **最后一步**：重写 `eval/SUMMARY_v21.md`（与原 chain 同一段生成逻辑：`per_step` 末步 + val PSNR/SSIM），
  写 `DONE_v21`。
- 所有动作追加到 `chain_v21_status`（`[resume-v21 ...]` 行），失败落 `FAILED_v21`。

## 验证记录（22:31，链路正常时）

```
[2026-12-04T22:31:22+08:00] OK  stage=v21_s2 step=3120/11406 ep=2 loss=0.14447
    best_psnr=27.7998 eta=11.02h | GPU=97%x4 60C | disk_free=62G | logAge=57s
detail: chain=297638 train=alive(85p) rfid=none resume=none
JUDGE=OK 训练在推进，无需干预
```

- 训练在跑时执行 `v21_resume_chain.sh`：`rc=0`，日志记 `resume 检查: 训练进程已存在, 拒绝重复启动`（防护生效）。
- `DRY=1 v21_resume_chain.sh`：`v21_s2: RUN wrapper` / `v21_s9: RUN wrapper` / 三档 rFID `RUN`（决策正确）。
- `SKIP_BAD=0 / LOSS_NAN=0`：当前 `skip=0` 日志不误报。
- GPU 解析修复：`mthreads-gmi` 的 `%GPU` 值带 `|` 前缀（`|97%`），直接 `$i+0` 得 0，改为去非数字字符后再转数。

## 定时任务

```
id:      schedule-659188b6-50f3-4715-8cd8-36e722330cf5
rrule:   DTSTART;TZID=Asia/Shanghai:20261204T230000
         RRULE:FREQ=HOURLY;INTERVAL=2
target:  当前 DSH 会话（投递后由我执行巡检并处置，不是纯日志）
```

- 首次 23:00，之后 01:00、03:00 …；`JUDGE=DONE` 时提示词里包含任务 id，会自行
  `schedule_edit(delete)`，链路做完自动收摊，不会长期空转。
- 备用（不依赖 DSH 会话的等价 cron，慎用 `--fix` 的自动续跑语义）：

```
0 */2 * * * cd /home/linaro/dsh/v20_work && ./mon_v21.sh --fix >> mon_v21.log 2>&1
```

## 局限

- 依赖工控机在线 + SSH 端口 17677 可达；AutoDL 实例被平台回收/欠费停机时，续跑脚本无从执行。
- `BAD` 与 `SSH_FAIL` 不自动处置：前者需要人决定调参还是停训，后者自动重启无意义。
- 巡检间隔 2h 是按用户要求；真 STALL 的最坏发现延迟 ≈ 2h，但 wrapper 自带 20min 看门狗已覆盖挂死场景，
  外层只兜"整条链死掉/FAILED"这种看门狗覆盖不到的情况。
