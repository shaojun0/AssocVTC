# v2.1 夜间运行状态（2026-12-03 22:20 —— 本地工控机即将断电换硬盘）

> 本地（工控机）到这里为止不再承担任何计算/编排：**所有夜间工作已搬到远端自治运行**
> （`setsid nohup bash /root/autodl-tmp/v21_night_remote.sh`），工控机断电不影响。
> 远端编排 pid / 日志：`/root/autodl-tmp/v20_224/night_v21_remote.log`。

## 1. 已完成的旧 v2.0 s9-flat8 结果（3ep，ckpt_best = step 5501 的 val 权重）

- **PSNR = 23.003 dB**（vs s8 22.766 / s6 22.548），SSIM 0.6169，L1 0.2145
- **逐迭代 rFID（n=5000, 8 档）**：step1 89.885 → step6 **85.985**（最低）→ step8 **85.752**
  ⇒ 末步 rFID **85.75**（vs s8 87.44、s6 91.29，同 4,103.2 bit/图）
- 原始文件：`artifacts/results/s9flat8_rfid.json`、`artifacts/logs/s9flat8_rfid.log`

## 2. 方差差距分解（回答 17:32 的"扩散 vs 循环预测方差差距"问题）

| 臂 | rFID | = 均值项 + 协方差项 | 均值项占比 | PSNR |
|---|---|---|---|---|
| s2（639 bit） | 19.741 | 5.207 + 14.535 | 26.4% | 28.058 |
| s6（4,103 bit, 嵌套 8 步） | 91.290 | 30.169 + 61.122 | 33.0% | 22.548 |
| **s9-flat8（4,103 bit, 单步给满 ×8 迭代）** | **85.751** | **28.809 + 56.943** | **33.6%** | **23.003** |

⇒ 高码率下 rFID 的**大头是协方差项**（≈57 vs 总 85.8），s9 相对 s6 的改善主要来自
协方差项（61.1→56.9，−4.2）而非均值项（30.2→28.8，−1.4）；s2 两项都小。这直接支持
"确定性循环收敛到条件均值 + 方差坍缩"的解释（详见 `doc/2026-12-03/THEORY_*.md`）。
原始文件：`artifacts/results/decomp_{s2,s6,s9}.json`、`artifacts/logs/decomp_*.md`

## 3. v2.1 前置检查（21:40–21:50，全部 PASS）

- `py_compile` + cfg 字段检查通过（model md5 `1365a42a458249f9f814bc8666343c0d`）
- 三段 20 步 GPU smoke：s1（T=1，19.1G，59 img/s）、s2（T=16，10.4G）、
  **s9 token6（257 行 memory，14.5G，9 img/s，未 OOM ⇒ accum 保持 2）**
- ckpt 断言通过：`model_ver=v2.1`、`pe_type=rope2d`、`rope_base=100.0`、
  `band_width=16`、`max_steps=64`、s9 `fsq_layout=token6`
- 日志：远端 `/root/autodl-tmp/v20_224/preflight_v21.log`

## 4. 正在跑：v2.1 三阶段链（21:49:56 起）

| 阶段 | 配置 | 状态（22:20） | ETA |
|---|---|---|---|
| **v21_s1** | 从 0，T=1，45 ep，bs128/accum1 | step 1150/42750，88 img/s，19.1G | ~16.8 h → 12-04 15:20 |
| v21_s2 | T=16 fixed/block2，6 ep，从 s1 best 热启动 | 未开始 | ~13 h → 12-05 04:00 |
| v21_s9 | **T=8，(256,6) token6 + flat**，3 ep，从 s2 best 热启动 | 未开始 | ~8 h → 12-05 12:00 |

链尾自动：三档 rFID（`fast_rfid_1.py`）→ `$ST/eval/SUMMARY_v21.md` → `DONE_v21`。
每个 run 脚本自带：崩溃 ≤5 次从 `ckpt_last` 续训 + **挂死 watchdog**（日志 20 min 不动 ⇒ kill & resume）。

## 5. 事故记录（本次夜间）

1. **旧 v2.0 s9 在 ep2 边界（19:10）MUSA/MCCL 挂死**（GPU 99% 但日志停 15 min；ep1 同边界仅 16 s）。
   处置：kill → wrapper 自动 `--resume ckpt_last`（attempt 2），恢复后正常。**根因未定（驱动/集合通信）**。
2. **ep3 末的 5703 步 val 再次挂死**（21:00–21:17）。处置：kill 训练与 wrapper，
   手工在 `status_s9flat8` 写终局 `rc=0`（注明"用 step5501 的 ckpt_best 评测"）⇒ 不重跑坏 val。
   该 ckpt_best 就是 23.00 dB 那份，评测已完成。
3. **SSH 偶发 `kex_exchange_identification` 断连**把本地编排误判成"训练失败"（20:58）。
   处置：编排的 SSH 层加错误过滤/重试、只认 wrapper 终局 `rc=` 行、文件存在性用 `test -f && echo YES`；
   并因工控机要断电，把编排整体搬到**远端自治**（本文件 §0）。
4. 远端 v2.1 三臂 run 脚本已加挂死 watchdog（`WATCHDOG_STALE_S` 默认 1200 s）。

## 6. 明天怎么查（换完硬盘、开机后任意一台机器）

**A. 只看结果（不需要本地任何东西）**：仓库里 `doc/2026-12-03/v21/` 有提交说明/调研/审计；
远端结果在 `/root/autodl-tmp/v20_224/`：
```bash
ssh -p 17677 root@connect.sha1.seetacloud.com
tail -40 /root/autodl-tmp/v20_224/night_v21_remote.log   # 每 10 min 一行进度
tail -20 /root/autodl-tmp/v20_224/chain_v21_status
for s in v21_s1 v21_s2 v21_s9; do tail -1 /root/autodl-tmp/v20_224/$s.log 2>/dev/null; done
cat /root/autodl-tmp/v20_224/eval/SUMMARY_v21.md 2>/dev/null
ls /root/autodl-tmp/v20_224/{DONE_v21,FAILED_v21} 2>/dev/null
```
**B. 旧工控机恢复后**：`bash /home/linaro/dsh/v20_work/v21_status_report.sh` 一键汇总
（脚本已在，只依赖 ssh；本地 repo 已提交推送，不会丢）。

## 7. 若夜间中断（手动续跑）

```bash
# 单阶段续训（有 ckpt_last 就自动从它续）
bash /root/autodl-tmp/v20_224_run_s1_v21.sh    # s2/s9 同理
# 整链续跑（会跳过已完成阶段：看 status rc=0 + ckpt_best 存在）
setsid nohup bash /root/autodl-tmp/v20_224_chain_v21.sh > /root/autodl-tmp/v20_224/chain_v21.out 2>&1 &
# 若整条远程编排也需要重启：
setsid nohup bash /root/autodl-tmp/v21_night_remote.sh > /root/autodl-tmp/v20_224/night_v21_remote.out 2>&1 &
```

## 8. 本地换盘恢复记录（22:48 关机 → 23:10 恢复）

- 22:48 按计划关机换盘（用户换装内置 2242 M.2）；22:55 开机后 `/home/linaro/dsh` 的 20G 卷未挂载，
  表现为"工作区消失"（fstab 里该卷是 U 盘上的 `dsh-vol.img`，`nofail` 会静默跳过）。
  **远端 v2.1 链全程不受影响**（远端自治，见 §0）。
- 23:08 用户把旧 USB 盘重新插回（SanDisk SSD PLUS 480G，exfat UUID `DA5A-37F5`，未换盘、数据完好）；
  23:08 / 23:09 分别挂起 `/mnt/usb0` 与 `/home/linaro/dsh`（loop0，20G 卷 4.2G 用 / 16G 空闲）；
  fstab 未改，`mnt-usb0.mount`、`home-linaro-dsh.mount` 两个 systemd unit 均 active(mounted)。
- 恢复后校验：v2.1 代码 md5 全部一致（model `1365a42a` / train `5276fef4` / fast_rfid `e681b562`）；
  repo HEAD 仍为 `0a48c1a` 且无未提交改动；`dsh-qqbot` 已恢复（23:10 Bot ready）。
- 内置 2242 M.2 仍**不被固件识别**：设备树里 `sata@fe210000/220000/230000`、
  `pcie@fe160000/fe180000` 全是 `status=disabled`；内核 `CONFIG_OF_OVERLAY` 未开（无运行时 dtbo），
  apt 源也没有 `u-boot-tools`/`kexec-tools`。要认这块盘只能改 boot 分区 p3 的 U-Boot FIT 内嵌 DTB
  （有变砖风险，需备份 p3/p4 + recovery/串口兜底）⇒ 待用户在场合另议，今日继续用 USB 盘上的镜像卷。
- 教训：镜像卷在 U 盘上时，**拔盘/换盘前必须先 `umount /home/linaro/dsh`**；`nofail` 的静默跳过
  不等于数据丢失（卷本身完好，重新插盘即可挂回）。
