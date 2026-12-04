# dsh 工作区搬离 U 盘：loop 镜像 → NVMe 真实目录（2026-12-04 20:0x）

## 背景

`/home/linaro/dsh` 原来是 U 盘上的 20G ext4 镜像（`/mnt/usb0/dsh-vol.img`，loop 挂载，实际用了 4.2G）。
`/home` 已在 NVMe 后，把工作区直接放到 `/home` 里即可，不再需要 loop 镜像和 U 盘。

## 操作

1. 用非递归 bind 拿到被 loop 遮挡的底层目录：`mount --bind /home /mnt/homeview`
   （`/mnt/homeview/linaro/dsh` 就是 NVMe home 上那个被 loop 遮住的空目录，dev 校验确认是 nvme 分区）。
2. 拷贝：`rsync -aHAXx --numeric-ids /home/linaro/dsh/ /mnt/homeview/linaro/dsh/`
   - `-x` 跳过 `label-studio/local-files`（它是 /userdata 的 bind，不搬）；
   - 4.44 GB，21,732 条目，112 MB/s。
3. 校验：两遍 rsync 后条目数一致（21,732 vs 21,732）；按路径排序确定性抽样 **1,366 个文件 sha256 完全一致**
   （`openfish` 下有少量 root 权限文件双方都读不到，属既有问题，大小统计一致）。
4. fstab（备份 `/etc/fstab.bak.usb_*`）：
   - 删除 loop 行：`/mnt/usb0/dsh-vol.img /home/linaro/dsh ext4 loop,...`
   - 删除 U 盘行：`UUID=DA5A-37F5 /mnt/usb0 exfat-fuse ...`
   - 保留 `label-studio` bind 行（源在 /userdata，与 U 盘无关）
   - `findmnt --verify`：0 parse errors。
5. 开机自检脚本 `/usr/local/bin/nvme-home-postcheck.sh` 更新：
   - 检查 `/home/linaro/dsh` 已不是挂载点（= NVMe 真实目录）、工作区条目数、关键文件；
   - 若 `/mnt/usb0` 未挂载且 `/dev/sda` 存在，自动执行 `udisksctl power-off -b /dev/sda`（安全断电，可拔）。
6. 因为 workspace 正被运行中的 DSH 占用，切换需要再重启一次（20:0x 调度，日志写
   `/userdata/home_migration_check.log`）。

## 结果/影响

- 工作区路径不变（`/home/linaro/dsh`），容量从 19.5G（15.1G 可用）变成 **196G（191G 可用）**，不再依赖 U 盘。
- U 盘上原有数据（models 18G / data 31G / cot-backup 79G / dsh-backup / dsh-vol.img 20G 等，约 287G）**没有删除**，
  只是本机不再挂载；以后需要可重新插上手动挂载（`sudo mount -t exfat-fuse /dev/sda1 /mnt/usb0`）。
- 遗留脚本/文档里出现过 `/mnt/usb0` 路径的（`srdiff_fetch/fetch_all.sh`、`prompt_synth/*.py`、`openfish/.private/README.md`、
  `_dsh_egress/tool-usage.json` 等十余处），拔盘后如果要跑这些脚本需改路径；当前没有进程占用该盘。
- 旧 U 盘镜像 `dsh-vol.img` 保留在这次搬完时的状态，作为一次性冷备份（之后不再更新）。

## 附：20:12 的「非正常重启」记录

时间线（`journalctl` / `last -x`）：

| 时间 | 事件 |
|---|---|
| 20:07:24 | 按计划重启，20:07:58 自检通过：`/home`=nvme0n1p1、工作区=NVMe 真实目录、`udisksctl power-off /dev/sda` 成功（U 盘可拔） |
| 20:12:09 | **短按电源键** → Enter suspend（`power-key.sh: Prepare to suspend`） |
| 20:12:27 | 再按电源键，**按住 3 秒** → 20:12:30 `Power key long press (3s)` → `Prepare to power off`（脚本里就是 `poweroff`） |
| 20:12:41 | 重新开机；20:12:43 根分区 `EXT4-fs (mmcblk2p6): recovery complete`（journal 回放） |

结论：不是崩溃，是**电源键长按触发的强制关机路径**（且在刚唤醒/挂起切换的瞬间，systemd 没来得及干净卸载）。

检查结果（20:14）：

- 4 个文件系统 `tune2fs` 状态均为 **clean**（root / /home / /mnt/nvme / /userdata）；
- 仅 eMMC 根走了 journal 恢复，`/lost+found` 为空（无孤儿文件）；`/home`、`/mnt/nvme`、`/userdata` 干净挂载无恢复；
- journald 的 `system.journal`、`user-1000.journal` 被标记 unclean 后重命名替换（只影响旧日志文件，无数据影响）；
- 工作区 `git fsck` 通过、0 个未提交项；`doc/2026-12-04/` 下文档齐全；dsh web 3080 / aurabot 3085 正常；
- U 盘已不在系统中（`/dev/sda` 不存在，仅 USB Hub/HID）。

经验：正常关机用 `sudo shutdown -h now`；短按电源键是挂起、长按 3 秒是强制关机，换盘/拔 USB 不需要关机。
