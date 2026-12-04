# /home 迁移到 NVMe（2026-12-04 19:5x）

目标：把 `/home` 从 14G 的 eMMC 根分区挪到 512G NVMe（已确认的拆机盘），**不动 boot 分区**，
零启动风险，可回滚。完整启动链/真 root 方案的风险分析见 `ROOT_ON_NVME_FEASIBILITY.md`。

## 分区方案

NVMe `SKHynix_HFS512GDE9X084N`（476.9G）：

| 分区 | 大小 | 挂载点 | label | UUID |
|---|---|---|---|---|
| nvme0n1p1 | 200G | `/home` | home | `baf88d22-7250-425f-bd1f-3c6cd2dafea7` |
| nvme0n1p2 | 276.9G | `/mnt/nvme`（数据区） | data | `f1ef1400-ce9b-47e0-a45f-00f52ab1067b` |

## 操作记录

1. `umount /mnt/nvme`；`sgdisk -Z` + 新建 p1(200G,home)/p2(data)；`mkfs.ext4 -L home|data -m 1`。
   - 注意：旧 fstab 里 `/mnt/nvme` 的 UUID 行会让 systemd 在 udev 事件后自动重挂，**先删旧行**再分区/格式化。
2. `rsync -aHAXx --numeric-ids /home/ /mnt/newhome/`（3.43G，140,077 个文件；`-x` 跳过 `/home/linaro/dsh` 的 loop 挂载）。
3. 命名空间预演：`unshare -m --propagation private` 内把 p1 挂到 `/home`，确认内容/属主/node 可执行/authorized_keys/dsh 挂载点均正常，不影响运行中的系统。
4. fstab 新增两行（`nofail` + `x-systemd.device-timeout=10`）；`findmnt --verify` 0 parse errors
   （唯一 [E] 是历史遗留的 exfat-fuse 类型不匹配提示，开机一直正常）。
5. systemd 依赖实测（systemd 247，mount 层级自动加依赖）：
   - `home.mount`：`WantedBy=local-fs.target`、`Before=systemd-user-sessions.service` ⇒ 用户会话前挂好；
   - `home-linaro-dsh.mount`（U 盘 loop）：自动 `Requires/After=home.mount` ⇒ 嵌套顺序没问题；
   - `/home/linaro/dsh/label-studio/local-files` bind 同理。
6. 开机自检：`nvme-home-postcheck.service`（oneshot，`/usr/local/bin/nvme-home-postcheck.sh`）把结果写到
   **`/userdata/home_migration_check.log`**（eMMC，不依赖 /home 是否挂上），记录 /home 来源、df、家目录、关键文件、dsh 进程。

## 回滚

在 `/etc/fstab` 删掉 `UUID=baf88d22-... /home ...` 一行 → 重启即回到 eMMC 的 `/home`（旧数据完整保留，未删除）。
当前 fstab 备份：`/etc/fstab.bak.prehome2_*`、`/etc/fstab.bak.home_*`。

## 迁移后预期

- eMMC 根占用 8.6G → 约 5.1G（36%）；`/home` 200G 可用；
- `/userdata`（30G/44G）、`/mnt/usb0`（U 盘 175G 可用）不受影响；dsh 工作区仍在 U 盘 loop 镜像上（4.2G），
  后续可选：把 loop 镜像搬到 NVMe（`/mnt/nvme` 或直接改成 /home 下的真实目录）。


## 执行结果（2026-12-04 19:47 重启后）

- 重启过程：19:45:06 调度 `sudo shutdown -r +2 "DSH: /home 已迁移到 NVMe，重启生效"`，19:47:06 优雅重启
  （journal：`System is rebooting (DSH: /home 已迁移到 NVMe，重启生效)`）。**不是崩溃**：
  会话被这次计划内重启打断，最后一条总结没来得及发出。
- 开机自检日志 `/userdata/home_migration_check.log`：

```
===== 2026-12-04T19:47:41+08:00 boot check =====
-- /home:        /dev/nvme0n1p1 ext4 rw,noatime
-- /mnt/nvme:    /dev/nvme0n1p2 ext4 rw,noatime
-- /home/linaro/dsh: /dev/loop0 ext4
/dev/nvme0n1p1 ext4 196G 3.6G 191G 2% /home
/dev/nvme0n1p2 ext4 272G 28K 269G 1% /mnt/nvme
```

- 数据校验（旧 eMMC home 用 `mount --bind / /mnt/oldroot` 的非递归视图对照，残留 loop 目录已排除）：
  - 清单：旧 153,748 条目全部存在于新 home（新 home 仅多 `lost+found`、`.resized` 两个 fs 产物）；
  - 内容：按路径排序确定性抽样 1,250 个文件，新旧 sha256 **完全一致**。
- 服务恢复：`dsh web` 3080、`aurabot` 3085 正常监听；`systemd --user` 下 aurabot/dsh 系列单元自动拉起；
  `nvme-home-postcheck.service` 开机执行后退出（oneshot，inactive 属正常）。
- **eMMC 根仍占 8.6G**：旧 `/home`（4.28G，含 loop 迁移前残留的 `AssocVTC_push`/`openfish`）还在 eMMC 上作为回滚副本，
  确认稳定后可删除释放（root 会降到约 4.3G）。
- 远端 v2.1 训练链不受影响（本机重启不影响 AutoDL）：s2 step 1280/11406，loss 0.17，ETA ~12.9h。

## 备注：为什么不做真 root

真 root 需要改 eMMC p3 里 FIT 内嵌 DTB 的 `root=PARTUUID=614e0000-0000` 并重算 FIT SHA256；
改坏后本机无启动菜单/网络引导，HDMI 只能看不能操作，只能靠串口或 MASKROM 救。
在恢复通道准备好之前（USB-TTL 串口线 / rkdeveloptool + OTG），/home 迁移是收益/风险最优解。
