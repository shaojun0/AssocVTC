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

## 备注：为什么不做真 root

真 root 需要改 eMMC p3 里 FIT 内嵌 DTB 的 `root=PARTUUID=614e0000-0000` 并重算 FIT SHA256；
改坏后本机无启动菜单/网络引导，HDMI 只能看不能操作，只能靠串口或 MASKROM 救。
在恢复通道准备好之前（USB-TTL 串口线 / rkdeveloptool + OTG），/home 迁移是收益/风险最优解。
