# 可行性分析：把根文件系统搬到 NVMe（root on NVMe）

结论先说：**技术上可行，但改坏了这台机器没有（目前确认的）恢复手段就会变砖**。路径已经摸清，
是否执行取决于能否准备串口/MASKROM 恢复通道。另附零风险的等效替代方案。

## 1. 本机启动链（2026-12-04 实测）

```
BootROM → eMMC p1「uboot」(FIT, raw) → u-boot → eMMC p3「boot」加载 FIT
        → kernel cmdline 取自该 FIT 内嵌 DTB 的 /chosen/bootargs
        → kernel 直接挂 eMMC p6「rootfs」(ext4, 无 initramfs)
```

GPT 布局（`mmcblk2`）：p1 uboot 4M / p2 misc 4M / p3 boot 64M / p4 recovery 128M /
p5 backup 32M / p6 rootfs 14G / p7 oem 128M / p8 userdata 44G。

当前 cmdline（`/proc/cmdline`，与 p3 FIT 里 DTB 的 bootargs 完全一致）：

```
earlycon=uart8250,mmio32,0xfeb50000 console=ttyFIQ0 ... root=PARTUUID=614e0000-0000 fsck.mode=force fsck.repair=yes
```

`root=PARTUUID=614e0000-0000` 即 eMMC p6（完整 PARTUUID `614e0000-0000-4b53-8000-1d28000054a9`）。

## 2. p3 里 FIT 的结构（已解析）

`dd if=/dev/mmcblk2p3 of=/tmp/boot_p3.itb` 后：

| 项 | 值 |
|---|---|
| FIT 顶层 | `description = "U-Boot FIT source file for arm"`，totalsize `0x237ce00` |
| `fdt` | data-position `0x800`，data-size `0x45488` |
| `kernel` | data-position `0x45e00`，data-size `0x22e8200` |
| `resource` | data-position `0x232e000`，data-size `0x4ea00`（multi） |
| `configurations.conf` | fdt/kernel/multi，含 `signature { algo = "sha256,rsa2048"; key-name-hint = "dev"; }` 但**节点无 value（实际未签名）** |

cmdline 字符串在 fdt 子镜像内的文件偏移 `213538` 处（`grep -abo` 可见）：
`root=PARTUUID=614e0000-0000` 占 `root=` + 22 字符，位于 DTB strings 区。

**FIT 的 hash 是可重算的**（已验证）：`sha256(fdt 子镜像) = 9232fef03eb80314...acdc41bc`，
与 FIT 中 `fdt.hash.value` 8 个大端 u32 完全一致。即如果只改 DTB 里的 bootargs 字符串：

1. 同长度原地替换：`PARTUUID=614e0000-0000`(22B) → `/dev/nvme0n1p1`(14B) + 8 空格，总长度不变；
2. 重算 fdt 子镜像 SHA256，写回 FIT 里 fdt 节点的 hash value（8 个 BE u32）；
3. `dd` 写回 `/dev/mmcblk2p3`。
   u-boot 的 hash 校验即可通过；kernel 重算不涉及（kernel 本身未改）。

## 3. 与 root on NVMe 相关的内核配置（`/proc/config.gz`）

| 配置 | 值 | 含义 |
|---|---|---|
| `CONFIG_BLK_DEV_NVME` | `y` | NVMe 驱动内置 |
| `CONFIG_NVME_CORE` | `y` | — |
| `CONFIG_EXT4_FS` | `y` | 根 fs 内置 |
| 有无 initramfs | **无** `/boot/initrd*` | kernel 直接挂 root，不需要 initramfs（否则要往 initrd 塞 nvme 模块） |
| `CONFIG_KEXEC` | `y` | 可用 kexec 做**无损**「从 NVMe 挂根」预演（kexec 失败只会挂起，断电重启仍走原 eMMC 启动，不动 boot 分区） |
| 硬件 | `nvme0n1` 3.1s 被识别，8 队列；kernel `rootwait` | 启动时序够 |

## 4. 方案 A：真 root on NVMe（需要恢复通道）

步骤草案：

1. 备份 p1/p3/p6 到 `/userdata/backup/` 和 `/mnt/nvme/backup/`（p3 64M、p1 4M；p6 用 dd 或 rsync）。
2. NVMe 重新分区：p1 `rootfs` 100G（ext4）+ p2 `data` 剩余 ~370G（ext4）；或 p1 直接整盘再缩。
3. rsync eMMC `/` → NVMe p1（`-aHAX --numeric-ids --exclude={/proc,/sys,/dev,/mnt/nvme}`，跑两遍）。
4. **kexec 预演**：`kexec -l <kernel> --append "...root=/dev/nvme0n1p1 rw rootwait rootfstype=ext4 console=ttyFIQ0" -d <dtb> && kexec -e`。
   - 起得来 ⇒ 证明 NVMe 挂根成立，再做第 5 步；
   - 起不来（已知本板历史上有 kexec 挂起的记录）⇒ 断电重启回 eMMC，**boot 分区未动，不会变砖**。
5. 改 p3 FIT 的 bootargs（同长度替换）+ 重算 fdt hash + `dd` 写回（约 1~2 秒）。
6. 重启验收：`findmnt /` 应为 `/dev/nvme0n1p1`；`/oem`、`/userdata` 仍按 PARTLABEL 挂 eMMC。
7. 回滚：若系统能起来但有问题，从 NVMe root 上 `dd if=backup/boot_p3_orig.itb of=/dev/mmcblk2p3` 写回原 FIT 重启即回到 eMMC 根。

**风险点**（必须提前接受）：

- FIT 改坏 / u-boot hash 校验失败 / NVMe 掉线 → kernel 挂不到根 → panic。
  这台机器**没有启动菜单、没有网络引导**，HDMI/DP 只能看画面不能操作，`/dev/ttyS1` 不是调试串口。
  即：一旦 boot 失败，唯一出路是串口调试台（UART2，`0xfeb50000`，板上 debug 针脚）
  或 maskrom + `rkdeveloptool` 从另一台电脑烧回 p3。两者当前都未准备。
- 可先补齐恢复能力：USB-TTL（CP2102/CH340，约 10 元）接板上 3 针 debug UART；
  或确认板上 MASKROM 按键/焊盘 + OTG 口可用（`rkdeveloptool` 可从另一台 Linux 机救回）。

## 5. 方案 B：零风险等效方案（不动 boot，NVMe 当扩容）

eMMC 根 14G 目前只用了 8.6G；真正吃紧的是 `/userdata`（30G/44G）和 U 盘上 dsh 的 20G loop 卷。
把大目录放到 NVMe 再 bind mount，效果和「根目录变大」基本等价，且随时可撤：

1. NVMe 单分区 ext4 已挂 `/mnt/nvme`（当前状态，464G 可用）。
2. 迁移候选：
   - `/userdata` 下的大目录（python-packages 2.0G / dsh-offload 2.6G / npm_cache 3.0G / caches 3.4G / texlive 4.3G / docker 4.4G）；
   - `/var/cache`（72M）、`/var/log`（303M）、`/usr/local`、`/opt`（142M）；
   - dsh 的 20G loop 镜像（`/mnt/usb0/dsh-vol.img`）搬到 NVMe，释放 U 盘与 USB 带宽；
   - 新建 `/mnt/nvme/datasets` 放训练/评测数据。
3. fstab 写 `UUID=... /mnt/nvme ext4 defaults,noatime,nofail`（已写入），再按需加 bind mount，`nofail` 保证掉盘不卡开机。

## 6. 现状

- NVMe 已格式化为单分区 ext4（`nvme_data`，UUID `3e01dc80-...`），挂载 `/mnt/nvme`，464G 可用；
  若走方案 A 需要重新分区（会清掉当前内容，目前无数据，无损失）。
- 速度：顺序写 840 MB/s，4K 随机写 433 MB/s。
- 待用户确认：走 A 还是 B；若走 A，能否提供串口/MASKROM 恢复通道。
