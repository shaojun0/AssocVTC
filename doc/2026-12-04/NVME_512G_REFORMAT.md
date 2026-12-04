# 本地 NVMe M.2 512G 拆机盘：检测 / 清盘 / 格式化为 ext4 数据盘（2026-12-04 19:25）

## 硬件

| 项 | 值 |
|---|---|
| 盘 | SK Hynix `HFS512GDE9X084N`（2280，NVMe PCIe，512GB 标称） |
| 主机 | JWIPC JEA-E088（RK3588，板 `IR88MX01 LP4X V10`） |
| 插槽 | M.2 PCIe NVMe-only 槽（此前空槽、无设备）。用户反馈 2242 固定位无螺丝，改插 2280 盘 |
| 内核识别 | `nvme0n1`，`pci function 0000:01:00.0`，8 队列，dmesg 3.15s 完成分区扫描 |

盘上原内容（清盘前）：完整 Windows 系统（EFI 260M + MSR + Windows-SSD 198.9G + WinRE 1.1G + Data 275.7G），
`hiberfil.sys` 16G 存在 ⇒ Windows 侧未完全干净关机。

**清盘前已向用户确认**：用户选择「确认全部抹掉，整盘做成 ext4 数据盘」。

## 操作步骤

```bash
# 1) 卸载 udisks2 自动挂载（NTFS 分区均为 ro，vfat 分区会自动重挂，需要重试）
for m in $(mount | grep nvme | awk '{print $3}'); do sudo umount "$m"; done

# 2) 清签名 + 清 GPT（wipefs 抹 PMBR/GPT 主备，sgdisk -Z 重建空表）
sudo wipefs -a /dev/nvme0n1
sudo sgdisk -Z /dev/nvme0n1

# 3) 新建 GPT，单分区占满全盘，类型 8300，名 nvme_data
sudo sgdisk -n 1:0:0 -t 1:8300 -c 1:nvme_data /dev/nvme0n1
sudo partprobe /dev/nvme0n1

# 4) 格式化（注意：旧 EFI 分区的 vfat 签名在原偏移处，udisks 会按它自动重挂 SYSTEM_DRV，
#    必须再 umount 一次并用 -F 强制覆盖）
sudo umount <自动重挂点>
sudo mkfs.ext4 -F -L nvme_data -m 1 /dev/nvme0n1p1

# 5) fstab 持久挂载（nofail，避免盘异常时开机卡住）
sudo mkdir -p /mnt/nvme
sudo cp /etc/fstab /etc/fstab.bak.$(date +%Y%m%d_%H%M%S)
echo "UUID=3e01dc80-9afd-43b1-bc67-4521ddcd7acb /mnt/nvme ext4 defaults,noatime,nofail,x-systemd.device-timeout=10 0 2" | sudo tee -a /etc/fstab
sudo systemctl daemon-reload && sudo mount /mnt/nvme
sudo chown linaro:linaro /mnt/nvme

# 6) SSD 定期 TRIM
sudo systemctl enable --now fstrim.timer
```

## 结果

```
/dev/nvme0n1p1  ext4  nvme_data  UUID=3e01dc80-9afd-43b1-bc67-4521ddcd7acb
/mnt/nvme  ext4  rw,noatime  总 469G  已用 28K  可用 464G
挂载点/owner: /mnt/nvme  linaro:linaro
```

速度实测（dd，单线程）：

| 项 | 结果 |
|---|---|
| 顺序写 2G（fdatasync） | **840 MB/s** |
| 顺序读 2G | 5.4 GB/s（含页缓存，实际受 RK3588 PCIe 链路限制） |
| 4K 随机写 10000 块 | 433 MB/s |
| SMART | critical_warning=0，media_errors=0，percentage_used=1%，温度 43°C，通电 12751h / 1781 次 |

## 注意事项

1. **机械固定**：2280 盘插在 2242 固定位、无螺丝，是靠插槽摩擦力+下方支撑悬着。建议用尼龙柱/绝缘胶带/泡棉把远端垫住，避免振动移位或 USB 外壳/机壳短路。当前机器横放时注意别压到盘尾。
2. 该盘是拆机盘（Windows 系统盘），清盘后原 Windows 及「Data」分区约 440G 个人文件（实验/微信归档/迅雷下载/dataset/dify 镜像等）**已按用户确认全部销毁**。
3. 无盘时系统正常；`nofail` 保证盘掉线时开机不卡。
4. 后续可用途径（未执行，待用户定）：把 `/home/linaro/dsh` 工作区从 U 盘 loop 镜像（20G，已用 4.2G）迁到 NVMe；或作为本地数据/缓存盘（当前 `/mnt/usb0` 剩 175G）。
