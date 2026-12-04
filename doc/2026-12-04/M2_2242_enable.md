# 内置 2242 M.2 启用尝试记录（2026-12-03 夜 ~ 2026-12-04 上午）

## 结论
- **kexec 路线不可用**（这块 RK3588 板 + 厂商 U-Boot/内核组合），两次均卡死在 kexec 转移/极早期，
  未进入 init：① 12-04 00:18 补丁 DTB；② 12-04 09:13 原版 DTB（探针 init，`/userdata/kexec_probe.log` 未生成）。
- 内置 2242（M.2，槽丝印 PCIe/NVMe）**仍不被系统识别**，根因是固件 DTB：
  `sata@fe210000/220000/230000`、`pcie@fe160000/fe180000` 均 `status=disabled`；
  已 enabled 的 PCIe：`fe150000`(x4，抓不到链路 "PCIe Link Fail")、`fe170000`/`fe190000`（各挂一片 RTL8111 网卡）。
- 内核 `CONFIG_OF_OVERLAY` 未开（无运行时 dtbo），DTB 内嵌在 boot 分区 p3 的 U-Boot FIT 里（sub-image `fdt`：
  data-position 0x800，size 0x45488）；启动时 U-Boot 会校验 FIT hash（串里见 "Checking hash(es) for FIT Image"），
  FIT 配置里还有 `signature (sha256,rsa2048, key=dev)` 节点。

## 已做的无损准备（都保留着）
- 启动分区全量备份：`/mnt/usb0/dsh-backup/boot_20261203/p1..p5.bin`（md5 见目录，p3 = `0738ceb9...`）。
- 内核 Image 抽取：p3 内 `kernel` sub-image（data-position 0x45e00 / size 0x22e8200，magic `ARMd` 校验通过）。
- 原始 DTB 抽取：`fdt` sub-image → `board.dtb`；补丁版 `board_patched.dtb`（`pcie@fe160000`、`pcie@fe180000` → okay，fdtput -t s）。
- 探针 init：`/root/kcprobe.sh`（记录 dmesg/lspci/分区到 /userdata 后 reboot -f，60s 兜底）。

## 要永久启用，只剩「改 p3 闪存 DTB」一条路（需物理在场）
前置条件（至少其一）：板子 MASKROM 键（RK 常规：按住上电，USB2.0 OTG 接电脑用 rkdeveloptool 回写 p3）
或 串口控制台（本机那根 USB 转串口线接笔记本，U-Boot 里 `mmc` 命令回写）。
步骤：改 p3 内 fdt（先只开一个 PCIe 控制器）→ 修 FIT hash → （必要时）删 FIT 签名节点 → `dd` 写回 p3 →
重启看 `/dev/nvme0n1`；失败则经 MASKROM/串口回写备份 p3。
风险：U-Boot 若强制验签会拒启；DT 若引发早期 panic 会起不来 —— 无物理兜底时不要做。

## 现状
- 工作区仍用 USB 480G SSD 上的 `dsh-vol.img`（20G ext4，4.2G 用/16G 空闲），日常够用；
  断电后卷 `Filesystem state: clean`，未损坏。
