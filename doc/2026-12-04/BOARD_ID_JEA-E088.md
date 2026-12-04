# 本机身份确认：JWIPC JEA-E088（板号 IR88MX01）

## 结论
工控机 = **JWIPC（智微智能）JEA-E088**，Rockchip RK3588 Edge AI BOX；
内核 DTB model 字符串：`Rockchip RK3588 IR88MX01 LP4X V10 Board`。

## 证据（与官方规格书逐条对上）
| 项 | 本机实测 | JEA-E088 规格书 |
|---|---|---|
| SoC | RK3588（IR88MX01，LP4X） | Rockchip RK3588 |
| 内存 | 7.7GiB ≈ 8GB LPDDR4X | 4GB/8GB LPDDR4X |
| eMMC | 58.4GiB ≈ 64GB（uboot/misc/boot/recovery/backup/rootfs/oem/userdata 分区） | 32GB/64GB eMMC 5.1 |
| 网口 | 2× RTL8111，分别挂在 pcie@fe170000 / pcie@fe190000 | 2× RJ45 GbE，芯片 RTL8111H |
| OS | Ubuntu 20.04（linaro-alip） | Ubuntu 18.04/20.04、Debian 11、Android 12 |
| 恢复 | U-Boot 串里有 `boot mode: recovery (key)` | 1× Power button + **1× Recovery button** |

**存储槽（规格书原文）**：`1x M.2 2280 (PCIe x4) for NVMe SSD or AI accelerator` + `1x Micro SD`；
另有 `1x M.2 Key B for 4G/5G`（不是存储槽）。

## 关键推论（纠正此前判断）
- 存储槽 = **PCIe 3.0 x4** = `pcie@fe150000`，**固件里本来就是 `status=okay`（已启用）**——
  之前的 kexec / 改 DTB 尝试方向是错的，这条槽不需要改设备树。
- 实际启动日志：`rk-pcie fe150000.pcie: PCIe Linking... LTSSM is 0x0 → 0x1` → `5.7s: PCIe Link Fail`。
  意思是**槽上没有任何 PCIe 设备**（链路训练失败）。
  ⇒ 装进去的那条 2242 若为 **SATA 协议（B+M key）**，在这块只走 PCIe/NVMe 的槽上永远不会被识别；
  换 **NVMe（M key）** 款即可，固件无需任何修改。
- 若确认是 NVMe 仍不识别，看两点：① 2280 槽插 2242 短卡时，固定铜柱/螺丝是否移到 2242 孔位、卡是否插到底；
  ② 卡供电（槽 3.3V 由 `vcc3v3-pcie30` 供给）。
- 附带好消息：有 **Recovery 按钮**，将来真要动 boot 分区 p3 也有物理兜底。

## 官方文档（本次搜到）
- JWIPC 产品页（E088）：https://www.jwipc.com/productinfo29.html
- **官方规格书 PDF**：https://www.jwipc.com/upload/download/2024-11/673337b5e0667.pdf
  （同目录存档：`JWIPC_JEA-E088_spec.pdf` / `.txt`）
- 同族板 JEA-E88A（IR88SC01）规格书：https://www.jwipc.com/upload/download/2024-11/673339e1e8025.pdf
  （存档 `JWIPC_JEA-E88A_spec.pdf`）
- E088 用户手册（官网直连有反爬，需浏览器打开）：
  https://www.jwipc.com/uploads/file/e088-users-manual-v1-0.pdf
  镜像：https://manuals.plus/jwipc/e088-edge-box-manual
- Rockchip 官方资料：RK3588 TRM/Datasheet 镜像 https://github.com/liqiwenx/rk3588-TRM-and-Datasheet ；
  数据手册索引 https://opencca.github.io/content/docs/reference/rk3588/datasheets.md ；
  开源 wiki https://opensource.rock-chips.com/wiki_RK3588 ；
  Linux 内核 DTS/bindings https://github.com/rockchip-linux/kernel
- 同族厂商 vendor DTS（可对照 PCIe/SATA 配置）：
  https://raw.githubusercontent.com/qbisi/nixos-images/560fe0e2e8f60d4922f9edd96cffb5c487462464/dts/vendor/rk3588-jwipc-e88a.dts
