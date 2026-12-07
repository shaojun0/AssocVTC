# PLAN — s9g48k：48h 对抗训练续跑，数据换 ImageNet-1K 全量 1000 类

- 日期：2026-12-07 10:17 启动（Asia/Shanghai）
- 用户指令（2026-12-07）：「继续训练 48 小时对抗，数据看看这次能不能使用 imagenet-1k，
  看看硬盘够不够」+「另外为了兼顾速度，这次改成循环 2 次吧！」
- 起点：`v21_s9gan4/ckpt_last.pt`（36h IN-100 对抗训练终点，旧 val rFID 65.996）
- 硬件：AutoDL 4×MTT S4000 49GB，MUSA/torch 2.11，`DDP_BACKEND=mccl DDP_IMPL=patched`

## 1. 磁盘可行性（用户问的核心）

| 项 | 值 |
|---|---|
| 数据盘 `/root/autodl-tmp` | 300G，操作前 **剩 30G（91% 占用）** |
| 清理（旧长跑探针快照/冒烟/坏 ckpt） | `probe_s2` 22G + `v21_s9gan4_smoke` 3.6G + `v21_s2_broken_*` 1.8G = **释放 27.4G** |
| 清理后 | 剩 **55G** |
| ImageNet-1K 镜像 | `evanarlian/imagenet_1k_resized_256`（hf-mirror，**25.1GB**，58 parquet：52 train + 2 val + 4 unlabeled test） |
| 装完 | 数据集 25G，数据盘剩 **31G**（训练期 ckpt_last+best 3.8G + 探针快照上限 4×1.9G ⇒ 仍在余量内） |

结论：**够**，但必须换镜像口径。原始分辨率 IN-1K ≈ 146GB（`mrm8488/ImageNet1K-train`），
30G 余量装不下；该镜像是 256 短边 JPEG（≈10-27KB/图），才能塞进 25G。

- 下载：hf-mirror `-P6` 并发，实测 ≈11MB/s/连接，25.1G 约 40 分钟
- 转换：parquet → ImageFolder（`train/<label:03d>/<idx:06d>.jpg` + `val/...`），
  逐 shard 转换后立刻删 parquet（峰值 ≈26G，不会撞盘）
- 校验：train **1,281,167 张 / 1000 类**，val **50,000 张 / 1000 类（每类 50）**，坏图 0

## 2. 为什么必须同时换验证集（泄漏）

旧 IN-100 数据集的 5,000 张 val 是**从 train 池按类内等距抽的**（`data_linattn.py` 明确写
「126,689 张无官方 val 划分」）⇒ 这 5,000 张本身就在 IN-1K **train** 里。若继续用旧 val，
新训练集（IN-1K train 1.28M）会把它们全部覆盖 ⇒ rFID 直接泄漏。

因此：训练 = IN-1K train；验证/探针 = **IN-1K 官方 val**（50k，每类 50 张，与 train 不交）。
旧 100 类条件下的 65.996 与新数据不可直接比 —— 镜像图是 256 短边 JPEG（旧 IN-100 是
原始分辨率 500×375 等），绝对 FID 会整体下移。**已先用同一 ckpt 在新 val 上重测基线**：

| 新 val（IN-1K 官方 val 5,000 张 = 1000 类 × 5）| step1 | step2 | step3 | step4 |
|---|---|---|---|---|
| `v21_s9gan4/ckpt_last.pt` rFID | 63.417 | **61.320** | 61.590 | 62.341 |
| 同 ckpt PSNR | 23.907 | 24.047 | 24.069 | 24.066 |
| （旧 val 对照）| 68.588 | **65.272** | 65.272 | 65.996 |

⇒ 本次的对照基线是 **61.32（T=2）/ 62.34（T=4）**，不是 65.996。

## 3. 训练配置：与 s9gan4 只差 3 项（为可归因）

| 项 | s9gan4（36h） | s9g48k（本次 48h） |
|---|---|---|
| 数据 | IN-100 121,689 张 / 100 类 | **IN-1K train 1,281,167 张 / 1000 类** |
| 验证 | 同目录等距抽 5,000 | **独立 val_dir：IN-1K 官方 val 5,000（1000 类×5）** |
| 时长/循环 | 21 ep × 1,901 步 = 39,921 步（时间预算截断）| **2 ep × 20,018 步 = 40,036 步**（用户指定 2 次循环）|
| 起点/调度 | resume 逻辑 + 旧 cosine 尾部 | `--init_from ckpt_last.pt` 起**新阶段**（2ep cosine 从头算，lr 2.5e-5 → 5e-7，否则旧 schedule 已在尾部、lr 立刻掉到 min_lr 等于不学） |
| 其余超参 | — | **逐项不变**：T=4 全参、逐步平权 L1 + 0.05 VGG16(3,8,15) + λ≤0.8 自适应 PatchGAN(hinge, ndf64/l3/d_lr 5e-5)、batch 64、accum 2、AMP、rope2d/max_steps 64、token6 257 codes 4,103.21 bit/图 |

冒烟测试（2026-12-07，`--smoke`）：`--init_from` 逐 key 干净加载（missing=[] unexpected=[]），
`val_dir` 生效（train=512/val=5000），GAN/自适应 λ 正常。**batch 128 实测 40.2G VRAM 且只有
12 img/s（比 batch 64 的 17.8 更慢）⇒ 正式跑保持 batch 64**。

## 4. 运行与监控

- 启动：2026-12-07 10:17:36；实测 20.4 img/s、VRAM 25.3G、ETA ≈33.9h ⇒ 训练约 12-08 22:00 结束，末评 5k+10k 约 +0.5h
- 探针：每 3h 用 `fast_rfid_1_gan.py` 评 `ckpt_last`（新 val，1000 类×5=5,000），写 `probes.jsonl`；
  快照保留最近 4 个（磁盘保护）
- 加固：原子 ckpt（500 步）、崩溃自动 resume ≤5 次、日志停更 1800s 看门狗、单实例护栏
- 末评：`probes/final_last.json`（5k，与探针同口径）+ `probes/final_last_10k.json`（10k，每类 10 张）

## 5. 判据（这次要回答什么）

1. 旧 100 类到 1000 类的**数据规模效应**多大：新 val 上 rFID 相对 61.32 降多少？
   - 明显下降（≥3）⇒ 类数/数据量确实是瓶颈之一，可继续加数据/加时长
   - 持平（±1）⇒ 100 类不是瓶颈，瓶颈是**配方/渲染器**（对齐 2026-12-07 讨论的 A/A'/C 路线）
2. 对抗项在 36h 后再续 2 epoch 是否继续有效（D 是否又饱和：看 `d_real/acc_f/λ`）
3. 为「rFID<20 需要什么」提供第三个数据点：同率 4.1k bit 下数据×10 的收益上限

## 6. 文件

远端：
- `/root/autodl-tmp/v20_224/v20_224_run_s48h_in1k.sh`（wrapper）
- `/root/autodl-tmp/v20_224/s48h_probe.sh`（3h 探针）
- `/root/AssocVTC_tok448/data_linattn_gan.py`（新：1000 类 + `val_dir` 支持；原 `data_linattn.py` 不动）
- `/root/AssocVTC_tok448/train_linattn_1_gan.py`（新增 `--val_dir`）、`fast_rfid_1_gan.py`（换数据模块）
- 数据：`/root/autodl-tmp/datasets/imagenet1k_256/{train,val}`（+ 抓取/转换脚本 `in1k_fetch_convert.sh`）
- 运行：`/root/autodl-tmp/v20_224/v21_s9g48k/`（ckpt/status/probes/snaps/args.json）
代码快照见 `tools/v21_s9g48k/`；结果另见 `RESULT_s9g48k_*.md`（跑完后补）

## 7. 2026-12-07 11:41 更正启动：循环 = 解码步 T，不是 epoch（T=4→2）

11:30 用户澄清：「循环 2 次」指**解码循环**——mem `256×6` + patch `196×d` → 输出
`256×d + patch` → 回灌作下一步输入，这个循环原来跑 4 次，现在跑 2 次（`--dec_steps 1,2`）。
不是 epoch 数。据此 11:41 重新启动（T=4 版只跑了 1,150 步，已作废并归档）：

| 项 | T=4 版（作废）| **T=2 版（当前）** |
|---|---|---|
| 解码步数 | `--dec_steps 1,2,3,4` | **`--dec_steps 1,2`**（每步仍读满 257 码 = 4,103.2 bit/图 常驻，步间不新增信息）|
| 实测吞吐 | 20.4 img/s（3.1s/步）| **31.4 img/s（2.0s/步）** |
| VRAM | 25.3G | **18.5G** |
| 48h 内循环数 | 2 ep = 40,036 步（22h 就跑完）| **4 ep = 80,072 步 ≈ 45.3h**（填满 48h）|
| 起点 | 今早 s9gan4/ckpt_last.pt（step 36,300, ep20, best_psnr 23.957）| 同 |
| init_from | missing=[] unexpected=[] | missing=[] unexpected=[]（权重与 T 无关，干净热启）|

**为什么 T=2 不亏质量**：同一 ckpt 在新 val 5k 上的逐步 rFID 是
T=2 **61.320** < T=4 62.341（PSNR 24.047 vs 24.066，几乎不变）——T=2 本来就是最优截断点，
所以「减半计算 + 更优 FID」两头都占。本轮**对照基线 = 61.32（T=2）**。

- 时间线：2026-12-07 11:41 启动，ETA ≈45.3h ⇒ 训练约 12-09 09:00 结束，末评 5k+10k 后 ≈10:00
- 调度：4 ep 总 80,072 步，cosine lr 2.5e-5 → 5e-7，warmup 800 步；GAN 从 2%（步 1,601）启用、ramp 到 5%
- 加固：每 500 步原子 ckpt、崩溃自动 resume ≤5、日志停更 1800s 看门狗、探针快照最多留 4 个
- 归档：`s9g48k_T4aborted.log` / `status_s9g48k_T4aborted`（T=4 版 1,150 步的记录）
