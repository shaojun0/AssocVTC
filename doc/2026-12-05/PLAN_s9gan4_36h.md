# s9gan4 — 基于 s9 的 36 小时对抗训练（计划 / 启动记录）

- 启动时间: **2026-12-05 19:16:45 +08:00**
- 预算: 训练 **35.5h** + 末次 val/final eval ≈ 0.6h ⇒ 总 ~36h，预计 **2026-12-07 06:2x** 结束
- 远端: AutoDL 4×MTT S4000 49GB（`mccl` DDP / patched impl），输出目录 `/root/autodl-tmp/v20_224/v21_s9gan4`
- 用户指令: 「基于 s9 花 36 小时做做对抗学习」→ 用户选定 **B 方案（端到端训练编码器）+ T=4**

## 1. 起点与基线

| 项 | 值 |
|---|---|
| 起点 ckpt | `v21_s9/ckpt_best.pt`（v2.1, T=8, token6, FSQ 3ep 纯 L1 训练） |
| 码率 | 257 codes（1 z_cls + 32×8 组），**4103.21 bit/图**（与 s9 完全相同, 率不变） |
| s9 T=8 末步基线 | rFID **87.084** / PSNR 23.445 / L1_255 11.709 / SSIM 0.6335 |
| **本臂 T=4 基线**（s9 ckpt 第 4 步, 来自 `v21_s9_rfid.json` per_step）| **rFID 84.825** / PSNR 23.451 / L1_255 11.713 |

选 T=4 的依据（s9 逐步曲线）：PSNR 第 4 步即饱和（23.451 vs 第 8 步 23.445），rFID 第 4 步
84.825 优于第 8 步 87.084（refine 越多 FID 反而退化）⇒ T=4 不损失质量，解码算力减半，
同样 36h 能走 ~2× 优化步（实测 3.14–3.27 s/step vs s9 的 4.85 s/step）。

## 2. 设计（与 2026-11-22 负结果的对应关系）

2026-11-22 在 tok256x12_t8 上做过 1.5h 事后 PatchGAN 微调：rFID **86.50 → 153.02**（负结果），
归因写在 `sr-diffusion-v3/doc/2026-11-22/REPORT_k256x12_t8.md` §4.7：
(a) 对抗只作用在**末步**，破坏累计解码轨迹一致性（step7 21.90 → step8 21.60dB 单调反转）；
(b) D 过强（lr 1e-4）；(c) 无感知/色彩锚；(d) 预算太短（1100 步）；(e) 事后微调而非早期参与。

本臂逐条对应修正：

| 负结果归因 | 本臂做法 |
|---|---|
| 末步单点对抗 | **全部 4 个解码步**都加对抗项（`--gan_steps all`，逐 step 的 `Y_pix[:,t]` 反归一化成图） |
| D 过强 | D lr **5e-5**（旧 1e-4 的一半）+ VQGAN 自适应 λ（梯度比目标 0.8，含 start 2% + ramp 5%） |
| 无感知/色彩锚 | **VGG16(relu1_2/2_2/3_3) 特征 L1, weight 0.05，作用在全部 4 步**（旧实验事后 w=0.15 也负，但那时没有 D；本轮是"锚 + 对抗"组合） |
| 预算太短 | 35.5h ≈ **3.9 万优化步**（旧 1100 步） |
| 事后微调 | 端到端重训：编码器也训（用户选 B），lr 6e-5 cosine→1e-6，2% warmup |

损失（每个优化步）：

```
L = L1_rec(逐步平权, 模型原 loss)
  + 0.05 · mean_{t=1..4} VGG_L1(ŷ_t, y)
  + λ_t · mean_{t=1..4} [ −D(ŷ_t) ]        # hinge G 项
λ_t = 0.8 · ‖∂L_rec/∂w_head‖ / ‖∂L_adv/∂w_head‖ × ramp(step)
D 更新（每优化步一次）: 0.5·[relu(1−D(y)) + relu(1+D(ŷ_t))] 的均值，fake 取全部 4 步拼批
```

判别器：PatchGAN 70×70（ndf 64 / 3 层 / InstanceNorm / hinge），2.77M 参数，fp32，
手动 allreduce（MUSA 上 DDP 双 backward 不稳），Adam(0.5, 0.9)。

## 3. 实现改动（相对 v2.1 canonical 代码，全部另存为 `*_gan.py`，不改 canonical）

1. `train_linattn_1_gan.py`（基于 `train_linattn_1.py`, md5 5276fef4…）:
   - 新增 `--gan_steps/--perc_steps/--gan_d_fake`；对抗与感知逐解码步计算（旧代码只用 `F_hat` 末步）；
   - D 的 fake 用全部步拼批（`cat` + real `repeat`），G 项为各步均值；
   - `save_ckpt` 改**原子落盘**（`.tmp` + `os.replace`）——探针进程会并发读 `ckpt_last.pt`。
2. `model_v2_1_gan.py`（基于 `model_v2_1.py`）: `fsq_flat=1` 时允许解码步数 **T ≠ G×循环数**
   （canonical 里 `T=4` 直接断言失败：`嵌套 FSQ 要求 T=4 == fsq_groups=8`）。flat 臂每步
   读满 257 码，前缀与 T 无关 ⇒ T=4 语义合法；非 flat 嵌套臂保持旧约束。
3. `fast_rfid_1_gan.py`: 同款放宽断言 + 只换 `model_v2_1_gan` import（评测口径不变）。
4. `v20_224_run_s9gan4.sh`: wrapper（单实例护栏 / watchdog 日志停更 1800s / 崩溃 ≤5 次
   从 ckpt_last 续训 / 结束时 final eval）。
5. `s9gan4_probe.sh`: **每 3h** 复制 `ckpt_last.pt` 到 `snaps/` 并用 `fast_rfid_1_gan.py`
   评一次（n=5,000，与链上同口径），写 `probes.jsonl`；训练占 25.3G/49G，探针在 GPU0
   另占几 G 并发跑（batch 16，OOM 自动退 8）。
6. 监控三件套（本地）: `mon_s9gan4.sh`（只读 / `--fix` / `--probe`）+ 远端 `s9gan4_check.sh`
   + `s9gan4_resume.sh`；DSH 定时任务 `schedule-8625163a…` 每 2h 巡检。

## 4. 预算与时间线

- 1901 步/epoch；`--epochs 21` ⇒ 39,921 总步；`--time_budget_h 35.5` 兜底。
- 实测 3.14–3.27 s/step（冒烟 134 步 13min 含 1min 建模 + 末次 val）。
- 探针点（每 3h）：step ≈ 3.4k / 6.8k / 10.2k / …，共 ~11 个点，可看 rFID-vs-step 轨迹。
- 预期（科学假设）：L1 回归解是条件均值 ⇒ 纹理被平均，rFID 高；对抗信号把解码器推向
  "真图分布"，应压 rFID，代价是 PSNR/L1 下降（GAN 的典型 trade-off）。若 36h 后 rFID 仍
  无改善，则是"事后/端到端对抗在 4k bit/图 token6 率下无效"的干净负结果。

## 5. 风险与止损

| 风险 | 观测点 | 处置 |
|---|---|---|
| D 过强（`acc_f≈0`, `d_real≫1`）| 日志 `gan(…)` 统计 | 自适应 λ 兜底；若 3h 探针 rFID 爆炸（>150）则停训降 D lr 重来 |
| 对抗破坏逐步单调性 | 探针的 `per_step_rfid` | 本轮 4 步全加对抗，理论上不会再现"末步单独反转" |
| PSNR 掉太多（>3dB）| epoch val | 记录 trade-off 曲线；rFID 仍改善即保留 |
| MUSA/MCCL 崩溃 | watchdog + resume | wrapper 自动 ≤5 次；仍失败则人工 |
| 实例被回收 | SSH_FAIL | 需人工在 AutoDL 控制台恢复（监控会报） |

## 6. 交付物（跑完后）

- `doc/2026-12-07/RESULT_s9gan4_36h.md`：探针轨迹 + 最终 rFID/PSNR/SSIM/L1 + 逐步曲线 +
  与 s9(T=8)/T=4 基线对比 + 样本图；诚实标注"GAN 压 FID 的机制与代价"。
- 代码快照 `tools/v21_s9gan4/`、探针 JSON、最终 ckpt 的 rFID JSON。
- 结论若为负：明确写清"预算/施加位置/锚/D 强度"四个变量已按 11-22 复盘修正但仍无效 ⇒
  瓶颈是率（4,103 bit/图）而非解码器风格，下一杠杆是容量/码本而非损失。

## 7. 当前状态（启动记录）

> **已结束（2026-12-07 08:30）**：结果见 [2026-12-07/RESULT_s9gan4_36h.md](../2026-12-07/RESULT_s9gan4_36h.md)，
> 最终 step 36,300 ⇒ T=4 末步 rFID **65.996**（基线 84.825）/ PSNR 23.970；T=2 截断 rFID 65.272。

- 19:16:45 wrapper 启动，`--init_from v21_s9/ckpt_best.pt`（missing=[] unexpected=[]，严格干净）。
- 20:16 时点：step 1140/39921，loss 0.19–0.25，gn 0.6–0.9，vram 25.3G，
  `gan(λ≈0.0009 r≈0.01 adv≈1.5 d_real≈1.5 d_fake≈−1.8 acc_f=0.00)`（λ 仍在 ramp 前段）。
- 冒烟（134 步）: T=4 起点 PSNR 23.30dB（s9 第 4 步 23.45，一致）；eval 路径 n=1000 验证通过。
