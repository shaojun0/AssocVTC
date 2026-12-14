# ANALYSIS：为什么 8h 重热 chain 会饱和？「D 区分不开」的真相 —— 离线 D 可分性诊断

日期：2026-12-14（承接 [RESULT_weekend_chain_s9gres5_7.md](RESULT_weekend_chain_s9gres5_7.md)）

## 0. 结论速览

1. **「D 区分不开」不成立**：拿 512 张固定 val 图（真实 vs 重建，uint8 同 FID 口径），**全新 ResNet-D（无 R1）400 步就达到 AUC 0.9955 / 0.9985、平衡准确率 0.969 / 0.977** ⇒ 重建图在判别空间里仍然极其可分，对抗游戏远没有「打平」。
2. **但训练配方里的 R1(γ=10, 每 16 步) 把 D 的 real 侧判别摧毁了**：同一份数据、同一个 D 架构，加 R1 后 5a 的 `acc_real` 从 0.961 → **0.586**（AUC 0.9955 → 0.767）；s9gres4 更极端，直接塌成**常数输出**（`acc_real` 0.000 / logits −0.08，AUC 0.762）。这与训练日志里 `acc_real ≈ 0.48–0.59` 完全吻合 ⇒ **训练中的 D 从来不是「真实分布模型」，只是「伪影探测器」**。
3. **λ 自适应把 D 的强度中性化**：`λ = gw·‖g_rec‖/‖g_adv‖`，实测 r 从 Q1 的 0.17 掉到 Q4 的 0.02（旧臂）；D 越强 ⇒ 对抗梯度越大 ⇒ r 越小 ⇒ λ 越小 ⇒ G 的对抗梯度始终 ≈ `gw×重建梯度`。**系统自锁**：加训不会提升对抗压力，只有调 gw 才会；而 gw=4 时 D 仍无 real 侧模型，G 只能学「更锐的高频纹理去骗它」⇒ FID 52–56、L1 变差（见 RESULT）。
4. **物理侧证据**：重建图的 Laplacian 高频能量只有真实的 **30.8%（s9gres4）/ 34.3%（s9gres5a）**——重建普遍偏模糊；5a 比 4 高 11%，与 FID 略好方向一致。D 没有 real 侧模型时，对抗只能推动「减伪影/加纹理」，很快到达这套游戏的天花板。

## 1. 探针设置（可复现）

脚本：`artifacts/weekend_chain/probe_d_sep.py`（本仓库；远端 `/root/AssocVTC_tok448/probe_d_sep.py`）
- 固定 val 前 512 张（`build_datasets(data_dir, 224, val_per_class=5)`，`Subset[0:512]`），用 ckpt 跑 T=2 的**最后一个 step**重建，uint8 量化（`round(x*255)/255`，与 rFID 同口径）
- 训练**全新** `ResNetDiscriminator(ndf=48, blocks=(2,2,2,2))`（与训练配方同架构，6.28M），Adam lr 1e-4，bs 64，384 训练/128 测试，fp32
- 三种配置：`R1off`（400 步）、`R1on_g10`（γ=10、每 16 步，与训练一致）、`R1off_3x`（1200 步，排除欠训）
- 指标：`acc_real = P(D(real)>0)`、`acc_fake = P(D(recon)>0)`、平衡准确率、AUC、平均 logit
- 单卡 ~6 分钟/ckpt；结果 JSON：`probe_d_sep_5a.json`、`probe_d_sep_4.json`

## 2. 结果

### 2.1 D 可分性（测试集 128 真 / 128 重建）

| ckpt | 配置 | acc_real | acc_fake | 平衡准确率 | **AUC** | logit_real | logit_fake |
|---|---|---|---|---|---|---|---|
| **s9gres5a**（5k 42.82） | R1off | 0.961 | 0.977 | 0.969 | **0.9955** | +30.0 | −22.5 |
| s9gres5a | R1off ×3 步 | 0.953 | 0.984 | 0.969 | 0.9957 | +37.5 | −29.4 |
| s9gres5a | **R1on γ=10** | **0.586** | 0.766 | 0.676 | **0.7667** | **+0.37** | −0.14 |
| s9gres4（5k 45.73） | R1off | 0.961 | 0.992 | 0.977 | **0.9985** | +32.2 | −37.8 |
| s9gres4 | **R1on γ=10** | **0.000** | 1.000 | 0.500 | **0.7615** | −0.08 | −0.09 |
| s9gres4 | R1off ×3 步 | 0.961 | 0.992 | 0.977 | 0.9983 | +42.3 | −49.7 |

读数：
- **无 R1 时 D 学得非常干净**（logit 到 ±30~50，AUC≈1），且 3 倍步数不再提升（不是欠训）
- **加 R1 后 real 侧 logit 被压到 0 附近**（+0.37 / −0.08），s9gres4 那份直接退化成「全部判假」的常数器；AUC 掉到 0.76
- 数值级别与训练日志吻合（训练末段 `d_real ≈ +0.25~+0.50`、`acc_real ≈ 0.5–0.6`）

### 2.2 图像统计（同一批 512 张）

| ckpt | Laplacian 方差 real | Laplacian 方差 recon | **recon/real** | L1_255 |
|---|---|---|---|---|
| s9gres5a | 0.03844 | 0.01318 | **0.343** | 12.55 |
| s9gres4 | 0.03844 | 0.01182 | **0.308** | 12.39 |

⇒ 重建高频只剩真实的 1/3（偏糊）；5a 相对 4 高频多 11%、L1 略高 0.16（用像素误差换纹理），与 5k FID 42.82 vs 45.73 的方向一致。

## 3. 因果链（回答「为什么没效果、D 是不是压死了」）

```
重建图仍高度可分（AUC≈1，无 R1）
   │
   ├─ 但训练用 R1(γ=10, lazy per16) ──► D 的 real 侧 logit 被压到 0（acc_real≈0.5–0.6）
   │        ⇒ D 学的是「伪影探测器」，不是「真实分布模型」
   │
   ├─ λ = gw·‖g_rec‖/‖g_adv‖（实测 r: 0.17→0.02）
   │        ⇒ D 变强被直接换算成 λ 变小 ⇒ 对抗梯度 ≈ gw×重建梯度（自锁）
   │
   └─ 于是 G 的对抗信号 = "少一点 D 能看出来的伪影"，很快饱和；
           想加力 ⇒ 只能调 gw，而 gw=4 时 G 学"更锐的高频纹理骗 D"
           ⇒ FID 52–56（PSNR/L1 同时变差）——不是越强越好，是推错了方向
```

补充：重热循环在这套结构下**只能换轨迹/落点**（同 init+seed 确定性 45.0081，偶发分叉 42.86），不可能产生系统性 FID 增益——这正是周末 chain 观察到的现象。

## 4. 下一步（可直接执行，均单变量）

1. **修 D 的 real 侧（最高优先级）**：R1 γ 10 → **1~2**（或每 64 步 lazy；或只对 real 用 0.1γ）。
   - 验收门（训练中就要看）：`acc_real ≥ 0.75` 且 `acc_fake ≤ 0.30`，否则 D 不合格，本臂作废
2. **D 合格后再调 λ**：先固定 λ（如 0.05–0.1、关自适应 normalizer）跑短臂；或在 D 变强时收紧自适应 cap（当前 cap 0.25/0.5 会跟着 r 漂）
3. **把领先指标写进训练日志/巡检**：`acc_real`、`acc_fake`、`r`、以及近似 HF 比（可每 500 步抽 64 图算 Laplacian 方差比）——比等 8h 看 rFID 便宜 100×
4. 备选 D 形态：hinge + spectral norm（`GAN_D_SN=1`）或 patch-D（`patchgan.py` 已有），必要时提高 d_lr 到 2e-4；若仍学不出 real 侧，考虑增大 D 容量（ndf 96）

## 5. 产物

`artifacts/weekend_chain/`：
- `probe_d_sep.py`（本探针脚本）
- `probe_d_sep_5a.json` / `probe_d_sep_4.json`（完整指标）
- `probe_d_sep_5a.log` / `probe_d_sep_4.log`（原始输出）

复现：
```bash
cd /root/AssocVTC_tok448 && export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310 \
  HF_HUB_OFFLINE=1 SDPA_BACKEND=math HF_HOME=/root/autodl-tmp/hf_cache
MUSA_VISIBLE_DEVICES=0 python probe_d_sep.py --ckpt /root/autodl-tmp/v20_224/chain/best.pt \
  --tag s9gres5a --n 512 --out /root/autodl-tmp/v20_224/probe_d_sep_5a.json
```
