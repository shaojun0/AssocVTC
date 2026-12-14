# WEIGHTS & REPRO：周末 chain 实验的本地留存清单（2026-12-14）

> 目的：AutoDL 实例已关机（数据盘保留；若后续**释放实例**，远端内容会丢）。  
> 截至 2026-12-14 17:40，本机（`/home/linaro/dsh`）已留存**权重 + 训练代码 + 全部评估/训练记录**，
> 即使远端不可用，也能在本机或任意 GPU 机器上继续这个实验。

## 1. 权重（本机）

路径：`/home/linaro/dsh/v20_work/ckpts/`（每个 1,891,625,469 字节 ≈ 1.89GB）

| 文件 | md5 | 5k rFID | 10k rFID | 说明 |
|---|---|---|---|---|
| **`s9gres5a_step13500_ckpt_last.pt`** | **`236bc8cbb670f2a5405e24a45f90160a`** | **42.8206** | **37.1146** | **周末 best = 本线最好**，步数 13,500，旧配方 1×（gw2.0/cap0.25/d_lr5e-5/D6.28M） |
| `s9gres4_step13871_ckpt_last.pt` | `17c6b0e7d0d6af6b4ea5a74b37c90a1c` | 45.7279 | 39.861 | 周末起点（被 5a 超过） |
| `s9gres3_step13415_ckpt_last.pt` | `15475364566bc13e1fa346640f005ad2` | 49.635 | 44.164 | 更早一代 |

> 远端（实例关机中，数据盘保留）：`/root/autodl-tmp/v20_224/chain/best.pt` = 上表 best（同 md5），
> `v21_s9gres4/ckpt_last.pt`、`v21_s9gres3/ckpt_last.pt` 同样在盘上。**本机副本与远端逐字节一致（md5 已核）**。

## 2. 训练/评估代码（本机 + 本仓库快照）

- 本机工作副本：`/home/linaro/dsh/v20_work/v21/`
  （`train_linattn_1_gan.py`、`model_v2_1_gan.py`、`data_linattn_gan.py`、`fast_rfid_1_gan.py`、`patchgan.py`、`metrics_linattn.py`、`v20_224_run_s48h_in1k.sh`、`chain_s9gres_v2/v3.sh`、`kickoff_resdes4.sh`、`probe_d_sep.py`）
- 本仓库归档快照：`doc/2026-12-14/artifacts/code_snapshot/`（上列 10 个文件；其中 wrapper 为**实际跑 s9gres7/8 的 seed 参数化版** `65a20c52…`，旧版见 `doc/2026-12-11/artifacts/s9gres4_kickoff/`）
- 依赖环境：Conda python3.10 + torchvision（`PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310`）、`HF_HUB_OFFLINE=1`、`SDPA_BACKEND=math`；MoTT/MUSA 4×S4000（单卡 48G 可跑评测；训练需 4 卡）
- 探针：`code_snapshot/probe_d_sep.py`（本次原因分析脚本，见 `ANALYSIS_why_chain_saturated_D_separability.md`）

## 3. 数据（**不在本机**）

- ImageNet-1k 256（train/val）在远端数据盘：`/root/autodl-tmp/datasets/imagenet1k_256/{train,val}`
- 实例关机保留数据盘；**若释放实例则需重新准备数据集**（本实验代码只依赖 ImageNet-1k val 5k/10k 子集 + train）
- 评估用的 val 子集选取是确定性的：`build_datasets(data_dir, 224, val_per_class=5)` 取前 5,000 张（10k 用 `val_per_class=10`）

## 4. 评估/续训命令

```bash
# 5k rFID（结果应与 eval_s9gres5a_5k.json 逐位一致）
cd /root/AssocVTC_tok448
export PYTHONPATH=/home/torchvision/build/lib.linux-x86_64-cpython-310 HF_HUB_OFFLINE=1 SDPA_BACKEND=math \
       HF_HOME=/root/autodl-tmp/hf_cache
MUSA_VISIBLE_DEVICES=0 python fast_rfid_1_gan.py \
  --ckpt /root/autodl-tmp/v20_224/chain/best.pt --out /tmp/eval_best_5k.json --tag best_5k \
  --data_dir /root/autodl-tmp/datasets/imagenet1k_256/val --img_size 224 --batch_size 16 \
  --amp 1 --num_workers 4 --val_per_class 5
# 10k 把 --val_per_class 改 10（约 10–12 分钟）
```

续训入口（8h 退火臂，旧配方）：`v20_224_run_s48h_in1k.sh`（env: `TAG OUT LOG START_CKPT TB_H EP MAXTRAIN LR MINLR WUFRAC GW GAN_LAM_CAP DLR GAN_D_RES_NDF SEED GSF GRF ...`）
调度：`chain_s9gres_v3.sh`（`PFX` 前缀、`SEED_BASE`、`GAN_D_NDF`、周期自动 5k 评估与 best 回退）

## 5. 下一步（详见 ANALYSIS 文档 §4）

1. **R1 γ 10 → 1~2**（或每 64 步）单变量 8h 臂，从 `best.pt` 起；验收门：训练中 `acc_real ≥ 0.75` 且 `acc_fake ≤ 0.30`
2. 加监控：`acc_real / acc_fake / r / HF 能量比`（recon/real Laplacian 方差，best 当前 0.343）
3. 备选：固定 λ 关自适应；hinge+SN；patch-D

## 6. 本机其他留档

- `/home/linaro/dsh/v20_work/artifacts/chain_hist_2026-12-12/`、`chain_hist_2026-12-13/`：各代 eval/train 日志 + D 探针 JSON
- `/home/linaro/dsh/v20_work/artifacts/chain_snapshot_20261214.tgz`：远端 `chain/` 全量快照（41 文件，336KB，cKpt 除外）
- 本仓库：`doc/2026-12-14/RESULT_weekend_chain_s9gres5_7.md`、`doc/2026-12-14/ANALYSIS_why_chain_saturated_D_separability.md`（含全部 artifacts）
