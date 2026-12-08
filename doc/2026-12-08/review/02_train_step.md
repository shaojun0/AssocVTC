# 02 一个训练 step 的完整流程

> 行号指 `tools/v21_s9g48k/train_linattn_1_gan.py`（1,845 行）。这是**训练机正在跑的那份**，
> 与仓库主线 `train_linattn_1.py` 的差异见 `diff/trainer_gan_vs_canonical.patch`（112 行）。

## 0. 术语：micro-batch 与「优化步」

`--batch_size 64 --accum_steps 2` + 4 卡 ⇒ 每卡 micro_bs = 64/(2×4) = **8**（1334）。
一个**优化步** = 每卡 2 个 micro-batch（`accum`），共 4 卡 × 2 × 8 = 64 张图。
循环里用 `bi % accum == 0` 标记优化步开始、`last_micro = ((bi+1) % accum == 0)` 标记结束
（1437-1441），只有 `last_micro` 才做 `opt.step()`（1603-1623）。

## 1. 一步的 12 个动作（按时间顺序）

| # | 动作 | 行号 | 为什么这个顺序 |
|---|---|---|---|
| 1 | 按 `step` 算 lr 并写进 param_groups | 1433-1435 | 一个优化步内所有 micro 用同一 lr |
| 2 | `bi % accum == 0` ⇒ `opt.zero_grad()` + 清 `_dstat` | 1437-1440 | 累积起点 |
| 3 | 算 `rfid_lam` / `kd_lam`（start_frac + 线性 ramp） | 1443-1461 | 本轮两者都是 0（未开） |
| 4 | 定 `gan_lam`：优先用上一步末的 `gan_lam_state`，否则 `lam_at()` | 1469-1480 | 同一步内 λ 一致 |
| 5 | `no_sync()`（非最后 micro） | 1483-1485 | 少 allreduce，等价 DDP |
| 6 | `autocast(bf16)` → `model(x)` → `out["loss"]`；`base_loss = loss` | 1486-1502 | **在加辅助项之前**抓住重建损失，给自适应 λ 当分子 |
| 7 | 还原 `_tgt01` 与 `_pred_steps`（T 张 [0,1] 图） | 1510-1530 | 感知/对抗要逐解码步 |
| 8 | 加辅助项：rFID(末步) / VGG(全步均值) / KD(末步) / 对抗(全步均值 + 自适应 λ) | 1531-1599 | 见下面第 2 节 |
| 9 | `(loss / accum).backward()` | 1600 | 先除再反传 = 先累积再除 |
| 10 | 非最后 micro ⇒ `continue` | 1603-1604 | |
| 11 | `allreduce_gradients()`(ManualDDP) → `clip_grad_norm_(1.0)` → 判 `--skip_grad 50` → `opt.step()` | 1605-1623 | clip 与 skip 都用**裁剪前**的 `gn` |
| 12 | D 更新（每优化步 1 次） → `step += 1` → 周期存 ckpt / 日志 | 1624-1641 | D 在 G 之后 |

## 2. loss 组合与权重（本轮实际值）

```
L = 1.0 · mean_t L1                       # 模型内部，T 步平权（model_v2_2.py:2567-2576）
  + 0.0 · rFID                            # --rfid_weight 0 ⇒ 不进分支
  + 0.05 · mean_{t∈perc_steps} VGG(pred_t, tgt)
  + 0.0 · KD
  + λ_gan · mean_{t∈gan_steps} ( -mean D(pred_t) )     # λ_gan 自适应
```
- 重建项**没有单独的 λ**（硬编码 1.0），所以「recon 权重」只能通过改别的项的相对大小来调。
- `recon` 这个**日志量**是末步 L1（2578），而优化中的重建项是 T 步平均 —— 两者不同源，
  看日志时别把 `recon` 当成优化目标。
- 感知/对抗项对选中步**取平均**（1540、1581）⇒ 改 `--perc_steps 2,4` 不会改变总权重，
  只是把同样的梯度摊到更多步上。这一点与直觉相反，改参数时容易误判。

### 自适应 λ（VQGAN 思路，1582-1595）

```
λ_gan = gan_weight × ramp(step) × ‖∂L_rec/∂w‖ / ‖∂L_adv/∂w‖,   w = decoder.pixel_head 末层 weight
```
- 意图：让对抗项在**末端输出层**产生的梯度与重建项同量级；L1 收敛后 ‖∂L_rec/∂w‖ 变小，
  λ 会自动变小，避免「L1 已经很好、对抗项却把图推歪」。
- 只在 `last_micro` 且 `--gan_adaptive 1` 时重算；失败（返回 None）则退回固定权重（1596-1597）。
- 三个已知偏差写在 `05_review_checklist.md` 第 6/7/9 项（求导对象、无上界、一步滞后）。

## 3. D 更新（1624-1640）

```
fakes = [_pred_steps[t] for t in parse_step_sel(args.gan_d_fake, T)]     # 默认 all
real  = _tgt01.repeat(len(fakes),1,1,1);  fake = cat(fakes,0)            # 拼批对齐
gan.update_d(real, fake)     # hinge: 0.5·(relu(1−D(real)) + relu(1+D(fake)))
```
- real 是**原图**的重建目标（不是另一批真图）——重建任务里这是正确口径，VQGAN 同样用 `x`。
- fake 来自 `opt.step()` **之前**的前向 ⇒ 与 G 那一步看到的分布一致（别改成 step 后重算）。
- `update_d` 内部先 `zero_grad()` 再 backward（patchgan.py:84-85）⇒ G 侧写进 D 的梯度被丢弃。
- **D 不在 trainer 的 lr 调度里**（patchgan.py:66 用固定 `--gan_d_lr 5e-5`），
  而 G 的 lr 走 cosine 衰减 ⇒ 训练后期 D 相对越来越强。这是 D 饱和的次要原因。

## 4. lr 调度（283-288）

```
step < warmup:  lr = base · (step+1)/warmup            # warmup = 1% total（1364）
否则:           lr = min_lr + (base−min_lr)·0.5·(1+cos(π·t)),  t=(step−warmup)/(total−warmup)
```
本轮 `base=2.5e-5, min_lr=5e-7`，`total_steps = steps_per_epoch × 4 epochs`（1361-1363）。

## 5. 保护机制

| 机制 | 行号 | 作用 |
|---|---|---|
| `--grad_clip 1.0` | 1610-1613 | 裁剪 G 的全局梯度范数（只对 `raw_model.parameters()`） |
| `--skip_grad 50` | 1619-1621 | 裁剪前 `gn>50` 就**丢掉这一步更新**（历史事故：不设时 gn 冲到 3e8，一步把 PSNR 19.6→11.8 不可恢复） |
| `--save_every_steps 500` | 1642-1646 | 周期存 ckpt（原子落盘，1404-1411） |
| DDP 日志看门狗 | 启动脚本 `s48h` 包装 | 日志 30 分钟不动就 kill 并从 ckpt 续跑 |

**AMP 说明**：bf16 autocast **不需要 GradScaler**，代码里也没有（`grep scaler` 为空）。
所以「AMP 溢出跳步」这件事在本项目不存在，唯一的跳步机制就是 `--skip_grad`。
注意 **skip 时 D 仍然更新**（1625 行的条件只看 `gan_lam>0`）—— 见 05 清单第 10 项。

## 6. 一个 step 的数据流（形状）

```
x (8,3,224,224) ──model──> out: loss(标量), recon, Y_pix (8,2,196,768), target_pix (8,196,768)
                            │
              denorm01 ─────┼──> _pred_steps = 2 × (8,3,224,224)   _tgt01 = (8,3,224,224)
                            │
   VGG(每步) / D(每步) ─────┴──> 标量项 ──> loss ──> backward ──> (loss/2)
```
