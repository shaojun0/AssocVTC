# 上游官方实现取证摘要：VQGAN / Projected GAN / StyleGAN2-ADA

> 只抄原文与代码，不做评价、不给建议。行号均对应下列 SHA 抓取到的文件。

## 0. 取证方式与路径更正

- `web_fetch` 在本会话对所有目标 URL（raw 与 github.com 页面）均返回 `TypeError: fetch failed`；改用 `curl` 抓同一 URL（均 HTTP 200），落盘于 `/home/linaro/dsh/audit_refs/`，行号以落盘文件为准。
- 版本：taming-transformers `master` @ `3ba01b2`（2022-11-07）；projected-gan `main`；stylegan2-ada-pytorch `main`。
- taming 的 `environment.yaml` 固定 `pytorch-lightning==1.0.8`（L18），下文 H 项的多优化器行为以该版本源码为准。
- **路径更正**：`autonomousvision/projected_gan` 已改名为 `autonomousvision/projected-gan`（GitHub API 301 → `repositories/423511844`），且**不存在** `pg_modules/pg_modules/` 这层嵌套。实际文件为 `pg_modules/projector.py`、`pg_modules/discriminator.py`、`pg_modules/blocks.py`、`training/loss.py`、`training/training_loop.py`。
- **未获取到**：taming-transformers `master` 中不存在 `configs/vqgan_imagenet_f16_16384.yaml`（`commits?path=...` 返回空数组，仓库 `find` 无匹配）。可用的官方配置是 `imagenet_vqgan.yaml`（n_embed=1024）、`custom_vqgan.yaml`、`faceshq_vqgan.yaml`、`imagenetdepth_vqgan.yaml`。

## 1. 速查表 A–F

| 项 | VQGAN（taming） | Projected GAN | StyleGAN2-ADA |
|---|---|---|---|
| A. D 损失 | **hinge**：`0.5*(relu(1-D(x)) + relu(1+D(x̂)))`，再乘 `disc_factor`（启动后=1.0） | **hinge**：`mean(relu(1+D(fake))) + mean(relu(1-D(real)))`，无 0.5、无系数 | **非饱和 logistic**：`mean(softplus(D(fake)) + softplus(-D(real)))` |
| B. G 对抗项 | `-mean(D(fake))`，总损失 `nll + d_weight*disc_factor*g_loss + codebook_weight*quant` | `-mean(D(fake))` | `mean(softplus(-D(fake)))` |
| C. 自适应权重 | `calculate_adaptive_weight`，对 `decoder.conv_out.weight` 求梯度，clamp `[0, 1e4]`，再乘 `disc_weight`（配置 0.8） | 无 | 无（R1 固定 γ） |
| D. GAN 起点 | `disc_start` 必填；`imagenet_vqgan.yaml`（n_embed=1024）`250001`、custom `10000`、faceshq `30001`、depth `50001`；硬开关、无 ramp；λ 上限 `1e4*disc_weight` | 从第 0 步开始，无 `disc_start`、无 warmup；blur 默认关闭 | 从第 0 步开始；R1 从首次 Dreg tick 开始 |
| E. 优化器 | Adam，lr=`4.5e-6 × bs × ngpu × accumulate`，betas `(0.5,0.9)`；G/D 两个独立优化器，**1:1** | Adam，betas `[0,0.99]`，eps `1e-8`；G lr `0.002`(stylegan2)/`0.0025`，D lr `0.002`；D 再乘 `16/17`；名义 **1:1** | Adam，betas `[0,0.99]`，eps `1e-8`；G/D 同为 `spec.lrate`；D 乘 `16/17`、G 乘 `4/5`；**1:1** |
| F. 精度 | 仓库代码 **fp32**；全仓无 `autocast/GradScaler/amp`；Trainer 未设 precision；论文称"硬件允许时用 16-bit" | D 为 **fp32**（spectral-norm Conv + timm 主干）；无 autocast；`--fp32` 只关 G 的 fp16 | D **混合精度**：`num_fp16_res=4`、`conv_clamp=256`；R1 双反传在 fp32 输入上做 |

## 2. 逐项证据

### A/B. D 损失与 G 对抗项

**VQGAN** — [vqperceptual.py#L20-L31](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L20-L31)、[#L38-L58](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L38-L58)、[#L90-L130](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L90-L130)

```python
# L20-24
def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss

# L27-31
def vanilla_d_loss(logits_real, logits_fake):
    d_loss = 0.5 * (
        torch.mean(torch.nn.functional.softplus(-logits_real)) +
        torch.mean(torch.nn.functional.softplus(logits_fake)))
    return d_loss
```

- 默认 `disc_loss="hinge"`（L38），另有 `"vanilla"` 选项（L54-55）。配置未覆盖 → **hinge**。
- G：`g_loss = -torch.mean(logits_fake)`（L98）；总损失 `nll_loss + d_weight*disc_factor*g_loss + self.codebook_weight*codebook_loss.mean()`（L107）。`nll_loss = mean(|x-x̂| + perceptual_weight*LPIPS)`（L78-87）。
- D：`d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)`（L129-130），real/fake 输入均 `.detach()`（L123-124）。
- 论文 Eq.5 写作 `log D(x) + log(1-D(x̂))`，代码默认 hinge（不一致，事实陈述）。

**Projected GAN** — [training/loss.py#L48-L99](https://github.com/autonomousvision/projected-gan/blob/main/training/loss.py#L48-L99)

```python
# L57-63（Gmain）
gen_img = self.run_G(gen_z, gen_c)
gen_logits = self.run_D(gen_img, gen_c, blur_sigma=blur_sigma)
loss_Gmain = (-gen_logits).mean()
...
# L73-92（Dmain）
gen_logits = self.run_D(gen_img, gen_c, blur_sigma=blur_sigma)
loss_Dgen = (F.relu(torch.ones_like(gen_logits) + gen_logits)).mean()
...
real_img_tmp = real_img.detach().requires_grad_(False)
real_logits = self.run_D(real_img_tmp, real_c, blur_sigma=blur_sigma)
loss_Dreal = (F.relu(torch.ones_like(real_logits) - real_logits)).mean()
```

**StyleGAN2-ADA** — [training/loss.py#L67-L131](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py#L67-L131)

```python
# L71
loss_Gmain = torch.nn.functional.softplus(-gen_logits)          # -log(sigmoid(gen_logits))
# L102
loss_Dgen = torch.nn.functional.softplus(gen_logits)            # -log(1 - sigmoid(gen_logits))
# L118
loss_Dreal = torch.nn.functional.softplus(-real_logits)         # -log(sigmoid(real_logits))
# L131
(real_logits * 0 + loss_Dreal + loss_Dr1).mean().mul(gain).backward()
```

### C. 自适应权重（仅 VQGAN 有）

[vqperceptual.py#L63-L74](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L63-L74)、[vqgan.py#L121-L134](https://github.com/CompVis/taming-transformers/blob/master/taming/models/vqgan.py#L121-L134)

```python
# L63-74
def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
    if last_layer is not None:
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    else:
        nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

    d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
    d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
    d_weight = d_weight * self.discriminator_weight
    return d_weight
```

- 求梯度对象：`last_layer=self.get_last_layer()` → `return self.decoder.conv_out.weight`（[vqgan.py#L133-L134](https://github.com/CompVis/taming-transformers/blob/master/taming/models/vqgan.py#L133-L134)），即**解码器最后一层卷积的 weight**。
- clamp 上下界：`0.0` 与 `1e4`；数值稳定项：代码 `1e-4`（论文 Eq.7 写 `δ=10^-6`，不一致）。
- 乘的 `disc_weight`：`self.discriminator_weight`；类默认 `disc_weight=1.0`（L36），配置 `0.8`（ImageNet/custom/faceshq）、`0.75`（imagenetdepth）。
- 调用点：G step，L101；`adopt_weight` 在 L106 把 `disc_factor` 在 `disc_start` 前置 0。

### D. GAN 何时开始 / warmup / λ 上限

[vqperceptual.py#L14-L17](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L14-L17)

```python
# L14-17
def adopt_weight(weight, global_step, threshold=0, value=0.):
    if global_step < threshold:
        weight = value
    return weight
```

- `disc_start` 无默认值，是构造参数（L35）；`disc_factor` 默认 `1.0`，`disc_weight` 默认 `1.0`（L36）。
- 配置值：`imagenet_vqgan.yaml` `disc_start: 250001`、`disc_weight: 0.8`、`batch_size: 12`；`custom_vqgan.yaml` `10000`/`0.8`/`5`；`faceshq_vqgan.yaml` `30001`/`0.8`/`3`；`imagenetdepth_vqgan.yaml` `50001`/`0.75`/`3`。全部 `base_learning_rate: 4.5e-6`。
- 机制是**硬开关**（`global_step < disc_start` 时置 0），**没有 ramp**。λ 上限 = `clamp 1e4 × disc_weight`（0.8 时 8000）。
- 论文："λ in Eq. 5 is set to zero in an initial warm-up phase. Empirically, we found that longer warm-ups generally lead to better reconstructions. As a rule of thumb, we recommend setting λ = 0 for at least one epoch."（[arXiv 2012.09841](https://arxiv.org/abs/2012.09841)，Appendix）
- 相对总步数：配置未写总步数（训练长度由 CLI/Trainer 决定）；按 ImageNet `expected_length=1281167`（[imagenet.py#L141](https://github.com/CompVis/taming-transformers/blob/master/taming/data/imagenet.py#L141)）、batch 12 折算，1 epoch ≈ 106,764 step，`250001` ≈ 2.34 epoch（**算术换算，非文档原文**）。`disc_start` 之前 `disc_factor=0` → D 损失恒为 0（仍会前向/反传，但无有效梯度）。

**Projected GAN**：`ProjectedGANLoss` 无 `disc_start`/warmup；`blur_init_sigma=0, blur_fade_kimg=0` 默认（[loss.py#L24](https://github.com/autonomousvision/projected-gan/blob/main/training/loss.py#L24)），GAN 从第 0 步开始。

**StyleGAN2-ADA**：无 `disc_start`；R1 由 lazy 分支从第一次 `Dreg` tick 开始（`D_reg_interval=16`，[training_loop.py#L107](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/training_loop.py#L107)）。

### E. 优化器（VQGAN 明确；另两者对照）

[vqgan.py#L121-L131](https://github.com/CompVis/taming-transformers/blob/master/taming/models/vqgan.py#L121-L131)、[main.py#L536-L544](https://github.com/CompVis/taming-transformers/blob/master/main.py#L536-L544)

```python
# L121-131
def configure_optimizers(self):
    lr = self.learning_rate
    opt_ae = torch.optim.Adam(list(self.encoder.parameters())+
                              list(self.decoder.parameters())+
                              list(self.quantize.parameters())+
                              list(self.quant_conv.parameters())+
                              list(self.post_quant_conv.parameters()),
                              lr=lr, betas=(0.5, 0.9))
    opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                lr=lr, betas=(0.5, 0.9))
    return [opt_ae, opt_disc], []
```

```python
# main.py L536-542
bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
...
accumulate_grad_batches = lightning_config.trainer.accumulate_grad_batches or 1
...
model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
```

- 实际 lr = `4.5e-6 × 12 × ngpu × accumulate`；单卡不累积时 `5.4e-5`。G 与 D 用**同一个 lr**（TTUR 1:1），两个**独立** Adam 优化器。
- Projected GAN：`betas=[0,0.99], eps=1e-8`（[train.py#L167-L168](https://github.com/autonomousvision/projected-gan/blob/main/train.py#L167-L168)）；G lr `0.002`(stylegan2)/`0.0025`、D lr `0.002`（[L185-L186](https://github.com/autonomousvision/projected-gan/blob/main/train.py#L185-L186)，`--dlr` 默认 0.002）；因 `D_reg_interval=16`，D 的 lr 再乘 `16/17`、betas 取 `^(16/17)`（[training_loop.py#L206-L215](https://github.com/autonomousvision/projected-gan/blob/main/training/training_loop.py#L206-L215)）。fastgan 配置里 G=D=`0.0002`（L212）。
- StyleGAN2-ADA：`lr=spec.lrate`（stylegan2 0.002；paper256/512/cifar 0.0025；paper1024 0.002），两者相同；`betas=[0,0.99], eps=1e-8`（[train.py#L156-L187](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py#L156-L187)）；D 乘 `16/17`、G 乘 `4/5`（`G_reg_interval=4`，[training_loop.py#L106-L107](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/training_loop.py#L106-L107)）。

### F. 精度

- **VQGAN**：仓库内**无** `torch.cuda.amp.autocast`、`GradScaler`、`amp` 调用，也无 loss 侧的 autocast 特例；`main.py` 用 `Trainer.from_argparse_args`（L523）且没有任何配置写 `precision` → 默认 fp32。`get_input` 显式 `.float()`。论文则写："If hardware permits, 16-bit precision training is enabled."（[arXiv 2012.09841](https://arxiv.org/abs/2012.09841)，Appendix）。
- **Projected GAN**：D 主干是 timm EfficientNet（fp32）+ spectral-norm 卷积，`ProjectedDiscriminator.forward` 无 autocast；`--fp32` 只把 **G** 的 `num_fp16_res` 置 0（[train.py#L224-L226](https://github.com/autonomousvision/projected-gan/blob/main/train.py#L224-L226)）。即 **D 为 fp32**。
- **StyleGAN2-ADA**：`num_fp16_res=4`、`conv_clamp=256` 同时设给 G 与 D（[train.py#L181-L182](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py#L181-L182)）；R1 的双反传对 `real_img_tmp`（fp32 输入）做，并用 `conv2d_gradfix.no_weight_gradients()`（[loss.py#L123-L126](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py#L123-L126)）。

### G. D 结构（VQGAN `NLayerDiscriminator`）

[model.py#L8-L67](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/discriminator/model.py#L8-L67)

```python
# L8-14
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# L21, L30-37
def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
    if not use_actnorm:
        norm_layer = nn.BatchNorm2d
    else:
        norm_layer = ActNorm
...
# L41-62（关键层）
sequence = [nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1), nn.LeakyReLU(0.2, True)]
for n in range(1, n_layers):
    nf_mult = min(2 ** n, 8)
    sequence += [nn.Conv2d(ndf*nf_mult_prev, ndf*nf_mult, 4, 2, 1, bias=use_bias),
                 norm_layer(ndf*nf_mult), nn.LeakyReLU(0.2, True)]
sequence += [nn.Conv2d(ndf*nf_mult_prev, ndf*nf_mult, 4, 1, 1, bias=use_bias),
             norm_layer(ndf*nf_mult), nn.LeakyReLU(0.2, True)]
sequence += [nn.Conv2d(ndf*nf_mult, 1, kernel_size=4, stride=1, padding=1)]
```

- `ndf=64`、`n_layers=3`、`use_actnorm=False`（默认；配置未覆盖）→ **BatchNorm2d**；最后一层输出 **1 通道 patch 图**，无全局池化。
- 初始化：`self.discriminator = NLayerDiscriminator(...).apply(weights_init)`（[vqperceptual.py#L46-L50](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L46-L50)）。
- **不使用 spectral norm**（model.py 无 `spectral_norm`；`import` 仅 `functools`/`torch.nn`）。PatchGAN 结构说明见类 docstring（L18-20）。
- 论文 Table 7 注："For the discriminator, we use a patch-based model as in [28]."

### H. 更新节奏

- **VQGAN**：`automatic_optimization`（未关闭），两个 optimizer 按 `[opt_ae, opt_disc]` 顺序（[vqgan.py#L131](https://github.com/CompVis/taming-transformers/blob/master/taming/models/vqgan.py#L131)）。每个 batch 上：**G step 1 次 → D step 1 次**（同一 batch，先 G 后 D，即 `opt_ae.step()` 在 `opt_disc.step()` 之前，**不是** `opt_d.step()` 之后才 `opt_g.step()`），D 在 `optimizer_idx==1` 分支里**重新前向**并 `detach` 输入（[vqperceptual.py#L123-L124](https://github.com/CompVis/taming-transformers/blob/master/taming/modules/losses/vqperceptual.py#L123-L124)）。仓库内**没有显式 `zero_grad()`**。PL 1.0.8 的多优化器行为：进入某个 optimizer 的 step 前先 `toggle_optimizer`（先把所有参数 `requires_grad=False`，再把当前 optimizer 的参数置 True，[lightning.py#L1260-L1278](https://github.com/Lightning-AI/pytorch-lightning/blob/1.0.8/pytorch_lightning/core/lightning.py#L1260-L1278)），所以 G step 中 D 参数不参与求导；每个 optimizer 的 `zero_grad_handler` 在**该 optimizer step 之后**调用（[training_loop.py#L750](https://github.com/Lightning-AI/pytorch-lightning/blob/1.0.8/pytorch_lightning/trainer/training_loop.py#L750)）。
- **Projected GAN**：phases 顺序 = `Gboth`(interval 1) → `Dmain`(interval 1) → `Dreg`(interval 16)；`G_reg_interval=None`，没有 `Greg`。每个 tick：**1 次 G + 1 次 D**，`phase.opt.zero_grad(set_to_none=True)` 在每个 phase 开始时（[training_loop.py#L289-L317](https://github.com/autonomousvision/projected-gan/blob/main/training/training_loop.py#L289-L317)）；`Dreg` 因 `loss.py` 直接 return 而不产生梯度（无 R1）。
- **StyleGAN2-ADA**：`Gmain`/`Dmain` 每 tick 各 1 次；`Dreg`（R1）每 16 tick 1 次、`Greg`（path length）每 4 tick 1 次；reg 项在 backward 时乘 `gain=phase.interval`（所以 R1 实际乘 16，[training_loop.py#L283](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/training_loop.py#L283)、[loss.py#L131](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py#L131)）。

### I. Projected GAN 的做法

- **backbone**：[projector.py#L63](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/projector.py#L63) `timm.create_model('tf_efficientnet_lite0', pretrained=True)`，拆成 layer0–layer3 四级。
- **冻结**：README："make sure that the feature network is not trained, i.e., explicitly set `D.feature_network.requires_grad_(False)` in your training loop."（[README.md](https://github.com/autonomousvision/projected-gan/blob/main/README.md)）；训练循环在 D phase 内显式执行（[training_loop.py#L299](https://github.com/autonomousvision/projected-gan/blob/main/training/training_loop.py#L299)）；`ProjectedDiscriminator.train()` 把 `feature_network` 永久置 eval（[discriminator.py#L168-L171](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/discriminator.py#L168-L171)）。
- **输出通道/头分辨率**：CSM 投影 `proj_type=2, cout=64, expand=True` → `CHANNELS=[64,64,128,256]`（[projector.py#L7-L30](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/projector.py#L7-L30)）；`num_discs=4`，4 个 `SingleDisc` 分别在 `start_sz=[64,32,16,8]` 下采样到 `end_sz=8`，末尾 `conv2d(nfc[8], 1, 4, 1, 0)` → **每个 disc 输出 1 通道 patch 图**，`view(B,-1)` 后 concat（[discriminator.py#L136-L147](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/discriminator.py#L136-L147)）→ **per-patch logits，非全局标量**。
- **损失**：hinge（见 A/B）。
- **DiffAugment**：默认 `diffaug=True`，`DiffAugment(x, policy='color,translation,cutout')`（[discriminator.py#L176-L178](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/discriminator.py#L176-L178)）。
- **R1**：无。`loss.py` L52：`if phase in ['Dreg', 'Greg']: return  # no regularization needed for PG`。论文亦称 "we do not need any regularization other than spectral normalization"。
- **归一化**：`pg_modules/blocks.py` L11-12 对 `nn.Conv2d` 统一包 `spectral_norm`；`DownBlock` = `conv2d(4x4,s2) + NormLayer(BatchNorm2d) + LeakyReLU(0.2)`（[blocks.py#L173-L188](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/blocks.py#L173-L188)）。
- 输入分辨率：`interp224=(resolution < 224)`，小于 224 时 `F.interpolate(x, 224)`（[discriminator.py#L180-L181](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/discriminator.py#L180-L181)）。

### J. 已知失败模式（只抄原文）

| 现象/要求 | 原文 | 出处 |
|---|---|---|
| GAN 启动太早/ warmup 太短 → 重建变差 | "λ ... is set to zero in an initial warm-up phase. Empirically, we found that longer warm-ups generally lead to better reconstructions. As a rule of thumb, we recommend setting λ = 0 for at least one epoch." | [VQGAN paper](https://arxiv.org/abs/2012.09841) Appendix |
| 深层语义特征直接加对抗损失反而变差 | "Surprisingly, adding discriminators at deep layers hurts performance. We conclude that these more semantic features do not respond well to direct adversarial losses." | [PG paper](https://arxiv.org/abs/2111.01007) §4.1 |
| 把 RGB 判别器与 projected 判别器混用会破坏训练 | "integrating the original image, via an independent discriminator or CCM or CSM always resulted in worse performance. This failure suggests that naïvely combining non-projected with projected adversarial optimization impairs training dynamics." | [PG paper](https://arxiv.org/abs/2111.01007) §4.2 |
| PG 不需要自适应增强（logits 稳定） | "adaptive augmentation is unnecessary for Projected GANs as the logits are already stable." | [PG paper](https://arxiv.org/abs/2111.01007) Appendix |
| 特征网络必须冻结 | "make sure that the feature network is not trained, i.e., explicitly set `D.feature_network.requires_grad_(False)`" | [PG README](https://github.com/autonomousvision/projected-gan/blob/main/README.md) |
| StyleGAN2-ADA 对 lr 与 R1 敏感 | "we find that FastGAN is sensitive to the choice of batch size, and StyleGAN2-ADA to the learning rate and R1 penalty." | [PG paper](https://arxiv.org/abs/2111.01007) §5 |
| R1 的 γ 高度依赖数据集 | "The exception is the R1 gradient penalty [50], which is highly dependent on the dataset."；grid `γ ∈ {1,10,20,50}` | [PG paper](https://arxiv.org/abs/2111.01007) Appendix E.3 |
| R1 的 γ 需网格搜索，且随分辨率近似线性 | "Although the optimal γ does vary wildly, from 0.01 to 10, it seems to scale almost linearly with the resolution ... γ0 = 0.0002·N/M ... recommend γ ∈ [γ0/5, γ0·5]." | [ADA paper](https://arxiv.org/abs/2006.06676) Appendix |
| FP16 溢出会直接毁掉训练 | "any unexpected spikes in signal magnitude ... will immediately collapse the training dynamics." | [ADA paper](https://arxiv.org/abs/2006.06676) Appendix |
| 小数据集出现 "floating heads" | "we sometimes observe 'floating heads' on AFHQ ... animals appear in high quality but resemble cutouts on blurry or bland backgrounds." | [PG paper](https://arxiv.org/abs/2111.01007) §6 |
| R1 每 16 步一次、系数 ×16、Adam 状态共享 | "no harm is caused when R1 regularization is performed only once every 16 minibatches"；"We also multiply the regularization term by k ... We use k=16 for the discriminator and k=8 for the generator."；`λ'=c·λ, β'=β^c, c=k/(k+1)` | [StyleGAN2 paper](https://arxiv.org/abs/1912.04958) §3.1 + Appendix B |

## 3. StyleGAN2-ADA 的 R1 标准写法（代码 + 公式）

[training/loss.py#L108-L131](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py#L108-L131)

```python
if do_Dmain or do_Dr1:
    name = 'Dreal_Dr1' if do_Dmain and do_Dr1 else 'Dreal' if do_Dmain else 'Dr1'
    with torch.autograd.profiler.record_function(name + '_forward'):
        real_img_tmp = real_img.detach().requires_grad_(do_Dr1)
        real_logits = self.run_D(real_img_tmp, real_c, sync=sync)
        ...
        loss_Dreal = 0
        if do_Dmain:
            loss_Dreal = torch.nn.functional.softplus(-real_logits)
            ...
        loss_Dr1 = 0
        if do_Dr1:
            with torch.autograd.profiler.record_function('r1_grads'), conv2d_gradfix.no_weight_gradients():
                r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp], create_graph=True, only_inputs=True)[0]
            r1_penalty = r1_grads.square().sum([1,2,3])
            loss_Dr1 = r1_penalty * (self.r1_gamma / 2)
            ...
    with torch.autograd.profiler.record_function(name + '_backward'):
        (real_logits * 0 + loss_Dreal + loss_Dr1).mean().mul(gain).backward()
```

- 公式：`L_R1 = (γ/2) · E_x[ ||∇_x D(x)||² ]`（逐样本对 C,H,W 求和后对 batch 取 mean）。
- γ：`stylegan2` 配置 `gamma=10`；`paper256=1`、`paper512=0.5`、`paper1024=2`、`cifar=0.01`；`auto` 用 `γ0 = 0.0002·(res²)/mb`（[train.py#L156-L173](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py#L156-L173)）。`--gamma` 可覆盖（L200-L205）。
- 频率：`D_reg_interval=16`，即**每 16 个 D step 做一次**；R1 项 backward 时 `gain=16`（×16），并共享 Adam 状态、`lr*=16/17`、`betas**=(16/17)`。

## 4. 未获取到 / 不存在

| 项 | 状态 |
|---|---|
| `configs/vqgan_imagenet_f16_16384.yaml` | **不存在于 master**（commits API 空、find 无）；其 `disc_start/disc_weight` 无法从官方仓库取证。架构侧仅有 HF `dalle-mini/vqgan_imagenet_f16_16384` 的 `config.json`：`embed_dim=256, n_embed=16384, ch=128, ch_mult=[1,1,2,2,4], attn_resolutions=[16], z_channels=256`（不含 lossconfig）。 |
| `pg_modules/pg_modules/projected_discriminator.py`、`.../projector.py` | 404；正确路径为 `pg_modules/discriminator.py`、`pg_modules/projector.py`。 |
| `projected_gan` 顶层 README 中 "frozen pretrained features + lightweight head" / "DiffAugment" / "R1" 的逐字表述 | README 只逐字写了冻结特征网络；"lightweight head" 未在 README 出现（代码中为 CCM/CSM + 4 个 `SingleDisc` 卷积判别头）；DiffAugment/R1 只在代码与论文中出现。 |
| "D 过强导致 G 崩塌"、"需要 D 与 G 同规模"、"需要 EMA" 的明确原文 | **未获取到**（上述文档没有这三句的等价表述；ADA 的 EMA 仅作为配方的一部分被列出，未说明"必须有"）。 |

## 5. 落盘文件

`/home/linaro/dsh/audit_refs/`：taming 的 `vqperceptual.py`、`model.py`、`vqgan.py`、`main.py`、各 yaml；projected-gan 的 `projector.py`、`discriminator.py`、`blocks.py`、`loss.py`、`training_loop.py`、`train.py`；stylegan2-ada 的 `loss.py`、`training_loop.py`、`train.py`；以及 4 篇论文的 ar5iv 文本。
