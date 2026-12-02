"""单元自检: 嵌套 FSQ 臂（2026-12-02, FlexTok 每步信息量对齐）。

在 CPU 上跑小模型, 校验:
 1. 前向形状 / 损失有限 / 逐步 L1 存在
 2. 嵌套性质: t 步前缀 = up(前 t 组码), 末步 == 全量 FSQ(z_s)
 3. 组间增量非零（第 t 组确实带来新信息）
 4. 反向: fsq.down/up、fsq_cls_mod、decoder 都有梯度
 5. state_dict 往返严格加载; 模拟 s2 热启动（无 fsq 键）时 missing 只在 fsq* 前缀
"""
import torch
from model_v2_linattn import LinAttnConfig, SRPhase1LinAttn

torch.manual_seed(0)
cfg = LinAttnConfig(
    img_size=64, patch=16, num_specials=8,
    enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
    dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
    pixel_hidden=64, enc_attn="std", dec_attn="std",
    dec_recurrent=1, dec_parallel=0,
    dec_steps="1,2,3", dec_step_plan="fixed", dec_block=3,
    fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=3,
)
m = SRPhase1LinAttn(cfg).eval()
x = torch.randn(2, 3, 64, 64)
with torch.no_grad():
    out = m(x)
assert out["Y_pix"].shape == (2, 3, 16, 768), out["Y_pix"].shape
assert torch.isfinite(out["loss"]) and out["loss"] > 0
assert out["step_l1"].shape == (3,)
print("[1] forward ok  loss=%.4f  step_l1=%s" % (float(out["loss"]), [round(float(v),4) for v in out["step_l1"]]))

# 2) 嵌套性质
z_cls, z_s = m.encoder(x)
z_cls, z_s = m.project_code(z_cls, z_s)
pre = m.quant_prefixes(z_cls, z_s)
assert len(pre) == 3
full = m.fsq(z_s)
d = (pre[-1][1] - full).abs().max().item()
print("[2] last-prefix vs full FSQ  max|diff| = %.3e" % d)
assert d < 1e-5
# 3) 组间增量
d01 = (pre[0][1] - pre[1][1]).abs().mean().item()
d12 = (pre[1][1] - pre[2][1]).abs().mean().item()
print("[3] mean|p1-p2|=%.4e  mean|p2-p3|=%.4e" % (d01, d12))
assert d01 > 1e-6 and d12 > 1e-6

# 4) 反向
m.train()
out = m(x)
out["loss"].backward()
g = {n: (p.grad is not None and float(p.grad.abs().sum()) > 0)
     for n, p in m.named_parameters() if n.startswith(("fsq.", "fsq_cls_mod.", "decoder."))}
bad = [k for k, v in g.items() if not v]
print("[4] backward: %d grad-tensors, zero-grad: %s" % (len(g), bad[:6]))
assert not bad, bad

# 5) 往返 + 模拟 s2 热启动
sd = m.state_dict()
m2 = SRPhase1LinAttn(cfg)
miss, unexp = m2.load_state_dict(sd, strict=False)
assert not miss and not unexp, (list(miss)[:5], list(unexp)[:5])
sd_wo = {k: v for k, v in sd.items() if not k.startswith(("fsq.", "fsq_cls_mod."))}
m3 = SRPhase1LinAttn(cfg)
miss3, unexp3 = m3.load_state_dict(sd_wo, strict=False)
print("[5] roundtrip ok; warm-start(s2) missing=%d unexpected=%d" % (len(miss3), len(unexp3)))
assert not unexp3 and all(k.startswith(("fsq.", "fsq_cls_mod.")) for k in miss3)

# 6) cfg 计数
pc = m.count_params()
print("[6] bits/图=%.1f codes=%d groups=%d bits/token=%.2f"
      % (pc["fsq_bits_per_image"], pc["fsq_codes_per_image"],
         pc["fsq_groups"], pc["fsq_bits_per_token"]))
assert pc["fsq_codes_per_image"] == 8 * 3 + 1, pc["fsq_codes_per_image"]
print("ALL OK")
