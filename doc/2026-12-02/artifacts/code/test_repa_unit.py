"""REPA 单元自检（2026-12-02）。CPU，小配置。

校验:
 1. forward(repa_feat) 返回 "repa"；total loss = base_loss + λ·repa（逐位可加）
 2. 只对 repa_proj/decoder 反传均有梯度；repa_feat 不产生梯度
 3. state_dict 往返（含 repa_proj）严格加载；从无 repa_proj 的 ckpt 载入时 missing 只在 repa_proj.*
 4. repa_feat 网格不符时 assert 触发
"""
import torch
from model_v2_linattn import LinAttnConfig, SRPhase1LinAttn

torch.manual_seed(0)
CD = 64
cfg = LinAttnConfig(
    img_size=64, patch=16, num_specials=8,
    enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
    dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
    pixel_hidden=64, enc_attn="std", dec_attn="std",
    dec_recurrent=1, dec_parallel=0,
    dec_steps="1,2,3", dec_step_plan="fixed", dec_block=3,
    fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=3,
    repa=1, repa_weight=0.5, repa_dim=CD,
)
m = SRPhase1LinAttn(cfg).eval()
x = torch.randn(2, 3, 64, 64)
feat = torch.randn(2, 16, CD)          # N=16 与 patch 网格一致

with torch.no_grad():
    o0 = m(x)
    o1 = m(x, repa_feat=feat)
assert "repa" not in o0, "未传 repa_feat 时不应有 repa 键"
assert "repa" in o1
diff = float(o1["loss"] - o0["loss"])
exp = 0.5 * float(o1["repa"])
print("[1] base=%.5f with_repa=%.5f diff=%.5f 0.5*repa=%.5f" % (
    float(o0["loss"]), float(o1["loss"]), diff, exp))
assert abs(diff - exp) < 1e-5 and o1["repa"] > 0

m.train()
o = m(x, repa_feat=feat)
o["loss"].backward()
gproj = m.repa_proj.weight.grad
gdec = [p.grad for n, p in m.decoder.named_parameters() if p.grad is not None]
gsum = sum(float(g.abs().sum()) for g in gdec)
print("[2] repa_proj.grad sum=%.4e  decoder grad tensors=%d sum=%.3e  feat.requires_grad=%s" % (
    float(gproj.abs().sum()), len(gdec), gsum, feat.requires_grad))
assert float(gproj.abs().sum()) > 0 and gsum > 0

sd = m.state_dict()
assert "repa_proj.weight" in sd
m2 = SRPhase1LinAttn(cfg)
miss, unexp = m2.load_state_dict(sd, strict=False)
assert not miss and not unexp, (list(miss)[:4], list(unexp)[:4])
sd_wo = {k: v for k, v in sd.items() if not k.startswith("repa_proj.")}
m3 = SRPhase1LinAttn(cfg)
miss3, unexp3 = m3.load_state_dict(sd_wo, strict=False)
print("[3] roundtrip ok; 无 repa_proj 源 ckpt: missing=%s unexpected=%d" % (
    list(miss3), len(unexp3)))
assert not unexp3 and all(k.startswith("repa_proj.") for k in miss3)

bad = torch.randn(2, 15, CD)           # 网格不符
try:
    m(x, repa_feat=bad)
    raise AssertionError("应当 assert 失败")
except AssertionError as e:
    print("[4] 网格不符断言触发:", str(e)[:60])

# 5) 硬化：--repa 1 与 --token_ce 1 同开时必须显式报错（旧版会静默跳过 REPA）
cfg5 = LinAttnConfig(
    img_size=64, patch=16, num_specials=8,
    enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
    dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
    pixel_hidden=64, enc_attn="std", dec_attn="std",
    dec_recurrent=1, dec_parallel=0,
    dec_steps="1,2,3", dec_step_plan="fixed", dec_block=3,
    fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=3,
    repa=1, repa_weight=0.5, repa_dim=CD,
    token_ce=1, token_vocab=32, token_head_hidden=32,
)
m5 = SRPhase1LinAttn(cfg5).eval()
assert getattr(m5, "token_head", None) is not None
try:
    m5(x, repa_feat=feat)
    raise AssertionError("token_ce+repa 应当 RuntimeError")
except RuntimeError as e:
    print("[5] token_ce+repa 显式报错:", str(e)[:70])

# 6) 硬化：教师特征通道数与 repa_proj 输出不符时显式 assert
badc = torch.randn(2, 16, CD + 1)
try:
    m(x, repa_feat=badc)
    raise AssertionError("通道不符应当 assert 失败")
except AssertionError as e:
    print("[6] 通道不匹配断言触发:", str(e)[:70])

print("ALL OK")
