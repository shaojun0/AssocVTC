"""独立验证: REPA 语义对齐臂 (2026-12-02, s7repa)。

CPU-only；不触碰 GPU / 不跑 cuda/MUSA 计算 / 不改训练代码。检查:
  1  教师身份/健全: 参数量≈304M, patch=14, hidden=1024, 24 层; 前向 (B,196,1024) fp32;
     全部 requires_grad=False 且 training=False; (信息项) 位置编码插值与 HF v5 官方
     interpolate_pos_encoding 逐位一致; 教师输出 requires_grad=False(无图)。
  2  特征语义: x / x+0.25噪声 / 不同随机图 y 的逐 patch cosine; x-vs-xn 应 >2× x-vs-y。
  3  损失数学(最重要): 小模型 repa=1/λ=0.5/repa_dim=64:
     (a) loss(带) - loss(不带) == 0.5*repa (<1e-6);
     (b) 手工 1-cos 公式与 repa 键逐位一致; T=1 时用自身投影(detach)当教师 ⇒ repa≈0;
     (c) 网格不符(N≠16) 抛 AssertionError。
  4  梯度/冻结: 反传后 repa_proj.weight.grad 与 decoder 参数梯度非零; 报告 repa_feat
     是否保留图 (教师输出 requires_grad=False ⇒ 训练 no_grad 路径安全)。
  5  ckpt 完整性: 仅当 s7repa/ckpt_last.pt 存在且 mtime>60s 时读; 不得含教师参数;
     repa_proj.weight=(1024,1440); cfg repa=1/repa_weight=0.5。(否则 SKIP)
  6  eval 路径兼容(fast_rfid 式载入): 由 ckpt cfg 建模型(strict=False) 零 missing/unexpected,
     不带 repa_feat 前向正常。(CPU 小模型模拟)

退出码: 有 FAIL ⇒ 1。
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.manual_seed(0)

PROJ = os.path.dirname(os.path.abspath(__file__))
TEACHER_DIR = "/root/autodl-tmp/hf/dinov2-large"
CKPT = "/root/autodl-tmp/v20_224/s7repa/ckpt_last.pt"
sys.path.insert(0, PROJ)

RES, FAILS, INFO = [], [], []


def rep(name, cond, detail):
    cond = bool(cond)
    RES.append((name, cond, detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + " | " + detail, flush=True)
    if not cond:
        FAILS.append(name)


def info(name, detail):
    INFO.append((name, detail))
    print("[INFO] " + name + " | " + detail, flush=True)


WARNS = []


def warn(name, detail):
    WARNS.append((name, detail))
    print("[WARN] " + name + " | " + detail, flush=True)


# ═══════════════════════ 1. 教师身份/健全 ═══════════════════════
print("\n=== 1. TEACHER IDENTITY/SANITY ===", flush=True)
from repa_loss import build_teacher  # noqa: E402

t_build = time.time()
teacher = build_teacher(TEACHER_DIR, "", out_grid=14, img_size=224, verbose=True)
net = teacher.net
n_param = sum(p.numel() for p in net.parameters())
print(f"[教师] 构建 {time.time() - t_build:.1f}s, 参数量={n_param:,} "
      f"({n_param / 1e6:.2f} M)", flush=True)
_n_orig = n_param + (1369 - 256) * 1024  # 37x37=1369 → 16x16=256 位置编码被裁掉
rep("1a.teacher_param_count≈304M", 303.0e6 < n_param < 305.5e6,
    f"构建后 params={n_param:,} ({n_param / 1e6:.3f} M); 原版 DINOv2-L≈{_n_orig / 1e6:.2f}M "
    f"(pos-emb 1369→256 少 1.14M, 属预期)")
rep("1b.patch/hidden/layers",
    teacher.patch == 14 and teacher.hidden == 1024
    and len(net.encoder.layer) == 24 and int(net.config.num_hidden_layers) == 24,
    f"patch={teacher.patch} hidden={teacher.hidden} "
    f"layers={len(net.encoder.layer)} cfg_layers={net.config.num_hidden_layers}")
frozen = all(not p.requires_grad for p in net.parameters())
rep("1c.weights_frozen_net_eval", frozen and (net.training is False),
    f"all_requires_grad_false={frozen} net.training={net.training}")
warn("1c2.module_training_mode",
     f"build_teacher 返回的 SemanticFeatureTeacher.training={teacher.training}"
     f"（repa_loss.py 未 self.eval(); 内层 net.training={net.training}）"
     f" — train_linattn.py:976 已显式 .eval() ⇒ 运行时安全; 其它调用方需自行 eval()")
# 固定输入前向
g = torch.Generator().manual_seed(11)
x0 = torch.randn(2, 3, 224, 224, generator=g)
with torch.no_grad():
    o1 = teacher(x0)
    o2 = teacher(x0)
rep("1d.forward_shape_dtype",
    tuple(o1.shape) == (2, 196, 1024) and o1.dtype == torch.float32,
    f"shape={tuple(o1.shape)} dtype={o1.dtype}")
rep("1e.forward_deterministic", bool((o1 == o2).all()),
    f"max|Δ|={float((o1 - o2).abs().max()):.3e}")
rep("1f.teacher_output_no_graph", o1.requires_grad is False,
    f"out.requires_grad={o1.requires_grad} (forward 内 @torch.no_grad)")
info("1g.feature_stats",
     f"out_std={float(o1.std()):.4f} per_patch_norm_mean={float(o1.norm(dim=-1).mean()):.3f}")

# 1h(信息项): 手工 pos-emb 插值 vs HF v5 官方 interpolate_pos_encoding
try:
    from safetensors import safe_open
    st = os.path.join(TEACHER_DIR, "model.safetensors")
    pos_orig = None
    with safe_open(st, framework="pt") as f:
        for k in f.keys():
            if k.endswith("embeddings.position_embeddings"):
                pos_orig = f.get_tensor(k)
                break
    assert pos_orig is not None and pos_orig.dim() == 3
    emb = net.embeddings
    cur = emb.position_embeddings
    saved = cur
    with torch.no_grad():
        emb.position_embeddings = torch.nn.Parameter(pos_orig.float(), requires_grad=False)
        ref = net(x0).last_hidden_state[:, teacher.n_prefix:]
        B_, L_, C_ = ref.shape
        gg = int(round(math.sqrt(L_)))
        ref = ref.transpose(1, 2).reshape(B_, C_, gg, gg)
        if gg != teacher.out_grid:
            ref = F.interpolate(ref, size=(teacher.out_grid, teacher.out_grid),
                                mode="bicubic", align_corners=False)
        ref = ref.flatten(2).transpose(1, 2).float()
        emb.position_embeddings = saved
    md = float((ref - o1).abs().max())
    info("1h.pos_emb_vs_HF_official", f"max|Δ|={md:.3e} (HF v5 interpolate_pos_encoding 参考; "
                                      f"<1e-4 视为一致) {'OK' if md < 1e-4 else '差异较大(需人工看)'}")
except Exception as e:  # 信息项: 不因 HF 版本差异判 FAIL
    info("1h.pos_emb_vs_HF_official", f"跳过/失败: {type(e).__name__}: {str(e)[:120]}")

# ═══════════════════════ 2. 特征语义 ═══════════════════════
print("\n=== 2. FEATURE SEMANTICS ===", flush=True)


def syn_image(seed, B=2):
    """合成"图像": 低分辨率随机场 bicubic 上采样 + 平滑通道梯度, 标准化到 ~N(0,1)。"""
    gen = torch.Generator().manual_seed(seed)
    low = torch.randn(B, 3, 7, 7, generator=gen)
    img = F.interpolate(low, size=(224, 224), mode="bicubic", align_corners=False)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 224), torch.linspace(-1, 1, 224),
                            indexing="ij")
    grad = torch.stack([xx + yy, xx - yy, xx * yy], dim=0).unsqueeze(0)
    img = img + 0.5 * grad
    mu = img.mean(dim=(1, 2, 3), keepdim=True)
    sd = img.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return (img - mu) / sd


def patch_cos(p, q):
    c = F.cosine_similarity(p, q, dim=-1)
    return float(c.mean()), float(c.min())


g2 = torch.Generator().manual_seed(22)
x_a = syn_image(1)                                    # 合成图 x
x_n = x_a + 0.25 * torch.randn(x_a.shape, generator=g2)  # x + σ=0.25 噪声
x_b = syn_image(2)                                    # 不同的合成随机图 y
with torch.no_grad():
    f_all = teacher(torch.cat([x_a, x_n, x_b], dim=0))   # (6,196,1024)
cos_xn, min_xn = patch_cos(f_all[0:2], f_all[2:4])
cos_y, min_y = patch_cos(f_all[0:2], f_all[4:6])
ratio = cos_xn / max(cos_y, 1e-6)
info("2a.synthetic_raw", f"cos(x,x+noise)={cos_xn:.4f} (min_patch={min_xn:.4f})  "
                         f"cos(x,y)={cos_y:.4f} (min_patch={min_y:.4f})  比值={ratio:.2f}×")
if ratio > 2.0:
    rep("2b.synthetic_contrast", True,
        f"合成图: x-vs-xn={cos_xn:.4f} > 2× x-vs-y({cos_y:.4f}) ⇒ 比值 {ratio:.2f}×")
else:
    warn("2b.synthetic_contrast",
         f"合成平滑随机场(OOD): x-vs-xn={cos_xn:.4f}, x-vs-y={cos_y:.4f}, 比值={ratio:.2f}× "
         f"(<2×) —— 是 DINOv2 对 OOD 平滑图的特征退化, 非教师 bug; 真实图像见 2c")

# 2c/2d: 真实 ImageNet 图 (与训练同分布) — 更有意义的语义判据
NAT_DIR = "/root/autodl-tmp/datasets/imagenet100"
nat_ok, f_nat, nat_paths = False, None, []
try:
    from PIL import Image
    import glob
    cls = sorted(d for d in os.listdir(NAT_DIR) if os.path.isdir(os.path.join(NAT_DIR, d)))
    jpgs = [sorted(glob.glob(os.path.join(NAT_DIR, c, "*.jpg")))[:1] for c in cls[:2]]
    nat_paths = [j[0] for j in jpgs if j]
    if len(nat_paths) < 2:
        raise FileNotFoundError("找不到两个类别的 jpg")
    resample = getattr(Image, "Resampling", Image).BICUBIC
    mean01 = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std01 = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)

    def load_img(p):
        im = Image.open(p).convert("RGB").resize((224, 224), resample)
        import numpy as np
        z = torch.from_numpy(np.array(im)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        return (z - mean01) / std01

    nx = load_img(nat_paths[0])
    ny = load_img(nat_paths[1])
    nxn = nx + 0.25 * torch.randn(nx.shape, generator=g2)
    with torch.no_grad():
        f_nat = teacher(torch.cat([nx, nxn, ny], dim=0))   # (3,196,1024)
    c_xn, _ = patch_cos(f_nat[0:1], f_nat[1:2])
    c_y, _ = patch_cos(f_nat[0:1], f_nat[2:3])
    r_nat = c_xn / max(c_y, 1e-6)
    nat_ok = True
    info("2c.natural_raw", f"ImageNet 大类 {os.path.basename(os.path.dirname(nat_paths[0]))}/"
                           f"{os.path.basename(nat_paths[0])} vs "
                           f"{os.path.basename(os.path.dirname(nat_paths[1]))}/"
                           f"{os.path.basename(nat_paths[1])}: "
                           f"cos(x,xn)={c_xn:.4f}  cos(x,y)={c_y:.4f}  比值={r_nat:.2f}×")
    rep("2d.natural_contrast", r_nat > 2.0,
        f"真实图: x-vs-xn={c_xn:.4f} > 2× x-vs-y({c_y:.4f}) ⇒ 比值 {r_nat:.2f}×")
    # 2e: 去均值(逐图 patch 均值)余弦 ⇒ 语义内容对比更干净
    def ccos(p, q):
        p = p - p.mean(dim=1, keepdim=True)
        q = q - q.mean(dim=1, keepdim=True)
        return patch_cos(p, q)[0]
    cc_xn, cc_y = ccos(f_nat[0:1], f_nat[1:2]), ccos(f_nat[0:1], f_nat[2:3])
    rep("2e.center_cos", cc_xn > 2.0 * max(cc_y, 1e-6),
        f"逐图去均值后: cos(x,xn)={cc_xn:.4f} vs cos(x,y)={cc_y:.4f} "
        f"⇒ 比值={cc_xn / max(cc_y, 1e-6):.2f}×")
    # 2f: 公共方向/坍缩底 (信息项): 常数向量也能取得高 cos?
    fg = f_nat[0:1]
    mu_img = fg.mean(dim=1, keepdim=True).expand_as(fg)
    mu_glb = f_nat.mean(dim=(0, 1), keepdim=True).expand_as(f_nat)
    info("2f.collapse_floor",
         f"常数向量(逐图 teacher 均值) vs 自身 patch 的 raw cos={patch_cos(mu_img, fg)[0]:.4f}"
         f" (1-cos={1 - patch_cos(mu_img, fg)[0]:.3f}); 全局常数向量={patch_cos(mu_glb, f_nat)[0]:.4f}"
         f" (1-cos={1 - patch_cos(mu_glb, f_nat)[0]:.3f}) ⇒ 常数解只能到 L≈0.4-0.5, "
         f"不同图之间 floor≈{1 - c_y:.2f}; L_repa 含较大公共方向分量")
except Exception as e:
    if not nat_ok:
        warn("2c.natural_contrast", f"跳过真实图判据 ({type(e).__name__}: {str(e)[:100]})")

# ═══════════════════════ 3. 损失数学 ═══════════════════════
print("\n=== 3. LOSS MATH ===", flush=True)
from model_v2_linattn import LinAttnConfig, SRPhase1LinAttn  # noqa: E402

CD = 64
BASE = dict(img_size=64, patch=16, num_specials=8,
            enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
            dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
            pixel_hidden=64, enc_attn="std", dec_attn="std",
            dec_recurrent=1, dec_parallel=0,
            dec_steps="1,2,3", dec_step_plan="fixed", dec_block=3,
            fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=3,
            repa=1, repa_weight=0.5, repa_dim=CD)
cfg = LinAttnConfig(**BASE)
m = SRPhase1LinAttn(cfg).eval()
N = int(m.num_patches)
assert N == 16, N
x = torch.randn(2, 3, 64, 64)
feat = torch.randn(2, N, CD)
with torch.no_grad():
    o0 = m(x)                               # 不带 repa
    o1 = m(x, repa_feat=feat)               # 带 repa
    Ys = m.decoder.last_Y
diff = float(o1["loss"] - o0["loss"])
exp = 0.5 * float(o1["repa"])
rep("3a.loss_additivity", ("repa" in o0) is False and abs(diff - exp) < 1e-6,
    f"loss0={float(o0['loss']):.6f} loss1={float(o1['loss']):.6f} Δ={diff:.7f} "
    f"0.5*repa={exp:.7f} |Δ-期望|={abs(diff - exp):.2e} (<1e-6)")
rep("3b.base_loss_unchanged",
    abs(float(o0["loss"]) - (float(o1["loss"]) - exp)) < 1e-6,
    f"base0={float(o0['loss']):.7f} base1={float(o1['loss']) - exp:.7f}")

# 手工公式: 1 - cos(proj(norm_out(Y_t)), teacher_patch) 的逐位复算
with torch.no_grad():
    sf = F.normalize(m.repa_proj(m.decoder.norm_out(Ys)).float(), dim=-1)   # (B,T,N,C)
    tf = F.normalize(feat.float(), dim=-1).unsqueeze(1)                     # (B,1,N,C)
    manual = float((1.0 - (sf * tf).sum(-1)).mean())
    info("3c.shapes", f"last_Y={tuple(Ys.shape)} sf={tuple(sf.shape)} tf={tuple(tf.shape)}")
rep("3d.true_1minus_cos", abs(manual - float(o1["repa"])) < 1e-6,
    f"repa键={float(o1['repa']):.8f} 手工mean(1-cos)={manual:.8f} "
    f"|Δ|={abs(manual - float(o1['repa'])):.2e}")

# (b) 对齐教师目标 ⇒ repa≈0: 教师是"每步共享"的单组特征, 只有 T=1 才能精确为 0
CFG1 = dict(BASE)
CFG1["dec_steps"] = "1"
CFG1["fsq_groups"] = 0      # 嵌套臂要求 G==T; 对齐测试只关心 REPA 数学, 关掉嵌套
m1 = SRPhase1LinAttn(LinAttnConfig(**CFG1)).eval()
with torch.no_grad():
    _ = m1(x)
    Y1 = m1.decoder.last_Y                             # (B,1,N,dec)
    feat1 = m1.repa_proj(m1.decoder.norm_out(Y1[:, 0])).detach()   # (B,N,CD)
    o2 = m1(x, repa_feat=feat1)
al = float(o2["repa"])
rep("3e.aligned_target_T1", al < 1e-4,
    f"repa={al:.3e} (<1e-4) ⇒ 损失确为 1−cos (自身特征当教师 ⇒ cos=1)")
# T=3 下"末步特征当教师"的期望 = mean_t(1-cos(sf_t, sf_T)), 报告以说明为何需 T=1
with torch.no_grad():
    lastfeat = m.repa_proj(m.decoder.norm_out(Ys[:, -1])).detach()
    sfT = F.normalize(lastfeat, dim=-1)
    exp3 = float((1.0 - (sf * sfT.unsqueeze(1)).sum(-1)).mean())
    o3 = m(x, repa_feat=lastfeat)
info("3f.T3_laststep_teacher", f"repa={float(o3['repa']):.6f} 期望(手工)={exp3:.6f} "
                               f"⇒ T>1 时逐 step 特征不同, 不可能≈0 (教师跨步共享)")

# (c) 网格不符
try:
    with torch.no_grad():
        m(x, repa_feat=torch.randn(2, 15, CD))
    ok_c, msg_c = False, "未抛异常"
except AssertionError as e:
    ok_c, msg_c = True, str(e)[:90]
except Exception as e:  # 非 AssertionError 不算通过
    ok_c, msg_c = False, f"{type(e).__name__}: {str(e)[:90]}"
rep("3g.grid_mismatch_assert", ok_c, f"err={msg_c}")
try:
    with torch.no_grad():
        m(x, repa_feat=torch.randn(2, N, CD // 2))
    ok_ch, msg_ch = False, "未抛异常"
except AssertionError:
    ok_ch, msg_ch = True, "AssertionError"
except Exception as e:
    ok_ch, msg_ch = False, f"{type(e).__name__}: {str(e)[:80]}"
info("3h.channel_mismatch", f"repa_dim 不符时: {msg_ch} (仅网格有显式 assert; 通道维走 broadcast 报错)")

# ═══════════════════════ 4. 梯度/冻结 ═══════════════════════
print("\n=== 4. GRADIENT/FREEZE ===", flush=True)
m.train()
m.zero_grad(set_to_none=True)
out = m(x, repa_feat=torch.randn(2, N, CD))
out["loss"].backward()
gp = float(m.repa_proj.weight.grad.abs().sum())
gdec = [p.grad for _, p in m.decoder.named_parameters() if p.grad is not None]
gd = sum(float(gg.abs().sum()) for gg in gdec)
rep("4a.grads_flow", gp > 0.0 and gd > 0.0,
    f"repa_proj.grad_sum={gp:.3e} (>0) decoder_grad_tensors={len(gdec)} sum={gd:.3e} (>0)")
# 反传 REPA 项单独: res["repa"] 是 detach 的, 只能经总 loss 反传(基损失也贡献 decoder 梯度;
# repa_proj 的梯度 100% 来自 REPA 项)
info("4b.repa_key_detached", "out['repa'] 为 _repa.detach() ⇒ 不能单独 backward; "
                              "repa_proj 的梯度全部来自 L_repa 项, 已由 4a 验证")
# repa_feat 是否保留计算图
m.zero_grad(set_to_none=True)
featL = torch.randn(2, N, CD, requires_grad=True)
out = m(x, repa_feat=featL)
out["loss"].backward()
info("4c.feat_graph", f"repa_feat(requires_grad=True).grad is not None = "
                      f"{(featL.grad is not None)} ⇒ 模型不 detach repa_feat(float() 保图); "
                      f"训练侧因教师输出 requires_grad=False(1f) 而安全")
rep("4d.no_teacher_grads", all(p.grad is None for p in net.parameters()),
    "教师参数无梯度/未进优化器 (教师不在模型内)")

# ═══════════════════════ 5. ckpt 完整性(条件) ═══════════════════════
print("\n=== 5. CKPT INTEGRITY (if present & stable) ===", flush=True)
import torch as _t  # noqa: F401


def ckpt_check():
    if not os.path.exists(CKPT):
        print(f"[SKIP] 5.ckpt | {CKPT} 不存在(训练尚未到 save_every_steps)", flush=True)
        return
    age = time.time() - os.path.getmtime(CKPT)
    if age < 60.0:
        print(f"[SKIP] 5.ckpt | mtime 仅 {age:.0f}s (<60s, 可能正在写)", flush=True)
        return
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck.get("model", {})
    keys = list(sd.keys())
    tkeys = set(net.state_dict().keys())
    inter = sorted(set(keys) & tkeys)
    badpat = [k for k in keys if k.startswith(("teacher.", "repa_teacher.", "dinov2."))
              or ".encoder.layer." in k or k.startswith("embeddings.")
              or k.startswith("pooler.")]
    badtop = [k for k in ck.keys() if k in ("teacher", "repa_teacher", "dinov2")]
    rep("5a.no_teacher_params", not inter and not badpat and not badtop,
        f"ckpt_model_keys={len(keys)} 与教师key交集={inter[:4]} 教师模式命中={badpat[:4]} "
        f"顶层教师键={badtop} (教师≈{n_param / 1e6:.1f}M 参数不应进 ckpt)")
    w = sd.get("repa_proj.weight")
    b = sd.get("repa_proj.bias")
    rep("5b.repa_proj_in_ckpt",
        w is not None and tuple(w.shape) == (1024, 1440) and b is not None
        and tuple(b.shape) == (1024,),
        f"repa_proj.weight={None if w is None else tuple(w.shape)} "
        f"bias={None if b is None else tuple(b.shape)} 期望 (1024,1440)/(1024,)")
    cfgk = ck.get("cfg", {}) or {}
    rep("5c.cfg_repa", int(cfgk.get("repa", -1)) == 1
        and abs(float(cfgk.get("repa_weight", -1)) - 0.5) < 1e-9
        and int(cfgk.get("repa_dim", -1)) == 1024,
        f"cfg.repa={cfgk.get('repa')} repa_weight={cfgk.get('repa_weight')} "
        f"repa_dim={cfgk.get('repa_dim')}")
    ntot = sum(int(v.numel()) for v in sd.values())
    info("5d.ckpt_size", f"mtime_age={age:.0f}s model_params={ntot / 1e6:.2f}M "
                         f"step={ck.get('step')} repa_keys="
                         f"{[k for k in keys if k.startswith('repa_proj')]}")


ckpt_check()

# ═══════════════════════ 6. eval 路径兼容 (fast_rfid 式) ═══════════════════════
print("\n=== 6. EVAL-PATH CKPT COMPAT (fast_rfid style) ===", flush=True)
tmp_ck = "/tmp/verify_repa_eval_ckpt.pt"
try:
    cd = cfg.to_dict()
    blob = {"model": m.state_dict(), "cfg": cd, "args": {}}
    torch.save(blob, tmp_ck)
    ck2 = torch.load(tmp_ck, map_location="cpu", weights_only=False)
    cfg2 = LinAttnConfig(**{k: v for k, v in ck2["cfg"].items()
                            if k in LinAttnConfig.__dataclass_fields__})
    ev = SRPhase1LinAttn(cfg2)
    miss, unexp = ev.load_state_dict(ck2["model"], strict=False)
    ev.eval()
    with torch.no_grad():
        oev = ev(x)
    rep("6a.eval_load", (not miss) and (not unexp) and ("repa" not in oev)
        and torch.isfinite(oev["loss"]),
        f"missing={list(miss)[:4]} unexpected={list(unexp)[:4]} "
        f"eval_loss={float(oev['loss']):.5f} 无repa键={'repa' not in oev}")
    # 旧(无 repa)ckpt 载入 repa=1 模型: 只允许缺 repa_proj.* (train init_from 容忍规则)
    sd_old = {k: v for k, v in m.state_dict().items() if not k.startswith("repa_proj.")}
    mr = SRPhase1LinAttn(cfg2)
    miss2, unexp2 = mr.load_state_dict(sd_old, strict=False)
    rep("6b.init_from_tolerance",
        (not unexp2) and set(miss2) == {"repa_proj.weight", "repa_proj.bias"},
        f"无repa源ckpt ⇒ missing={list(miss2)} unexpected={list(unexp2)}")
except Exception as e:
    rep("6a.eval_load", False, f"{type(e).__name__}: {str(e)[:150]}")
finally:
    if os.path.exists(tmp_ck):
        os.remove(tmp_ck)

# ── 汇总 ──
print("\n=== SUMMARY ===", flush=True)
n_pass = sum(1 for _, c, _ in RES if c)
print(f"RESULT: {'PASS' if not FAILS else 'FAIL'}  "
      f"pass={n_pass}/{len(RES)}  fails={FAILS}  warns={[w[0] for w in WARNS]}  "
      f"infos={len(INFO)}", flush=True)
print("SCRIPT: " + os.path.abspath(__file__), flush=True)
sys.exit(0 if not FAILS else 1)
