"""独立验证脚本: 嵌套 FSQ 臂 (2026-12-02, /root/AssocVTC_tok448/model_v2_linattn.py)

CPU-only; 不触碰 GPU 训练。用 src 小配置跑, 检查:
  1a 因果性(组级): 只改第 >t 组码 → 解码步 1..t 输出逐位不变, 步 >t 可变
  1b 前缀因果性:  只改第 t 组码 → 前缀 1..t-1 逐位不变, 前缀 t..G 变
  1c 索引映射:    只改前缀元素 t-1 → 解码步 1..t-1 逐位不变, 步 t 变 (抓 off-by-one)
  2  码数/信息量: count_params == K*G+1; bit/token; 每步恰 +K 码
  3  梯度: fsq.down/up, fsq_cls_mod.*, decoder.* 反向后有非零梯度
  4  前缀重建 == up(q*mask_t) (<=1e-6), 末前缀 == 全量 FSQ
  R  风险探针: nested + refiner(mem_extra) 是否被静默忽略 (informational)
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "")
import math, sys, json
import torch
from model_v2_linattn import LinAttnConfig, SRPhase1LinAttn

torch.set_num_threads(16)
torch.manual_seed(0)

K, G = 8, 3
CFG = dict(img_size=64, patch=16, num_specials=K,
           enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
           dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
           pixel_hidden=64, enc_attn="std", dec_attn="std",
           dec_recurrent=1, dec_parallel=0,
           dec_steps="1,2,3", dec_step_plan="fixed", dec_block=3,
           fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=G)
cfg = LinAttnConfig(**CFG)
m = SRPhase1LinAttn(cfg).eval()

REPORT, FAILS = [], []
def ok(name, cond, msg):
    REPORT.append({"check": name, "pass": bool(cond), "detail": msg})
    print(("[PASS] " if cond else "[FAIL] ") + name + " | " + msg, flush=True)
    if not cond:
        FAILS.append(name)

# ── 0. 基本前向 ──
x = torch.randn(2, 3, 64, 64)
with torch.no_grad():
    out = m(x)
K_eff = int(cfg.num_specials)
gs = int(m.fsq.nest_group_size)          # 每组维数 (6)
T = len(m.decoder.windows)
print(f"[cfg] K={K_eff} G={G} group_size={gs} N={m.num_patches} T={T} "
      f"windows={m.decoder.windows} fsq_dim={m.fsq.codebook_dim} "
      f"n_codes={m.fsq.n_codes:,}", flush=True)
ok("0.forward", out["Y_pix"].shape == (2, G, 16, 768) and torch.isfinite(out["loss"]),
   f"Y_pix={tuple(out['Y_pix'].shape)} loss={float(out['loss']):.5f} "
   f"step_l1={[round(float(v),4) for v in out['step_l1']]}")
ok("0.T==G", T == G, f"decoder 步数 T={T} == fsq_groups G={G}")

# ── 2. 每步码数 / 信息量 ──
pc = m.count_params()
per_group = float(m.fsq.bits_per_token) / G          # 每组 6 维的 bit 数
codes_cum = [(t + 1) * K_eff + 1 for t in range(G)]  # 含 z_cls 的 1 个单组码
diffs = [codes_cum[i + 1] - codes_cum[i] for i in range(len(codes_cum) - 1)]
big_tok = math.log2(64000) * 8                       # G=8, levels 重复 8 次
ok("2.fsq_codes_per_image", pc["fsq_codes_per_image"] == K_eff * G + 1,
   f"count_params={pc['fsq_codes_per_image']} (期望 K*G+1={K_eff*G+1}); codes_cum={codes_cum}")
ok("2.step_adds_K_codes", all(d == K_eff for d in diffs),
   f"每步增量={diffs} (应全为 K={K_eff}); 参考 K=32,G=8 codes_cum="
   f"{[(t+1)*32+1 for t in range(8)]}")
ok("2.bit_per_token", abs(per_group - math.log2(64000)) < 1e-9
   and abs(m.fsq.bits_per_token - G * math.log2(64000)) < 1e-9,
   f"bit/token={float(m.fsq.bits_per_token):.4f} = G*{per_group:.4f}; "
   f"每步新增信息=K*{per_group:.4f}={K_eff*per_group:.2f} bit; "
   f"G=8 外推 8*{math.log2(64000):.4f}={big_tok:.4f} bit/token")
ok("2.bit_per_image", abs(pc["fsq_bits_per_image"]
                          - (K_eff * G * per_group + per_group)) < 0.02,
   f"bit/图={pc['fsq_bits_per_image']} (期望 K*G*per+per={K_eff*G*per_group+per_group:.2f}); "
   f"G=8,K=32 外推={32*big_tok+per_group:.1f} bit/图")
try:
    m2 = SRPhase1LinAttn(cfg)
    m2.load_state_dict(m.state_dict(), strict=True)
    ok("2.state_dict_roundtrip", True,
       f"strict 往返 OK; fsq_cls_mod 键={sum(1 for k in m.state_dict() if k.startswith('fsq_cls_mod.'))}")
except Exception as e:
    ok("2.state_dict_roundtrip", False, f"state_dict 严格往返失败: {e!r}")

# ── 取真实量化码: 用 quantize_code 之前的投影值 (encode() 返回的是已量化重建!) ──
with torch.no_grad():
    zc_raw, zs_raw = m.encoder(x)
    zc_raw, zs_raw = m.project_code(zc_raw, zs_raw)     # pre-quant 投影
    zc_q, zs_q = m.quantize_code(zc_raw, zs_raw)        # 缓存 m._nested_prefixes
    pre_model = [(a.clone(), b.clone()) for a, b in m._nested_prefixes]
    Y_ref = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    x2 = torch.randn(2, 3, 64, 64)
    zc2_raw, zs2_raw = m.encoder(x2)
    zc2_raw, zs2_raw = m.project_code(zc2_raw, zs2_raw)

def codes_of(zs):
    return m.fsq.quantize(m.fsq.bound(m.fsq.down(zs.float())))

q_ref = codes_of(zs_raw)      # (B,K,G*gs) ∈[-1,1], 与 quant_prefixes 内部 q 同口径
q2 = codes_of(zs2_raw)

@torch.no_grad()
def prefixes_from_codes(q):
    """独立重建 prefixes: prefix_t = up(q * keep_t), keep_t 只留前 t 组。"""
    zcq = pre_model[0][0]
    out = []
    for t in range(1, G + 1):
        keep = torch.ones_like(q)
        keep[..., t * gs:] = 0.0
        out.append((zcq, m.fsq.up(q * keep)))
    return out

base = prefixes_from_codes(q_ref)
with torch.no_grad():
    m._nested_prefixes = base
    Y_base = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    d_ref = float((Y_base - Y_ref).abs().max())
    d_native = float((Y_ref - out["Y_pix"]).abs().max())
print(f"[i] 独立重建 base vs 模型原生 decode max|Δ|={d_ref:.3e}; "
      f"本次 decode vs 最初 m(x) max|Δ|={d_native:.3e}", flush=True)

# ── 1a. 组级因果性: 只改 组>t 的码, 步 1..t 必须逐位不变 ──
for t in range(1, G):                                # t=1..G-1
    qp = q_ref.clone()
    qp[..., t * gs:] = q2[..., t * gs:]              # 换成另一张图的后段码
    with torch.no_grad():
        m._nested_prefixes = prefixes_from_codes(qp)
        Y = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    eq = [torch.equal(Y[:, i], Y_base[:, i]) for i in range(G)]
    d_after = [float((Y[:, i] - Y_base[:, i]).abs().max())
               for i in range(t, G)]
    ok(f"1a.causal_groups_gt_{t}", all(eq[:t]),
       f"改第>{t}组: 步1..{t} 逐位相等={eq[:t]}; 步{t}..{G} max|Δ|={['%.2e' % v for v in d_after]}"
       + ("" if any(v > 0 for v in d_after) else " (后段恰好未变, 允许)"))

# ── 1b. 前缀级因果性: 只改第 t 组, 前缀 1..t-1 不变, 前缀 t..G 变 ──
for gi in range(G):                                  # 1-based 组号 t=gi+1
    qp = q_ref.clone()
    qp[..., gi * gs:(gi + 1) * gs] = q2[..., gi * gs:(gi + 1) * gs]
    pp = prefixes_from_codes(qp)
    same_pref = [torch.equal(pp[i][1], base[i][1]) for i in range(gi)]
    d_changed = [float((pp[i][1] - base[i][1]).abs().max()) for i in range(gi, G)]
    ok(f"1b.prefix_causality_group_{gi+1}",
       all(same_pref) and d_changed[0] > 0,
       f"改第{gi+1}组: 前缀1..{gi} 不变={same_pref}; 前缀{gi+1}..{G} max|Δ|="
       f"{['%.2e' % v for v in d_changed]}")

# ── 1c. 索引映射: 只改前缀元素 t-1 → 步 1..t-1 不变, 步 t 变 ──
pre2 = prefixes_from_codes(q2)
for t in range(1, G + 1):
    pp = [(a.clone(), b.clone()) for a, b in base]
    pp[t - 1] = (pp[t - 1][0], pre2[t - 1][1].clone())   # 换该步前缀
    with torch.no_grad():
        m._nested_prefixes = pp
        Y = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    eq_before = all(torch.equal(Y[:, i], Y_base[:, i]) for i in range(t - 1))
    d_step = float((Y[:, t - 1] - Y_base[:, t - 1]).abs().max())
    ok(f"1c.index_map_prefix{t}_to_step{t}", eq_before and d_step > 0,
       f"只改前缀#{t}: 步1..{t-1} 逐位相等={eq_before}; 步{t} max|Δ|={d_step:.3e}")

# ── 4. 前缀重建 == up(q*mask_t) ──
with torch.no_grad():
    m._nested_prefixes = None
    zc_raw2, zs_raw2 = m.encoder(x)
    zc_raw2, zs_raw2 = m.project_code(zc_raw2, zs_raw2)
    zc_q2, zs_q2 = m.quantize_code(zc_raw2, zs_raw2)  # 走真实 quantize_code 缓存
    pre_real = m._nested_prefixes
    q_real = codes_of(zs_raw2)                        # 与 quant_prefixes 内部 q 同口径
    dmax = 0.0
    for i, t in enumerate(range(1, G + 1)):
        keep = torch.ones_like(q_real)
        keep[..., t * gs:] = 0.0
        indep = m.fsq.up(q_real * keep)
        dmax = max(dmax, float((indep - pre_real[i][1]).abs().max()))
    d_full = float((pre_real[-1][1] - m.fsq(zs_raw2)).abs().max())
    zc_ok = all(torch.equal(pre_real[i][0], m.fsq_cls_mod(zc_raw2))
                for i in range(G))
ok("4.prefix_recon_eq_up_masked_code", dmax < 1e-6,
   f"max|prefix_t - up(q*keep_t)|={dmax:.3e} (<1e-6); 末前缀 vs 全量FSQ={d_full:.3e}; "
   f"z_cls 恒等={zc_ok}")
ok("4.last_prefix_in_full_quantizer", d_full < 1e-6,
   f"末前缀==全量 FSQ(z_s) max|Δ|={d_full:.3e}")
with torch.no_grad():
    zcq_direct = m.fsq_cls_mod(zc_raw2)
    zc_ok2 = torch.equal(pre_real[0][0], zcq_direct) and \
            all(torch.equal(pre_real[i][0], zcq_direct) for i in range(G))
ok("4.z_cls_single_group_quantizer", zc_ok2,
   f"z_cls 走 fsq_cls_mod (6 维 1 组), 各步恒等={zc_ok2}")

# ── 3. 反向梯度 (train 模式) ──
torch.manual_seed(7)
m.train()
out = m(x)
loss = out["loss"]
loss.backward()
names = [n for n, _ in m.named_parameters()]
targets = [n for n in names if n.startswith("fsq.")] \
        + [n for n in names if n.startswith("fsq_cls_mod.")] \
        + [n for n in names if n.startswith("decoder.")]
bad = [n for n in targets if m.get_parameter(n).grad is None
       or float(m.get_parameter(n).grad.abs().sum()) == 0.0]
ok("3.backward_grads", len(bad) == 0,
   f"loss={float(loss):.5f}; 检查 {len(targets)} 个参数: "
   f"fsq={len([n for n in names if n.startswith('fsq.')])}, "
   f"fsq_cls_mod={len([n for n in names if n.startswith('fsq_cls_mod.')])}, "
   f"decoder={len([n for n in names if n.startswith('decoder.')])}; 零梯度={bad[:6]}")
# up.weight 各输入组是否都吃到梯度 (STE 掩码下所有组最终都要被训练)
upw = m.fsq.up.weight.grad
colsum = upw.abs().sum(0)                       # (G*gs,)
groups_nz = [bool(colsum[i * gs:(i + 1) * gs].sum() > 0) for i in range(G)]
ok("3.all_code_groups_receive_grad", all(groups_nz),
   f"up.weight 各组列 |grad| 和>0: {groups_nz}")

# ── R. 风险探针: nested + refiner (mem_extra) 是否被静默忽略 (informational) ──
try:
    cfg_r = LinAttnConfig(**{**CFG, "refiner_layers": 1, "refiner_dim": 64,
                             "refiner_heads": 4, "refiner_mlp_ratio": 2.0,
                             "refiner_grow": 2})
    mr = SRPhase1LinAttn(cfg_r).eval()
    with torch.no_grad():
        ns = len(mr.decoder.steps)
        mr._grow_tokens = (lambda pf, n: torch.zeros(2, ns * 2, 96))
        Ya = mr(x)["Y_pix"].clone()
        mr._grow_tokens = (lambda pf, n: torch.full((2, ns * 2, 96), 0.5))
        Yb = mr(x)["Y_pix"].clone()
        dropped = torch.equal(Ya, Yb)
    REPORT.append({"check": "R.refiner_mem_extra_ignored", "pass": None,
                   "detail": f"nested+refiner: 改 _grow_tokens 输出 (0 vs 0.5) → "
                             f"Y_pix 逐位相同={dropped} (True ⇒ mem_extra 被静默丢弃)"})
    print(f"[RISK] nested+refiner: 改 _grow_tokens(0 vs 0.5) → Y_pix 逐位相同={dropped} "
          f"(True ⇒ E-B3 生长 token 在嵌套臂被静默忽略)", flush=True)
except Exception as e:
    print(f"[RISK] refiner 探针无法执行 (info): {e!r}", flush=True)

n_fail = len(FAILS)
print("\n=== SUMMARY ===", flush=True)
for r in REPORT:
    st = "PASS" if r["pass"] is True else ("FAIL" if r["pass"] is False else "INFO")
    print(f"{st:4s} {r['check']}: {r['detail']}", flush=True)
print(f"FAILS={n_fail}/{sum(1 for r in REPORT if r['pass'] is not None)}", flush=True)
print("RESULT_JSON " + json.dumps({"fails": FAILS,
                                   "n_pass": sum(1 for r in REPORT if r["pass"] is True)},
                                  ensure_ascii=False), flush=True)
sys.exit(0 if n_fail == 0 else 1)
