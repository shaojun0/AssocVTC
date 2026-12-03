"""独立验证: 嵌套 FSQ「每组 32 码连续循环 2 次」臂 (2026-12-03)。

CPU-only, 不碰 GPU 训练进程。小配置 (K=8, G=3, rep=2, T=6) 检查:
  0  T == G*rep; Y_pix 形状
  2  码数/信息量: 末步仍 K*G+1 码; 每组首步 +K 码, 重复步 +0
  3  state_dict strict 往返
  4  前缀重建 == up(q*keep_t), 末前缀 == 全量 FSQ, z_cls 恒等
  5  因果性: (a) 改组>t 的码 ⇒ 步 si<2t 逐位不变;
           (b) 改第 gi 组 ⇒ 前缀 Grp<=gi 不变; (c) 换前缀元素 i ⇒ 步<i 不变, 步 i 变
  6  重复步: mem[i]==mem[i+1] (i 偶数) 且 Y_pix 不同 (第二次是 refinement 而非复制)
  7  梯度: fsq/fsq_cls_mod/decoder 参数非零梯度; up.weight 各组列吃到梯度
  8  向后兼容: rep=1 配置 (dec_steps="1,2,3") 仍产出 T=3、前缀 3 个
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "")
import json
import math
import sys

import torch

from model_v2_linattn import LinAttnConfig, SRPhase1LinAttn

torch.set_num_threads(4)
torch.manual_seed(0)

K, G, REP = 8, 3, 2
DS = ",".join(str(min(i // REP + 1, G)) for i in range(G * REP))   # 1,1,2,2,3,3
BASE = dict(img_size=64, patch=16, num_specials=K,
            enc_dim=96, enc_depth=1, enc_heads=4, enc_mlp_ratio=2.0,
            dec_dim=96, dec_depth=1, dec_heads=4, dec_mlp_ratio=2.0,
            pixel_hidden=64, enc_attn="std", dec_attn="std",
            dec_recurrent=1, dec_parallel=0,
            dec_steps=DS, dec_step_plan="fixed", dec_block=3,
            fsq=1, fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_groups=G)

REPORT, FAILS = [], []


def ok(name, cond, msg):
    REPORT.append({"check": name, "pass": bool(cond), "detail": msg})
    print(("[PASS] " if cond else "[FAIL] ") + name + " | " + msg, flush=True)
    if not cond:
        FAILS.append(name)


def grp(si):
    """0-based 步 si 可见的组数 (1..G)。"""
    return min(si // REP + 1, G)


cfg = LinAttnConfig(**BASE)
m = SRPhase1LinAttn(cfg).eval()
T = len(m.decoder.steps)
pc = m.count_params()
print(f"[cfg] K={K} G={G} rep={m._nest_repeat} T={T} dec_steps={DS} "
      f"windows={m.decoder.windows} codes/图={pc['fsq_codes_per_image']} "
      f"bit/图={pc['fsq_bits_per_image']:.2f}", flush=True)

# ── 0. 前向 ──
x = torch.randn(2, 3, 64, 64)
with torch.no_grad():
    out = m(x)
ok("0.forward", tuple(out["Y_pix"].shape) == (2, T, 16, 768)
   and torch.isfinite(out["loss"]),
   f"Y_pix={tuple(out['Y_pix'].shape)} loss={float(out['loss']):.5f} "
   f"step_l1={[round(float(v), 4) for v in out['step_l1']]}")
ok("0.T_eq_G_rep", T == G * REP, f"T={T} == G*rep={G * REP}")

# ── 2. 码数/信息量 ──
ok("2.codes_per_image", pc["fsq_codes_per_image"] == K * G + 1,
   f"{pc['fsq_codes_per_image']} == K*G+1={K * G + 1}")
codes = [grp(si) * K + 1 for si in range(T)]
inc = [codes[0]] + [codes[i] - codes[i - 1] for i in range(1, T)]
expect_inc = [codes[0]] + [K if si % REP == 0 else 0
                                for si in range(1, T)]
ok("2.step_increment", inc == expect_inc,
   f"per-step 码增量={inc} (期望 {expect_inc}); codes_cum={codes}")
per = float(m.fsq.bits_per_token) / G
ok("2.bits", abs(m.fsq.bits_per_token - G * math.log2(64000)) < 1e-9
   and abs(pc["fsq_bits_per_image"] - (K * G + 1) * per) < 0.02,
   f"bit/token={float(m.fsq.bits_per_token):.3f}=G*{math.log2(64000):.3f}; "
   f"bit/图={pc['fsq_bits_per_image']:.1f} (未变)")

# ── 3. state_dict 往返 ──
try:
    m2 = SRPhase1LinAttn(cfg)
    m2.load_state_dict(m.state_dict(), strict=True)
    ok("3.state_dict_roundtrip", True, "strict 往返 OK (T 不产生任何参数)")
except Exception as e:                                    # pragma: no cover
    ok("3.state_dict_roundtrip", False, repr(e))

# ── 取真实码 & 独立重建前缀 ──
with torch.no_grad():
    zc_raw, zs_raw = m.encoder(x)
    zc_raw, zs_raw = m.project_code(zc_raw, zs_raw)
    zc_q, zs_q = m.quantize_code(zc_raw, zs_raw)          # 缓存 _nested_prefixes
    pre = [(a.clone(), b.clone()) for a, b in m._nested_prefixes]
    Y_ref = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    x2 = torch.randn(2, 3, 64, 64)
    zc2, zs2 = m.encoder(x2)
    zc2, zs2 = m.project_code(zc2, zs2)
gs = int(m.fsq.nest_group_size)


def codes_of(zs):
    return m.fsq.quantize(m.fsq.bound(m.fsq.down(zs.float())))


q_ref, q2 = codes_of(zs_raw), codes_of(zs2)


@torch.no_grad()
def build_prefixes(q):
    zcq = pre[0][0]
    out = []
    for si in range(T):
        keep = torch.ones_like(q)
        keep[..., grp(si) * gs:] = 0.0
        out.append((zcq, m.fsq.up(q * keep)))
    return out


base = build_prefixes(q_ref)
with torch.no_grad():
    m._nested_prefixes = base
    Y_base = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
d_ref = float((Y_base - Y_ref).abs().max())
ok("4.independent_prefix_rebuild", d_ref < 1e-5,
   f"独立重建前缀 → decode 与原路径 max|Δ|={d_ref:.3e}")

# ── 4. 前缀重建公式 & 末前缀全量 ──
dmax = 0.0
for si in range(T):
    keep = torch.ones_like(q_ref)
    keep[..., grp(si) * gs:] = 0.0
    dmax = max(dmax, float((m.fsq.up(q_ref * keep) - pre[si][1]).abs().max()))
d_full = float((pre[-1][1] - m.fsq(zs_raw)).abs().max())
zc_ok = all(torch.equal(pre[i][0], pre[0][0]) for i in range(T))
ok("4.prefix_eq_up_masked", dmax < 1e-6,
   f"max|prefix-up(q*keep)|={dmax:.3e} (<1e-6), 末前缀 vs 全量FSQ={d_full:.3e}, "
   f"z_cls 恒等={zc_ok}")
ok("4.last_prefix_full", d_full < 1e-6, f"末前缀==全量 FSQ max|Δ|={d_full:.3e}")

# ── 6. 重复步: 同前缀、不同输出 ──
same_mem = [torch.equal(pre[si][1], pre[si + 1][1])
            for si in range(0, T - 1, REP)]
diff_y = [float((Y_base[:, si] - Y_base[:, si + 1]).abs().max())
          for si in range(0, T - 1, REP)]
ok("6.repeat_same_prefix", all(same_mem),
   f"mem[2i]==mem[2i+1]={same_mem}")
ok("6.refine_not_copy", all(d > 1e-6 for d in diff_y),
   f"同前缀第二次前向输出不同 (refinement): max|Δ|={['%.2e' % d for d in diff_y]}")

# ── 5a. 组级因果: 换掉组>=t 的码 ⇒ 可见组数<=t 的步 (si<2t) 逐位不变 ──
for t in range(1, G):
    qp = q_ref.clone()
    qp[..., t * gs:] = q2[..., t * gs:]
    with torch.no_grad():
        m._nested_prefixes = build_prefixes(qp)
        Y = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    safe = [si for si in range(T) if grp(si) <= t]
    after = [si for si in range(T) if grp(si) > t]
    eq = all(torch.equal(Y[:, si], Y_base[:, si]) for si in safe)
    d_after = [float((Y[:, si] - Y_base[:, si]).abs().max()) for si in after]
    ok(f"5a.causal_keep_first_{t}_groups", eq,
       f"换组>={t}的码: 步 {safe} 逐位相等={eq}; 步 {after} max|Δ|="
       f"{['%.2e' % v for v in d_after]}")

# ── 5b. 前缀级因果: 改第 gi 组 ⇒ Grp<=gi 的前缀不变 ──
for gi in range(G):
    qp = q_ref.clone()
    qp[..., gi * gs:(gi + 1) * gs] = q2[..., gi * gs:(gi + 1) * gs]
    pp = build_prefixes(qp)
    safe = [si for si in range(T) if grp(si) <= gi]
    changed = [si for si in range(T) if grp(si) > gi]
    same = all(torch.equal(pp[si][1], base[si][1]) for si in safe)
    d_ch = [float((pp[si][1] - base[si][1]).abs().max()) for si in changed]
    ok(f"5b.prefix_causal_group_{gi}", same and (not d_ch or d_ch[0] > 0),
       f"改第{gi}组: 前缀 {safe} 不变={same}; 前缀 {changed} max|Δ|="
       f"{['%.2e' % v for v in d_ch]}")

# ── 5c. 索引映射: 只换前缀元素 i ⇒ 步<i 不变, 步 i 变 ──
pre2 = build_prefixes(q2)
for si in range(T):
    pp = [(a.clone(), b.clone()) for a, b in base]
    pp[si] = (pp[si][0], pre2[si][1].clone())
    with torch.no_grad():
        m._nested_prefixes = pp
        Y = m.decode(zc_q, zs_q, x)["Y_pix"].clone()
    eq_before = all(torch.equal(Y[:, i], Y_base[:, i]) for i in range(si))
    d_step = float((Y[:, si] - Y_base[:, si]).abs().max())
    ok(f"5c.index_map_prefix{si}_to_step{si}", eq_before and d_step > 0,
       f"只换前缀#{si}: 步<{si} 逐位相等={eq_before}; 步{si} max|Δ|={d_step:.3e}")

# ── 7. 梯度 ──
torch.manual_seed(7)
m.train()
out = m(x)
out["loss"].backward()
names = [n for n, _ in m.named_parameters()]
targets = ([n for n in names if n.startswith("fsq.")]
           + [n for n in names if n.startswith("fsq_cls_mod.")]
           + [n for n in names if n.startswith("decoder.")])
bad = [n for n in targets if m.get_parameter(n).grad is None
       or float(m.get_parameter(n).grad.abs().sum()) == 0.0]
upw = m.fsq.up.weight.grad
groups_nz = [bool(upw.abs().sum(0)[i * gs:(i + 1) * gs].sum() > 0)
             for i in range(G)]
ok("7.grads", not bad and all(groups_nz),
   f"检查 {len(targets)} 个参数零梯度={bad[:5]}; up.weight 各组列有梯度={groups_nz}")

# ── 8. 向后兼容: rep=1 时 T=G, 前缀 G 个 ──
cfg1 = LinAttnConfig(**{**BASE, "dec_steps": "1,2,3"})
m1 = SRPhase1LinAttn(cfg1).eval()
with torch.no_grad():
    o1 = m1(x)
    r1 = m1._nested_prefixes
ok("8.rep1_backward_compat",
   len(m1.decoder.steps) == G and len(r1) == G and m1._nest_repeat == 1,
   f"rep=1: T={len(m1.decoder.steps)}, 前缀={len(r1)}, _nest_repeat={m1._nest_repeat}, "
   f"Y_pix={tuple(o1['Y_pix'].shape)}")

# ── 风险探针: nested + refiner (mem_extra) ──
try:
    cfg_r = LinAttnConfig(**{**BASE, "refiner_layers": 1, "refiner_dim": 64,
                             "refiner_heads": 4, "refiner_mlp_ratio": 2.0,
                             "refiner_grow": 2})
    mr = SRPhase1LinAttn(cfg_r).eval()
    with torch.no_grad():
        ns = len(mr.decoder.steps)
        mr._grow_tokens = (lambda pf, n: torch.zeros(2, ns * 2, 96))
        Ya = mr(x)["Y_pix"].clone()
        mr._grow_tokens = (lambda pf, n: torch.full((2, ns * 2, 96), 0.5))
        Yb = mr(x)["Y_pix"].clone()
    print(f"[RISK] nested+refiner: mem_extra 被静默丢弃={torch.equal(Ya, Yb)}",
          flush=True)
except Exception as e:                                    # pragma: no cover
    print(f"[RISK] refiner 探针无法执行: {e!r}", flush=True)

print("\n=== SUMMARY ===", flush=True)
for r in REPORT:
    print(("PASS" if r["pass"] else "FAIL") + " " + r["check"] + ": " + r["detail"],
          flush=True)
print(f"FAILS={len(FAILS)}/{len(REPORT)}", flush=True)
print("RESULT_JSON " + json.dumps({"fails": FAILS, "n_pass": len(REPORT) - len(FAILS)},
                                  ensure_ascii=False), flush=True)
sys.exit(0 if not FAILS else 1)
