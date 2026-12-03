#!/usr/bin/env python3
"""v2.1 强回归: `pe_type="learned"` 的 v2.1 必须与 v2.0 bidir **逐位等价**。

作者: v21-verify（独立审计, 不信任作者自测）。

思路: 同一个 tiny 配置分别实例化 v2.0 / v2.1（learned）; 把 v2.0 的 state_dict
灌进 v2.1 —— **唯一允许的差异**是 `decoder.step_emb` 形状从 (1,T,1,dim) 变成
(1,max_steps,1,dim)（零初始化表）, 该键单独补零。其余 key 集合/形状必须完全
相同（strict=True）。然后同一输入 forward, loss / Y_pix / F_hat / target_pix /
step_l1 必须**逐位相等**（最坏 ≤1e-6）。

这条能抓出所有"不该动的部分被动了"（坐标/归一化/锚注入顺序/step_emb 用法等）。

CPU-only, tiny 配置（本机 7G 内存, 绝不实例化真尺寸）。
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V20 = os.environ.get(
    "V20_MODEL", "/home/linaro/dsh/v20_work/bidir/model_v2_linattn.py")
V21 = os.environ.get("V21_MODEL", os.path.join(HERE, "model_v2_1.py"))

TOL = 1e-6

PASS, FAIL = [], []


def chk(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  [{detail}]" if detail else ""))


def load_mod(name, path):
    if not os.path.isfile(path):
        raise SystemExit(f"找不到模型文件: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ── 全实验共用 tiny 配置（合同环境纪律）──
# img 32 / patch 8 → N=16; K=4; T=3; enc/dec 都小到几十万参数
TINY = dict(
    img_size=32, patch=8, num_specials=4,
    enc_attn="std", enc_dim=64, enc_depth=2, enc_heads=4,
    dec_attn="std", dec_dim=48, dec_depth=2, dec_heads=6, dec_mlp_ratio=4.0,
    pixel_hidden=32, dec_recurrent=1, dec_steps="1,2,3",
    dec_step_plan="fixed", dec_block=1, dec_arch="bidir", dec_specials_carry=1,
    dropout=0.0,
)
# v2.1 新增字段
TINY_V21 = dict(pe_type="learned", max_steps=8, fsq_layout="groups48")


def make(mod, d):
    """只传目标模块认识的 cfg 字段（v2.0 不认识 pe_type/max_steps/...）。"""
    fields = set(mod.LinAttnConfig.__dataclass_fields__)
    kw = {k: v for k, v in d.items() if k in fields}
    return mod.SRPhase1LinAttn(mod.LinAttnConfig(**kw))


def maxdiff(a, b):
    if a.shape != b.shape:
        return float("inf")
    return float((a.float() - b.float()).abs().max().item())


def main():
    torch.manual_seed(0)
    print("=" * 78)
    print(f"V20 = {V20}")
    print(f"V21 = {V21}")
    OLD = load_mod("m_v20_reg", V20)
    NEW = load_mod("m_v21_reg", V21)
    print(f"  v2.0 md5-less mtime: {os.path.getmtime(V20):.0f} | "
          f"v2.1 mtime: {os.path.getmtime(V21):.0f}")

    fields21 = set(NEW.LinAttnConfig.__dataclass_fields__)
    print("A. cfg / 构造")
    # 先确认 v2.1 真的实现了合同字段（缺了 = FAIL, 不是静默跳过）
    # 注: CONTRACT 2026-12-03 19:22 修订删除 `rope_specials`（band 坐标硬编码始终开启）
    for f in ("pe_type", "rope_base", "rope_dim", "max_steps", "fsq_layout"):
        chk(f"A0 cfg 字段 {f!r} 存在", f in fields21)

    d = dict(TINY)
    d.update({k: v for k, v in TINY_V21.items() if k in fields21})
    torch.manual_seed(1234)
    m_old = make(OLD, TINY).eval()
    torch.manual_seed(9999)          # 故意不同种子: 只信 state_dict 灌入
    m_new = make(NEW, d).eval()

    chk("A1 v2.0 是 bidir 解码器",
        type(m_old.decoder).__name__ == "BidirectionalLoopDecoder",
        type(m_old.decoder).__name__)
    chk("A2 v2.1 learned 也是 bidir 解码器",
        type(m_new.decoder).__name__ == "BidirectionalLoopDecoder",
        type(m_new.decoder).__name__)
    chk("A3 步数 T 一致（3）",
        m_old.decoder.T == m_new.decoder.T == 3,
        f"{m_old.decoder.T} vs {m_new.decoder.T}")
    chk("A4 windows 一致",
        list(m_old.decoder.windows) == list(m_new.decoder.windows),
        f"{m_old.decoder.windows} vs {m_new.decoder.windows}")

    print("B. state_dict 结构（唯一允许差异: step_emb 行数）")
    sd_old, sd_new = m_old.state_dict(), m_new.state_dict()
    chk("B0 key 集合相同", set(sd_old) == set(sd_new),
        f"old={len(sd_old)} new={len(sd_new)} "
        f"仅old={sorted(set(sd_old)-set(sd_new))[:4]} "
        f"仅new={sorted(set(sd_new)-set(sd_old))[:4]}")
    same_keys = set(sd_old) & set(sd_new)
    shape_diff = {k: (tuple(sd_old[k].shape), tuple(sd_new[k].shape))
                  for k in same_keys if tuple(sd_old[k].shape) != tuple(sd_new[k].shape)}
    chk("B1 除 decoder.step_emb 外无形状差异",
        set(shape_diff) <= {"decoder.step_emb"},
        f"diff={shape_diff}")
    se_new_shape = tuple(sd_new.get("decoder.step_emb", torch.empty(0)).shape)
    print(f"    decoder.step_emb: v2.0={tuple(sd_old.get('decoder.step_emb', torch.empty(0)).shape)}"
          f" → v2.1={se_new_shape}  (期望 (1,max_steps,1,dec_dim)=(1,8,1,48))")
    chk("B2 step_emb 形状 = (1, max_steps, 1, dec_dim)",
        se_new_shape == (1, 8, 1, 48), f"{se_new_shape}")

    print("C. 灌权重 (v2.0 state_dict → v2.1; step_emb 形状差 → 置零)")
    feed = dict(sd_old)
    if "decoder.step_emb" in sd_new:
        ro = sd_old.get("decoder.step_emb")
        rn = sd_new["decoder.step_emb"]
        if ro is None or tuple(ro.shape) != tuple(rn.shape):
            feed["decoder.step_emb"] = torch.zeros_like(rn)
    try:
        m_new.load_state_dict(feed, strict=True)
        loaded = True
        err = ""
    except Exception as e:                       # noqa: BLE001
        loaded, err = False, f"{type(e).__name__}: {e}"
    chk("C1 load_state_dict(strict=True) 成功（step_emb 置零后）", loaded, err)
    if not loaded:
        report()
        return 1

    # 灌入后 zero step_emb 必须真的为 0（零初始化语义）
    chk("C2 灌入后 step_emb 全 0",
        float(m_new.decoder.step_emb.abs().max()) == 0.0)
    # 非 step_emb 参数逐位相同
    diff_t = {k: maxdiff(sd_old[k], m_new.state_dict()[k])
              for k in same_keys if k != "decoder.step_emb"}
    bad = {k: v for k, v in diff_t.items() if v != 0.0}
    chk("C3 其余参数逐位相同", not bad, f"不同键={list(bad)[:5]}")

    print("D. 同一输入 forward（eval, no_grad, 逐位比较）")
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        o_old = m_old(x)
        o_new = m_new(x)
    chk("D0 输出 key 集合一致", set(o_old) == set(o_new),
        f"old={sorted(o_old)} new={sorted(o_new)}")
    T, N, pp = 3, 16, 3 * 8 * 8
    chk("D1 Y_pix 形状 (B,T,N,3pp)", tuple(o_new["Y_pix"].shape) == (2, T, N, pp),
        tuple(o_new["Y_pix"].shape))
    for key in ("loss", "recon"):
        a, b = o_old[key], o_new[key]
        exact = (a.shape == b.shape) and torch.equal(a, b)
        diff = maxdiff(a, b)
        chk(f"D2 {key} 逐位/≤{TOL:g} 一致", exact or diff <= TOL,
            f"exact={exact} maxdiff={diff:.3e}")
    for key in ("Y_pix", "F_hat", "target_pix"):
        a, b = o_old[key], o_new[key]
        exact = a.shape == b.shape and torch.equal(a, b)
        diff = maxdiff(a, b)
        chk(f"D3 {key} 逐位/≤{TOL:g} 一致", exact or diff <= TOL,
            f"exact={exact} maxdiff={diff:.3e}")
    if "step_l1" in o_old and "step_l1" in o_new:
        a, b = o_old["step_l1"], o_new["step_l1"]
        exact = a.shape == b.shape and torch.equal(a, b)
        chk("D4 step_l1 逐位一致", exact, f"maxdiff={maxdiff(a, b):.3e}")

    print("E. 参数量（learned 行为不变; step_emb 表 T→max_steps 的 +Δ 是设计预期）")
    po, pn = dict(m_old.count_params()), dict(m_new.count_params())
    chk("E1 count_params['encoder'] 相同", po.get("encoder") == pn.get("encoder"),
        f"v2.0={po.get('encoder')} v2.1={pn.get('encoder')}")
    se_old = int(sd_old["decoder.step_emb"].numel())
    se_new = int(sd_new["decoder.step_emb"].numel())
    chk("E2 decoder 去掉 step_emb 后参数量相同",
        po.get("decoder") - se_old == pn.get("decoder") - se_new,
        f"v2.0={po.get('decoder') - se_old} v2.1={pn.get('decoder') - se_new}")
    chk("E3 decoder 总差 == step_emb 表差 (max_steps-T)*dec_dim",
        pn.get("decoder") - po.get("decoder") == se_new - se_old,
        f"Δ={pn.get('decoder') - po.get('decoder')} 期望 {se_new - se_old} "
        f"((max_steps-T)*dec_dim)")
    chk("E4 total 差 == step_emb 表差", 
        pn.get("total") - po.get("total") == se_new - se_old,
        f"Δ={pn.get('total') - po.get('total')} 期望 {se_new - se_old}")

    print("F. train 模式一次 forward+backward（v2.1 learned 不得崩/NaN）")
    m_new.train()
    out = m_new(x)
    out["loss"].backward()
    nog = [n for n, p in m_new.named_parameters()
           if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
    chk("F1 loss 有限且 >0", bool(torch.isfinite(out["loss"])) and float(out["loss"]) > 0,
        f"{float(out['loss']):.6f}")
    chk("F2 全部可训参数有梯度", not nog, f"零梯度={nog[:5]}")
    m_new.zero_grad(set_to_none=True)

    return report()


def report():
    print("\n" + "=" * 78)
    print(f"PASS {len(PASS)} / FAIL {len(FAIL)}")
    if FAIL:
        print("失败项:")
        for f in FAIL:
            print("  -", f)
        print("REGRESS FAIL ❌")
        return 1
    print("REGRESS ALL PASS ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
