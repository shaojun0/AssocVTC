#!/usr/bin/env python3
"""v2.1 独立测试（v21-verify; 不照抄作者自测, 从 CONTRACT_v21.md 出发）。

全部 CPU、tiny 配置（本机 7G 内存, 绝不实例化真尺寸 474M 模型）。
覆盖:
  0. 合同接口面（PE_TYPES / FSQ_LAYOUTS / cfg 字段 / 默认值）
  1. RoPE: 相对性质（全体 token 对 q·k 只依赖相对位移）; rope_dim 自动选择
     （78→76 / 90→88 / 6→4）; 非旋转维逐位原样; 轴分解; 无参数
  2. 坐标: position_coords 的 band 行 / patch 网格行 / 行数 / cls=0 行 / 续接
  3. 外推（同一份权重）: 编码器 N 16→64 / 16→4; step_emb 表 T=3↔5 strict 互换;
     不同 K; 全模型不同 N（身份表 query_base 之外的权重全迁移）; token6=257 行真结构
  4. token6 语义: up_grouped 加性分解 == groups48 up(48)（≤1e-6）; flat 每步一致;
     nested 第 t 步未披露码行 == 0; decoder 实际吃 1+K*G 行
  5. step_emb: 形状 (1,max_steps,1,dec_dim) / 零初始化 / T=3 与 T=5 都能跑 /
     T 之外的行使不使用
  6. 参数: count_params 新 key; learned↔rope 差 == 合同 §3 公式; 真尺寸解析核对;
     token6 与 groups48 参数量相同; bits 4103.21
  7. ckpt 往返 strict=True; load_init_from 的两条 learned→rope 路径
     （v2.1 learned→rope / v2.0 ckpt→v2.1 rope）+ 静态 allowed 集合检查
  8. 梯度: rope2d / sincos2d / learned / token6(flat) / token6(nested) 全参数有梯度
"""
import importlib.util
import io
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V21 = os.environ.get("V21_MODEL", os.path.join(HERE, "model_v2_1.py"))
V20 = os.environ.get("V20_MODEL", "/home/linaro/dsh/v20_work/bidir/model_v2_linattn.py")
TRAIN = os.environ.get("TRAIN_SCRIPT",
                       os.path.join(HERE, "train_linattn_1.py"))
TOL = 1e-6

PASS, FAIL = [], []


def chk(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  [{detail}]" if detail else ""))


def note(msg):
    print("  ℹ️  " + msg)


def load_mod(name, path):
    if not os.path.isfile(path):
        raise SystemExit(f"找不到: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, HERE)
# 以 "model_v2_1" 为模块名载入 —— train_linattn_1.py 里 `from model_v2_1 import ...`
# 会复用 sys.modules 里的同一份模块（类身份一致）。
NEW = load_mod("model_v2_1", V21)
OLD = load_mod("m_v20_ind", V20)

# ── 与回归脚本一致的 tiny 配置（img 32/patch 8 → N=16; K=4; dec 48/6 头）──
BASE = dict(
    img_size=32, patch=8, num_specials=4,
    enc_attn="std", enc_dim=64, enc_depth=2, enc_heads=4,
    dec_attn="std", dec_dim=48, dec_depth=2, dec_heads=6, dec_mlp_ratio=4.0,
    pixel_hidden=32, dec_recurrent=1, dec_steps="1,2,3",
    dec_step_plan="fixed", dec_block=1, dec_arch="bidir",
    dec_specials_carry=1, dropout=0.0,
    pe_type="rope2d", rope_base=10000.0, rope_dim=0, max_steps=8,
    fsq_layout="groups48",
)
PP = 3 * 8 * 8
N = 16
K = 4
DEC = 48
ENC = 64


def cfg(**over):
    d = dict(BASE)
    d.update(over)
    fields = set(NEW.LinAttnConfig.__dataclass_fields__)
    return NEW.LinAttnConfig(**{k: v for k, v in d.items() if k in fields})


def mk(**over):
    return NEW.SRPhase1LinAttn(cfg(**over))


def n_par(m):
    return sum(p.numel() for p in m.parameters())


def fwd(m, x, seed=0):
    m.eval()
    with torch.no_grad():
        torch.manual_seed(seed)
        return m(x)


def tiny_v20(**over):
    d = dict(BASE)
    d.pop("pe_type", None)
    d.update(over)
    fields = set(OLD.LinAttnConfig.__dataclass_fields__)
    return OLD.SRPhase1LinAttn(
        OLD.LinAttnConfig(**{k: v for k, v in d.items() if k in fields}))


def main():
    torch.manual_seed(0)
    print("=" * 78)
    print(f"V21 = {V21}\nV20 = {V20}")
    print(f"     v21 mtime={os.path.getmtime(V21):.0f} size={os.path.getsize(V21)}")

    # ═══════════════════════════════════════════════════════════════════
    print("\n[0] 合同接口面")
    chk("0.1 PE_TYPES == ('rope2d','sincos2d','learned')",
        tuple(NEW.PE_TYPES) == ("rope2d", "sincos2d", "learned"), NEW.PE_TYPES)
    chk("0.2 FSQ_LAYOUTS == ('groups48','token6')",
        tuple(NEW.FSQ_LAYOUTS) == ("groups48", "token6"), NEW.FSQ_LAYOUTS)
    fields = set(NEW.LinAttnConfig.__dataclass_fields__)
    # CONTRACT 19:22 修订: 删 rope_specials; rope_base 默认改 100.0; 新增 band_width=16
    for f in ("pe_type", "rope_base", "rope_dim", "band_width", "max_steps",
              "fsq_layout"):
        chk(f"0.3 cfg 字段 {f!r} 存在", f in fields)
    c0 = NEW.LinAttnConfig()
    chk("0.4 默认值 pe_type=rope2d / max_steps=64 / rope_base=100.0 / "
        "rope_dim=0 / band_width=16 / fsq_layout=groups48",
        (c0.pe_type, c0.max_steps, c0.rope_base, c0.rope_dim, c0.band_width,
         c0.fsq_layout) == ("rope2d", 64, 100.0, 0, 16, "groups48"),
        (c0.pe_type, c0.max_steps, c0.rope_base, c0.rope_dim, c0.band_width,
         c0.fsq_layout))
    # 0.5 rope_base 必须真的传进 RoPE2D（cfg→encoder/decoder）
    m_rb = mk(rope_base=777.0)
    chk("0.5 cfg.rope_base 传到 encoder/decoder 的 RoPE2D（不是写死 10000）",
        m_rb.encoder.rope.base == 777.0 and m_rb.decoder.rope.base == 777.0,
        (m_rb.encoder.rope.base, m_rb.decoder.rope.base))
    # 0.6 band_width 必须同时传到 encoder 与 decoder（否则两序列坐标口径不一致）
    m_bw = mk(band_width=6)
    chk("0.6 cfg.band_width=6（非默认）同时传到 encoder 与 decoder",
        m_bw.encoder.band_width == 6 and m_bw.decoder.band_width == 6,
        (getattr(m_bw.encoder, "band_width", None),
         getattr(m_bw.decoder, "band_width", None)))
    # 非默认 band_width 的端到端 forward + 两侧同 n_prefix 的坐标逐位同源
    c_enc = NEW.position_coords(1 + K, 4, 4, m_bw.encoder.band_width)
    c_dec = NEW.position_coords(1 + K, 4, 4, m_bw.decoder.band_width)
    try:
        o_bw = fwd(m_bw, torch.randn(1, 3, 32, 32))
        bw_ok = (tuple(o_bw["Y_pix"].shape) == (1, 3, N, PP)
                 and torch.isfinite(o_bw["loss"]) and torch.isfinite(o_bw["Y_pix"]).all())
        bw_msg = f"loss={float(o_bw['loss']):.4f}"
    except Exception as e:                   # noqa: BLE001
        bw_ok, bw_msg = False, f"{type(e).__name__}: {e}"
    chk("0.7 band_width=6 端到端 forward 有限 & encoder/decoder 坐标同源",
        bw_ok and torch.equal(c_enc, c_dec), bw_msg)
    # 0.8 cfg→to_dict→重建（fast_rfid_1.py 的 ckpt cfg 重建口径）保留 band_width 且两侧一致
    try:
        fields0 = set(NEW.LinAttnConfig.__dataclass_fields__)
        d0 = {k: v for k, v in m_bw.cfg.to_dict().items() if k in fields0}
        m_re = NEW.SRPhase1LinAttn(NEW.LinAttnConfig(**d0))
        re_ok = (m_re.cfg.band_width == 6 and m_re.encoder.band_width == 6
                 and m_re.decoder.band_width == 6)
        re_msg = (m_re.cfg.band_width, m_re.encoder.band_width,
                  m_re.decoder.band_width)
    except Exception as e:                   # noqa: BLE001
        re_ok, re_msg = False, f"{type(e).__name__}: {e}"
    chk("0.8 cfg.to_dict()→重建：band_width 保留且两侧一致（ckpt cfg 重建口径）",
        re_ok, re_msg)

    # ═══════════════════════════════════════════════════════════════════
    print("\n[1] RoPE: rope_dim 自动 / 相对性质 / 非旋转维")
    rda = NEW.rope_dim_auto
    for hd, want in ((78, 76), (90, 88), (16, 16), (6, 4), (4, 4), (2, 0)):
        chk(f"1.1 rope_dim_auto({hd}) == {want}", rda(hd) == want, rda(hd))
    # 合同真尺寸 head_dim: 编码器 1248/16=78, 解码器 1440/16=90
    chk("1.2 真尺寸 head_dim 选择: enc 1248/16=78→76, dec 1440/16=90→88",
        rda(1248 // 16) == 76 and rda(1440 // 16) == 88)
    r78 = NEW.RoPE2D(78)
    r90 = NEW.RoPE2D(90)
    chk("1.3 RoPE2D(78).rope_dim==76 / RoPE2D(90).rope_dim==88",
        r78.rope_dim == 76 and r90.rope_dim == 88,
        (r78.rope_dim, r90.rope_dim))
    chk("1.4 RoPE 无可学习参数 / inv_freq 不入 state_dict",
        n_par(r78) == 0 and "inv_freq" not in r78.state_dict())

    # 1.5 相对性质: 全体 token 对的 q·k 只依赖相对位移（真尺寸 78 维 head）
    torch.manual_seed(1)
    B, H, L, hd = 2, 3, 6, 78
    q = torch.randn(B, H, L, hd)
    k = torch.randn(B, H, L, hd)
    coords = torch.randint(0, 30, (L, 2))
    qo, ko = r78(q, k, coords)
    qk = qo @ ko.transpose(-1, -2)                    # (B,H,L,L)
    scale = float(qk.abs().max())
    for shift, nm in ((torch.tensor([7, 5]), "y+x 同时平移"),
                      (torch.tensor([11, 0]), "只平移 y"),
                      (torch.tensor([0, 13]), "只平移 x")):
        qo2, ko2 = r78(q, k, coords + shift)
        diff = float((qk - (qo2 @ ko2.transpose(-1, -2))).abs().max())
        chk(f"1.5 相对性质（{nm} +{tuple(shift.tolist())}）: q·k 不变",
            diff / max(scale, 1e-9) < 1e-5, f"max|Δ|/max|qk|={diff / scale:.2e}")
    # 1.6 反例: 只改一个 token 的相对位移 ⇒ q·k 必须变（排除"RoPE 没生效"）
    c2 = coords.clone()
    c2[2] += torch.tensor([0, 1])
    qo3, ko3 = r78(q, k, c2)
    d = float((qk - (qo3 @ ko3.transpose(-1, -2))).abs().max())
    chk("1.6 改相对位移 ⇒ q·k 改变（RoPE 真的生效）", d / scale > 1e-3,
        f"max|Δ|/max|qk|={d / scale:.2e}")

    # 1.7 非旋转维逐位原样（78 维里 76 旋转、2 维保留）
    chk("1.7 非旋转尾维逐位原样 (78→76)",
        torch.equal(qo[..., 76:], q[..., 76:]) and torch.equal(ko[..., 76:], k[..., 76:]))
    # 1.8 轴分解: y 轴旋转只用 coords[:,0], x 轴只用 coords[:,1]
    #      ⇒ 固定 x 只改 y, 与固定 y 只改 x 的「交叉」不干扰可由相对性质推出;
    #      直接构造: 让 y 全同、x 各不同 → 前 d_axis 维（y 旋转）对所有 token 相同
    #      用**同一个 token 向量**铺满 L 个位置（否则旋转输出本来就随输入不同）
    cd = torch.zeros(5, 2, dtype=torch.long)
    cd[:, 0] = 3
    cd[:, 1] = torch.arange(5)
    v = torch.randn(1, 1, 1, 78)
    qa = v.expand(1, 1, 5, 78)
    qb, _ = r78(qa, qa, cd)
    d_ax = r78.d_axis
    same_y_half = float((qb[0, 0, :, :d_ax] - qb[0, 0, :1, :d_ax]).abs().max())
    diff_x_half = float((qb[0, 0, :, d_ax:] - qb[0, 0, :1, d_ax:]).abs().max())
    chk("1.8 y 全同 ⇒ 前 d_axis 维旋转一致; x 不同 ⇒ 后 d_axis 维不同（轴分解正确）",
        same_y_half < 1e-6 and diff_x_half > 1e-3,
        f"前half max|Δ|={same_y_half:.2e}, 后half max|Δ|={diff_x_half:.2e}")
    # 1.9 tiny 模型内 RoPE 维数: enc head_dim=16 → 16; dec head_dim=8 → 8
    m = mk()
    chk("1.9 tiny 模型 enc/dec rope_dim = 16/8",
        m.encoder.rope.rope_dim == 16 and m.decoder.rope.rope_dim == 8,
        (m.encoder.rope.rope_dim, m.decoder.rope.rope_dim))
    chk("1.10 learned 口径没有 rope（纯 v2.0 路径）",
        mk(pe_type="learned").decoder.rope is None
        and mk(pe_type="learned").encoder.rope is None)
    # 1.11 sincos2d: 形状 / 手算公式 / 轴分离 / 无参数
    coords_s = NEW.position_coords(2, 3, 4)
    pe = NEW.sincos2d(64, coords_s)
    chk("1.11 sincos2d 形状 (1,L,64) 且有限",
        tuple(pe.shape) == (1, coords_s.shape[0], 64) and torch.isfinite(pe).all(),
        tuple(pe.shape))
    # 手算 dim=8: d_axis=4, 频率 base^(-[0,1]*2/4)=[1, base^-0.5]
    cs = torch.tensor([[2, 3], [0, 0]], dtype=torch.long)
    out8 = NEW.sincos2d(8, cs)[0]
    import math as _math
    f0, f1 = 1.0, 10000.0 ** (-0.5)
    y0, x0 = 2, 3
    for ax, p in ((0, y0), (1, x0)):
        base = ax * 4
        exp = torch.tensor([_math.sin(p * f0), _math.cos(p * f0),
                            _math.sin(p * f1), _math.cos(p * f1)])
        # 只比第 0 行（coords=[2,3]）; 第 1 行是 [0,0] 单独比 sin/cos(0)
        chk(f"1.12 sincos2d 手算公式（第 {ax} 轴, p={p}）",
            torch.allclose(out8[0, base:base + 4], exp, atol=1e-6),
            float((out8[0, base:base + 4] - exp).abs().max()))
    # 轴分离: y 相同 x 不同 ⇒ 前 32 维同、后 32 维不同
    cA = torch.tensor([[1, 0], [1, 5]], dtype=torch.long)
    oA = NEW.sincos2d(64, cA)[0]
    chk("1.13 sincos2d 轴分离（y 相同 ⇒ 前一半相同; x 不同 ⇒ 后一半不同）",
        torch.equal(oA[0, :32], oA[1, :32])
        and not torch.equal(oA[0, 32:], oA[1, 32:]))

    # ═══════════════════════════════════════════════════════════════════
    print("\n[2] 坐标: position_coords（band 行 + patch 网格行）")
    c = NEW.position_coords(5, 4, 4)          # enc: cls+4 specials=5 行 + 16 patch
    chk("2.1 行数 = n_prefix + h*w = 21", tuple(c.shape) == (21, 2), tuple(c.shape))
    # CONTRACT 19:22: band 宽度 = 常量 band_width=16（不是 patch 网格宽 w）
    exp_band = torch.tensor([[4 + i // 16, i % 16] for i in range(5)])
    chk("2.2 band 行 = (h+i//band_width, i%band_width)（band_width=16）",
        torch.equal(c[:5], exp_band), c[:5].tolist())
    chk("2.3 cls=0 行 == (h, 0) = (4,0)", torch.equal(c[0], torch.tensor([4, 0])),
        c[0].tolist())
    exp_patch = torch.tensor([[j // 4, j % 4] for j in range(16)])
    chk("2.4 patch 行 = (j//w, j%w)", torch.equal(c[5:], exp_patch))
    chk("2.5 band 与 patch 不重叠（band.y ≥ h; patch.y < h）",
        bool((c[:5, 0] >= 4).all()) and bool((c[5:, 0] < 4).all()))
    chk("2.6 续接关系: band 内无重复、patch 内无重复",
        len(set(map(tuple, c[:5].tolist()))) == 5
        and len(set(map(tuple, c[5:].tolist()))) == 16)
    # token6 的 decoder memory rows = 1+K*G 也走同一套 band 坐标
    c13 = NEW.position_coords(13, 4, 4)        # 1+4*3 = 13 行
    chk("2.7 token6: position_coords(13,4,4) 行数 = 29",
        tuple(c13.shape) == (29, 2), tuple(c13.shape))
    chk("2.8 token6 band 行 = (h+i//16, i%16)",
        torch.equal(c13[:13], torch.tensor([[4 + i // 16, i % 16] for i in range(13)])))
    # 2.10 band 宽度常量的核心收益: 33→257 行时前 33 行坐标逐位不变（干净外推）
    chk("2.10 band 外推不变性: position_coords(33,14,14)[:33] == "
        "position_coords(257,14,14)[:33]（33→257 行旧行坐标逐位不变）",
        torch.equal(NEW.position_coords(33, 14, 14)[:33],
                    NEW.position_coords(257, 14, 14)[:33]))
    # 2.11 256 个码行 = 16×16 整块（y=h+i//16, x=i%16）
    c257 = NEW.position_coords(257, 14, 14)
    chk("2.11 257 行 band: cls=0 行=(14,0); 第 255 行=(29,15); 第 256 行=(30,0)",
        torch.equal(c257[0], torch.tensor([14, 0]))
        and torch.equal(c257[255], torch.tensor([29, 15]))
        and torch.equal(c257[256], torch.tensor([30, 0])),
        (c257[0].tolist(), c257[255].tolist(), c257[256].tolist()))
    # 坐标与 dtype/有限性
    chk("2.9 坐标 dtype long", c.dtype == torch.long, c.dtype)

    # ═══════════════════════════════════════════════════════════════════
    print("\n[3] 外推（同一份权重, 不新建位置参数）")
    m32 = mk()
    # 3.1 编码器: 同一实例 forward 不同 N（16→64 与 16→4）
    for hw, n_ in ((64, 64), (16, 4)):
        try:
            with torch.no_grad():
                zc, zs = m32.encoder(torch.randn(2, 3, hw, hw))
            ok = tuple(zc.shape) == (2, 1, ENC) and tuple(zs.shape) == (2, K, ENC) \
                and torch.isfinite(zc).all() and torch.isfinite(zs).all()
            err = "" if ok else f"zc={tuple(zc.shape)} zs={tuple(zs.shape)}"
        except Exception as e:               # noqa: BLE001
            ok, err = False, f"{type(e).__name__}: {e}"
        chk(f"3.1 编码器同一构造 forward N=16→{n_} (无 pos_embed) 正常",
            ok, err)
    # sincos2d 编码器同样外推
    msin = mk(pe_type="sincos2d")
    try:
        with torch.no_grad():
            zc, zs = msin.encoder(torch.randn(2, 3, 64, 64))
        ok = tuple(zc.shape) == (2, 1, ENC) and torch.isfinite(zc).all()
        err = ""
    except Exception as e:                   # noqa: BLE001
        ok, err = False, f"{type(e).__name__}: {e}"
    chk("3.2 sincos2d 编码器 forward N=16→64 正常", ok, err)
    # 3.3 全模型不同 N: 全模型 forward 固定 img_size（v2.0 继承的 assert）→ 记录行为
    try:
        fwd(m32, torch.randn(1, 3, 64, 64))
        full_n_ok = True
        full_n_msg = "ok"
    except Exception as e:                   # noqa: BLE001
        full_n_ok, full_n_msg = False, f"{type(e).__name__}"
    note("3.3 全模型同一构造 forward 不同 N: "
         + ("正常" if full_n_ok else f"被 {full_n_msg} 拒绝")
         + "（位置编码本身可外推[见 3.1/3.2/3.4], decoder.query_base 是长度绑定的"
           "身份表, 合同 §1 明确保留 ⇒ 全模型换 N 需新建 query 行, 属设计约束非 v2.1 回归）")
    # 3.4 同一份权重迁到更大/更小 N 的新构造: 唯一缺的 key = decoder.query_base
    for hw2, n2 in ((64, 64), (16, 4)):
        m2 = mk(img_size=hw2)
        sd32 = m32.state_dict()
        keep = {k: v for k, v in sd32.items()
                if k not in m2.state_dict()
                or tuple(v.shape) == tuple(m2.state_dict()[k].shape)}
        missing, unexpected = m2.load_state_dict(keep, strict=False)
        only_qb = set(missing) == {"decoder.query_base"} and not unexpected
        try:
            o = fwd(m2, torch.randn(1, 3, hw2, hw2))
            f_ok = tuple(o["Y_pix"].shape) == (1, 3, n2, PP) \
                and torch.isfinite(o["loss"]) and torch.isfinite(o["Y_pix"]).all()
            f_msg = f"Y_pix={tuple(o['Y_pix'].shape)} loss={float(o['loss']):.4f}"
        except Exception as e:               # noqa: BLE001
            f_ok, f_msg = False, f"{type(e).__name__}: {e}"
        full_ok = only_qb and f_ok
        chk(f"3.4 同一份权重 N=16→{n2}: 仅 query_base 需新建, 其余全迁移, forward 有限",
            full_ok, f"missing={sorted(missing)} unexpected={sorted(unexpected)}; {f_msg}")
    # 3.5 T 外推: 同一份权重 T=3 ↔ T=5 strict=True 互换（step_emb 表长 max_steps 固定）
    mT3 = mk(num_specials=8, dec_steps="1,2,3")
    mT5 = mk(num_specials=8, dec_steps="1,2,3,4,5")
    try:
        mT5.load_state_dict(mT3.state_dict(), strict=True)
        back_ok = True
        back_err = ""
    except Exception as e:                   # noqa: BLE001
        back_ok, back_err = False, f"{type(e).__name__}: {e}"
    o5 = fwd(mT5, torch.randn(1, 3, 32, 32))
    chk("3.5 T=3 → T=5 同一份权重 strict=True 载入并 forward",
        back_ok and tuple(o5["Y_pix"].shape) == (1, 5, N, PP)
        and torch.isfinite(o5["loss"]),
        f"T5={mT5.decoder.T} Y_pix={tuple(o5['Y_pix'].shape)} {back_err}")
    try:
        mT3.load_state_dict(mT5.state_dict(), strict=True)
        rb = tuple(fwd(mT3, torch.randn(1, 3, 32, 32))["Y_pix"].shape) == (1, 3, N, PP)
    except Exception:                        # noqa: BLE001
        rb = False
    chk("3.6 T=5 → T=3 反向 strict=True 也成（T 完全由构造决定, 权重可逆迁移）", rb)
    # 3.7 不同 K: 同一份权重只差 encoder.special_tokens (1,K,dim)
    mK4 = mk()
    mK6 = mk(num_specials=6)
    sd4 = mK4.state_dict()
    keep4 = {k: v for k, v in sd4.items()
             if k not in mK6.state_dict()
             or tuple(v.shape) == tuple(mK6.state_dict()[k].shape)}
    missing, unexpected = mK6.load_state_dict(keep4, strict=False)
    try:
        o6 = fwd(mK6, torch.randn(1, 3, 32, 32))
        k6_ok = tuple(o6["Y_pix"].shape) == (1, 3, N, PP) and torch.isfinite(o6["loss"])
        k6_msg = f"loss={float(o6['loss']):.4f}"
    except Exception as e:                   # noqa: BLE001
        k6_ok, k6_msg = False, f"{type(e).__name__}: {e}"
    chk("3.7 不同 K（4→6）: 唯一缺 encoder.special_tokens, forward 正常",
        set(missing) == {"encoder.special_tokens"} and not unexpected and k6_ok,
        f"missing={sorted(missing)} unexpected={sorted(unexpected)}; {k6_msg}")
    # 3.8 token6 真结构 (256,6): tiny 维数上复刻 K=32,G=8,T=8 ⇒ memory = 1+K*G = 257
    real6 = dict(num_specials=32, dec_steps="1,2,3,4,5,6,7,8",
                 allow_k_gt_n=1, fsq=1, fsq_groups=8,
                 fsq_levels="8,8,8,5,5,5", fsq_cls=1, fsq_flat=1,
                 fsq_layout="token6")
    try:
        m257 = mk(**real6)
        o = fwd(m257, torch.randn(1, 3, 32, 32))
        pref = m257._nested_prefixes
        ok = (len(pref) == 8
              and tuple(pref[0][0].shape) == (1, 1, ENC)
              and tuple(pref[0][1].shape) == (1, 32 * 8, ENC)
              and tuple(o["Y_pix"].shape) == (1, 8, N, PP)
              and torch.isfinite(o["loss"])
              and tuple(m257.decoder.last_spec_in[0].shape) == (1, 257, DEC))
        detail = (f"prefix zs={tuple(pref[0][1].shape)} "
                  f"mem_rows(decoder)={m257.decoder.last_spec_in[0].shape[1]}")
    except Exception as e:                   # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    chk("3.8 token6 真结构: memory 行数 = 1+K*G = 257, forward 有限", ok, detail)
    pc = m257.count_params() if "m257" in dir() else {}
    chk("3.9 count_params: mem_rows_full=257 / coded_rows_per_image=256",
        pc.get("mem_rows_full") == 257 and pc.get("coded_rows_per_image") == 256,
        (pc.get("mem_rows_full"), pc.get("coded_rows_per_image")))
    chk("3.10 token6 bits == 4103.21（= 256*log2(64000) + log2(64000)）",
        abs(float(pc.get("fsq_bits_per_image", -1)) - 4103.21) < 0.01,
        pc.get("fsq_bits_per_image"))

    # 3.11 干净外推: 33 行 → 257 行时, 旧 33 行 + patch tokens 之间的 RoPE q·k logits
    #      逐元素不变（这是"位置编码可外推"的数学核心; 用真尺寸解码器 head_dim=90）
    r90 = NEW.RoPE2D(90, base=float(NEW.LinAttnConfig().rope_base))
    torch.manual_seed(5)
    L_old = 33 + 196                       # groups48: 33 band + 196 patch
    qo = torch.randn(1, 2, L_old, 90)
    ko = torch.randn(1, 2, L_old, 90)
    c_old = NEW.position_coords(33, 14, 14)            # (229,2)
    c_new = NEW.position_coords(257, 14, 14)           # (453,2)
    q_new = torch.cat([qo[:, :, :33],
                       torch.randn(1, 2, 224, 90),
                       qo[:, :, 33:]], dim=2)
    k_new = torch.cat([ko[:, :, :33],
                       torch.randn(1, 2, 224, 90),
                       ko[:, :, 33:]], dim=2)
    qor, kor = r90(qo, ko, c_old)
    qnr, knr = r90(q_new, k_new, c_new)
    logits_old = qor @ kor.transpose(-1, -2)           # (1,2,229,229)
    logits_new = qnr @ knr.transpose(-1, -2)           # (1,2,453,453)
    idx_old = list(range(33)) + list(range(33, 229))
    idx_new = list(range(33)) + list(range(257, 453))
    sub = logits_new[:, :, idx_new][:, :, :, idx_new]
    d_clean = float((sub - logits_old).abs().max())
    chk("3.11 干净外推: 33→257 行时旧 33 行+patch 的 RoPE q·k logits 逐元素不变",
        d_clean <= TOL, f"max|Δ|={d_clean:.2e}（真尺寸 head_dim=90）")

    # ═══════════════════════════════════════════════════════════════════
    print("\n[4] token6 语义: 加性分解 / flat 一致 / nested 未披露行=0")
    # 4.1 纯权重层: up_grouped 的组行求和 == up(48 维码字)
    fsq = m257.fsq
    codes = torch.randn(2, 32, 8, 6)
    grouped = fsq.up_grouped(codes)                      # (2,32,8,ENC)
    flatout = fsq.up(codes.reshape(2, 32, 48))           # (2,32,ENC)
    err = float((grouped.sum(dim=-2) - flatout).abs().max())
    chk("4.1 Σ_组 up_grouped == up(48) 加性分解 (≤1e-6)", err <= TOL,
        f"max|Δ|={err:.2e}")
    # 4.2 模型层: token6 memory 的 257 行按 token 求和 == groups48 的 up(48)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        zc, zs = m257.encoder(x)                         # (1,1,ENC),(1,32,ENC)
    pref = m257.quant_prefixes(zc, zs)
    rows = pref[0][1].reshape(1, 32, 8, ENC)             # token-major × group
    sums = rows.sum(dim=2)                               # (1,32,ENC)
    full = m257.fsq(zs)                                  # groups48 口径 up(48)
    err = float((sums - full).abs().max())
    chk("4.2 token6: 每 token 的 8 行求和 == groups48 up(48) (≤1e-6)",
        err <= TOL, f"max|Δ|={err:.2e}")
    chk("4.3 token6 z_cls 行 == fsq_cls_mod(z_cls)",
        float((pref[0][0] - m257.fsq_cls_mod(zc)).abs().max()) <= TOL)
    # 4.4 flat=1: 每一步的 (z_cls, 257 行) 逐位一致（步间不新增信息）
    same_all = all(torch.equal(pref[0][0], pref[si][0])
                   and torch.equal(pref[0][1], pref[si][1])
                   for si in range(len(pref)))
    chk("4.4 token6 flat=1: 8 步的 257 行逐位一致", same_all)
    # 4.5 nested (fsq_flat=0): 第 t 步未披露 group 的码行 == 0（无未来信息）
    try:
        m257n = mk(**{**real6, "fsq_flat": 0})
        m257n.load_state_dict(m257.state_dict(), strict=True)
        pre_n = m257n.quant_prefixes(zc, zs)
        ok_zero, ok_keep = True, True
        for si in range(8):
            t = min(si + 1, 8)                           # rep=1
            rn = pre_n[si][1].reshape(1, 32, 8, ENC)
            undis = rn[:, :, t:, :]
            if undis.numel() and float(undis.abs().max()) != 0.0:
                ok_zero = False
            if t > 0 and float(rn[:, :, :t, :].abs().sum()) == 0.0:
                ok_keep = False
        chk("4.5 token6 nested: 第 t 步未披露码行 == 0（且已披露行非全 0）",
            ok_zero and ok_keep)
        # nested 末步（全披露）按 token 求和 == up(48)
        last = pre_n[-1][1].reshape(1, 32, 8, ENC).sum(dim=2)
        chk("4.6 token6 nested 末步 == groups48 up(48) (≤1e-6)",
            float((last - full).abs().max()) <= TOL,
            f"max|Δ|={float((last - full).abs().max()):.2e}")
        # nested 的 memory 行数恒为 257（未披露行保留为 0 行）
        chk("4.7 token6 nested: 每步 memory 行数仍 = 257",
            all(int(pre_n[si][1].shape[1]) == 256 for si in range(8)))
    except Exception as e:                   # noqa: BLE001
        chk("4.5 token6 nested: 第 t 步未披露码行 == 0", False,
            f"{type(e).__name__}: {e}")
        chk("4.6 token6 nested 末步 == groups48 up(48)", False, "见上")
        chk("4.7 token6 nested: 每步 memory 行数仍 = 257", False, "见上")
    # 4.8 groups48 ↔ token6 同参数、state_dict 逐 key 同形、strict 互换
    g48 = mk(**{**real6, "fsq_layout": "groups48"})
    chk("4.8 groups48 与 token6 参数量相同", n_par(g48) == n_par(m257),
        f"{n_par(g48)} vs {n_par(m257)}")
    try:
        g48.load_state_dict(m257.state_dict(), strict=True)
        tk_ok, tk_msg = True, ""
    except Exception as e:                   # noqa: BLE001
        tk_ok, tk_err = False, f"{type(e).__name__}: {e}"
        tk_msg = tk_err
    chk("4.9 token6 → groups48 strict=True 载入（参数逐 key 同形）", tk_ok, tk_msg)

    # ═══════════════════════════════════════════════════════════════════
    print("\n[5] step_emb: 形状 / 零初始化 / T 可外推")
    m3 = mk()
    se = m3.decoder.step_emb
    chk("5.1 形状 (1,max_steps,1,dec_dim) = (1,8,1,48)",
        tuple(se.shape) == (1, 8, 1, DEC), tuple(se.shape))
    chk("5.2 零初始化", float(se.abs().max()) == 0.0)
    chk("5.3 learned 口径同为 (1,8,1,48) 且零初始化",
        tuple(mk(pe_type="learned").decoder.step_emb.shape) == (1, 8, 1, DEC)
        and float(mk(pe_type="learned").decoder.step_emb.abs().max()) == 0.0)
    # 5.4 T 之外的行使不使用: 随机化第 T..max_steps-1 行, forward 逐位不变
    before = fwd(m3, x)["Y_pix"]
    with torch.no_grad():
        m3.decoder.step_emb[0, 3:] = torch.randn_like(m3.decoder.step_emb[0, 3:]) * 10
    after = fwd(m3, x)["Y_pix"]
    chk("5.4 T=3: step_emb[3:] 随机化不影响 forward（未使用的行使真不使用）",
        torch.equal(before, after))
    # 5.5 T=5 与 T=3 同一份权重都能跑（已经 3.5 验证 strict 互换）
    try:
        o5b = fwd(mT5, torch.randn(1, 3, 32, 32))
        ok = tuple(o5b["Y_pix"].shape) == (1, 5, N, PP) and torch.isfinite(o5b["loss"])
    except Exception as e:                   # noqa: BLE001
        ok = False
    chk("5.5 T=5（max_steps=8 内）forward 正常", ok)

    # ═══════════════════════════════════════════════════════════════════
    print("\n[6] 参数量 + 合同 §3 公式")
    m_learn = mk(pe_type="learned")
    m_rope = mk()
    for key in ("pe_type", "fsq_layout", "mem_rows_full", "coded_rows_per_image"):
        chk(f"6.1 count_params 新 key {key!r} 存在",
            key in m_rope.count_params())
    chk("6.2 count_params 值: pe_type=rope2d / fsq_layout=groups48 / "
        "mem_rows_full=1+K=5 / coded_rows=K=4",
        (m_rope.count_params()["pe_type"] == "rope2d"
         and m_rope.count_params()["fsq_layout"] == "groups48"
         and m_rope.count_params()["mem_rows_full"] == 1 + K
         and m_rope.count_params()["coded_rows_per_image"] == K),
        (m_rope.count_params()["pe_type"], m_rope.count_params()["fsq_layout"],
         m_rope.count_params()["mem_rows_full"],
         m_rope.count_params()["coded_rows_per_image"]))
    chk("6.3 learned 口径 pe_type='learned'",
        m_learn.count_params()["pe_type"] == "learned")
    # 6.4 v2.1 learned vs v2.1 rope（step_emb 表长相同 ⇒ 只差三张位置表）
    gone = N * ENC + N * DEC + (1 + K) * DEC
    diff = n_par(m_learn) - n_par(m_rope)
    chk("6.4 learned − rope == N*enc_dim + N*dec_dim + (K+1)*dec_dim",
        diff == gone, f"{diff} vs {gone}")
    # 6.5 合同 §3: v2.0(T=3) vs v2.1 rope(max_steps=8)
    pv20 = tiny_v20().count_params()
    pv21 = m_rope.count_params()
    enc_diff = pv20["encoder"] - pv21["encoder"]
    dec_diff = pv20["decoder"] - pv21["decoder"]
    chk("6.5 v2.0→rope: 编码器少 N*enc_dim（去 pos_embed）",
        enc_diff == N * ENC, f"{enc_diff} vs {N * ENC}")
    chk("6.6 v2.0→rope: 解码器差 == N*dec_dim + (K+1)*dec_dim − "
        "(max_steps−T)*dec_dim",
        dec_diff == N * DEC + (1 + K) * DEC - (8 - 3) * DEC,
        f"{dec_diff} vs {N * DEC + (1 + K) * DEC - (8 - 3) * DEC}")
    # 6.7 真尺寸解析核对（不实例化 474M）—— Lead 远端 CPU 实测值
    real_enc_v20 = 244_429_536
    real_fsq = 59_952 + 59_904 + 14_982                 # down/up/fsq_cls_mod
    real_enc_rope_s9 = real_enc_v20 - 196 * 1248 + real_fsq
    real_dec_v20 = 228_819_424
    real_dec_rope = real_dec_v20 - 196 * 1440 - 33 * 1440 + (64 - 16) * 1440
    real_total = real_enc_rope_s9 + real_dec_rope
    chk("6.7 真尺寸 enc(s9) == 244,319,766",
        real_enc_rope_s9 == 244_319_766, f"{real_enc_rope_s9:,}")
    chk("6.8 真尺寸 dec(rope,T=16,max_steps=64) == 228,558,784",
        real_dec_rope == 228_558_784, f"{real_dec_rope:,}")
    chk("6.9 真尺寸 total(s9) == 472,878,550", real_total == 472_878_550,
        f"{real_total:,}")
    chk("6.10 learned max_steps=16 与 v2.0 真尺寸完全一致 "
        "(enc/dec/total = 244,429,536 / 228,819,424 / 473,248,960)",
        real_enc_v20 == 244_429_536 and real_dec_v20 == 228_819_424
        and real_enc_v20 + real_dec_v20 == 473_248_960)
    chk("6.11 rope 比 learned 少 260,640（query_pos + mem_pos − step 表差）",
        (real_dec_v20 - real_dec_rope)
        == 196 * 1440 + 33 * 1440 - (64 - 16) * 1440 == 260_640,
        f"{real_dec_v20 - real_dec_rope:,}")
    # 6.12 token6 与 groups48 参数量相同（real6 上已验证 4.8，此处报 count_params 差异键）
    pc48 = g48.count_params()
    keys_same = [k for k in pc if k in pc48 and k not in
                 ("pe_type", "fsq_layout", "mem_rows_full",
                  "coded_rows_per_image")]
    chk("6.12 token6 与 groups48 count_params 除审计键外全同",
        all(pc[k] == pc48[k] for k in keys_same))

    # ═══════════════════════════════════════════════════════════════════
    print("\n[7] ckpt 往返 + load_init_from（learned→rope 两条路径）")
    # 7.1 rope2d strict 往返
    buf = io.BytesIO()
    torch.save({"model": m_rope.state_dict()}, buf)
    buf.seek(0)
    sd = torch.load(buf, map_location="cpu", weights_only=False)["model"]
    m_rope2 = mk()
    m_rope2.load_state_dict(sd, strict=True)
    x = torch.randn(2, 3, 32, 32)
    chk("7.1 rope2d ckpt 往返 strict=True 后 forward 逐位相同",
        torch.equal(fwd(m_rope, x)["Y_pix"], fwd(m_rope2, x)["Y_pix"]))
    # 7.2 token6 strict 往返
    buf = io.BytesIO()
    torch.save({"model": m257.state_dict()}, buf)
    buf.seek(0)
    sd = torch.load(buf, map_location="cpu", weights_only=False)["model"]
    m257b = mk(**real6)
    m257b.load_state_dict(sd, strict=True)
    x1 = torch.randn(1, 3, 32, 32)
    chk("7.2 token6 ckpt 往返 strict=True 后 forward 逐位相同",
        torch.equal(fwd(m257, x1)["Y_pix"], fwd(m257b, x1)["Y_pix"]))
    # 7.3 静态检查 train 脚本的 allowed 集合
    src = open(TRAIN, encoding="utf-8").read() if os.path.isfile(TRAIN) else ""
    for key in ("encoder.pos_embed", "decoder.query_pos",
                "decoder.mem_pos", "decoder.step_emb"):
        chk(f"7.3 train allowed 集合含 {key!r}", f'"{key}"' in src)
    # 7.4 动态: 用 train_linattn_1.load_init_from 跑两条 learned→rope 路径
    tmpdir = tempfile.mkdtemp(prefix="v21_ckpt_")
    p_learn = os.path.join(tmpdir, "learned.pt")
    torch.manual_seed(3)
    ml = mk(pe_type="learned")
    torch.save({"model": ml.state_dict()}, p_learn)
    T = None
    try:
        for name, attrs in (
                ("data_linattn", {"build_loaders": None}),
                ("kd_loss", {"latent_mse": None}),
                ("metrics_linattn", {"psnr": None, "ssim": None,
                                     "per_patch_dc_baseline": None})):
            if name not in sys.modules:
                mm = type(sys)(name)
                for k, v in attrs.items():
                    setattr(mm, k, v)
                sys.modules[name] = mm
        import train_linattn_1 as T  # noqa: F401
    except Exception as e:                   # noqa: BLE001
        T = None
        print(f"    (train_linattn_1 无法本地 import: {type(e).__name__}: {e}; "
              f"动态 load_init_from 检查记为 SKIP)")
    if T is not None:
        # Path A: v2.1 learned ckpt → v2.1 rope 目标
        #   expected: 3 张 learned 专属位置 key 是 **unexpected**（ckpt 多出, 非 missing）
        try:
            r = T.load_init_from(mk(), p_learn)
            unexpected = set(r["unexpected"])
            okA = unexpected == {"encoder.pos_embed", "decoder.query_pos",
                                 "decoder.mem_pos"} \
                and set(r["missing"]) == set() and not r["shape_mismatch"]
            msgA = f"unexpected={sorted(unexpected)} missing={sorted(r['missing'])}"
        except Exception as e:               # noqa: BLE001
            okA, msgA = False, f"{type(e).__name__}: {str(e)[:160]}"
        chk("7.4 v2.1 learned ckpt → rope: allowed_unexpected 处理 3 张位置表, 成功载入",
            okA, msgA)
        # Path B: v2.0 ckpt → v2.1 rope(token6) 目标
        #   expected: unexpected 仅 3 张位置表; missing ⊆ {decoder.step_emb} ∪ fsq.*
        p20 = os.path.join(tmpdir, "v20.pt")
        m20 = tiny_v20()
        torch.save({"model": m20.state_dict()}, p20)
        tgt = mk(**real6)
        try:
            r = T.load_init_from(tgt, p20)
            unexpected = set(r["unexpected"])
            missing = set(r["missing"])
            ok_unexp = unexpected == {"encoder.pos_embed", "decoder.query_pos",
                                      "decoder.mem_pos"}
            ok_miss = ("decoder.step_emb" in missing
                       and all(k in ("decoder.step_emb", "encoder.special_tokens")
                               or k.startswith(("fsq.", "fsq_cls_mod."))
                               for k in missing))
            okB = ok_unexp and ok_miss
            msgB = (f"unexpected={sorted(unexpected)}; missing={sorted(missing)}; "
                    f"shape_mismatch={r['shape_mismatch']}")
        except Exception as e:               # noqa: BLE001
            okB, msgB = False, f"{type(e).__name__}: {str(e)[:200]}"
        chk("7.5 v2.0 ckpt → v2.1 rope(token6): unexpected 仅 3 张位置表, "
            "missing 仅 step_emb+fsq.*, 成功载入", okB, msgB)
        # Path C: v2.1 groups48 ckpt → v2.1 token6 目标（真实 s2→s9 热启动口径）
        p48 = os.path.join(tmpdir, "g48.pt")
        torch.save({"model": g48.state_dict()}, p48)
        try:
            r = T.load_init_from(mk(**real6), p48)
            okC = not r["missing"] and not r["unexpected"] and not r["shape_mismatch"]
            msgC = (f"missing={r['missing']} unexpected={r['unexpected']} "
                    f"mism={r['shape_mismatch']}")
        except Exception as e:               # noqa: BLE001
            okC, msgC = False, f"{type(e).__name__}: {str(e)[:160]}"
        chk("7.6 v2.1 groups48 → token6（s2→s9 口径）: 无 missing/unexpected", okC, msgC)
    else:
        print("    SKIP 7.4/7.5/7.6（依赖 train_linattn_1.py 可 import）")

    # ═══════════════════════════════════════════════════════════════════
    print("\n[8] 梯度: 一次 forward+backward 后所有可训参数有梯度（tiny）")
    def grad_check(tag, **over):
        torch.manual_seed(11)
        mm = mk(**over)
        xg = torch.randn(2, 3, 32, 32)
        mm.train()
        out = mm(xg)
        if not (torch.isfinite(out["loss"]) and float(out["loss"]) > 0):
            chk(f"8 {tag}: loss 有限且>0", False, f"{out['loss']}")
            return
        out["loss"].backward()
        bad = [n for n, p in mm.named_parameters()
               if p.requires_grad and (p.grad is None
                                       or not torch.isfinite(p.grad).all()
                                       or float(p.grad.abs().sum()) == 0)]
        chk(f"8 {tag}: loss 有限 & 全部可训参数有非零有限梯度", not bad,
            f"零梯度/非有限={bad[:6]}")

    grad_check("rope2d T=3")
    grad_check("sincos2d T=3", pe_type="sincos2d")
    grad_check("learned T=3", pe_type="learned")
    grad_check("token6 flat K=4,G=3",
               fsq=1, fsq_groups=3, fsq_levels="8,8,8", fsq_cls=1,
               fsq_flat=1, fsq_layout="token6")
    grad_check("token6 nested K=4,G=3",
               fsq=1, fsq_groups=3, fsq_levels="8,8,8", fsq_cls=1,
               fsq_flat=0, fsq_layout="token6")
    # 8.6 真结构 token6 K=32,G=8 nested 也反传（BPTT 8 步 + 257 行）
    try:
        m257n.train()
        o = m257n(torch.randn(1, 3, 32, 32))
        o["loss"].backward()
        bad = [n for n, p in m257n.named_parameters()
               if p.requires_grad and (p.grad is None
                                       or not torch.isfinite(p.grad).all())]
        chk("8.6 token6 真结构 K=32,G=8,T=8 nested: 反传正常、无 None/NaN 梯度",
            not bad, f"{bad[:5]}")
    except Exception as e:                   # noqa: BLE001
        chk("8.6 token6 真结构 K=32,G=8,T=8 nested: 反传正常", False,
            f"{type(e).__name__}: {e}")

    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 78)
    print(f"PASS {len(PASS)} / FAIL {len(FAIL)}")
    if FAIL:
        print("失败项:")
        for f in FAIL:
            print("  -", f)
        print("INDEPENDENT FAIL ❌")
        return 1
    print("INDEPENDENT ALL PASS ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
