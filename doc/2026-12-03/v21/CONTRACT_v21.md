# model_v2_1.py（v2.1）接口冻结 — 2026-12-03 19:35

用户指令（2026-12-03 19:11）：
> 这次这样改改，编码器和解码器都用可外推的位置编码，看看主流别人都在用啥位置编码，
> 然后 s9bidir 采用 (256,6)。…代码作为 model_v2_1.py 提交上去。我明天审核。

## 0. 上下文
- 基线 = `bidir/model_v2_linattn.py`（v2.0 新架构：`dec_arch="bidir"` 双向单序列循环解码器）。
- 旧链（v2.0 bidir）今晚可能已排队，**v2.1 是全新文件，绝不改动 v2.0 任何文件/脚本**。
- 服务器：`R=/home/linaro/dsh/v20_work/rsh`（ssh 包装，一律 `< /dev/null`，失败重试）。
  远端代码目录 `/root/AssocVTC_tok448/`，运行目录 `/root/autodl-tmp/v20_224/`。
- 本地开发机只有 7 G 内存，**不能**实例化 4.7 亿参数模型；真尺寸只能算参数公式，
  实例化测试一律用小配置（CPU）或远端。

## 1. 位置编码（v2.1 的核心改动）

新增 cfg 字段（编码器与解码器统一用同一个 `pe_type`）：

| 字段 | 默认 | 语义 |
|---|---|---|
| `pe_type` | `"rope2d"` | `"rope2d"` / `"sincos2d"` / `"learned"`（`learned` = v2.0 逐位不变，仅用于回归对照） |
| `rope_base` | `100.0` | RoPE 基频（**注意不是 10000**：14×14 网格 + ≤30 的 band 坐标下 base 10000 会让后一半频率对几乎不转；依据 v21/POS_ENC_SURVEY.md §3/§3.8） |
| `rope_dim` | `0` | 0 = auto：每个 head 取不超过 head_dim 的最大 4 的倍数（编码器 1240/16=78 → **76**；解码器 1440/16=90 → **88**），剩余维不旋转（partial RoPE） |
| `band_width` | `16` | 非 patch 行（cls/特殊 token/码行）的 band 宽度，**常量**：行坐标只由行下标决定，与 H/W、总行数无关 ⇒ 33→257 行时旧行坐标逐位不变（cls=第 0 行，256 个码行 = 第 1..256 行，跨 y=h..h+16 共 17 条 band 线） |
| `max_steps` | `64` | `step_emb` 表行数：形状 (1, max_steps, 1, dec_dim)，**零初始化** ⇒ T 可外推 |
| `fsq_layout` | `"groups48"` | `"groups48"` = v2.0 行为；`"token6"` = (256,6) 行式布局 |

- band 坐标始终开启（非 patch token 用 `(h + i//band_width, i%band_width)`，band_width 是常量 16，不可关，故无 `rope_specials` 开关）。
- 坐标系统一：`position_coords(n_rows, h, w)` → (L, 2) long；前 `n_rows` 行是 band
  坐标 `(h + idx//band_width, idx%band_width)`（idx=0 是 cls，1.. 是特殊 token / 码行），其后 h*w 个
  patch 用网格坐标 `(y, x)`。编码器序列 `[cls; specials(K); patches(N)]`，
  解码器序列 `[mem_rows(1+K*G 或 1+K); queries(N)]`，两边同一套坐标。
- `rope2d`：在每层注意力里对 q/k 的**前 rope_dim 维**做旋转（先劈成 y 轴 / x 轴两半，
  每半内部按相邻维配对 (2i,2i+1)），其余维不旋转；不加任何可学习位置参数。
- `sincos2d`：把固定 2D 正弦位置向量**加**到 token 表征上（无参数），模型维 1248/1440
  两轴各一半，不受 head_dim 奇偶限制。
- `learned`：完全保留 v2.0 的 `encoder.pos_embed`、`decoder.query_base + query_pos`、
  `decoder.mem_pos`（用于"v2.1 learned == v2.0 逐位等价"的回归测试）。
- 因此 `pe_type != "learned"` 时 state_dict **没有** `encoder.pos_embed` /
  `decoder.query_pos` / `decoder.mem_pos`；`decoder.query_base` (196,dec_dim) 保留
  （它是 query 身份表，不是位置）。
- 迭代步身份：`step_emb` 由 (1,T,1,dim) 改为 (1,max_steps,1,dim) 零初始化表；
  第 t 步用第 t 行 ⇒ T 从 16 变 8 不用重建（s2 训练过的前 8 行直接可用）。

## 2. (256,6) 布局（`fsq_layout="token6"`）

- 码网格与 v2.0 完全一样：每 token `down: Linear(1248 → G*6)` 得 G 个 6 维码
  （`fsq_levels="8,8,8,5,5,5"`，G=`fsq_groups`，默认 8），z_cls 单独一组码。
- **唯一差别是解码器 memory 的行方式**：
  - `groups48`（v2.0）：每 token 48 维码 → `up: Linear(48→1248)` → **1 行/token**，
    memory = 33 行（1 + K=32）。
  - `token6`（v2.1 s9bidir）：每个 6 维码单独一行，行嵌入 = `up.weight[g*6:(g+1)*6] @ code`
    （组内 6→1248 的子矩阵，与 v2.0 的 `up` **同一份权重**，加性分解
    `up(48) = Σ_g up_g(code_g)`）⇒ memory = **1 + K*G = 257 行**。
- 参数量：`fsq.down`/`fsq.up` 形状与 v2.0 完全相同（1248→48、48→1248, bias=False），
  **不新增 FSQ 参数**；新增参数只有 s9 臂本来就需要的 `fsq_cls_mod`。
- 信息调度：`fsq_flat=1`（s9bidir 口径）= 每步 257 行全部可见，8 步纯迭代；
  嵌套（`fsq_flat=0`）= 第 t 步只披露前 t 组码（未披露码置 0 ⇒ 行嵌入为 0）。
- `fsq_layout="token6"` 只支持 `dec_arch="bidir"` + `fsq_groups>0`（显式 assert）。

## 3. 参数量预期（真尺寸，供审计）
- 编码器 244,429,536（v2.0/v2.1 同，rope 不增参、去掉 pos_embed 反而少 244,608）
- v2.0 bidir 解码器 228,819,424；v2.1 rope 版 = 上式 − `query_pos`(196×1440=282,240)
  − `mem_pos`(33×1440=47,520) + `step_emb` 差 (64−T)*1440（T=16 时 +69,120）
- s9 臂额外 `fsq.down` 59,952 + `fsq.up` 59,904 + `fsq_cls_mod` 14,982 = 134,838（与 v2.0 同）

## 4. 文件分工（写盘范围，互不重叠）
- **Lead（我）**：`/home/linaro/dsh/v20_work/v21/model_v2_1.py`（唯一作者）
- **v21-train**：`v21/train_linattn_1.py`、`v21/fast_rfid_1.py`、
  `v21/v20_224_run_s1_v21.sh`、`v21/v20_224_run_s2_v21.sh`、`v21/v20_224_run_s9_v21.sh`、
  `v21/preflight_v21.sh`、`v21/v20_224_chain_v21.sh`
- **v21-verify**：`v21/verify_v21_independent.py`、`v21/regress_v21_vs_v20.py`、
  `v21/AUDIT_v21.md`
- 任何人不写别人的文件；远端只在 Lead 发话后上传。

## 5. 三臂超参（与 v2.0 bidir 脚本只差 PE/FSQ 布局；其余逐字照抄）
- s1_v21：T=1（`--step_plan cumulative --dec_steps 32`）、45 ep、bs128 accum1、
  val_batches 40、from scratch、run 目录 `$ST/v21_s1`
- s2_v21：`--dec_specials_carry 0`、T=16（`--step_plan fixed --block 2 --dec_steps 1..16`）、
  6 ep、bs64 accum2、`--init_from $ST/v21_s1/ckpt_best.pt`、`$ST/v21_s2`
- s9_v21：`--dec_specials_carry 1`、T=8（`--block 4 --dec_steps 1..8 --dec_grad_ckpt 1`）、
  `--fsq 1 --fsq_groups 8 --fsq_levels 8,8,8,5,5,5 --fsq_cls 1 --fsq_flat 1
   --fsq_layout token6`、3 ep、bs64 accum2、`--init_from $ST/v21_s2/ckpt_best.pt`、`$ST/v21_s9`
- 三臂共同：`--enc_attn std --enc_dim 1248 --enc_depth 13 --enc_heads 16 --patch 16
  --img_size 224 --num_specials 32 --dec_arch bidir --dec_attn std --dec_dim 1440
  --dec_depth 9 --dec_heads 16 --pixel_hidden 1024 --pe_type rope2d --rope_base 100
  --rope_dim 0 --max_steps 64 --lr 2e-4 --weight_decay 0.05 --warmup_ratio 0.08
  --save_every_steps 300 --save_opt 0`
- 端口：s1 30601+/s2 30701+/s9 30801+；smoke 用 309xx；**不得占用 30301/30401/30501**。
- 结果/评测目录 `$ST/eval/`，标记文件 `$ST/PREFLIGHT_OK_v21` / `DONE_v21` / `FAILED_v21`。

## 6. 重要禁令
1. 旧 s9-flat8 正在训练（GPU 满载到约 20:35）⇒ **任何人不得启动 GPU 任务**。
2. 不碰 `/root/AssocVTC_tok448/model_v2_linattn.py` / `train_linattn.py`（v2.0 在跑）。
3. 不碰 `/root/autodl-tmp/v20_224/` 下现有 run 目录/status 文件。
4. 真尺寸模型实例化只能在远端；本地只做静态检查与 tiny 配置。
