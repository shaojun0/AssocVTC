"""REPA 教师硬化验证（2026-12-02）：外层 bf16 autocast 下教师仍输出 fp32 且与无 autocast 一致。"""
import torch
import torch.nn.functional as F
from repa_loss import build_teacher

t = build_teacher("/root/autodl-tmp/hf/dinov2-large", out_grid=14, verbose=True).to("cuda")
x = torch.randn(2, 3, 224, 224, device="cuda")
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f_amp = t(x)
    f_ref = t(x)
print("[dtype] amp=%s ref=%s maxdiff=%.3e" % (
    f_amp.dtype, f_ref.dtype, (f_amp.float() - f_ref.float()).abs().max().item()))
print("[dtype] teacher training flag:", t.training, "net training:", t.net.training)
y = torch.randn(2, 3, 224, 224, device="cuda")
with torch.no_grad():
    f_y = t(y)
def mean_cos(a, b):
    return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).mean().item()
f0 = f_ref.float()
print("[sem] cos(x,x)=%.4f cos(x,y)=%.4f" % (mean_cos(f0, f0), mean_cos(f0, f_y.float())))
assert f_amp.dtype == torch.float32 and f_ref.dtype == torch.float32
assert (f_amp.float() - f_ref.float()).abs().max().item() < 1e-5
assert not t.training
print("TEACHER_FP32_OK")
