"""tbf16.enable(): process-wide routing of bf16 nn.Linear and SDPA, in any thread, under
no_grad, inference_mode and autocast(bf16); gradients stay native."""
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

import tbf16
from tbf16 import ops

torch.manual_seed(0)
calls = {"n": 0}
_orig = ops.scaled_linear


def _count(*a, **k):
    calls["n"] += 1
    return _orig(*a, **k)


import sys
P = sys.modules["tbf16.patch"]
P.scaled_linear = _count

model = nn.Sequential(nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 768)).cuda().bfloat16()
x = torch.randn(4, 256, 1024, device="cuda").bfloat16()
with torch.no_grad():
    native = model(x)
ref = model.double()(x.double()); model.bfloat16()


def err(y):
    return ((y.double() - ref).norm() / ref.norm()).item()


assert tbf16.enable(force=True)
res = {}
with torch.no_grad():
    res["no_grad"] = err(model(x))
with torch.inference_mode():
    res["inference_mode"] = err(model(x.clone()))


def worker():
    with torch.no_grad():
        res["other thread"] = err(model(x))


t = threading.Thread(target=worker); t.start(); t.join()
assert calls["n"] == 6, calls
m32 = model.float()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    y = m32(x.float())
assert y.dtype == torch.bfloat16 and calls["n"] == 8, (y.dtype, calls)
res["autocast(bf16), fp32 weights"] = err(y)
model.bfloat16()
n = calls["n"]
xg = x.clone().requires_grad_(True)
model(xg).float().sum().backward()  # gradients: native path
assert calls["n"] == n and xg.grad is not None
with torch.no_grad():
    assert model(x[:1, :1].reshape(1, 1024)).shape == (1, 768)  # a single row stays native
q = torch.randn(1, 4, 512, 64, device="cuda").bfloat16()
with torch.no_grad():
    o = F.scaled_dot_product_attention(q, q, q)
o_ref = torch.softmax(q.double() @ q.double().transpose(-1, -2) / 8, -1) @ q.double()
res["sdpa"] = ((o.double() - o_ref).norm() / o_ref.norm()).item()
tbf16.disable()
n = calls["n"]
with torch.no_grad():
    assert torch.equal(model(x), native) and calls["n"] == n
print(f"native bf16 {err(native):.2e}  " + "  ".join(f"{k} {v:.2e}" for k, v in res.items()))
assert max(res.values()) < 5e-3
print("OK")
