"""bf16 matrix products (torch.matmul, @, bmm, mm) through tbf16.enable() and patch(), vs fp64."""
import torch

import tbf16

torch.manual_seed(0)
dev = "cuda"


def r(*shape, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).bfloat16()


def err(y, ref):
    return ((y.double() - ref).norm() / ref.norm()).item()


cases = {
    "2D x 2D": (r(512, 1024), r(1024, 768)),
    "batched x 2D": (r(4, 300, 1024), r(1024, 768)),
    "bmm": (r(8, 256, 512), r(8, 512, 384)),
    "attention scores q @ k^T (short K: stays native)": (r(2, 16, 1024, 64), r(2, 16, 1024, 64).transpose(-1, -2)),
    "broadcast (1,H) x (B,1)": (r(1, 4, 256, 512), r(3, 1, 512, 128)),
    "2D x batched": (r(256, 512), r(5, 512, 320)),
    "huge and tiny values": (r(4, 256, 512, scale=3e4), r(4, 512, 256, scale=1e-6)),
    "odd sizes": (r(3, 257, 515), r(3, 515, 131)),
}
z = r(4, 256, 512); z[:, 7] = 0; z[1] = 0
cases["zero rows"] = (z, r(4, 512, 256))

assert tbf16.enable(force=True)
worst = 0.0
for name, (a, b) in cases.items():
    ref = a.double() @ b.double()
    tbf16.disable(); native = a @ b; tbf16.enable(force=True)
    with torch.no_grad():
        outs = {"@": a @ b, "torch.matmul": torch.matmul(a, b), "Tensor.matmul": a.matmul(b)}
        if a.dim() == b.dim() == 3:
            outs["torch.bmm"] = torch.bmm(a, b); outs["Tensor.bmm"] = a.bmm(b)
        if a.dim() == b.dim() == 2:
            outs["torch.mm"] = torch.mm(a, b); outs["Tensor.mm"] = a.mm(b)
    for k, y in outs.items():
        assert y.dtype == torch.bfloat16 and y.shape == ref.shape and torch.isfinite(y).all(), (name, k)
        assert torch.equal(y, outs["@"]), (name, k)
    e, en = err(outs["@"], ref), err(native, ref)
    worst = max(worst, e)
    print(f"{name:50s} native bf16 {en:.2e}   tbf16 {e:.2e}")
    assert e < 3e-3, (name, e)

# routing really happened, gradients and small products stay native, patch() gives the same
P = __import__("sys").modules["tbf16.patch"]
n = {"c": 0}
orig = P.scaled_matmul
P.scaled_matmul = lambda a, b: (n.__setitem__("c", n["c"] + 1), orig(a, b))[1]
a, b = cases["bmm"]
with torch.no_grad():
    y = a @ b
    _ = r(4, 8, 8) @ r(4, 8, 8)            # below MIN_MATMUL_WORK
    _ = a.float() @ b.float()              # not bf16
    _ = r(512) @ r(512)                    # 1-D
    _ = r(16, 1024, 64) @ r(16, 64, 1024)  # short inner dimension
assert n["c"] == 1, n
ag = a.clone().requires_grad_(True)
(ag @ b).float().sum().backward()
assert n["c"] == 1 and ag.grad is not None
tbf16.disable()
assert n["c"] == 1 and torch.equal(a @ b, torch.bmm(a, b))
with torch.no_grad(), tbf16.patch() as mode:
    y2 = a @ b
    y3 = torch.bmm(a, b)
assert mode.stats["matmul"] == 2 and torch.equal(y, y2) and torch.equal(y, y3) and n["c"] == 3
P.scaled_matmul = orig

# speed, attention-score shape
import time
a, b = r(16, 1024, 1024), r(16, 1024, 1024)
def bench(f):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / 5 * 1e3
tn = bench(lambda: a @ b); tbf16.enable(force=True)
with torch.no_grad(): tt = bench(lambda: a @ b)
tbf16.disable()
a2, b2 = r(8192, 3072), r(3072, 3072)
tn2 = bench(lambda: a2 @ b2); tbf16.enable(force=True)
with torch.no_grad(): tt2 = bench(lambda: a2 @ b2)
tbf16.disable()
print(f"(16,1024,1024) @ (16,1024,1024): native bf16 {tn:.1f} ms, tbf16 {tt:.1f} ms   8192x3072 @ 3072x3072: native {tn2:.1f} ms, tbf16 {tt2:.1f} ms")
print("OK")
