"""bf16 nn.Conv1d/2d/3d through tbf16.enable() and patch() (no convert()), vs fp64."""
import torch
import torch.nn as nn

import tbf16

torch.manual_seed(0)
dev = "cuda"
cases = {
    "conv2d 3x3 pad 1": (nn.Conv2d(64, 128, 3, padding=1), (2, 64, 96, 96)),
    "conv2d 3x3 stride 2": (nn.Conv2d(64, 64, 3, stride=2, padding=1), (2, 64, 96, 96)),
    "conv2d 1x1 (linear path)": (nn.Conv2d(256, 512, 1), (2, 256, 48, 48)),
    "conv2d 1x1 no bias": (nn.Conv2d(256, 512, 1, bias=False), (2, 256, 48, 48)),
    "conv2d padding='same' dilation 2": (nn.Conv2d(32, 32, 3, padding="same", dilation=2), (1, 32, 64, 64)),
    "conv2d reflect padding": (nn.Conv2d(32, 64, 3, padding=1, padding_mode="reflect"), (1, 32, 64, 64)),
    "conv2d groups 4": (nn.Conv2d(64, 64, 3, padding=1, groups=4), (2, 64, 64, 64)),
    "conv2d depthwise 5x5": (nn.Conv2d(64, 64, 5, padding=2, groups=64), (2, 64, 64, 64)),
    "conv1d k 7": (nn.Conv1d(128, 256, 7, padding=3), (4, 128, 2048)),
    "conv3d 3x3x3": (nn.Conv3d(32, 64, 3, padding=1), (1, 32, 8, 48, 48)),
    "conv3d (1,3,3) stride (1,2,2)": (nn.Conv3d(32, 32, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)), (1, 32, 8, 48, 48)),
}
P = __import__("sys").modules["tbf16.patch"]
n = {"c": 0}
orig = P.scaled_conv
P.scaled_conv = lambda *a, **k: (n.__setitem__("c", n["c"] + 1), orig(*a, **k))[1]
for name, (conv, shape) in cases.items():
    conv = conv.to(dev).bfloat16()
    x = (torch.randn(*shape, device=dev) * 30).bfloat16()
    ref = conv.double()(x.double()); conv.bfloat16()
    with torch.no_grad():
        native = conv(x)
        c0 = n["c"]
        assert tbf16.enable(force=True)
        y = conv(x)
        with torch.inference_mode():
            yi = conv(x.clone())
        tbf16.disable()
        with tbf16.patch() as mode:
            yp = conv(x)
    assert n["c"] == c0 + 3 and mode.stats["conv"] == 1, (name, n, mode.stats)
    assert y.dtype == torch.bfloat16 and y.shape == ref.shape and torch.isfinite(y).all(), name
    assert torch.equal(y, yi) and torch.equal(y, yp), name
    e = ((y.double() - ref).norm() / ref.norm()).item(); en = ((native.double() - ref).norm() / ref.norm()).item()
    print(f"{name:34s} native bf16 {en:.2e}   tbf16 {e:.2e}")
    assert e < 4e-3, (name, e)
conv = nn.Conv2d(64, 64, 3, padding=1).to(dev).bfloat16()
x = torch.randn(2, 64, 32, 32, device=dev).bfloat16().requires_grad_(True)
tbf16.enable(force=True); c0 = n["c"]
conv(x).float().sum().backward()           # gradients: native
with torch.no_grad():
    conv(x[0].detach())                    # unbatched input: native
    conv.float()(x.detach().float())       # not bf16
tbf16.disable()
assert n["c"] == c0 and x.grad is not None
P.scaled_conv = orig

import time
conv = nn.Conv2d(320, 320, 3, padding=1).to(dev).bfloat16(); x = torch.randn(2, 320, 128, 128, device=dev).bfloat16()
def bench(f):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / 5 * 1e3
with torch.no_grad():
    tn = bench(lambda: conv(x)); tbf16.enable(force=True); tt = bench(lambda: conv(x)); tbf16.disable()
    c16, x16 = nn.Conv2d(320, 320, 3, padding=1).to(dev).half(), x.half(); t16 = bench(lambda: c16(x16))
print(f"Conv2d(320,320,3) on 2x320x128x128: native bf16 {tn:.1f} ms, tbf16 {tt:.1f} ms, fp16 {t16:.1f} ms")
print("OK")
