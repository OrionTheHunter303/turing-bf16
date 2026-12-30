"""All-zero and tiny activation rows (padding tokens) must stay finite on both backends.
The Triton quantize kernel used to give NaN for a zero row with the L1 target (0 * inf);
in ComfyUI that turned Qwen-Image pictures black when the CUDA kernels were not built."""
import subprocess
import sys

CODE = r'''
import torch, tbf16
from tbf16 import ops
torch.manual_seed(0)
for M, K, N in ((220, 12288, 3072), (64, 3072, 3072), (300, 20000, 512)):
    x = torch.randn(M, K, device="cuda").bfloat16()
    x[0] = 0; x[19] = 0; x[5] = 1e-30; x[7, 1:] = 0
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16(); b = torch.randn(N, device="cuda").bfloat16()
    ref = x.double() @ w.double().t() + b.double()
    for l1 in (False, True):
        x16, s = ops.quantize_rows(x, 15 if l1 else 0, l1)
        assert torch.isfinite(x16).all() and torch.isfinite(s).all(), (M, K, N, l1)
        assert torch.equal((x16.float() * s[:, None]).bfloat16()[[0, 7, 19]], x[[0, 7, 19]])
    y = tbf16.scaled_linear(x, *tbf16.prepare_weight(w), b)
    assert torch.isfinite(y).all(), (M, K, N)
    err = ((y.double() - ref).norm() / ref.norm()).item()
    assert err < 3e-3, err
    assert torch.equal(y[0], y[19])  # zero rows give the bias
print("ok")
'''
for backend in ("cuda", "triton"):
    import os
    r = subprocess.run([sys.executable, "-c", CODE], env=dict(os.environ, TBF16_BACKEND=backend), capture_output=True, text=True)
    print(f"{backend:7s}", (r.stdout.strip().splitlines() or ["FAIL"])[-1])
    assert r.returncode == 0, r.stderr[-2000:]
print("OK")
