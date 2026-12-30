"""torch.inference_mode(): tensors have no version counter, so the caches must not read it.
(ComfyUI samples under inference_mode.)"""
import torch

import tbf16
from tbf16.ops import prepare_weight, scaled_linear

torch.manual_seed(0)
dev = "cuda"
lin = torch.nn.Linear(1024, 768, device=dev, dtype=torch.bfloat16)
x = torch.randn(4, 512, 1024, device=dev).bfloat16()
ref = (x.double() @ lin.weight.double().t() + lin.bias.double())


def err(y):
    return ((y.double() - ref).norm() / ref.norm()).item()


with torch.inference_mode():
    xi, wi = x.clone(), lin.weight.clone()  # inference tensors
    assert xi.is_inference() and wi.is_inference()
    e1 = err(scaled_linear(xi, *prepare_weight(wi), lin.bias))
    with tbf16.patch() as mode:
        e2 = err(torch.nn.functional.linear(xi, wi, lin.bias))
        # in-place change of an inference tensor must be seen (no stale cache)
        xi.mul_(2); wi.mul_(0.5)
        e3 = err(torch.nn.functional.linear(xi, wi, lin.bias))
        q = torch.randn(1, 4, 512, 64, device=dev).bfloat16()
        o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        o_ref = torch.softmax(q.double() @ q.double().transpose(-1, -2) / 8, -1) @ q.double()
        e4 = ((o.double() - o_ref).norm() / o_ref.norm()).item()
    assert mode.stats["linear"] == 2 and mode.stats["sdpa"] == 1, mode.stats
print(f"inference_mode: scaled_linear {e1:.2e}, patch {e2:.2e}, after in-place change {e3:.2e}, sdpa {e4:.2e}")
assert max(e1, e2, e3, e4) < 3e-3
print("OK")
