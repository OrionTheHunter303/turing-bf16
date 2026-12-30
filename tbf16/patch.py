"""Drop-in: run unmodified bf16 PyTorch code on fp16 tensor cores.

    with tbf16.patch():
        out = model(**inputs)

Intercepts F.linear, F.scaled_dot_product_attention, F.conv1d/2d/3d and matrix products
(torch.matmul, @, bmm, mm) on bf16 CUDA tensors. Weight conversions are cached per weight
tensor and redone if the weight changes in place. Everything else runs as before.

    tbf16.enable()

does the same for the whole process, in every thread, until tbf16.disable().
"""
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.weak import WeakIdKeyDictionary

from .attention import sdpa
from .conv import prepare_conv_weight, scaled_conv
from .ops import prepare_weight, scaled_linear, scaled_matmul

# Fewer query rows than this (decoding) run attention natively: it is as fast and skips
# the scaling kernels. Linear layers with a single row run natively too (memory bound).
MIN_ROWS = 16


# The functions as torch defines them, whatever enable() does to the names later.
_N = {
    "linear": F.linear, "sdpa": F.scaled_dot_product_attention,
    "conv1d": F.conv1d, "conv2d": F.conv2d, "conv3d": F.conv3d,
    "matmul": torch.matmul, "bmm": torch.bmm, "mm": torch.mm,
    "T.matmul": torch.Tensor.matmul, "T.__matmul__": torch.Tensor.__matmul__,
    "T.bmm": torch.Tensor.bmm, "T.mm": torch.Tensor.mm,
}
_CONVS = (_N["conv1d"], _N["conv2d"], _N["conv3d"])
_MATMULS = tuple(_N[k] for k in ("matmul", "bmm", "mm", "T.matmul", "T.__matmul__", "T.bmm", "T.mm"))
_TENSORS = (torch.Tensor, torch.nn.Parameter)
# Linear layers with one row run natively (memory bound). Products smaller than this many
# multiply-adds do too: the scaling passes cost more than tensor cores save.
MIN_LINEAR_ROWS = 2
MIN_MATMUL_WORK = 1 << 20
MIN_MATMUL_KN = 1 << 15
MIN_BATCHED_K = 512


def _ok(*ts):
    return all(type(t) in _TENSORS and t.is_cuda and t.dtype == torch.bfloat16 for t in ts)


def _no_grad(*ts):
    return not (torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in ts))


def _autocast_bf16():
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


class _Cache:
    """fp16 copies per weight tensor, redone when the weight changes in place. Inference tensors
    have no version counter, so they are converted on every call (0.05-0.3 ms for a 3072-wide layer)."""

    def __init__(self, make):
        self.make, self.items = make, WeakIdKeyDictionary()

    def __call__(self, w):
        if w.is_inference():
            return self.make(w.detach())
        hit = self.items.get(w)
        if hit is None or hit[0] != w._version:
            hit = (w._version, self.make(w.detach()))
            self.items[w] = hit
        return hit[1]


def _route_linear(x, w, b, weights, min_rows=MIN_LINEAR_ROWS):
    """The tbf16 result, or NotImplemented to run natively."""
    if not (type(x) in _TENSORS and type(w) in _TENSORS and x.is_cuda and w.is_cuda and x.dim() >= 2 and _no_grad(x, w, b)):
        return NotImplemented
    if _autocast_bf16() and x.is_floating_point():  # what autocast would do inside F.linear
        x, w = x.to(torch.bfloat16), w.to(torch.bfloat16)
        b = None if b is None else b.to(torch.bfloat16)
    if not (x.dtype == w.dtype == torch.bfloat16 and (b is None or b.dtype == torch.bfloat16)
            and x.numel() // x.shape[-1] >= min_rows):
        return NotImplemented
    return scaled_linear(x, *weights(w), b)


def _route_conv(x, w, b, stride, padding, dilation, groups, weights):
    if not (type(x) in _TENSORS and type(w) in _TENSORS and x.is_cuda and w.is_cuda and x.dim() == w.dim()
            and _no_grad(x, w, b)):
        return NotImplemented
    if _autocast_bf16() and x.is_floating_point():
        x, w = x.to(torch.bfloat16), w.to(torch.bfloat16)
        b = None if b is None else b.to(torch.bfloat16)
    if not (x.dtype == w.dtype == torch.bfloat16 and (b is None or b.dtype == torch.bfloat16)):
        return NotImplemented
    return scaled_conv(x, *weights(w), b, stride, padding, dilation, groups)


def _route_matmul(a, b):
    if not (_ok(a, b) and a.dim() >= 2 and b.dim() >= 2 and a.shape[-1] == b.shape[-2] and a.shape[-2] >= 2
            and a.shape[-2] * a.shape[-1] * b.shape[-1] >= MIN_MATMUL_WORK and _no_grad(a, b)):
        return NotImplemented
    K, N = b.shape[-2], b.shape[-1]
    # Short inner dimensions are memory bound: native bf16 is as fast or faster there (measured on
    # a V100S: batched products gain from K >= 512, a single right-hand matrix from K * N >= 2^15).
    if (K * N < MIN_MATMUL_KN) if b.dim() == 2 else (K < MIN_BATCHED_K):
        return NotImplemented
    return scaled_matmul(a, b)


def _conv_args(args, kwargs):
    names = ("input", "weight", "bias", "stride", "padding", "dilation", "groups")
    v = dict(zip(names, (None, None, None, 1, 0, 1, 1)))
    v.update(zip(names, args))
    v.update(kwargs)
    return tuple(v[n] for n in names)


class TuringBF16Mode(TorchFunctionMode):
    def __init__(self, min_rows=MIN_ROWS):
        super().__init__()
        self.min_rows = min_rows
        self._weight = _Cache(prepare_weight)
        self._conv_weight = _Cache(prepare_conv_weight)
        self.stats = {"linear": 0, "linear_native": 0, "sdpa": 0, "sdpa_native": 0, "conv": 0, "matmul": 0}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is _N["linear"]:
            x, w = args[0], args[1]
            b = args[2] if len(args) > 2 else kwargs.get("bias")
            if _ok(x, w):
                out = _route_linear(x, w, b, self._weight)
                if out is not NotImplemented:
                    self.stats["linear"] += 1
                    return out
                self.stats["linear_native"] += 1
        elif func is _N["sdpa"]:
            kwargs = dict(kwargs)  # q, k, v may come as keywords (diffusers passes query=, key=, value=)
            q, k, v = (args[i] if i < len(args) else kwargs.pop(n) for i, n in enumerate(("query", "key", "value")))
            rest = args[3:]
            # Few query rows (decoding): native bf16 is as fast and skips the scaling kernels.
            if _ok(q, k, v) and not torch.is_grad_enabled() and q.dim() == 4 and q.shape[-1] <= 256 and q.shape[-2] >= self.min_rows:
                self.stats["sdpa"] += 1
                return sdpa(q, k, v, *rest, **kwargs)
            self.stats["sdpa_native"] += 1
            return func(q, k, v, *rest, **kwargs)
        elif func in _CONVS:
            out = _route_conv(*_conv_args(args, kwargs), self._conv_weight)
            if out is not NotImplemented:
                self.stats["conv"] += 1
                return out
        elif func in _MATMULS and len(args) == 2 and not kwargs:
            out = _route_matmul(args[0], args[1])
            if out is not NotImplemented:
                self.stats["matmul"] += 1
                return out
        return func(*args, **kwargs)


def patch(min_rows=MIN_ROWS):
    """Context manager. Inference only for now: calls with grad enabled run natively."""
    return TuringBF16Mode(min_rows)


# ---- process-wide switch -------------------------------------------------------------------
import os
import time

# What enable() did: calls routed to fp16 tensor cores and bf16 CUDA calls left native, per kind.
# With TBF16_PROFILE=1 every such call is also timed (with a GPU sync, so the program gets
# slower): the way to see where a bf16 program spends its time on these cards.
_PROFILE = os.environ.get("TBF16_PROFILE") == "1"
_stats = {}


def _count(kind, routed, t0=None):
    s = _stats.setdefault(kind, {"routed": 0, "native": 0, "routed_s": 0.0, "native_s": 0.0})
    s["routed" if routed else "native"] += 1
    if t0 is not None:
        torch.cuda.synchronize()
        s["routed_s" if routed else "native_s"] += time.perf_counter() - t0


def _t0():
    if _PROFILE:
        torch.cuda.synchronize()
        return time.perf_counter()
    return None


def _is_bf16(*ts):
    return any(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.bfloat16 for t in ts)


def stats(reset: bool = False):
    """{kind: {routed, native, routed_s, native_s}} since enable(): bf16 CUDA calls that went to
    fp16 tensor cores and those left native (too small, gradients needed, unsupported shape).
    Times are filled only with TBF16_PROFILE=1."""
    out = {k: dict(v) for k, v in _stats.items()}
    if reset:
        _stats.clear()
    return out


_enabled = False
_weights = _Cache(prepare_weight)
_conv_weights = _Cache(prepare_conv_weight)


def _linear(input, weight, bias=None):
    t0 = _t0()
    out = _route_linear(input, weight, bias, _weights)
    if out is NotImplemented:
        out = _N["linear"](input, weight, bias)
        if _is_bf16(input):
            _count("linear", False, t0)
        return out
    _count("linear", True, t0)
    return out


def _sdpa_counted(query, key, value, *args, **kwargs):
    from .convert import _sdpa, _sdpa_routes
    t0 = _t0()
    routed = _sdpa_routes(query, key, value)
    out = _sdpa(query, key, value, *args, **kwargs)
    if routed or _is_bf16(query):
        _count("sdpa", routed, t0)
    return out


def _make_conv(native):
    def conv(*args, **kwargs):
        t0 = _t0()
        out = _route_conv(*_conv_args(args, kwargs), _conv_weights)
        if out is NotImplemented:
            out = native(*args, **kwargs)
            if _is_bf16(*args[:1]) or _is_bf16(kwargs.get("input")):
                _count("conv", False, t0)
            return out
        _count("conv", True, t0)
        return out
    conv.__name__ = conv.__qualname__ = native.__name__
    return conv


def _make_matmul(native, name):
    def matmul(*args, **kwargs):
        t0 = _t0()
        if len(args) == 2 and not kwargs:
            out = _route_matmul(args[0], args[1])
            if out is not NotImplemented:
                _count("matmul", True, t0)
                return out
        out = native(*args, **kwargs)
        if _is_bf16(*args[:2]):
            _count("matmul", False, t0)
        return out
    matmul.__name__ = matmul.__qualname__ = name
    return matmul


def enable(force: bool = False) -> bool:
    """One call for a whole program: from now on every bf16 nn.Linear / F.linear,
    F.scaled_dot_product_attention, F.conv1d/2d/3d and matrix product (torch.matmul, @, bmm, mm)
    on CUDA runs on fp16 tensor cores, in any thread, with no change to the model. Inference
    only (calls that need gradients run natively; use convert(model, train=True) for training).
    A no-op returning False on GPUs that are not Volta/Turing unless force=True. Call it before
    code that does `from torch.nn.functional import linear`. Undo with disable().
    `python -m tbf16 --autoload on` makes every program in this Python environment do this by
    itself when it first uses the GPU."""
    global _enabled
    from .convert import is_supported_gpu
    if not force and not is_supported_gpu():
        return False
    if not _enabled:
        F.linear = _linear
        F.scaled_dot_product_attention = _sdpa_counted
        for n in ("conv1d", "conv2d", "conv3d"):
            setattr(F, n, _make_conv(_N[n]))
        for n in ("matmul", "bmm", "mm"):
            setattr(torch, n, _make_matmul(_N[n], n))
        for n in ("matmul", "__matmul__", "bmm", "mm"):
            setattr(torch.Tensor, n, _make_matmul(_N["T." + n], n))
        _enabled = True
    return True


def disable():
    global _enabled
    if _enabled:
        F.linear, F.scaled_dot_product_attention = _N["linear"], _N["sdpa"]
        for n in ("conv1d", "conv2d", "conv3d"):
            setattr(F, n, _N[n])
        for n in ("matmul", "bmm", "mm"):
            setattr(torch, n, _N[n])
        for n in ("matmul", "__matmul__", "bmm", "mm"):
            delattr(torch.Tensor, n)  # back to the inherited method
        _enabled = False


def enabled() -> bool:
    return _enabled
