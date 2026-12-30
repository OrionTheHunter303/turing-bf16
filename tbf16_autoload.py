"""Switches tbf16 on by itself in every program of this Python environment.

`python -m tbf16 --autoload on` writes `tbf16_autoload.pth` (one line: `import tbf16_autoload`)
into site-packages, so this module is imported at every interpreter start. It imports nothing
heavy. When the program imports torch, a call is queued for the moment torch first initialises
CUDA; only then is tbf16 imported and `tbf16.enable()` called, which does nothing unless the
card is Volta or Turing (fp16 tensor cores, no bf16 ones). Programs that never touch the GPU
pay nothing.

TBF16_AUTO=0 switches it off for one process; TBF16_AUTO_VERBOSE=1 prints what it did;
TBF16_STATS=1 prints at exit how many bf16 calls went to tensor cores and how many stayed
native (with TBF16_PROFILE=1 also the time in each).
`python -m tbf16 --autoload off` removes the .pth file.
"""
import importlib.abc
import importlib.util
import os
import sys

state = "waiting for torch"  # for `python -m tbf16 --autoload status` and debugging


def _say(msg):
    if os.environ.get("TBF16_AUTO_VERBOSE"):
        print(f"[tbf16 autoload] {msg}", file=sys.stderr)


def _enable():
    global state
    try:
        import tbf16
        on = tbf16.enable()
        state = "enabled" if on else "not needed on this GPU"
    except Exception as e:  # never break the host program
        state = f"failed: {type(e).__name__}: {e}"
    _say(state)
    if state == "enabled" and os.environ.get("TBF16_STATS"):
        import atexit
        atexit.register(_report)


def _report():
    import tbf16
    for kind, s in sorted(tbf16.stats().items()):
        print(f"[tbf16] {kind:7s} routed {s['routed']:7d} ({s['routed_s']:8.1f} s)   native bf16 {s['native']:7d} ({s['native_s']:8.1f} s)",
              file=sys.stderr)


def _torch_ready(torch):
    global state
    try:
        if not torch.cuda.is_available():
            state = "no CUDA"
            return _say(state)
        state = "waiting for first GPU use"
        torch.cuda._lazy_call(_enable)  # runs now if CUDA is already initialised
    except Exception as e:
        state = f"failed: {type(e).__name__}: {e}"
        _say(state)


class _Finder(importlib.abc.MetaPathFinder):
    """Lets the normal machinery import `torch`, then calls _torch_ready once. It stays on
    sys.meta_path until torch has really been executed: programs also call
    importlib.util.find_spec("torch") just to look (ComfyUI does, to read the version), and
    the spec of such a lookup is thrown away."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "torch" or getattr(self, "_busy", False):
            return None
        self._busy = True
        try:
            spec = importlib.util.find_spec("torch")
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return None
        loader, exec_module = spec.loader, spec.loader.exec_module

        def exec_and_hook(module):
            loader.exec_module = exec_module
            exec_module(module)
            if self in sys.meta_path:
                sys.meta_path.remove(self)
                _torch_ready(module)

        loader.exec_module = exec_and_hook
        return spec


def install():
    if os.environ.get("TBF16_AUTO", "1") == "0":
        return
    if "torch" in sys.modules:
        _torch_ready(sys.modules["torch"])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
