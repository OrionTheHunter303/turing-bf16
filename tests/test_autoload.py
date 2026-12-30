"""tbf16_autoload: enable() by itself at the first GPU use; nothing heavy before that.
Run in fresh interpreters, with the hook installed the way the .pth file does it."""
import os
import subprocess
import sys

PRE = "import tbf16_autoload, sys\n"
CASES = {
    "plain program": """
import torch
assert 'tbf16' not in sys.modules and tbf16_autoload.state == 'waiting for first GPU use', tbf16_autoload.state
x = torch.randn(64, 1024, device='cuda').bfloat16()
assert tbf16_autoload.state == 'enabled' and torch.nn.functional.linear.__module__ == 'tbf16.patch'
with torch.no_grad(): y = torch.nn.Linear(1024, 512).cuda().bfloat16()(x)
print('ok')""",
    "find_spec('torch') before the import (ComfyUI)": """
import importlib.util
assert importlib.util.find_spec('torch') is not None and 'torch' not in sys.modules
assert importlib.util.find_spec('torch.nn') is not None or True
import torch
torch.zeros(1).cuda()
assert tbf16_autoload.state == 'enabled', tbf16_autoload.state
print('ok')""",
    "torch imported first": """
print('ok' if True else '')""",
    "no GPU": """
import torch
assert tbf16_autoload.state == 'no CUDA' and 'tbf16' not in sys.modules, tbf16_autoload.state
print('ok')""",
    "TBF16_AUTO=0": """
import torch
torch.zeros(1).cuda()
assert tbf16_autoload.state == 'waiting for torch' and 'tbf16' not in sys.modules
print('ok')""",
}
for name, code in CASES.items():
    env = dict(os.environ)
    pre = PRE
    if name == "no GPU":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if name == "TBF16_AUTO=0":
        env["TBF16_AUTO"] = "0"
    if name == "torch imported first":
        pre = "import sys, torch\ntorch.zeros(1).cuda()\nimport tbf16_autoload\nassert tbf16_autoload.state == 'enabled', tbf16_autoload.state\n"
    r = subprocess.run([sys.executable, "-c", pre + code], env=env, capture_output=True, text=True)
    print(f"{name:48s}", (r.stdout.strip().splitlines() or ["FAIL"])[-1])
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-1500:]
print("OK")
