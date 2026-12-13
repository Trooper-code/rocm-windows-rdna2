"""Quick check that PyTorch can really use your AMD GPU (fp32/fp16 matmul, fp16 Conv2d, attention).

Run it inside the activated ROCm environment:

    python check-gpu.py

Part of rocm-windows-rdna2 (MIT license).
"""
import os
import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed in this Python.")
    print("Activate the ROCm environment first (your prompt should start with (.venv-nightly)).")
    sys.exit(1)

print(f"PyTorch: {torch.__version__}")

if "rocm" not in torch.__version__:
    print("This PyTorch is not a ROCm build, so it cannot use your AMD GPU.")
    print("You are probably using your system Python. Activate the ROCm environment first.")
    sys.exit(1)

if not torch.cuda.is_available():
    print("PyTorch is a ROCm build but cannot see a GPU.")
    print("Check that your AMD driver is up to date and try: set HIP_VISIBLE_DEVICES=0")
    sys.exit(1)

print(f"GPU: {torch.cuda.get_device_name(0)}  (devices visible: {torch.cuda.device_count()})")

failures = []


def check(name, fn):
    try:
        result = fn()
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(result.float()).all().item())
        print(f"  [{'OK' if ok else 'FAIL'}] {name}: output shape {tuple(result.shape)}")
        if not ok:
            failures.append(name)
    except Exception as error:  # report any failure in plain text
        print(f"  [FAIL] {name}: {error}")
        failures.append(name)


device = "cuda"
a32 = torch.randn(1000, 1000, device=device)
a16 = torch.randn(1024, 1024, device=device, dtype=torch.float16)
conv = torch.nn.Conv2d(16, 32, 3).to(device).half()
x = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float16)
q = torch.randn(1, 8, 128, 64, device=device, dtype=torch.float16)

check("fp32 matmul 1000x1000", lambda: a32 @ a32)
check("fp16 matmul 1024x1024", lambda: a16 @ a16)
check("fp16 Conv2d", lambda: conv(x))
check("fp16 attention (SDPA)", lambda: F.scaled_dot_product_attention(q, q, q))

print()
if failures:
    print("Some checks failed: " + ", ".join(failures))
    print("Please open an issue and include the lines above.")
    code = 1
else:
    print("All checks passed. PyTorch is working on your AMD GPU.")
    code = 0

sys.stdout.flush()
# ROCm on Windows can hang while shutting down, so exit immediately.
os._exit(code)
