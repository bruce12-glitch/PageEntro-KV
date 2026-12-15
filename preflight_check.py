import os
import shutil
import torch

print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA not visible!"

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name} | {props.total_memory / 1e9:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}")

for path in [os.path.expanduser("~"), os.environ.get("HF_HOME", ".")]:
    if os.path.exists(path):
        total, used, free = shutil.disk_usage(path)
        print(f"Disk [{path}]: {free / 1e9:.1f} GB free / {total / 1e9:.1f} GB total")

for pkg in ["transformers", "datasets", "triton", "vllm", "rouge", "jieba", "fuzzywuzzy"]:
    try:
        m = __import__(pkg)
        print(f"OK: {pkg} ({getattr(m, '__version__', 'installed')})")
    except Exception as e:
        print(f"MISSING/ERR: {pkg} -> {e}")

x = torch.randn((512, 512), device="cuda:0", dtype=torch.bfloat16)
y = x @ x.T
assert torch.isfinite(y).all(), "Non-finite BF16 matmul!"
print("PREFLIGHT PASSED.")
