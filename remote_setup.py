"""Report preinstalled dependencies in the explicitly requested remote CPU runtime."""
import importlib.util
import sys

print({m: bool(importlib.util.find_spec(m)) for m in ["torch", "transformers", "soundfile", "numpy"]}, flush=True)
print("Python", sys.version, flush=True)
import torch
import transformers
print("REMOTE", "torch", torch.__version__, "transformers", transformers.__version__, "CUDA available", torch.cuda.is_available(), flush=True)
assert not torch.cuda.is_available(), "Assignment requires a CPU runtime"
