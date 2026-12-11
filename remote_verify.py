"""Run uploaded verification in a fresh process, outside Colab's module cache."""
import os
import subprocess
import sys
from pathlib import Path

script = os.environ.get("VERIFY_SCRIPT", "verify.py")
if script not in {"verify.py", "verify_extra.py"}:
    raise ValueError("VERIFY_SCRIPT must be verify.py or verify_extra.py")
print(f"Launching fresh CPU {script} process in /content", flush=True)
result = subprocess.run([sys.executable, "-u", f"/content/{script}"], cwd="/content",
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
Path("/content/verification_artifacts").mkdir(exist_ok=True)
Path(f"/content/verification_artifacts/{Path(script).stem}.log").write_text(result.stdout)
print(result.stdout, flush=True)
if result.returncode:
    raise RuntimeError(f"Verification exited with code {result.returncode}")
