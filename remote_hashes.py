"""Record hashes of the exact uploaded sources used for CPU verification."""
import hashlib
import json
from pathlib import Path

root = Path("/content")
files = ["train.py", "test.py", "verify.py", "verify_extra.py"]
hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
(root/"verification_artifacts/source_sha256.json").write_text(json.dumps(hashes, indent=2))
print(json.dumps(hashes, indent=2), flush=True)
