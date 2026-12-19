"""Downloads PARSeq (Apache 2.0), the model that reads the display of the balance. About 100 MB, needs git.

    python -m pip install --no-deps timm
    python scripts/get_parseq.py
"""
import hashlib
import os
import subprocess
import urllib.request

COMMIT = "1902db043c029a7e03a3818c616c06600af574be"
WEIGHTS = "parseq-bb5792a6.pt"
SHA256 = "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party")
os.makedirs(folder, exist_ok=True)
code = os.path.join(folder, "parseq")
if not os.path.exists(code):
    subprocess.run(["git", "clone", "https://github.com/baudm/parseq", code], check=True)
    subprocess.run(["git", "-C", code, "checkout", COMMIT], check=True)
path = os.path.join(folder, WEIGHTS)
if not os.path.exists(path):
    urllib.request.urlretrieve(f"https://github.com/baudm/parseq/releases/download/v1.0.0/{WEIGHTS}", path)
with open(path, "rb") as f:
    assert hashlib.sha256(f.read()).hexdigest() == SHA256, f"{path} is damaged, delete it and start again"
print("PARSeq is in", os.path.abspath(folder))
