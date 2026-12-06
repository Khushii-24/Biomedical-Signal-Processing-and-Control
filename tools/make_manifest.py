"""Write SHA-256 hashes of the split files:  python tools/make_manifest.py"""
import hashlib, os
d = os.path.join(os.path.dirname(__file__), "..", "data", "splits")
lines = []
for n in sorted(os.listdir(d)):
    if n.endswith(".csv"):
        h = hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest()
        lines.append(f"{h}  {n}")
open(os.path.join(d, "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
