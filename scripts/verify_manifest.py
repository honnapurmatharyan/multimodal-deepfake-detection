# scripts/verify_manifest.py
import sys
from collections import Counter
from pathlib import Path
import random

manifest = Path("audio_labels.csv")
if not manifest.exists():
    print("ERROR: audio_labels.csv not found in project root.")
    sys.exit(1)

lines = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"Total lines in manifest: {len(lines)}")
pairs = []
for L in lines:
    try:
        p,lab = L.split(",",1)
        pairs.append((p.strip(), int(lab.strip())))
    except:
        print("Malformed line:", L)
        continue

cnt = Counter([l for _,l in pairs])
print("Counts by label:", dict(cnt))
# sample 3 examples per label
for lab in sorted(cnt.keys()):
    samples = [p for p,l in pairs if l==lab]
    print(f"\nLabel {lab} sample paths (up to 3):")
    for s in random.sample(samples, min(3, len(samples))):
        print(" ", s)
# quick existence check
missing = [p for p,_ in pairs if not Path(p).exists()]
print(f"\nMissing files: {len(missing)} (first 5):")
for m in missing[:5]:
    print(" ", m)
if missing:
    print("\nIf there are missing files, check paths in audio_labels.csv or re-run the PowerShell manifest commands.")
else:
    print("\nManifest verified: all files present.")
