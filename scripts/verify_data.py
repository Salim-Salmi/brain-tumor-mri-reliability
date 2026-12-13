"""Check that a local copy of a dataset matches the released manifest.

Every manifest row stores the image path (relative to the dataset root) and the MD5 of the raw
file bytes. The check reports missing files and checksum mismatches; it never modifies anything.

python scripts/verify_data.py --root data/raw/sartaj --manifest results/sartaj/data/manifest.csv
"""
import argparse, hashlib, os, sys
import pandas as pd


def verify(root, manifest):
    m = pd.read_csv(manifest)
    missing, bad = [], []
    for p, h in zip(m.path, m.md5_bytes):
        fp = os.path.join(root, p)
        if not os.path.exists(fp):
            missing.append(p); continue
        if hashlib.md5(open(fp, "rb").read()).hexdigest() != h:
            bad.append(p)
    return len(m), missing, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True); ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    n, missing, bad = verify(a.root, a.manifest)
    print(f"{a.manifest}: {n} images, {len(missing)} missing, {len(bad)} checksum mismatches")
    for p in (missing + bad)[:10]:
        print("  ", p)
    sys.exit(1 if missing or bad else 0)


if __name__ == "__main__":
    main()
