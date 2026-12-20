"""Compare two extract.py outputs field by field (the eX3 output test against
the same span run on the workstation). Prints, per field, the largest
absolute difference and that relative to the field's largest magnitude.

Usage: python compare_npz.py <a.npz> <b.npz>
"""

import sys

import numpy as np


def main():
    a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
    keys = sorted(set(a.files) | set(b.files))
    missing = [k for k in keys if k not in a.files or k not in b.files]
    print("same fields:", not missing, missing or "")
    worst = 0.0
    for k in keys:
        if k in missing:
            continue
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        if x.shape != y.shape:
            print(f"{k:10s} shapes differ {x.shape} {y.shape}")
            worst = np.inf
            continue
        d = float(np.abs(x - y).max()) if x.size else 0.0
        m = float(np.abs(x).max()) if x.size else 0.0
        rel = d / m if m > 0 else d
        worst = max(worst, rel)
        print(f"{k:10s} shape {x.shape!s:12s} max |diff| {d:.3e}  relative {rel:.3e}")
    print(f"largest relative difference {worst:.3e}")


if __name__ == "__main__":
    main()
