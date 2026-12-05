import numpy as np

d = np.load("data/train.npz")
X, y = d["X"], d["y"]
ink = X.sum(axis=1)   # total ink per image: the sum of its 64 pixel values

print("Ink per digit class (mean, min, max):")
for c in range(10):
    v = ink[y == c]
    print(f"  digit {c}: mean {v.mean():6.0f}   min {v.min():4.0f}   max {v.max():4.0f}")

print("\nFraction of each class kept, for different thresholds:")
for t in [200, 225, 250, 275, 300, 325]:
    keep = ink > t
    per_class = [(keep & (y == c)).sum() / (y == c).sum() for c in range(10)]
    print(f"  ink > {t}: kept {keep.mean():.0%} overall | per class: "
          + " ".join(f"{p:.2f}" for p in per_class))