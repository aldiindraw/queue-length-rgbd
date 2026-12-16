"""Reproduce the accuracy figures of the paper from data/annotations.csv (needs numpy only)."""
import csv
from pathlib import Path

import numpy as np

rows = list(csv.DictReader(open(Path(__file__).parent / "data" / "annotations.csv", encoding="utf-8")))


def value(text):
    """Ground truth in meters; None when recorded as longer than 20 m."""
    return None if text.startswith(">") else float(text)


def report(name, pairs):
    e = np.array([est - gt for est, gt in pairs])
    print(f"{name:32s} n={len(e):2d}  MAE={np.abs(e).mean():.2f}  "
          f"RMSE={np.sqrt((e ** 2).mean()):.2f}  bias={e.mean():+.2f}")


def icc21(m):
    """ICC(2,1), absolute agreement (McGraw & Wong, 1996)."""
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = (((m - gm) ** 2).sum() - msr * (n - 1) - msc * (k - 1)) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


est = [float(r["system_estimate_m"]) for r in rows]
g1 = [value(r["gt_reader1_m"]) for r in rows]
g2 = [value(r["gt_reader2_m"]) for r in rows]

main = [i for i in range(len(rows)) if g1[i] is not None]
report("Reader 1, samples up to 20 m", [(est[i], g1[i]) for i in main])
both = [i for i in main if g2[i] is not None]
report("Reader 2, same samples", [(est[i], g2[i]) for i in both])
report("Reader 1, all 90 (30 m ruler)",
       [(est[i], g1[i] if g1[i] is not None else float(rows[i]["gt_reader1_extended_m"]))
        for i in range(len(rows))])
print(f"ICC(2,1) between readers         n={len(both)}  "
      f"{icc21(np.array([[g1[i], g2[i]] for i in both])):.2f}")
