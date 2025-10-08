import pandas as pd
import numpy as np
import os

ROOT = "."
VT_PATH = os.path.join(ROOT, "data", "vt_estimates.csv")
OUT_PATH = os.path.join(ROOT, "data", "real_stats.csv")

df = pd.read_csv(VT_PATH)
area_cols = [c for c in df.columns if c.startswith("A")]

stats = {
    "tube": area_cols,
    "mean": [df[c].mean() for c in area_cols],
    "std": [df[c].std() for c in area_cols],
    "min": [df[c].min() for c in area_cols],
    "max": [df[c].max() for c in area_cols],
}
pd.DataFrame(stats).to_csv(OUT_PATH, index=False)
print(f"Saved baseline stats to {OUT_PATH}")
