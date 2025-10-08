
import os
import numpy as np
import pandas as pd

ROOT = "."
VT_TEST = os.path.join(ROOT, "data", "vt_estimates_test.csv")
REAL_STATS = os.path.join(ROOT, "data", "real_stats.csv")
OUT_WINDOW = os.path.join(ROOT, "data", "vt_test_window_scores.csv")
OUT_FILE = os.path.join(ROOT, "data", "test_scores.csv")


AREA_COLS = [f"A{i}" for i in range(1, 16)]
Z_THRESH = 2.0   


if not os.path.exists(VT_TEST):
    raise FileNotFoundError(f"{VT_TEST} not found. Run the estimator first.")
if not os.path.exists(REAL_STATS):
    raise FileNotFoundError(f"{REAL_STATS} not found. Run analyze_real_distribution.py first.")

df_vt = pd.read_csv(VT_TEST)
real_stats = pd.read_csv(REAL_STATS).set_index("tube")


available_area_cols = [c for c in AREA_COLS if c in df_vt.columns]
if len(available_area_cols) == 0:
    raise ValueError("No A1..A15 columns found in vt_estimates_test.csv")


means = np.array([real_stats.loc[c, "mean"] if c in real_stats.index else np.nan for c in available_area_cols], dtype=float)
stds  = np.array([real_stats.loc[c, "std"]  if c in real_stats.index else np.nan for c in available_area_cols], dtype=float)

stds[stds == 0] = 1e-6


rows = []
for idx, row in df_vt.iterrows():
    wav = row.get("wav", "")
    window_start = row.get("window_start_time", np.nan)
    
    vals = np.array([row[c] for c in available_area_cols], dtype=float)
    
    z_tubes = np.abs(vals - means) / (stds + 1e-9)
    
    z_tubes = np.nan_to_num(z_tubes, nan=9.99)
    mean_z = float(np.mean(z_tubes))
    median_z = float(np.median(z_tubes))
    max_z = float(np.max(z_tubes))
    frac_over2 = float(np.mean(z_tubes > Z_THRESH))
    rows.append({
        "wav": wav,
        "window_start_time": window_start,
        "mean_z": mean_z,
        "median_z": median_z,
        "max_z": max_z,
        "frac_tubes_over_2": frac_over2,
        "num_tubes": len(available_area_cols)
    })
df_window_scores = pd.DataFrame(rows)


df_window_scores.to_csv(OUT_WINDOW, index=False)


grouped = df_window_scores.groupby("wav")

out_rows = []
for wav, g in grouped:
    out_rows.append({
        "wav": wav,
        "num_windows": int(len(g)),
        "mean_of_window_mean_z": float(g["mean_z"].mean()),
        "median_of_window_mean_z": float(g["mean_z"].median()),
        "max_of_window_max_z": float(g["max_z"].max()),
        "frac_windows_with_any_tube_over_2": float(np.mean(g["max_z"] > Z_THRESH)),
        "mean_frac_tubes_over_2": float(g["frac_tubes_over_2"].mean())
    })

df_file_scores = pd.DataFrame(out_rows).sort_values("mean_of_window_mean_z", ascending=False)
df_file_scores.to_csv(OUT_FILE, index=False)


print("Per-file scores (top 20 by mean_z):")
print(df_file_scores.head(20).to_string(index=False))
print("\nSaved per-window z scores to:", OUT_WINDOW)
print("Saved per-file test scores to:", OUT_FILE)
