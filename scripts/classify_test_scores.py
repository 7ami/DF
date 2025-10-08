import os
import pandas as pd
import numpy as np

ROOT = "."
IN_PATH = os.path.join(ROOT, "data", "test_scores.csv")
OUT_PATH = os.path.join(ROOT, "data", "test_classification.csv")

MEAN_Z_THRESH = 1.2
FRAC_WIN_THRESH = 0.4


def score_confidence(mean_z, frac_windows):
    # Normalize mean_z: 0.8 -> 0, 2.0 -> 1
    mean_z_norm = np.clip((mean_z - 0.8) / (2.0 - 0.8), 0.0, 1.0)
    # Normalize frac_windows: 0.2 -> 0, 0.6 -> 1
    frac_norm = np.clip((frac_windows - 0.2) / (0.6 - 0.2), 0.0, 1.0)
    # combine giving more weight to mean_z
    return float(np.clip(0.65 * mean_z_norm + 0.35 * frac_norm, 0.0, 1.0))


if not os.path.exists(IN_PATH):
    raise FileNotFoundError(f"{IN_PATH} not found. Run scoring step first.")

df = pd.read_csv(IN_PATH)

out_rows = []
for _, r in df.iterrows():
    wav = r['wav']
    mean_z = float(r['mean_of_window_mean_z'])
    frac_w = float(r['frac_windows_with_any_tube_over_2'])
    # decision logic
    if mean_z > MEAN_Z_THRESH:
        pred = "FAKE"
        reason = f"mean_z {mean_z:.3f} > {MEAN_Z_THRESH}"
    elif frac_w > FRAC_WIN_THRESH:
        pred = "SUSPICIOUS"
        reason = f"frac_windows_with_any_tube_over_2 {frac_w:.3f} > {FRAC_WIN_THRESH}"
    else:
        pred = "REAL"
        reason = f"mean_z {mean_z:.3f} <= {MEAN_Z_THRESH} and frac_windows {frac_w:.3f} <= {FRAC_WIN_THRESH}"
    confidence = score_confidence(mean_z, frac_w)
    out_rows.append({
        "wav": wav,
        "mean_of_window_mean_z": mean_z,
        "frac_windows_with_any_tube_over_2": frac_w,
        "prediction": pred,
        "confidence": round(confidence, 3),
        "reason": reason
    })

pd.DataFrame(out_rows).to_csv(OUT_PATH, index=False)
print("Saved classification to", OUT_PATH)
print(pd.DataFrame(out_rows).to_string(index=False))
