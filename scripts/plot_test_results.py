
import os
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = r"."
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "test_classification.csv")


df = pd.read_csv(CSV_PATH)
if df.empty:
    print("No data found in test_classification.csv")
    exit()


print("\n===== TEST SUMMARY =====")
print("Total test files:", len(df))
print(df["prediction"].value_counts(), "\n")
print("Average mean_z:", round(df["mean_of_window_mean_z"].mean(), 3))
print("Average frac_windows>2:", round(df["frac_windows_with_any_tube_over_2"].mean(), 3))


plt.figure(figsize=(10, 5))
plt.bar(df['wav'], df['mean_of_window_mean_z'], label='mean_z', width=0.4)
plt.bar(df['wav'], df['frac_windows_with_any_tube_over_2'], label='frac_windows>2', width=0.4, alpha=0.6)
plt.xticks(rotation=45, ha='right')
plt.ylabel('Score values')
plt.title('Vocal Tract Scores per Test Audio')
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(6, 6))
colors = df['prediction'].map({'REAL': 'green', 'SUSPICIOUS': 'orange', 'FAKE': 'red'})
plt.scatter(df['mean_of_window_mean_z'], df['frac_windows_with_any_tube_over_2'], c=colors, s=100, alpha=0.8)
plt.axvline(1.2, color='gray', linestyle='--', label='mean_z = 1.2')
plt.axhline(0.4, color='gray', linestyle='--', label='frac_windows>2 = 0.4')
plt.xlabel('Mean of window mean z-score')
plt.ylabel('Fraction of windows with tube > 2σ')
plt.title('Classification Boundary (REAL vs SUSPICIOUS)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


out_plot = os.path.join(PROJECT_ROOT, "data", "classification_scatter.png")
plt.savefig(out_plot, dpi=300)
print(f"\nScatter plot saved to: {out_plot}")
