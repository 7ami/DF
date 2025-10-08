
import os
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from tqdm import tqdm

PROJECT_ROOT = r"."
REAL_STATS = os.path.join(PROJECT_ROOT, "data", "real_stats.csv")
TEST_DIR = os.path.join(PROJECT_ROOT, "data", "Testaudio")
OUT_PATH = os.path.join(PROJECT_ROOT, "data", "deepfake_scores.csv")

TARGET_SR = 16000
N_TUBES = 15


real_stats = pd.read_csv(REAL_STATS).set_index("tube")
area_cols = [f"A{i}" for i in range(1, N_TUBES+1)]

def score_vocal_tract(test_areas):
    z_scores = []
    for i, A in enumerate(test_areas, start=1):
        tube = f"A{i}"
        if tube not in real_stats.index:
            continue
        mu = real_stats.loc[tube, "mean"]
        sigma = real_stats.loc[tube, "std"]
        z = abs(A - mu) / (sigma + 1e-6)
        z_scores.append(z)
    return float(np.mean(z_scores)) if z_scores else float('nan')

def estimate_tube_areas(signal, sr, n_tubes=N_TUBES):
  
    if len(signal) < 64:
        return np.zeros(n_tubes)
    mag = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    if mag.size < n_tubes:
        # pad if tiny
        mag = np.pad(mag, (0, max(0, n_tubes - mag.size)))
    mag = mag / (np.max(mag) + 1e-9)
    bins = np.array_split(mag, n_tubes)
    pseudo_areas = [np.mean(b) * 5 for b in bins]
    return np.array(pseudo_areas)

def load_and_prep(wav_path, sr=TARGET_SR):
   
    y, orig_sr = librosa.load(wav_path, sr=sr, mono=True)
    if len(y) == 0:
        return None, sr
  
    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak
    return y, sr

results = []
for fname in tqdm(sorted(os.listdir(TEST_DIR)), desc="Testing audios"):
    if not fname.lower().endswith(".wav"):
        continue
    path = os.path.join(TEST_DIR, fname)
    try:
        sig, sr = load_and_prep(path, TARGET_SR)
        if sig is None:
            print("Skipping empty:", fname)
            continue
        
        energy = np.abs(sig)
        if energy.mean() < 1e-4:
            print("Very low energy, skipping:", fname)
            continue
        areas = estimate_tube_areas(sig, sr)
        score = score_vocal_tract(areas)
        verdict = "REAL" if score < 1.5 else "FAKE"
        results.append({"file": fname, "score": score, "prediction": verdict})
    except Exception as e:
        print("Error processing", fname, str(e))

df = pd.DataFrame(results)
df.to_csv(OUT_PATH, index=False)
print("\nSaved:", OUT_PATH)
print(df)
