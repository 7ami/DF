
import os
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm


SAMPLE_RATE = 16000
N_TUBES = 15
C = 35000.0  
DENSITY = 1.14e-3  
ITER = 80
LR = 0.03

PROJECT_ROOT = r"."
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "bigram_windows.csv")
OUT_PATH = os.path.join(PROJECT_ROOT, "data", "vt_estimates.csv")


def compute_transfer(areas, freqs):
    """Stable magnitude response |H(f)| for a set of tube areas."""
    eps = 1e-6
    Z = np.zeros(len(freqs), dtype=np.complex128)
    n = len(areas)
    for i, f in enumerate(freqs):
        k = 2 * np.pi * f / C
        ZL = 1e6  
        for A in reversed(areas):
            A = max(A, eps)
            rho_c_A = DENSITY * C / A
            denom = (rho_c_A + 1j * ZL * np.tan(k * 1.0))
            if abs(denom) < eps:
                denom = eps
            ZL = rho_c_A * (ZL + 1j * rho_c_A * np.tan(k * 1.0)) / denom
        Z[i] = ZL
    H = 1.0 / (np.abs(Z) + eps)
    return H

def loss(areas, target_mag, freqs):
    pred = compute_transfer(areas, freqs)
    return np.mean((np.log(pred + 1e-9) - np.log(target_mag + 1e-9)) ** 2)

def gradient_descent(target_mag, freqs, n_tubes=N_TUBES, iters=ITER, lr=LR):
    """Optimize tube areas to fit FFT magnitude."""
    A = np.abs(np.random.normal(1.0, 0.5, n_tubes)) + 0.1
    for _ in range(iters):
        base_loss = loss(A, target_mag, freqs)
        grad = np.zeros_like(A)
        eps = 1e-2
        for i in range(n_tubes):
            A_eps = A.copy()
            A_eps[i] += eps
            grad[i] = (loss(A_eps, target_mag, freqs) - base_loss) / eps
        A -= lr * grad
        A = np.clip(A, 0.05, 10.0)
    return A


def main():
    df = pd.read_csv(CSV_PATH)
    if df.empty:
        print("No bigram windows found!")
        return

    
    df = df.sample(n=min(200, len(df)), random_state=42)

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Estimating VTs"):
        wav_path = row["wav"]
        start_s = row["window_start_time"]
        end_s = row["window_end_time"]
        phone_a, phone_b = row["phone_a"], row["phone_b"]

        if not os.path.exists(wav_path):
            continue
        samples, sr = sf.read(wav_path)
        if sr != SAMPLE_RATE:
            continue
        s0, s1 = int(start_s * sr), int(end_s * sr)
        window = samples[s0:s1]
        if len(window) < 200:
            continue

        
        mag = np.abs(np.fft.rfft(window * np.hanning(len(window))))
        freqs = np.fft.rfftfreq(len(window), 1.0 / sr)
        mag /= np.max(mag) + 1e-9

        
        areas = gradient_descent(mag, freqs)
        row_out = {
            "wav": wav_path,
            "window_start_time": start_s,
            "phone_a": phone_a,
            "phone_b": phone_b
        }
        for i, A in enumerate(areas, start=1):
            row_out[f"A{i}"] = A
        results.append(row_out)

    pd.DataFrame(results).to_csv(OUT_PATH, index=False)
    print("Saved vocal-tract estimates to", OUT_PATH)

if __name__ == "__main__":
    main()
