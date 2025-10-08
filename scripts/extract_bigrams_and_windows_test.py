
import os
import glob
import math
import numpy as np
import pandas as pd
from textgrid import TextGrid
import soundfile as sf
from tqdm import tqdm


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 565            
OVERLAP_SAMPLES = 115
HOP_SAMPLES = WINDOW_SAMPLES - OVERLAP_SAMPLES


PROJECT_ROOT = r"."
MFA_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "mfa_output_test")
WAV_DIR = os.path.join(PROJECT_ROOT, "data", "Testaudio")
OUT_CSV = os.path.join(PROJECT_ROOT, "data", "bigram_windows_test.csv")

def find_textgrids(mfa_output_dir):
    patterns = [
        os.path.join(mfa_output_dir, "**", "*.TextGrid"),
        os.path.join(mfa_output_dir, "**", "*.textgrid"),
        os.path.join(mfa_output_dir, "**", "*.TextGrid.txt"),
        os.path.join(mfa_output_dir, "**", "*.LongTextGrid"),  # some variants
        os.path.join(mfa_output_dir, "**", "*.long_textgrid")
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=True))
    return sorted(files)

def get_tiers(tg: TextGrid):
    
    phone_tier = None
    word_tier = None
    for tier in tg.tiers:
        name = tier.name.lower()
        if "phone" in name or name == "phones":
            phone_tier = tier
        if "word" in name or name == "words":
            word_tier = tier
    return phone_tier, word_tier

def time_to_samples(t):
    return int(round(t * SAMPLE_RATE))

def extract_bigrams_from_textgrid(tg_path):
    tg = TextGrid.fromFile(tg_path)
    phone_tier, word_tier = get_tiers(tg)
    if phone_tier is None:
        return []  
    
    word_intervals = []
    if word_tier:
        for w in word_tier.intervals:
            word_intervals.append((w.minTime, w.maxTime, w.mark.strip()))
    
    phones = [(iv.minTime, iv.maxTime, iv.mark.strip()) for iv in phone_tier.intervals if iv.mark.strip() != ""]
    bigrams = []
    
    for i in range(len(phones)-1):
        a_start, a_end, a_ph = phones[i]
        b_start, b_end, b_ph = phones[i+1]
        same_word = True
        if word_tier:
            a_center = (a_start + a_end) / 2.0
            b_center = (b_start + b_end) / 2.0
            a_word = None
            b_word = None
            for (ws, we, wmark) in word_intervals:
                if ws <= a_center <= we:
                    a_word = (ws, we, wmark)
                if ws <= b_center <= we:
                    b_word = (ws, we, wmark)
            if a_word is None or b_word is None or a_word != b_word:
                same_word = False
        if same_word:
            bigram_start = a_start
            bigram_end = b_end
            bigrams.append({
                "start_time": bigram_start,
                "end_time": bigram_end,
                "phone_a": a_ph,
                "phone_b": b_ph
            })
    return bigrams

def window_bigrams_for_wav(wav_path, bigrams, out_rows):
    
    info = sf.info(wav_path)
    sr = info.samplerate
    if sr != SAMPLE_RATE:
        print(f"Warning: {wav_path} samplerate {sr} != expected {SAMPLE_RATE}")
    for bigram in bigrams:
        bs = bigram["start_time"]
        be = bigram["end_time"]
        
        win_len_sec = WINDOW_SAMPLES / SAMPLE_RATE
        hop_sec = HOP_SAMPLES / SAMPLE_RATE
        w_idx = 0
        t0 = bs
        
        while t0 + win_len_sec <= be + 1e-9:
            t1 = t0 + win_len_sec
            out_rows.append({
                "wav": wav_path,
                "bigram_start": bs,
                "bigram_end": be,
                "phone_a": bigram["phone_a"],
                "phone_b": bigram["phone_b"],
                "window_index": w_idx,
                "window_start_time": t0,
                "window_end_time": t1
            })
            w_idx += 1
            t0 += hop_sec

def main():
    tg_files = find_textgrids(MFA_OUTPUT_DIR)
    if not tg_files:
        print("No TextGrid files found in", MFA_OUTPUT_DIR)
        return
    rows = []
    for tg in tqdm(tg_files, desc="TextGrids"):
        base = os.path.splitext(os.path.basename(tg))[0]
        
        wav_candidates = glob.glob(os.path.join(WAV_DIR, "**", base + "*.wav"), recursive=True)
        if not wav_candidates:
            wav_candidates = glob.glob(os.path.join(WAV_DIR, "**", base + ".wav"), recursive=True)
        if not wav_candidates:
            print("Could not find wav for", base, "skipping")
            continue
        wav = wav_candidates[0]
        try:
            bigrams = extract_bigrams_from_textgrid(tg)
        except Exception as e:
            print("Error reading TextGrid", tg, e)
            continue
        if not bigrams:
            continue
        window_bigrams_for_wav(wav, bigrams, rows)
    df = pd.DataFrame(rows)
    if df.empty:
        print("No windows extracted.")
    else:
        df.to_csv(OUT_CSV, index=False)
        print("Saved bigram windows to", OUT_CSV)

if __name__ == "__main__":
    main()
