import glob, subprocess, os

for f in glob.glob(r".\\data\\Testaudio\\*.wav"):
    # whisper CLI: outputs .txt by default in same dir
    cmd = ["whisper", f, "--model", "small", "--task", "transcribe", "--output_format", "txt", "--language", "en"]
    print("Running:", cmd)
    subprocess.run(cmd)
