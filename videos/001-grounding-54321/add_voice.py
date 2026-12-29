"""Adds a spoken voiceover to a finished video, lowering the music under speech.
Needs kokoro-onnx + ffmpeg. Usage: add_voice.py IN.mp4 OUT.mp4 VOICE MODEL_DIR [LINES.json]"""
import json, subprocess, sys, tempfile
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
# start second, latest end second, spoken line
LINES = [
 (0.5, 6, "Feeling anxious? Try this with me."),
 (6.6, 16, "Look around, and name five things you can see."),
 (16.6, 25, "Now, notice four things you can feel."),
 (25.6, 33, "Listen for three things you can hear."),
 (33.6, 41, "Find two things you can smell."),
 (41.6, 49, "And notice one thing you can taste."),
 (49.4, 54, "Now, take a slow breath."),
 (54.2, 59.6, "Struggling? You don't have to face it alone. Talk to someone you trust, or a professional."),
]
src, dst, voice, models = sys.argv[1:5]
if len(sys.argv) > 5: LINES = json.load(open(sys.argv[5]))
k = Kokoro(f"{models}/kokoro.onnx", f"{models}/voices.bin")
track = np.zeros(60 * 24000, np.float32)
for start, end, text in LINES:
    speed = 0.88
    while True:
        a, sr = k.create(text, voice=voice, speed=speed, lang="en-gb")
        if start + len(a) / sr <= end or speed > 1.2: break
        speed += 0.06
    print(f"{start:5.1f}-{start + len(a) / sr:5.1f} (limit {end}) speed {speed:.2f} {text}")
    assert start + len(a) / sr <= end, "line too long"
    s = int(start * sr); track[s:s + len(a)] += a
with tempfile.TemporaryDirectory() as d:
    sf.write(f"{d}/v.wav", track, 24000)
    fc = ("[1:a]aresample=44100,loudnorm=I=-16:TP=-2,aresample=44100,aformat=channel_layouts=stereo,asplit[v][k];"
          "[0:a]volume=0.5[m];[m][k]sidechaincompress=threshold=0.03:ratio=5:attack=80:release=900[md];"
          "[v][md]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.84:level=0[a]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", f"{d}/v.wav", "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-t", "60", "-movflags", "+faststart", dst], check=True)
