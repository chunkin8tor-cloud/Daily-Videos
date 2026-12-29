"""Renders the 60s vertical "5-4-3-2-1" grounding video. Needs numpy, Pillow, ffmpeg.
Usage: python3 make_video.py OUTPUT.mp4"""
import math, os, subprocess, sys, tempfile, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR = 1080, 1920, 30, 60
LW, LH = W // 4, H // 4                      # backgrounds are drawn small, then upscaled
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-%s.otf"
# start, end, number of lights, text lines (text, size, weight), top colour, bottom colour
SCENES = [
 (0, 6, 0, [("Feeling anxious?", 112, "Bold"), ("Try this with me.", 76, "Medium")], (38, 48, 96), (150, 110, 150)),
 (6, 16, 5, [("Name 5 things", 100, "Bold"), ("you can see", 84, "Medium")], (24, 66, 110), (96, 160, 180)),
 (16, 25, 4, [("Notice 4 things", 100, "Bold"), ("you can feel", 84, "Medium")], (22, 80, 84), (120, 170, 140)),
 (25, 33, 3, [("Listen for 3 things", 98, "Bold"), ("you can hear", 84, "Medium")], (52, 50, 110), (130, 130, 190)),
 (33, 41, 2, [("Find 2 things", 100, "Bold"), ("you can smell", 84, "Medium")], (84, 50, 100), (200, 130, 150)),
 (41, 49, 1, [("Notice 1 thing", 100, "Bold"), ("you can taste", 84, "Medium")], (110, 58, 76), (220, 155, 120)),
 (49, 54, 0, [("Take a slow breath", 100, "Bold")], (30, 60, 100), (130, 150, 180)),
 (54, 60, 0, [("Struggling?", 104, "Bold"), ("You don't have to", 72, "Medium"), ("face it alone.", 72, "Medium"),
              ("Talk to someone you trust", 64, "SemiBold"), ("or a professional.", 64, "SemiBold")], (30, 60, 100), (170, 140, 160)),
]
yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
rng = np.random.default_rng(7)
MOTES = rng.random((26, 5))
NOISE = rng.integers(0, 4, (H, W, 1), dtype=np.uint8)
ease = lambda x: (lambda c: c * c * (3 - 2 * c))(min(1, max(0, x)))

def glow(img, x, y, r, col, a):
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    m = (a * np.exp(-d2 / (r * r)))[..., None]
    img += (np.array(col, np.float32) - img) * m

def text_layer(i):
    _, _, n, lines, _, _ = SCENES[i]
    im = Image.new("RGBA", (W, H), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    if n:
        d.text((W / 2, 720), str(n), font=ImageFont.truetype(FONT % "Bold", 380), fill="white", anchor="mm")
        y = 1190
    else:
        y = 1130 if i == 6 else 700 if i == 7 else 780
    for k, (t, s, w) in enumerate(lines):
        if i == 7 and k in (1, 3): y += 50
        d.text((W / 2, y), t, font=ImageFont.truetype(FONT % w, s), fill="white", anchor="mm"); y += int(s * 1.4)
    a = np.asarray(im)[..., 3:].astype(np.float32) / 255
    rows = np.where(a.any((1, 2)))[0]
    return rows[0] - 8, a[rows[0] - 8:rows[-1] + 9]  # padding keeps the shadow from wrapping

def frame(t, layers):
    i = next(k for k, s in enumerate(SCENES) if s[0] <= t < s[1])
    s0, s1, n, _, top, bot = SCENES[i]
    top, bot = np.array(top, np.float32), np.array(bot, np.float32)
    if i:                                     # ease colours across from the previous scene
        k = ease((t - s0) / 1.5)
        top = np.array(SCENES[i-1][4]) * (1 - k) + top * k
        bot = np.array(SCENES[i-1][5]) * (1 - k) + bot * k
    g = (yy / LH + 0.05 * np.sin(xx / 60 + t * 0.4))[..., None].clip(0, 1)
    img = (top * (1 - g) + bot * g).astype(np.float32)
    for m in MOTES:
        x = (m[0] * LW + 10 * math.sin(t * 0.3 + m[2] * 6)) % LW
        y = (m[1] * (LH + 40) - t * (2 + 5 * m[3])) % (LH + 40) - 20
        glow(img, x, y, 2 + 9 * m[4], (255, 240, 220), 0.10 + 0.12 * m[2])
    for h, (base, amp, f, sp) in enumerate([(395, 14, 48, .10), (420, 11, 34, .18), (446, 9, 26, .28)]):
        edge = base + amp * np.sin(xx / f + t * sp + h * 2) + amp * .5 * np.sin(xx / (f * .43) - t * sp)
        img += (top * (0.75 - 0.18 * h) - img) * ((yy - edge) / 2 + .5).clip(0, 1)[..., None] * 0.75
    cx, cy = LW / 2, 180
    if n:
        glow(img, cx, cy, 62, (255, 245, 225), 0.22 + 0.05 * math.sin(t * 1.3))
        for k in range(n):                    # lights appear one at a time
            a = ease((t - s0 - 0.8 - k * 0.8) / 0.8) * ease((s1 - t) / 0.5)
            th = -math.pi / 2 + 2 * math.pi * k / n + 0.06 * math.sin(t * .6)
            x, y = cx + 92 * math.cos(th), cy + 92 * math.sin(th)
            glow(img, x, y, 17, (255, 215, 150), 0.6 * a); glow(img, x, y, 6.5, (255, 252, 240), a)
    elif i == 6:                              # breathing circle: in, then out
        u = (t - s0) / (s1 - s0); r = 34 + 40 * math.sin(math.pi * u) ** 2
        glow(img, cx, cy, r * 1.4, (255, 235, 210), 0.45 * ease((t - s0) / .6) * ease((s1 - t) / .6))
        d = np.hypot(xx - cx, yy - cy)
        m = ((r - d) / 1.5 + .5).clip(0, 1)[..., None] * 0.4 * ease((t - s0) / .6) * ease((s1 - t) / .6)
        img += (np.array((255, 246, 230), np.float32) - img) * m
    big = np.asarray(Image.fromarray(img.clip(0, 252).astype(np.uint8)).resize((W, H), Image.BICUBIC))
    big = big + np.minimum(NOISE, 255 - big)
    a = (1.0 if i == 0 else ease((t - s0) / 0.6)) * ease((s1 - t) / 0.5 if i < 7 else 1)
    y0, m = layers[i]; reg = big[y0:y0 + len(m)].astype(np.float32)
    sh = np.roll(m, (4, 3), (0, 1)) * a * 0.3  # soft drop shadow for legibility
    reg *= 1 - sh; reg += (255 - reg) * m * a
    big[y0:y0 + len(m)] = reg.astype(np.uint8)
    if t > DUR - 0.8: big = (big * max(0, (DUR - t) / 0.8)).astype(np.uint8)
    return big

def chunk(job):
    a, b, path = job; layers = [text_layer(i) for i in range(len(SCENES))]
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in range(a, b): p.stdin.write(frame(f / FPS, layers).tobytes())
    p.stdin.close(); assert p.wait() == 0
    return path

def music(path, sr=44100):
    N = sr * DUR; out = np.zeros((N, 2)); r = np.random.default_rng(3)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    chords = [(48, 55, 64, 71), (45, 52, 60, 67), (41, 48, 57, 64), (43, 50, 59, 62)]  # Cmaj7 Am7 Fmaj7 G
    def add(start, sig, pan):
        s = int(start * sr); e = min(N, s + len(sig))
        if e > s: out[s:e] += sig[:e - s, None] * np.array([1 - pan, pan])
    for c in range(8):
        T = np.arange(int(10 * sr)) / sr; env = np.clip(T / 2.5, 0, 1) * np.clip((10 - T) / 2.5, 0, 1)
        for k, m in enumerate(chords[c % 4]):
            for det in (-.15, .15):
                f = hz(m) + det
                add(c * 7.5, env * .05 * (np.sin(2*np.pi*f*T) + .3*np.sin(4*np.pi*f*T) + .1*np.sin(6*np.pi*f*T)), .35 + .1 * k)
        for b in range(5):                    # sparse soft piano-like notes
            T2 = np.arange(4 * sr) / sr; f = hz(chords[c % 4][r.integers(1, 4)] + 12)
            n = np.exp(-T2 * 1.4) * np.clip(T2 / .012, 0, 1) * (np.sin(2*np.pi*f*T2) + .25*np.exp(-T2*2)*np.sin(4*np.pi*f*T2))
            add(c * 7.5 + b * 1.5, n * .09, r.uniform(.3, .7))
    L = 3 * sr; ir = r.normal(size=(L, 2)) * np.exp(-np.arange(L) / sr * 2.2)[:, None]; ir /= np.sqrt((ir ** 2).sum(0))
    n = 2 ** math.ceil(math.log2(N + L))
    out = out + .35 * np.fft.irfft(np.fft.rfft(out, n, axis=0) * np.fft.rfft(ir, n, axis=0), n, axis=0)[:N]
    t = np.arange(N) / sr; out *= (np.clip(t / 1.5, 0, 1) * np.clip((DUR - t) / 3, 0, 1))[:, None]
    out *= .7 / np.abs(out).max()
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((out * 32767).astype("<i2").tobytes())

def render(out):
    with tempfile.TemporaryDirectory() as d:
        total, step = DUR * FPS, 150
        jobs = [(a, min(total, a + step), f"{d}/{a:05d}.mp4") for a in range(0, total, step)]
        with Pool(os.cpu_count()) as p: parts = p.map(chunk, jobs, 1)
        open(f"{d}/l.txt", "w").write("".join(f"file '{x}'\n" for x in parts)); music(f"{d}/m.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{d}/l.txt", "-i", f"{d}/m.wav",
            "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "44100", "-c:a", "aac", "-b:a", "192k", "-t", str(DUR), "-movflags", "+faststart", out], check=True)

if __name__ == "__main__":
    if len(sys.argv) == 3:                    # preview: make_video.py out.png SECONDS
        Image.fromarray(frame(float(sys.argv[2]), [text_layer(i) for i in range(len(SCENES))])).save(sys.argv[1]); sys.exit()
    render(sys.argv[1])
