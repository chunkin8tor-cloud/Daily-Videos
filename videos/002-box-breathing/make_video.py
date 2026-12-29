"""Renders the 60s box breathing video (three 16-second rounds). Shares its look with video 001.
Usage: python3 make_video.py OUTPUT.mp4   (or: OUT.png SECONDS for a preview)"""
import math, multiprocessing, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "001-grounding-54321"))
import make_video as base
W, H, LW, LH, xx, yy, ease, glow = base.W, base.H, base.LW, base.LH, base.xx, base.yy, base.ease, base.glow

START, END, BEAT = 5, 53, 4
CX, CY, HALF = LW / 2, 185, 84                # box centre and half-width, in low-res pixels
PAL = [((24, 60, 104), (96, 160, 180)), ((44, 52, 112), (130, 135, 190)),
       ((22, 80, 84), (120, 170, 145)), ((40, 56, 98), (140, 130, 170))]
LABELS = ["Breathe in", "Hold", "Breathe out", "Hold"]

def text(lines):                              # (text, size, weight, y centre)
    im = Image.new("L", (W, H)); d = ImageDraw.Draw(im)
    for t, s, w, y in lines: d.text((W / 2, y), t, font=ImageFont.truetype(base.FONT % w, s), fill=255, anchor="mm")
    a = np.asarray(im)[..., None].astype(np.float32) / 255; r = np.where(a.any((1, 2)))[0]
    return r[0] - 8, a[r[0] - 8:r[-1] + 9]

def layers():
    L = {"intro": text([("Feeling tense?", 116, "Bold", 760), ("Breathe with me.", 78, "Medium", 890)]),
         "note": text([("Go at your own pace.", 52, "Medium", 1270), ("Skip the holds if they're uncomfortable.", 46, "Medium", 1340)]),
         "end": text([("Well done.", 116, "Bold", 660), ("If things feel heavy,", 70, "Medium", 830),
                      ("talk to someone you trust", 70, "SemiBold", 925), ("or a professional.", 70, "SemiBold", 1020)])}
    for p in LABELS: L[p] = text([(p, 80, "Bold", CY * 4 - 60)])
    for n in range(1, 5): L[n] = text([(str(n), 130, "Bold", CY * 4 + 60)])
    for r in range(3): L[f"r{r}"] = text([(f"Round {r + 1} of 3", 50, "Medium", 300)])
    return L

def put(big, layer, a):
    if a < 0.02: return
    y0, m = layer; reg = big[y0:y0 + len(m)].astype(np.float32)
    reg *= 1 - np.roll(m, (4, 3), (0, 1)) * (1 - m) * a * 0.3; reg += (255 - reg) * m * a
    big[y0:y0 + len(m)] = (reg + 0.5).astype(np.uint8)

def corner(k, f):                             # point on the box: up the left, along the top, down, back
    a = -HALF + 2 * HALF * f
    return [(-HALF, -a), (a, -HALF), (HALF, a), (-a, HALF)][k]

def frame(t, L):
    on = START <= t < END; u = (t - START) if on else 0
    k, f = int(u // BEAT) % 4, (u % BEAT) / BEAT
    now, prev = PAL[k if on else 3], PAL[(k - 1) % 4 if on and u >= BEAT else 3]
    e = ease(f * BEAT / 1.5) if on else 1
    top, bot = (np.array(prev[j], np.float32) * (1 - e) + np.array(now[j], np.float32) * e for j in (0, 1))
    g = (yy / LH + 0.05 * np.sin(xx / 60 + t * 0.4))[..., None].clip(0, 1)
    img = (top * (1 - g) + bot * g).astype(np.float32)
    for m in base.MOTES:
        glow(img, (m[0] * LW + 10 * math.sin(t * 0.3 + m[2] * 6)) % LW, (m[1] * (LH + 40) - t * (2 + 5 * m[3])) % (LH + 40) - 20,
             2 + 9 * m[4], (255, 240, 220), 0.10 + 0.12 * m[2])
    for h, (b, amp, w, sp) in enumerate([(395, 14, 48, .10), (420, 11, 34, .18), (446, 9, 26, .28)]):
        edge = b + amp * np.sin(xx / w + t * sp + h * 2) + amp * .5 * np.sin(xx / (w * .43) - t * sp)
        img += (top * (0.75 - 0.18 * h) - img) * ((yy - edge) / 2 + .5).clip(0, 1)[..., None] * 0.75
    vis = ease((t - START + .6) / .6) * ease((END - t) / .5)
    if vis > 0:
        dx, dy = xx - CX, yy - CY
        s = f * f * (3 - 2 * f)
        r = 46 + 26 * ([s, 1, 1 - s, 0][k] if on else 0)   # circle breathes with the viewer
        glow(img, CX, CY, r * 1.35, (255, 235, 210), 0.30 * vis)
        img += (np.array((255, 246, 230), np.float32) - img) * ((r - np.hypot(dx, dy)) / 1.5 + .5).clip(0, 1)[..., None] * 0.16 * vis
        ring = np.abs(np.maximum(np.abs(dx), np.abs(dy)) - HALF)
        img += (255 - img) * (1.6 - ring).clip(0, 1)[..., None] * 0.35 * vis
        if on:
            for j in range(k + 1):            # sides already travelled stay lit
                x0, y0 = corner(j, 0); x1, y1 = corner(j, f if j == k else 1)
                seg = (dx >= min(x0, x1) - 1.5) & (dx <= max(x0, x1) + 1.5) & (dy >= min(y0, y1) - 1.5) & (dy <= max(y0, y1) + 1.5)
                img += (np.array((255, 225, 165), np.float32) - img) * seg[..., None] * 0.8 * vis
            x, y = corner(k, f)
            glow(img, CX + x, CY + y, 17, (255, 215, 150), 0.7 * vis); glow(img, CX + x, CY + y, 6.5, (255, 252, 240), vis)
    big = np.asarray(Image.fromarray(img.clip(0, 252).astype(np.uint8)).resize((W, H), Image.BICUBIC))
    big = big + np.minimum(base.NOISE, 255 - big)
    if t < START: put(big, L["intro"], ease((START - .6 - t) / .5))
    elif on:
        put(big, L[LABELS[k]], ease(f * BEAT / .25) * ease((1 - f) * BEAT / .2) * vis)
        c = u % 1; put(big, L[int(u % BEAT) + 1], ease(c / .15) * ease((1 - c) / .15) * vis)
        v = u % 16; put(big, L[f"r{int(u // 16)}"], ease(v / .5) * ease((16 - v) / .4))
        if u < 16: put(big, L["note"], ease(u / .6) * ease((16 - u) / .6))
    else: put(big, L["end"], ease((t - END) / .6))
    if t > base.DUR - .8: big = (big * max(0, (base.DUR - t) / .8)).astype(np.uint8)
    return big

if __name__ == "__main__":
    if len(sys.argv) == 3: Image.fromarray(frame(float(sys.argv[2]), layers())).save(sys.argv[1]); sys.exit()
    multiprocessing.set_start_method("fork")  # workers inherit the overrides below
    base.Pool = multiprocessing.Pool
    ready = layers(); base.text_layer = lambda i: None; base.frame = lambda t, _: frame(t, ready)
    base.render(sys.argv[1])
