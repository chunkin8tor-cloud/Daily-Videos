"""Renders the 60s worry list video. Shares its look with video 001.
Usage: python3 make_video.py OUTPUT.mp4   (or: OUT.png SECONDS for a preview)"""
import math, multiprocessing, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "001-grounding-54321"))
import make_video as base
W, H, LW, LH, xx, yy, ease, glow = base.W, base.H, base.LW, base.LH, base.xx, base.yy, base.ease, base.glow
font = lambda w, s: ImageFont.truetype(base.FONT % w, s)

# start, end, text lines (text, size, weight, y centre)
SCENES = [
 (0, 5.5, [("Can't sleep?", 122, "Bold", 900), ("Try a worry list.", 80, "Medium", 1030)]),
 (5.5, 15, [("1. Write it down", 96, "Bold", 330), ("Whatever's on your mind", 60, "Medium", 440)]),
 (15, 25, [("2. Add a small step", 96, "Bold", 330), ("Something you could do tomorrow", 60, "Medium", 440)]),
 (25, 34, [("3. Let the rest wait", 96, "Bold", 330), ("Can't change it? Not tonight.", 60, "Medium", 440)]),
 (34, 42, [("4. Put it away", 96, "Bold", 330), ("It will keep until morning", 60, "Medium", 440)]),
 (42, 51, [("Now, rest", 110, "Bold", 1060), ("Drop your shoulders. Breathe slowly.", 58, "Medium", 1175)]),
 (51, 60, [("Worry or poor sleep", 84, "Bold", 830), ("keeps getting to you?", 84, "Bold", 930),
           ("Talk to someone you trust", 66, "SemiBold", 1070), ("or a professional.", 66, "SemiBold", 1160)]),
]
CW, CH, CY = 820, 640, 900                    # paper size and centre height
INK, BLUE, SOFT = (52, 56, 84), (44, 98, 150), (140, 92, 130)
# x, y, text, size, weight, colour, time the writing starts
NOTES = [
 (90, 130, "Reply to that email", 50, "SemiBold", INK, 7.0), (90, 310, "The car needs fixing", 50, "SemiBold", INK, 9.0),
 (90, 490, "What people think of me", 50, "SemiBold", INK, 11.0),
 (130, 200, "\u2192 Two lines, after breakfast", 42, "Medium", BLUE, 17.0), (130, 380, "\u2192 Ring the garage at lunch", 42, "Medium", BLUE, 20.0),
 (130, 560, "\u2192 Not tonight", 42, "Medium", SOFT, 28.0)]

def text(lines):
    im = Image.new("L", (W, H)); d = ImageDraw.Draw(im)
    for t, s, w, y in lines: d.text((W / 2, y), t, font=font(w, s), fill=255, anchor="mm")
    a = np.asarray(im)[..., None].astype(np.float32) / 255; r = np.where(a.any((1, 2)))[0]
    return r[0] - 8, a[r[0] - 8:r[-1] + 9]

def layers():
    paper = Image.new("RGB", (CW, CH), (250, 243, 226)); d = ImageDraw.Draw(paper)
    for y in (240, 420, 600): d.line((60, y, CW - 60, y), fill=(226, 214, 192), width=3)
    notes = []
    for x, y, t, s, w, c, at in NOTES:
        m = Image.new("L", (CW, 90)); ImageDraw.Draw(m).text((x, 45), t, font=font(w, s), fill=255, anchor="lm")
        assert m.getbbox()[2] < CW - 30, t
        notes.append((y - 45, m, c, at))
    return [text(s[2]) for s in SCENES], paper, notes

def put(big, layer, a):
    if a < 0.02: return
    y0, m = layer; reg = big[y0:y0 + len(m)].astype(np.float32)
    reg *= 1 - np.roll(m, (4, 3), (0, 1)) * (1 - m) * a * 0.3; reg += (255 - reg) * m * a
    big[y0:y0 + len(m)] = (reg + 0.5).astype(np.uint8)

def moon(img, x, y, r, a):
    glow(img, x, y, r * 2.1, (225, 225, 255), 0.35 * a)
    m = ((r - np.hypot(xx - x, yy - y)) / 1.5 + .5).clip(0, 1)
    cut = ((r * .92 - np.hypot(xx - x - r * .5, yy - y + r * .22)) / 1.5 + .5).clip(0, 1)
    img += (np.array((255, 246, 222), np.float32) - img) * (m * (1 - cut))[..., None] * 0.95 * a

def frame(t, L):
    texts, paper, notes = L
    i = next(k for k, s in enumerate(SCENES) if s[0] <= t < s[1]); s0, s1, _ = SCENES[i]
    k = ease(t / 45)                          # the night slowly deepens
    top = np.array((26, 32, 78), np.float32) * (1 - k) + np.array((14, 20, 52), np.float32) * k
    bot = np.array((104, 92, 150), np.float32) * (1 - k) + np.array((56, 68, 118), np.float32) * k
    g = (yy / LH + 0.05 * np.sin(xx / 60 + t * 0.3))[..., None].clip(0, 1)
    img = (top * (1 - g) + bot * g).astype(np.float32)
    for n, m in enumerate(np.concatenate([base.MOTES, base.MOTES[:, ::-1]])):   # twinkling stars
        glow(img, m[0] * LW, m[1] * 380, 1 + 1.4 * m[4], (255, 250, 235), 0.45 + 0.3 * math.sin(t * (.5 + m[3]) + n))
    a_in = 1 if i == 0 else ease((t - s0) / .7); a = a_in * (ease((s1 - t) / .5) if i < 6 else 1)
    if i == 0: moon(img, LW / 2, 150, 42, ease((s1 - t) / .6))
    if i == 5: moon(img, LW / 2, 158, 46 + 5 * math.sin((t - s0) * 2 * math.pi / 8 - math.pi / 2), a_in)
    if i == 6: q = ease((t - s0) / 1.5); moon(img, LW / 2, 158 - 38 * q, 46 - 14 * q, 1)
    for h, (b, amp, w, sp) in enumerate([(395, 14, 48, .05), (420, 11, 34, .09), (446, 9, 26, .14)]):
        edge = b + amp * np.sin(xx / w + t * sp + h * 2) + amp * .5 * np.sin(xx / (w * .43) - t * sp)
        img += (top * (0.8 - 0.2 * h) - img) * ((yy - edge) / 2 + .5).clip(0, 1)[..., None] * 0.8
    big = np.asarray(Image.fromarray(img.clip(0, 252).astype(np.uint8)).resize((W, H), Image.BICUBIC))
    big = big + np.minimum(base.NOISE, 255 - big)
    if 5.5 <= t < 42:
        p = paper.copy()
        for y, m, c, at in notes:             # each note is written in from left to right
            w = int(CW * min(1, max(0, (t - at) / 1.6)))
            if w: mm = m.crop((0, 0, w, 90)); p.paste(Image.new("RGB", mm.size, c), (0, y), mm)
        f1, f2, gone = ease((t - 36) / 1.2), ease((t - 37.6) / 1.2), ease((t - 39.4) / 1.8)
        h = CH * (1 - .5 * f1) * (1 - .5 * f2); ap = ease((t - 5.5) / .8) * (1 - gone)
        if f1 > 0:                            # folding: the lower half swings up over the upper half
            blank = Image.new("RGB", (CW, CH), (240, 231, 211))
            p = Image.blend(p, blank, ease((t - 36.3) / .8))
        p = p.resize((CW, max(2, int(h)))); y = int(CY - h / 2 + 260 * gone + 24 * (1 - ease((t - 5.5) / .8)))
        mask = Image.new("L", p.size); ImageDraw.Draw(mask).rounded_rectangle((0, 0, p.width - 1, p.height - 1), 26, fill=int(247 * ap))
        im = Image.fromarray(big); x = (W - CW) // 2
        im.paste(Image.new("RGB", p.size, (8, 10, 30)), (x + 8, y + 14), mask.point(lambda v: v // 4)); im.paste(p, (x, y), mask)
        big = np.array(im)
    put(big, texts[i], a)
    if t > base.DUR - .8: big = (big * max(0, (base.DUR - t) / .8)).astype(np.uint8)
    return big

if __name__ == "__main__":
    if len(sys.argv) == 3: Image.fromarray(frame(float(sys.argv[2]), layers())).save(sys.argv[1]); sys.exit()
    multiprocessing.set_start_method("fork")  # workers inherit the overrides below
    base.Pool = multiprocessing.Pool
    ready = layers(); base.text_layer = lambda i: None; base.frame = lambda t, _: frame(t, ready)
    base.render(sys.argv[1])
