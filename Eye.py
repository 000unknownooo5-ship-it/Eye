#!/usr/bin/env python3
"""
ASCII EYE  --  a blood-shot, glitching, ASCII-art eye that follows your mouse.

Install & run
    pip install pygame numpy
    python ascii_eye.py              # default character size 12
    python ascii_eye.py 9            # smaller characters = more detail (slower)
    python ascii_eye.py --screenshot=eye.png   # render a few frames, save a PNG, quit

Controls
    mouse move     the eye tracks the cursor (wanders on its own when you go idle)
    left click     blink
    right click    glitch burst
    mouse wheel    dilate / constrict the pupil
    S              round pupil  <->  slit (reptile) pupil
    X              toggle the dark fissure that cuts across the eye
    G              toggle random glitch bursts
    C              toggle chromatic aberration (red / cyan split)
    V              toggle scanlines
    B              blink
    + / -          bigger / smaller characters (rebuilds the grid)
    SPACE          glitch burst
    F11            fullscreen
    ESC / Q        quit
"""

import math
import sys

import numpy as np
import pygame

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════════════
START_W, START_H = 1280, 800
DEFAULT_FONT_SIZE = 12
MIN_FONT, MAX_FONT = 6, 24
FONT_NAMES = "menlo,consolas,dejavusansmono,liberationmono,sfmono,monaco,couriernew,courier"
GUTTER_COLS = 4            # code-editor style line-number gutter on the left
FIRST_LINE_NUMBER = 7
FPS_CAP = 60
SEED = 1337
RAMP_LEVELS = 72
GLITCH_CODES = np.frombuffer(b"01#%@&$*+=<>/\\|[]{}", dtype=np.uint8)


def rgb(r, g, b):
    return np.array([r, g, b], np.float32)


PAL = {
    "sclera":        rgb(232, 176, 162),
    "sclera_shadow": rgb(92, 38, 42),
    "sclera_red":    rgb(215, 60, 62),
    "vein":          rgb(218, 20, 32),
    "vein_core":     rgb(118, 0, 12),
    "iris_pale":     rgb(240, 186, 164),
    "iris_red":      rgb(240, 26, 34),
    "iris_deep":     rgb(105, 0, 10),
    "limbus":        rgb(28, 0, 4),
    "pupil":         rgb(4, 0, 2),
    "pupil_rim":     rgb(95, 0, 12),
    "spec":          rgb(255, 245, 245),
    "lid":           rgb(6, 0, 2),
    "crease":        rgb(16, 2, 5),
    "waterline":     rgb(235, 120, 130),
    "skin_dark":     rgb(34, 4, 9),
    "skin_mid":      rgb(125, 18, 32),
    "skin_hi":       rgb(200, 62, 84),
    "glitch_pink":   rgb(255, 150, 178),
    "glitch_white":  rgb(255, 232, 238),
    "gutter_bg":     rgb(17, 15, 19),
    "gutter_fg":     rgb(84, 84, 98),
    "gutter_hi":     rgb(205, 205, 215),
    "status_bg":     rgb(40, 8, 14),
    "status_fg":     rgb(235, 160, 170),
    "badge_bg":      rgb(235, 150, 165),
    "badge_fg":      rgb(24, 4, 8),
}


# ════════════════════════════════════════════════════════════════════════════
#  MATH HELPERS
# ════════════════════════════════════════════════════════════════════════════
def smoothstep(e0, e1, x):
    """Hermite step. Works with e0 > e1 too (gives a falling edge)."""
    denom = e1 - e0
    if np.ndim(denom) == 0 and abs(float(denom)) < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp3(a, b, t):
    """Blend colour a -> b by t. a/b: (3,) or (rows, cols, 3); t: (rows, cols)."""
    return a + (b - a) * np.asarray(t, np.float32)[..., None]


def periodic_noise(n, rng, smooth=1):
    """A 1D loop of random values (for angular patterns that wrap around 360 deg)."""
    t = rng.random(n).astype(np.float32)
    for _ in range(smooth):
        t = (np.roll(t, 1) + 2.0 * t + np.roll(t, -1)) * 0.25
    return (t - t.min()) / (t.max() - t.min() + 1e-6)


def sample_periodic(table, x):
    """Linear-interpolated lookup in a periodic table; x in turns (1.0 = full loop)."""
    n = len(table)
    f = (x % 1.0) * n
    i0 = np.floor(f).astype(np.int32) % n
    i1 = (i0 + 1) % n
    fr = f - np.floor(f)
    return table[i0] * (1.0 - fr) + table[i1] * fr


class ValueNoise:
    """Tileable 2D value noise + fractal brownian motion, fully vectorised."""

    def __init__(self, seed, size=256):
        self.size = size
        self.table = np.random.default_rng(seed).random((size, size)).astype(np.float32)

    def sample(self, x, y):
        s = self.size
        xf, yf = np.floor(x), np.floor(y)
        tx, ty = x - xf, y - yf
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)
        x0 = xf.astype(np.int64) % s
        y0 = yf.astype(np.int64) % s
        x1, y1 = (x0 + 1) % s, (y0 + 1) % s
        t = self.table
        a, b, c, d = t[y0, x0], t[y0, x1], t[y1, x0], t[y1, x1]
        top = a + (b - a) * tx
        bot = c + (d - c) * tx
        return top + (bot - top) * ty

    def fbm(self, x, y, octaves=4, lacunarity=2.03, gain=0.5):
        total = np.zeros_like(x, dtype=np.float32)
        amp, norm = 0.5, 0.0
        for _ in range(octaves):
            total = total + amp * self.sample(x, y)
            norm += amp
            x = x * lacunarity + 31.7
            y = y * lacunarity + 17.9
            amp *= gain
        return total / norm


# ════════════════════════════════════════════════════════════════════════════
#  GLYPH ATLAS  (every printable char rendered once, sorted by ink density)
# ════════════════════════════════════════════════════════════════════════════
class GlyphAtlas:
    def __init__(self, size):
        path = pygame.font.match_font(FONT_NAMES)
        self.font = pygame.font.Font(path, size)      # path None -> pygame default
        chars = [chr(c) for c in range(32, 127)]
        self.cw = max(1, max(self.font.size(c)[0] for c in chars))
        self.ch = max(1, self.font.get_height())

        masks = np.zeros((len(chars), self.ch, self.cw), np.float32)
        for i, c in enumerate(chars):
            g = self.font.render(c, True, (255, 255, 255), (0, 0, 0))
            a = pygame.surfarray.array3d(g)[:, :, 0].T.astype(np.float32) / 255.0
            h, w = min(a.shape[0], self.ch), min(a.shape[1], self.cw)
            ox = (self.cw - w) // 2
            masks[i, :h, ox:ox + w] = a[:h, :w]
        self.masks = masks

        self.lookup = np.zeros(256, np.int32)
        for i, c in enumerate(chars):
            self.lookup[ord(c)] = i

        # density ramp: for evenly spaced ink levels pick the closest char
        dens = masks.mean(axis=(1, 2))
        cand = np.array([i for i, c in enumerate(chars) if c not in "_"], np.int32)
        cd = dens[cand]
        targets = np.linspace(0.0, max(float(cd.max()), 1e-6), RAMP_LEVELS)
        ramp = [int(cand[np.argmin(np.abs(cd - tv))]) for tv in targets]
        ramp[0] = 0                                     # level 0 is always a space
        self.ramp = np.array(ramp, np.int32)

    def codes(self, text):
        return self.lookup[np.frombuffer(text.encode("ascii", "replace"), np.uint8)]


# ════════════════════════════════════════════════════════════════════════════
#  EYE GEOMETRY
# ════════════════════════════════════════════════════════════════════════════
class Eye:
    """Almond eye. u = horizontal coord (/half width), v = vertical (/half height)."""

    def __init__(self, cx, cy, w, h):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h
        self.iris_r = h * 0.82

    def lids(self, u, openness):
        u = np.asarray(u, np.float32)
        ut = u + 0.10 * (1.0 - u * u)                 # upper lid peaks toward inner corner
        bt = np.clip(1.0 - ut * ut, 0.0, None)
        bb = np.clip(1.0 - u * u, 0.0, None)
        skew = -0.07 * u                              # outer corner slightly lifted
        top_open = -(bt ** 0.72) + skew
        bot_open = 0.80 * (bb ** 1.08) + skew
        closed = 0.24 * (bb ** 1.08) + skew           # where the lids meet in a blink
        o = float(np.clip(openness, 0.0, 1.1))
        top = closed + (top_open - closed) * o
        bot = closed + (bot_open - closed) * (min(1.0, o) ** 0.5)
        return top, bot


def build_vein_field(eye, fw, fh, rows, cols, cw, ch, rng):
    """Grow branching blood vessels with random walks, rasterise, average per cell."""
    surf = pygame.Surface((fw, fh))
    surf.fill((0, 0, 0))
    cx, cy, ew, eh, R = eye.cx, eye.cy, eye.w, eye.h, eye.iris_r

    def inside(x, y):
        u, v = (x - cx) / ew, (y - cy) / eh
        if abs(u) >= 0.995:
            return False
        top, bot = eye.lids(u, 1.0)
        return float(top) + 0.02 < v < float(bot) - 0.02

    def grow(x, y, ang, life, width, depth, strength):
        steer = 0.05 / (1 + depth)
        steps = 0
        while life > 0 and steps < 400:
            to_c = math.atan2(cy - y, cx - x)
            diff = (to_c - ang + math.pi) % (2 * math.pi) - math.pi
            ang += steer * diff + rng.normal(0.0, 0.30)
            step = 3.0 + rng.random() * 2.5
            nx, ny = x + math.cos(ang) * step, y + math.sin(ang) * step
            if math.hypot(nx - cx, ny - cy) < R * (0.98 + 0.1 * rng.random()):
                break
            if not inside(nx, ny):
                break
            shade = int(min(255, (110 + 55 * width) * strength))
            pygame.draw.line(surf, (shade, shade, shade), (x, y), (nx, ny),
                             max(1, int(round(width))))
            x, y = nx, ny
            life -= step
            steps += 1
            width = max(0.7, width * 0.988)
            if depth < 4 and rng.random() < 0.075:
                grow(x, y, ang + rng.choice((-1.0, 1.0)) * rng.uniform(0.45, 1.25),
                     life * rng.uniform(0.35, 0.8), width * 0.68, depth + 1, strength)

    # main vessels: enter from the lid edges, mostly from the corners
    for _ in range(36):
        side = rng.choice((-1.0, 1.0))
        u = float(np.clip(side * (1.0 - (rng.random() ** 1.7) * 0.9), -0.95, 0.95))
        top, bot = (float(a) for a in eye.lids(u, 1.0))
        if bot - top < 0.12:
            continue
        v = top + 0.05 if rng.random() < 0.55 else bot - 0.05
        x, y = cx + u * ew, cy + v * eh
        ang = math.atan2(cy - y, cx - x) + rng.normal(0.0, 0.6)
        grow(x, y, ang, rng.uniform(0.3, 0.85) * ew, rng.uniform(1.4, 3.2), 0, 1.0)

    # capillaries scattered over the white
    for _ in range(90):
        u = rng.uniform(-0.95, 0.95)
        top, bot = (float(a) for a in eye.lids(u, 1.0))
        if bot - top < 0.15:
            continue
        v = rng.uniform(top + 0.05, bot - 0.05)
        x, y = cx + u * ew, cy + v * eh
        if math.hypot(x - cx, y - cy) < R * 1.05:
            continue
        grow(x, y, rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.2) * ew, 1.0, 3, 0.7)

    a = pygame.surfarray.array3d(surf)[:, :, 0].T.astype(np.float32) / 255.0
    blk = a.reshape(rows, ch, cols, cw)
    mean, mx = blk.mean(axis=(1, 3)), blk.max(axis=(1, 3))
    return np.clip(np.clip(mean * 3.2, 0, 1) * 0.65 + mx * 0.35, 0, 1).astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
#  ANIMATION STATE  (gaze, blinking, pupil, glitches)
# ════════════════════════════════════════════════════════════════════════════
class State:
    def __init__(self):
        self.gx = self.gy = 0.0          # current gaze (-1..1)
        self.vx = self.vy = 0.0          # gaze velocity (spring)
        self.sx = self.sy = 0.0          # saccade micro-offset
        self.next_saccade = 0.0
        self.openness = 1.0
        self.blink_start = -10.0
        self.blink_dur = 0.22
        self.next_blink = 3.0
        self.pupil = 0.38
        self.pupil_base = 0.38
        self.slit = False
        self.crack = False
        self.glitch_on = True
        self.chroma_on = True
        self.scan_on = True
        self.glitch = 0.0
        self.next_glitch = 2.0
        self.flicker = 1.0
        self.bloodshot = 1.0
        self.runs = []                   # corrupted text runs [row, col, len, life, colour]
        self.mouse_speed = 0.0
        self.last_mouse = None
        self.idle = 0.0

    def blink(self, t):
        if t - self.blink_start > self.blink_dur:
            self.blink_start = t

    def update(self, dt, t, mouse, focused, eye, rows, cols, rng):
        mx, my = mouse
        # ---- mouse speed / idle ----
        if self.last_mouse is not None:
            d = math.hypot(mx - self.last_mouse[0], my - self.last_mouse[1])
            self.mouse_speed += (d / max(dt, 1e-3) - self.mouse_speed) * min(1.0, dt * 10)
            self.idle = 0.0 if d > 0.5 else self.idle + dt
        self.last_mouse = (mx, my)

        # ---- gaze target ----
        if focused and self.idle < 4.0:
            tgx = math.tanh((mx - eye.cx) / max(eye.w * 0.85, 1.0))
            tgy = math.tanh((my - eye.cy) / max(eye.h * 2.4, 1.0))
        else:                                       # idle: look around on its own
            tgx = 0.75 * math.sin(t * 0.37) * math.cos(t * 0.11)
            tgy = 0.55 * math.sin(t * 0.53 + 1.0)
        if t > self.next_saccade:                   # tiny involuntary jumps
            self.sx, self.sy = rng.normal(0, 0.025), rng.normal(0, 0.03)
            self.next_saccade = t + rng.uniform(0.25, 1.1)

        # spring with slight overshoot = organic eye motion
        k, damp = 260.0, 26.0
        self.vx += ((tgx + self.sx - self.gx) * k - self.vx * damp) * dt
        self.vy += ((tgy + self.sy - self.gy) * k - self.vy * damp) * dt
        self.gx = float(np.clip(self.gx + self.vx * dt, -1.05, 1.05))
        self.gy = float(np.clip(self.gy + self.vy * dt, -1.05, 1.05))

        # ---- blinking ----
        if t > self.next_blink:
            self.blink_start = t
            double = rng.random() < 0.2
            self.next_blink = t + (0.35 if double else rng.uniform(2.5, 7.0))
        p = (t - self.blink_start) / self.blink_dur
        if 0.0 <= p < 1.0:
            o = 1.0 - p / 0.35 if p < 0.35 else (p - 0.35) / 0.65
            o = max(0.0, o) ** 0.6
        else:
            o = 1.0
        breath = 0.93 + 0.07 * math.sin(t * 0.8)
        startle = 0.08 * min(1.0, self.mouse_speed / 3000.0)
        self.openness = float(np.clip(o * breath + startle * o, 0.0, 1.08))

        # ---- pupil: constrict when cursor is near ("light"), dilate when startled ----
        dist = math.hypot(mx - eye.cx, my - eye.cy) / max(eye.w, 1.0)
        light = max(0.0, 1.0 - dist)
        target = (self.pupil_base * (1.0 - 0.35 * light)
                  + 0.12 * min(1.0, self.mouse_speed / 2500.0)
                  + 0.015 * math.sin(t * 3.1))          # hippus: natural pupil wobble
        self.pupil += (target - self.pupil) * min(1.0, dt * 4.0)
        self.pupil = float(np.clip(self.pupil, 0.14, 0.72))

        # ---- glitches ----
        self.glitch *= math.exp(-dt * 5.0)
        if self.glitch_on:
            if t > self.next_glitch:
                self.glitch = max(self.glitch, rng.uniform(0.35, 1.0))
                self.next_glitch = t + rng.uniform(1.2, 5.5)
            if self.mouse_speed > 3500:
                self.glitch = max(self.glitch, 0.5)
        self.flicker = 1.0 - 0.05 * rng.random() - 0.25 * self.glitch * rng.random()
        self.bloodshot = 0.9 + 0.25 * self.glitch

        # corrupted text runs in the background
        if rng.random() < 0.22 + self.glitch and rows > 2 and cols > GUTTER_COLS + 3:
            colr = PAL["glitch_pink"] if rng.random() < 0.7 else PAL["glitch_white"]
            self.runs.append([int(rng.integers(0, rows - 1)),
                              int(rng.integers(GUTTER_COLS, cols - 2)),
                              int(rng.integers(3, 26)), rng.uniform(0.08, 0.6), colr])
        for r in self.runs:
            r[3] -= dt
        self.runs = [r for r in self.runs if r[3] > 0][-40:]


# ════════════════════════════════════════════════════════════════════════════
#  SCENE  (per-cell shading -> characters -> pixels -> post effects)
# ════════════════════════════════════════════════════════════════════════════
class Scene:
    def __init__(self, cols, rows, atlas, seed):
        self.cols, self.rows, self.atlas = cols, rows, atlas
        self.cw, self.ch = atlas.cw, atlas.ch
        self.fw, self.fh = cols * self.cw, rows * self.ch
        rng = np.random.default_rng(seed)
        self.noise = ValueNoise(seed)
        self.pnoise = ValueNoise(seed + 99, size=32)     # periodic noise for the iris

        xs = (np.arange(cols, dtype=np.float32) + 0.5) * self.cw
        ys = (np.arange(rows, dtype=np.float32) + 0.5) * self.ch
        self.PX, self.PY = np.meshgrid(xs, ys)           # cell centres in pixels

        gx0 = GUTTER_COLS * self.cw
        area_w, area_h = max(self.cw * 8, self.fw - gx0), max(self.ch * 8, (rows - 1) * self.ch)
        ew = min(area_w * 0.45, area_h * 1.0)
        eh = ew * 0.44
        cx, cy = gx0 + area_w * 0.5, area_h * 0.5 + eh * 0.10
        self.eye = Eye(cx, cy, ew, eh)
        self.U = (self.PX - cx) / ew
        self.V = (self.PY - cy) / eh
        self.Q = np.sqrt(self.U ** 2 + (self.V / 1.25) ** 2)   # ~1 at the eye outline

        # static textures
        self.skin_fine = self.noise.fbm(self.PX * 0.07 + 40, self.PY * 0.11 + 11, 3)
        self.crease_v = self.eye.lids(self.U, 1.0)[0] * 1.42 - 0.10
        rad = np.sqrt(((self.PX - cx) / max(self.fw * 0.55, 1.0)) ** 2 +
                      ((self.PY - cy) / max(self.fh * 0.60, 1.0)) ** 2)
        self.vignette = 1.0 - 0.45 * smoothstep(0.7, 1.4, rad)

        veins = build_vein_field(self.eye, self.fw, self.fh, rows, cols,
                                 self.cw, self.ch, rng)
        dc = np.hypot(self.PX - cx, self.PY - cy)
        self.veins = veins * smoothstep(self.eye.iris_r * 0.85, self.eye.iris_r * 1.08, dc)

        # angular pattern tables
        self.t_iris1 = periodic_noise(64, rng, 1)
        self.t_iris2 = periodic_noise(22, rng, 1)
        self.t_fine = periodic_noise(180, rng, 0)
        self.t_pupil = periodic_noise(24, rng, 2)
        self.t_lash = periodic_noise(30, rng, 1)
        self.t_lash_fine = periodic_noise(110, rng, 0)

        # line-number gutter
        self.gutter_idx = np.zeros((rows, GUTTER_COLS), np.int32)
        for r in range(rows - 1):
            self.gutter_idx[r] = atlas.codes(f"{FIRST_LINE_NUMBER + r:>{GUTTER_COLS - 1}} ")

    # ---------------------------------------------------------------- cells
    def render_cells(self, t, st, rng):
        e = self.eye
        U, V, PX, PY = self.U, self.V, self.PX, self.PY
        shape = U.shape

        # ── skin / background ──
        drift = t * 0.6
        n1 = self.noise.fbm(PX * 0.009 + drift, PY * 0.016 - drift * 0.3, 4)
        sk = 0.65 * n1 + 0.35 * self.skin_fine
        col = lerp3(PAL["skin_dark"], PAL["skin_mid"], smoothstep(0.38, 0.72, sk))
        col = lerp3(col, PAL["skin_hi"], smoothstep(0.66, 0.86, sk) * 0.7)
        wrinkles = 0.5 + 0.5 * np.sin(self.Q * 26.0 + n1 * 7.0)
        col *= (0.70 + 0.40 * wrinkles)[..., None]
        col *= (1.0 - 0.55 * smoothstep(1.55, 1.0, self.Q))[..., None]   # socket shadow

        # pink / white glitch patches drifting through the skin
        gp = self.noise.fbm(PX * 0.018 + 500.0, PY * 0.045 + t * 0.35, 3)
        gmask = smoothstep(0.60, 0.68, gp) * smoothstep(1.05, 1.35, self.Q)
        sparkle = (rng.random(shape) < 0.75).astype(np.float32)
        gcol = lerp3(PAL["glitch_pink"], PAL["glitch_white"], rng.random(shape))
        col = lerp3(col, gcol, gmask * sparkle * 0.85)

        # eyelid crease
        crease = np.exp(-((V - self.crease_v) / 0.07) ** 2) * smoothstep(0.95, 0.6, np.abs(U))
        col = lerp3(col, PAL["crease"], crease * 0.7)

        # ── eye opening ──
        top, bot = e.lids(U, st.openness)
        sd = np.minimum(V - top, bot - V)          # >0 inside the opening
        inside = smoothstep(-0.015, 0.02, sd)
        lidshadow = smoothstep(0.0, 0.42, sd)

        # sclera
        sphere = np.clip(1.0 - 0.42 * U * U - 0.22 * V * V, 0.0, 1.0)
        scl = lerp3(PAL["sclera_shadow"], PAL["sclera"],
                    np.clip(0.15 + 0.85 * lidshadow * sphere, 0.0, 1.0))
        scl = lerp3(scl, PAL["sclera_red"],
                    np.clip(smoothstep(0.45, 1.0, np.abs(U)) * 0.7 + 0.18 * st.bloodshot, 0, 1))
        pulse = 0.82 + 0.18 * math.sin(t * 2.4) ** 2     # vessels throb
        vf = np.clip(self.veins * 1.5 * pulse * st.bloodshot, 0.0, 1.0)
        scl = lerp3(scl, PAL["vein"], vf)
        scl = lerp3(scl, PAL["vein_core"], smoothstep(0.65, 1.0, vf) * 0.6)
        scl *= (0.88 + 0.24 * self.skin_fine)[..., None]

        # iris (foreshortened as the eye turns)
        R = e.iris_r
        icx = e.cx + st.gx * e.w * 0.50
        icy = e.cy + st.gy * e.h * 0.40
        fx, fy = 1.0 - 0.30 * abs(st.gx), 1.0 - 0.20 * abs(st.gy)
        dx, dy = (PX - icx) / (R * fx), (PY - icy) / (R * fy)
        r = np.sqrt(dx * dx + dy * dy)
        ang = (np.arctan2(dy, dx) / (2.0 * math.pi)) % 1.0
        p = st.pupil
        if st.slit:
            pd = np.sqrt((dx / (p * 0.42)) ** 2 + (dy / 0.93) ** 2)
            rr = np.clip((r - p * 0.3) / max(1.0 - p * 0.3, 1e-4), 0.0, 1.0)
        else:
            jag = 1.0 + 0.06 * (sample_periodic(self.t_pupil, ang) - 0.5)
            pd = r / (p * jag)
            rr = np.clip((r - p) / max(1.0 - p, 1e-4), 0.0, 1.0)

        a1 = sample_periodic(self.t_iris1, ang)
        a2 = sample_periodic(self.t_iris2, ang + 0.03 * np.sin(rr * 6.0))
        af = sample_periodic(self.t_fine, ang)
        n = 0.5 * a1 + 0.32 * a2 + 0.18 * af
        streak = smoothstep(0.30 + 0.24 * rr, 0.46 + 0.24 * rr, n)   # sunburst
        ic = lerp3(PAL["iris_pale"], PAL["iris_red"], streak)
        collarette = np.exp(-((rr - 0.16) / 0.10) ** 2)
        ic = lerp3(ic, PAL["iris_red"], collarette * 0.75)
        ic = lerp3(ic, PAL["iris_deep"], smoothstep(0.22, 0.0, rr) * 0.65)
        crypt = self.pnoise.sample(ang * 32.0, rr * 5.0 + 3.0)
        ic *= (0.80 + 0.22 * af + 0.18 * (crypt - 0.5))[..., None]
        ic = lerp3(ic, PAL["limbus"], smoothstep(0.80, 1.0, r))       # dark outer ring
        ic *= (0.35 + 0.65 * lidshadow)[..., None]
        iris_m = smoothstep(1.03, 0.98, r)
        eye_col = lerp3(scl, ic, iris_m)

        # pupil
        rim = np.exp(-((pd - 1.05) / 0.12) ** 2) * iris_m
        eye_col = lerp3(eye_col, PAL["pupil_rim"], rim * 0.5)
        eye_col = lerp3(eye_col, PAL["pupil"], smoothstep(1.0, 0.86, pd))

        # wet highlight
        hx = (PX - (icx - 0.36 * R * fx)) / (0.16 * R)
        hy = (PY - (icy - 0.40 * R * fy)) / (0.11 * R)
        spec = smoothstep(1.0, 0.3, np.sqrt(hx * hx + hy * hy)) * lidshadow
        eye_col = lerp3(eye_col, PAL["spec"], spec * 0.75)

        # waterline on the lower lid
        water = np.exp(-((bot - V) / 0.05) ** 2) * (V > 0)
        eye_col = lerp3(eye_col, PAL["waterline"], water * 0.35)

        # dark fissure across the eye
        if st.crack:
            xc = e.cx + e.w * (0.04 - 0.10 * V - 0.05 * V * V) + 3.0 * np.sin(V * 9.0)
            crack = smoothstep(self.cw * 1.2, self.cw * 0.35, np.abs(PX - xc))
            eye_col = lerp3(eye_col, PAL["lid"], crack * 0.92)

        col = lerp3(col, eye_col, inside)

        # ── lid outline + lashes ──
        thick = (self.ch * 1.15) / e.h
        corner = smoothstep(1.12, 1.0, np.abs(U))
        outline = smoothstep(-thick, -thick * 0.3, sd) * (1.0 - inside) * corner
        col = lerp3(col, PAL["lid"], outline)
        above = top - V
        lash_len = ((0.04 + 0.30 * sample_periodic(self.t_lash, (U + 1) * 0.5) ** 3)
                    * np.clip(1.0 - U * U, 0.0, 1.0))
        strand = sample_periodic(self.t_lash_fine, (U + 1) * 0.5) > 0.45
        lash = (above > 0) & (above < thick + lash_len) & (np.abs(U) < 0.95) & strand
        col = lerp3(col, PAL["lid"], lash * 0.85)

        # ── global light: rolling scan bar, vignette, flicker ──
        bar_y = (t * 140.0) % max(self.fh * 1.6, 1.0)
        band = np.exp(-((PY - bar_y) / (self.ch * 2.5)) ** 2)
        col *= (self.vignette * (1.0 + 0.22 * band) * st.flicker)[..., None]

        # ── brightness -> character ──
        L = (col @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
        L = np.clip(L * 1.25, 0.0, 1.0) ** 0.8
        dither = (rng.random(shape).astype(np.float32) - 0.5) * 0.09
        lvl = np.clip(np.rint((L + dither) * (RAMP_LEVELS - 1)), 0, RAMP_LEVELS - 1)
        idx = self.atlas.ramp[lvl.astype(np.int32)]
        fg = np.clip(col * 1.45 + 8.0, 0.0, 255.0).astype(np.float32)
        bg = (col * 0.24).astype(np.float32)                       # faint glow behind glyphs

        # ── character-level corruption ──
        max_r = max(1, self.rows - 1)
        for row, c0, ln, _, colr in st.runs:
            c1 = min(self.cols, c0 + ln)
            if 0 <= row < max_r and c0 < c1:
                idx[row, c0:c1] = self.atlas.lookup[rng.choice(GLITCH_CODES, c1 - c0)]
                fg[row, c0:c1] = colr
        if st.glitch > 0.3 and max_r > 2 and self.cols > GUTTER_COLS + 6:
            for _ in range(int(st.glitch * 4)):
                r0 = int(rng.integers(0, max_r))
                c0 = int(rng.integers(GUTTER_COLS, self.cols - 4))
                sl = (slice(r0, min(max_r, r0 + int(rng.integers(1, 4)))),
                      slice(c0, min(self.cols, c0 + int(rng.integers(4, 30)))))
                idx[sl] = self.atlas.lookup[rng.choice(GLITCH_CODES, idx[sl].shape)]
                fg[sl] = PAL["glitch_pink"] if rng.random() < 0.6 else PAL["glitch_white"]
            for _ in range(int(st.glitch * 3)):                     # row tears
                r0 = int(rng.integers(0, max_r))
                h = int(rng.integers(1, min(5, max_r - r0 + 1)))
                k = int(rng.integers(-12, 13))
                for arr in (idx, fg, bg):
                    arr[r0:r0 + h, GUTTER_COLS:] = np.roll(arr[r0:r0 + h, GUTTER_COLS:], k, axis=1)
        return idx, fg, bg

    # ------------------------------------------------------------- overlays
    def overlays(self, idx, fg, bg, st, mouse, fps):
        g = min(GUTTER_COLS, self.cols)
        idx[:, :g] = self.gutter_idx[:, :g]
        fg[:, :g] = PAL["gutter_fg"]
        bg[:, :g] = PAL["gutter_bg"]
        mr = int(mouse[1] // self.ch)
        mc = int(mouse[0] // self.cw)
        if 0 <= mr < self.rows - 1:                                  # current line
            fg[mr, :g] = PAL["gutter_hi"]
            bg[mr, :g] = PAL["gutter_bg"] * 1.8

        r = self.rows - 1
        badge = " EYE.PY "
        txt = (f"{badge} -- VISUAL --  Ln {FIRST_LINE_NUMBER + max(0, mr)}, Col {max(1, mc - g + 1)}"
               f"   gaze {st.gx:+.2f} {st.gy:+.2f}   pupil {st.pupil:.2f}"
               f" {'SLIT' if st.slit else 'ROUND'}   glitch {st.glitch:.2f}   {fps:4.0f} fps"
               f"   [S]lit [X]crack [G]litch [C]hroma [V]scan [B]link [+/-]size [Space]burst")
        txt = txt[:self.cols].ljust(self.cols)
        idx[r] = self.atlas.codes(txt)
        fg[r] = PAL["status_fg"]
        bg[r] = PAL["status_bg"]
        b = min(len(badge), self.cols)
        fg[r, :b] = PAL["badge_fg"]
        bg[r, :b] = PAL["badge_bg"]

    # -------------------------------------------------------------- compose
    def compose(self, idx, fg, bg):
        m = self.atlas.masks[idx][..., None]                         # (r, c, ch, cw, 1)
        out = bg[:, :, None, None, :] + (fg - bg)[:, :, None, None, :] * m
        out = out.transpose(0, 2, 1, 3, 4).reshape(self.fh, self.fw, 3)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ----------------------------------------------------------------- post
    def post(self, frame, st, rng):
        x0 = min(GUTTER_COLS * self.cw, frame.shape[1])
        y1 = max(1, (self.rows - 1) * self.ch)
        view = frame[:y1, x0:]
        W = view.shape[1]
        if W <= 0:
            return frame
        if st.chroma_on:                                             # red / cyan split
            ca = 2 + int(st.glitch * 9)
            view[..., 0] = np.roll(view[..., 0], -ca, axis=1)
            view[..., 2] = np.roll(view[..., 2], ca, axis=1)
        if st.glitch > 0.15:
            for _ in range(int(1 + st.glitch * 7)):                  # displaced slices
                y = int(rng.integers(0, max(1, y1 - 3)))
                h = int(rng.integers(2, max(3, int(self.ch * 2.5))))
                off = int(rng.normal(0, 50 * st.glitch))
                seg = view[y:y + h]
                if seg.size > 0:
                    seg[:] = np.roll(seg, off, axis=1)
                    if rng.random() < 0.4:
                        seg[..., 0] = np.roll(seg[..., 0], off // 2 + 6, axis=1)
            if rng.random() < st.glitch * 0.6 and W > 25 and y1 > 10:  # copied block
                bw = int(rng.integers(20, max(21, W // 4)))
                bh = int(rng.integers(6, max(7, y1 // 8)))
                sx, sy = int(rng.integers(0, W - bw)), int(rng.integers(0, y1 - bh))
                dx, dy = int(rng.integers(0, W - bw)), int(rng.integers(0, y1 - bh))
                view[dy:dy + bh, dx:dx + bw] = view[sy:sy + bh, sx:sx + bw].copy()
        if st.scan_on:
            view[1::2] = (view[1::2].astype(np.uint16) * 190 >> 8).astype(np.uint8)
        return frame

    def render_frame(self, t, st, rng, mouse, fps):
        idx, fg, bg = self.render_cells(t, st, rng)
        self.overlays(idx, fg, bg, st, mouse, fps)
        return self.post(self.compose(idx, fg, bg), st, rng)


# ════════════════════════════════════════════════════════════════════════════
#  APP
# ════════════════════════════════════════════════════════════════════════════
class App:
    def __init__(self, font_size):
        pygame.init()
        pygame.display.set_caption("ASCII EYE")
        self.font_size = font_size
        self.fullscreen = False
        self.screen = pygame.display.set_mode((START_W, START_H), pygame.RESIZABLE)
        self.rng = np.random.default_rng()
        self.st = State()
        self.clock = pygame.time.Clock()
        self.build()

    def build(self):
        w, h = self.screen.get_size()
        self.atlas = GlyphAtlas(self.font_size)
        self.cols = max(40, w // self.atlas.cw)
        self.rows = max(20, h // self.atlas.ch)
        self.scene = Scene(self.cols, self.rows, self.atlas, SEED)
        self.canvas = pygame.Surface((self.scene.fw, self.scene.fh))
        self.offset = ((w - self.scene.fw) // 2, (h - self.scene.fh) // 2)
        self.st.runs = []

    def set_font(self, size):
        size = int(np.clip(size, MIN_FONT, MAX_FONT))
        if size != self.font_size:
            self.font_size = size
            self.build()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((START_W, START_H), pygame.RESIZABLE)
        self.build()

    def handle(self, ev, t):
        st = self.st
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.VIDEORESIZE and not self.fullscreen:
            self.build()
        elif ev.type == pygame.MOUSEBUTTONDOWN:
            if ev.button == 1:
                st.blink(t)
            elif ev.button == 3:
                st.glitch = 1.2
        elif ev.type == pygame.MOUSEWHEEL:
            st.pupil_base = float(np.clip(st.pupil_base + ev.y * 0.03, 0.16, 0.68))
        elif ev.type == pygame.KEYDOWN:
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                return False
            elif k == pygame.K_s:
                st.slit = not st.slit
            elif k == pygame.K_x:
                st.crack = not st.crack
            elif k == pygame.K_g:
                st.glitch_on = not st.glitch_on
            elif k == pygame.K_c:
                st.chroma_on = not st.chroma_on
            elif k == pygame.K_v:
                st.scan_on = not st.scan_on
            elif k == pygame.K_b:
                st.blink(t)
            elif k == pygame.K_SPACE:
                st.glitch = 1.2
            elif k == pygame.K_F11:
                self.toggle_fullscreen()
            elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.set_font(self.font_size + 1)
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.set_font(self.font_size - 1)
        return True

    def run(self, screenshot=None):
        t, frame_no, running = 0.0, 0, True
        try:
            while running:
                dt = min(self.clock.tick(FPS_CAP) / 1000.0, 1.0 / 20.0)
                t += dt
                frame_no += 1
                for ev in pygame.event.get():
                    running = self.handle(ev, t) and running

                if screenshot:                              # scripted mouse for test renders
                    mouse = (self.scene.eye.cx + self.scene.eye.w * 0.6,
                             self.scene.eye.cy - self.scene.eye.h * 0.8)
                    focused = True
                else:
                    mx, my = pygame.mouse.get_pos()
                    mouse = (mx - self.offset[0], my - self.offset[1])
                    focused = bool(pygame.mouse.get_focused() and pygame.key.get_focused())

                self.st.update(dt, t, mouse, focused, self.scene.eye, self.rows, self.cols, self.rng)
                frame = self.scene.render_frame(t, self.st, self.rng, mouse, self.clock.get_fps())
                pygame.surfarray.blit_array(self.canvas, frame.swapaxes(0, 1))
                self.screen.fill((17, 15, 19))
                self.screen.blit(self.canvas, self.offset)
                pygame.display.flip()

                if screenshot and frame_no >= 45:
                    pygame.image.save(self.screen, screenshot)
                    running = False
        finally:
            pygame.quit()


def main():
    size, shot = DEFAULT_FONT_SIZE, None
    for a in sys.argv[1:]:
        if a.isdigit():
            size = int(a)
        elif a.startswith("--screenshot"):
            shot = a.split("=", 1)[1] if "=" in a else "eye.png"
    App(int(np.clip(size, MIN_FONT, MAX_FONT))).run(screenshot=shot)


if __name__ == "__main__":
    main()
