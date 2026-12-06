"""Step 3 - the objects the engine can draw, each with the motion that fits what it is.

  animal / bird / fish   walk, fly and swim across the stage (legs swing, wings flap, tails wag)
  tree / sprout          grow from the ground, then sway; the sprout ends in a flower
  planet / earth         a sun in the middle and planets going round it on their orbits
  coin (+ bank/basket)   money circulating on a loop between two places; alone, coins fall into a pile
  tag / bars_up          prices stepping up (or down), bars growing one after another
  cloud / drop / flood   clouds drift and rain, drops fall, flood water rises over the city
  moon / star / bed / brain / clock / heart / chip / signal / book / bulb / rocket / building / sun
  v2 (objects_more.py): car / gauge / gear / sound / phone / house / trophy / magnifier / camera / food / plane /
  gem / shield / battery

Everything is built from the same parts as the generic animation (`Layer` = sprite + keyframe tracks over the
scene fraction u in [0, 1]), so the renderer is shared. Every object starts at `ctx.u0`, the moment the narrator
says its word (sync.py). No text is drawn. Colours and sizes are our own choice (assumption, not measured).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from PIL import Image

from modules.video.animation import (GREY, INK, WHITE, YELLOW, Layer, Track, _circle, _line, _rrect, fade, hold,
                                     join, make_sprite, pop, wiggle)

SKY = (80, 150, 230)
GREEN = (84, 170, 98)
BROWN = (160, 112, 70)
RED_RIBBON = (214, 70, 70)


@dataclass(frozen=True)
class Ctx:
    x: float                       # centre of the object's slot
    gy: float                      # ground line (y)
    u0: float                      # moment (fraction of the scene) at which the object appears
    accent: tuple
    accent2: tuple
    energy: float = 1.0
    slot_w: float = 300.0
    x0: float = 100.0              # the whole stage (wide objects use all of it)
    x1: float = 1180.0
    variant: str = ""
    trend: int = 1                 # +1 rising, -1 falling
    partners: tuple = ()           # x of the other objects of the scene (money flows between them)
    rain: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


# ------------------------------------------------------------------ small helpers
_CACHE: dict = {}


def spr(key: tuple, size, pivot, draw) -> Image.Image:
    if key not in _CACHE:
        _CACHE[key] = make_sprite(size, pivot, draw)
    return _CACHE[key]


def _ell(d, k, box, fill=None, outline=None, width=0):
    d.ellipse(tuple(v * k for v in box), fill=fill, outline=outline, width=int(width * k))


def _poly(d, k, pts, fill=None, outline=None):
    d.polygon([(x * k, y * k) for x, y in pts], fill=fill, outline=outline)


def _star_pts(cx, cy, r1, r2, n=5):
    return [(cx + (r1 if i % 2 == 0 else r2) * math.sin(math.pi * i / n),
             cy - (r1 if i % 2 == 0 else r2) * math.cos(math.pi * i / n)) for i in range(2 * n)]


def sample(fn, u0: float, u1: float, n: int = 16) -> tuple:
    u1 = min(1.0, max(u1, u0 + 0.04))
    return tuple((u0 + (u1 - u0) * i / n, fn(i / n)) for i in range(n + 1))


def lin(keys: tuple) -> Track:
    """Linear track through sampled keys (value before the first key = the first value)."""
    return Track(join(((0.0, keys[0][1]),), keys), ease=False)


def offset(keys: tuple, d: float) -> Track:
    return lin(tuple((u, v + d) for u, v in keys))


def periodic(u0: float, period: float, fn, spc: int = 10) -> tuple:
    """Keys of a repeating movement: fn(phase in [0, 1)) sampled `spc` times per period."""
    out, j = [], 0
    while True:
        u = u0 + j * period / spc
        if u > 1.0:
            break
        out.append((u, fn((j % spc) / spc)))
        j += 1
    return tuple(out) if len(out) > 1 else ((u0, fn(0.0)), (min(1.0, u0 + 0.05), fn(0.0)))


def _in(c: Ctx, span: float = 0.05, peak: float = 1.12) -> dict:
    return dict(alpha=Track(fade(c.u0, c.u0 + span)), scale=Track(pop(c.u0, c.u0 + 2.4 * span, peak)))


def _pulse(c: Ctx, amp: float, cycles: float, start: float = 0.15) -> Track:
    return Track(join(pop(c.u0, c.u0 + 0.12, 1.12), wiggle(1.0, amp * c.energy, cycles, c.u0 + start, 1.0, 8)))


def _scl(tr: Track, f: float) -> Track:
    """The same scale track, f times bigger (single-sprite objects drawn at a readable size)."""
    return Track(tuple((u, v * f) for u, v in tr.keys), ease=tr.ease)


def _end(u: float, length: float) -> float:
    return min(1.0, u + length)


def _rain_alpha(phase: float) -> float:
    return max(0.0, min(1.0, phase * 10, (0.92 - phase) * 12))


def _mix(a, b, t: float) -> tuple:
    """Colour a -> b by t (opaque: sprites are drawn without alpha blending, so highlights must be solid colours)."""
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _polyw(d, k, pts, fill=None, outline=INK, width=4.0):
    """Polygon with a bold, round-jointed outline (PIL's polygon outline is 1 px)."""
    P = [(x * k, y * k) for x, y in pts]
    if fill is not None:
        d.polygon(P, fill=fill)
    if outline is not None:
        d.line(P + [P[0], P[1]], fill=outline, width=int(width * k), joint="curve")


def _spline(pts, n: int = 8) -> list:
    """Catmull-Rom curve through the points (smooth folds instead of zig-zag segments)."""
    if len(pts) < 3:
        return list(pts)
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(n):
            t = j / n
            out.append(tuple(0.5 * (2 * p1[a] + (-p0[a] + p2[a]) * t + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t * t
                                    + (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t ** 3) for a in (0, 1)))
    return out + [pts[-1]]


def _curve(d, k, pts, color, width):
    pts = _spline(pts)
    d.line([(x * k, y * k) for x, y in pts], fill=color, width=int(width * k), joint="curve")
    for p in (pts[0], pts[-1]):
        _circle(d, k, p, width / 2, fill=color)


def _blob(d, k, circles, fill, outline=INK, width=4.5):
    """A rounded shape made of overlapping circles, with ONE outline around the whole shape (outline pass, then fill)."""
    for c, r in circles:
        _circle(d, k, c, r + width, fill=outline)
    for c, r in circles:
        _circle(d, k, c, r, fill=fill)


# ------------------------------------------------------------------ sky and sleep
def moon(c: Ctx) -> list[Layer]:
    body = spr(("moon",), (120, 120), (60, 60), lambda d, k: (
        _circle(d, k, (60, 60), 50, fill=(250, 240, 190), outline=INK, width=5),
        [_circle(d, k, p, r, fill=(232, 218, 160)) for p, r in (((42, 48), 9), ((76, 70), 12), ((66, 36), 6))]))
    glow = spr(("moon_glow",), (210, 210), (105, 105), lambda d, k: _circle(d, k, (105, 105), 100, fill=(255, 250, 210, 70)))
    y, xs = c.gy - 330, sample(lambda f: c.x - 70 + 140 * f, c.u0, 1.0, 12)
    pin = _in(c)
    return [Layer("moon_glow", glow, lin(xs), hold(y), scale=_scl(_pulse(c, 0.08, 3), 1.3), alpha=Track(fade(c.u0, c.u0 + 0.06)), z=3),
            Layer("moon", body, lin(xs), hold(y), scale=_scl(pin["scale"], 1.3), alpha=pin["alpha"], z=4)]


def star(c: Ctx) -> list[Layer]:
    s = spr(("star",), (60, 60), (30, 30), lambda d, k: _poly(d, k, _star_pts(30, 31, 26, 11), fill=YELLOW, outline=INK))
    out = []
    for i, (dx, dy) in enumerate(((-100, -20), (0, 40), (105, -5))):
        u = min(0.8, c.u0 + 0.05 * i)
        out.append(Layer(f"star{i}", s, hold(c.x + dx), hold(c.gy - 330 + dy),
                         alpha=Track(join(fade(u, u + 0.05), wiggle(0.8, 0.2, 3 + i, u + 0.08, 1.0, 6))),
                         scale=_scl(Track(pop(u, u + 0.12, 1.3)), 1.4), rot=Track(((0.0, 0.0), (1.0, 25.0 * (i - 1))), ease=False), z=4))
    return out


def bed(c: Ctx) -> list[Layer]:
    wood, wood_d = BROWN, _mix(BROWN, INK, 0.3)
    blanket_l = _mix(c.accent, WHITE, 0.35)

    def draw(d, k):
        _rrect(d, k, (4, 40, 22, 150), 6, fill=wood, outline=INK, width=4)                 # headboard
        _rrect(d, k, (238, 76, 256, 150), 5, fill=wood, outline=INK, width=4)              # footboard
        _rrect(d, k, (10, 92, 250, 118), 6, fill=wood, outline=INK, width=4)
        _line(d, k, (18, 110), (242, 110), wood_d, 3)
        for x in (14, 230):
            _rrect(d, k, (x, 118, x + 16, 150), 3, fill=wood, outline=INK, width=3)
        _rrect(d, k, (14, 66, 246, 96), 12, fill=WHITE, outline=INK, width=4)              # mattress
        _rrect(d, k, (100, 56, 246, 96), 14, fill=c.accent, outline=INK, width=4)          # blanket
        _curve(d, k, [(112, 66), (170, 64), (236, 66)], blanket_l, 4)                     # folded edge
        for x in (150, 196):
            _curve(d, k, [(x, 74), (x + 6, 84), (x + 2, 92)], _mix(c.accent, INK, 0.25), 2.5)
        _rrect(d, k, (22, 52, 84, 80), 12, fill=(236, 240, 250), outline=INK, width=4)     # pillow
        _curve(d, k, [(32, 60), (50, 57), (70, 60)], WHITE, 3)
        _circle(d, k, (62, 58), 16, fill=(250, 225, 200), outline=INK, width=4)            # sleeper's head
        d.arc(tuple(v * k for v in (54, 54, 62, 62)), 20, 160, fill=INK, width=int(2.5 * k))   # closed eye
        _circle(d, k, (52, 64), 3, fill=(245, 170, 160))
    z = spr(("zzz",), (40, 40), (20, 20), lambda d, k: _line(d, k, (6, 8), (32, 8), (60, 50, 130), 6) or _line(d, k, (32, 8), (6, 32), (60, 50, 130), 6)
            or _line(d, k, (6, 32), (32, 32), (60, 50, 130), 6))
    out = [Layer("bed", spr(("bed2", c.accent), (260, 150), (130, 150), draw), hold(c.x), hold(c.gy), **_in(c), z=5)]
    for i in range(3):
        u = min(0.85, c.u0 + 0.10 + 0.10 * i)
        ys = periodic(u, 0.32, lambda p, i=i: c.gy - 150 - 150 * p)
        xs = periodic(u, 0.32, lambda p: c.x - 10 + 50 * p)
        al = periodic(u, 0.32, lambda p: _rain_alpha(p))
        out.append(Layer(f"z{i}", z, lin(xs), lin(ys), alpha=lin(al), scale=hold(1.1 + 0.3 * i), z=6))
    return out


BRAIN = (246, 168, 188)
BRAIN_D = (222, 124, 152)
BRAIN_L = (253, 212, 222)


def _brain_draw(d, k):
    """A brain seen from the side (what people recognise): folded cerebrum, ridged cerebellum, brain stem."""
    lobes = [((50, 54), 32), ((82, 42), 33), ((112, 52), 30), ((124, 76), 21), ((42, 80), 24), ((80, 76), 31), ((104, 82), 22)]
    cereb, stem = ((116, 98), 16), (88, 94, 102, 124)
    _rrect(d, k, (stem[0] - 4.5, stem[1], stem[2] + 4.5, stem[3] + 4), 7, fill=INK)
    _circle(d, k, cereb[0], cereb[1] + 4.5, fill=INK)
    for c, r in lobes:
        _circle(d, k, c, r + 4.5, fill=INK)
    _rrect(d, k, stem, 5, fill=BRAIN_D)
    _circle(d, k, cereb[0], cereb[1], fill=BRAIN_D)
    for y in (102, 108):                                         # ridges of the cerebellum
        _curve(d, k, [(104, y), (116, y + 3), (130, y - 1)], INK, 2.5)
    for c, r in lobes:
        _circle(d, k, c, r, fill=BRAIN)
    d.arc(tuple(v * k for v in (82, 60, 126, 104)), 15, 125, fill=INK, width=int(4.5 * k))     # cerebrum edge over the cerebellum
    d.arc(tuple(v * k for v in (103, 55, 145, 97)), 0, 95, fill=INK, width=int(4.5 * k))
    _curve(d, k, [(32, 34), (46, 25), (62, 21)], BRAIN_L, 5)       # light from the top left
    _curve(d, k, [(26, 60), (25, 72)], BRAIN_L, 4)
    folds = [
        [(84, 12), (79, 26), (86, 38), (78, 52), (82, 64)],                      # central sulcus
        [(28, 92), (44, 85), (60, 89), (76, 81), (94, 85), (108, 77)],           # lateral fissure
        [(38, 42), (48, 49), (41, 60), (53, 67)], [(60, 26), (67, 35), (60, 46)],
        [(100, 24), (106, 36), (98, 46), (108, 57)], [(120, 40), (127, 52), (119, 62)],
        [(62, 62), (70, 71), (62, 78)], [(94, 60), (101, 69), (96, 76)], [(122, 70), (128, 80)],
        [(46, 72), (56, 76)],
    ]
    for pts in folds:
        _curve(d, k, pts, BRAIN_D, 4.2)
        _curve(d, k, pts, INK, 2.2)


def brain(c: Ctx) -> list[Layer]:
    spark = spr(("spark2",), (26, 26), (13, 13), lambda d, k: _polyw(d, k, _star_pts(13, 13, 11, 4, n=4), fill=YELLOW, width=2.5))
    out = [Layer("brain", spr(("brain2",), (160, 130), (80, 65), _brain_draw), hold(c.x), hold(c.gy - 270),
                 scale=_scl(_pulse(c, 0.07, 4), 1.35), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=5)]
    for i, (dx, dy) in enumerate(((-78, -74), (2, -96), (80, -66))):
        u = min(0.88, c.u0 + 0.10 + 0.07 * i)
        out.append(Layer(f"spark{i}", spark, hold(c.x + dx), hold(c.gy - 270 + dy), scale=Track(join(pop(u, u + 0.08, 1.4), wiggle(1.0, 0.2, 3, u + 0.1, 1.0, 6))),
                         rot=Track(((0.0, 0.0), (1.0, 45.0 * (i - 1))), ease=False), alpha=Track(fade(u, u + 0.04)), z=6))
    return out


def clock(c: Ctx) -> list[Layer]:
    def face(d, k):
        _circle(d, k, (65, 65), 60, fill=c.accent, outline=INK, width=5)              # coloured case
        _circle(d, k, (65, 65), 49, fill=WHITE, outline=INK, width=3.5)
        d.arc(tuple(v * k for v in (22, 22, 108, 108)), 200, 250, fill=(225, 232, 245), width=int(5 * k))
        for i in range(60):
            a = i * math.pi / 30
            major, hour = i % 15 == 0, i % 5 == 0
            if not hour and i % 1:
                continue
            r0 = 34 if major else 38 if hour else 43
            _line(d, k, (65 + r0 * math.sin(a), 65 - r0 * math.cos(a)), (65 + 45 * math.sin(a), 65 - 45 * math.cos(a)),
                  INK if hour else GREY, 4.5 if major else 3.5 if hour else 1.6)
        _circle(d, k, (65, 65), 6, fill=INK)
    mh = spr(("clock_min",), (14, 60), (7, 52), lambda d, k: _line(d, k, (7, 52), (7, 8), INK, 6))
    hh = spr(("clock_hour",), (14, 44), (7, 38), lambda d, k: _line(d, k, (7, 38), (7, 12), INK, 8))
    cap = spr(("clock_cap", c.accent2), (20, 20), (10, 10), lambda d, k: _circle(d, k, (10, 10), 6, fill=c.accent2, outline=INK, width=3))
    y, u1 = c.gy - 250, _end(c.u0, 0.9)
    pin = _in(c)
    S = 1.35
    return [Layer("clock", spr(("clock2", c.accent), (130, 130), (65, 65), face), hold(c.x), hold(y), scale=_scl(pin["scale"], S), alpha=pin["alpha"], z=5),
            Layer("hour", hh, hold(c.x), hold(y), scale=hold(S), rot=Track(((0.0, 0.0), (c.u0, 0.0), (u1, -90.0)), ease=False), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=6),
            Layer("minute", mh, hold(c.x), hold(y), scale=hold(S), rot=Track(((0.0, 0.0), (c.u0, 0.0), (u1, -720.0)), ease=False), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=7),
            Layer("cap", cap, hold(c.x), hold(y), scale=hold(S), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=8)]


def heart(c: Ctx) -> list[Layer]:
    def draw(d, k):
        red, red_d = (225, 70, 90), (190, 44, 68)
        _circle(d, k, (38, 38), 32, fill=INK)                                          # outline pass
        _circle(d, k, (82, 38), 32, fill=INK)
        _poly(d, k, [(8, 50), (112, 50), (60, 108)], fill=INK)
        _circle(d, k, (38, 38), 27, fill=red)
        _circle(d, k, (82, 38), 27, fill=red)
        _poly(d, k, [(14, 52), (106, 52), (60, 101)], fill=red)
        _poly(d, k, [(60, 101), (106, 52), (108, 44), (96, 66)], fill=red_d)           # shade on the lower right
        _circle(d, k, (93, 40), 10, fill=red_d)
        _circle(d, k, (88, 34), 13, fill=red)
        _curve(d, k, [(22, 44), (24, 30), (36, 22)], (252, 168, 178), 6)               # shine
        _circle(d, k, (44, 22), 3.5, fill=(252, 200, 206))
    return [Layer("heart", spr(("heart2",), (120, 110), (60, 55), draw), hold(c.x), hold(c.gy - 230),
                  scale=_scl(Track(join(pop(c.u0, c.u0 + 0.1, 1.2), wiggle(1.0, 0.13 * c.energy, 7, c.u0 + 0.12, 1.0, 8))), 1.4),
                  alpha=Track(fade(c.u0, c.u0 + 0.05)), z=5)]


# ------------------------------------------------------------------ economy
def _coin_sprite():
    def draw(d, k):
        gold, gold_d, gold_l = YELLOW, (222, 160, 34), (255, 236, 160)
        _circle(d, k, (30, 30), 27, fill=gold_d, outline=INK, width=4.5)               # rim
        _circle(d, k, (30, 30), 21, fill=gold)
        _circle(d, k, (30, 30), 15, outline=gold_d, width=2.5)
        _polyw(d, k, _star_pts(30, 31, 9, 4), fill=gold_d, outline=None)              # embossed star (no writing)
        d.arc(tuple(v * k for v in (12, 12, 48, 48)), 195, 255, fill=gold_l, width=int(3.5 * k))
    return spr(("coin2",), (60, 60), (30, 30), draw)


def coin(c: Ctx) -> list[Layer]:
    s = _coin_sprite()
    if c.partners:                                          # money circulates between this place and its partner
        a, b = c.x, c.partners[0]
        cx, rx, y, ry = (a + b) / 2, max(60.0, abs(a - b) / 2), c.gy - 120, 95
        u1 = 1.0
        out = []
        for i in range(3):
            ph = i / 3.0
            ang = lambda f, ph=ph: 2 * math.pi * (ph + 1.4 * f)
            xs = sample(lambda f: cx + rx * math.cos(ang(f)), c.u0, u1, 36)
            ys = sample(lambda f: y - ry * math.sin(ang(f)), c.u0, u1, 36)
            pin = _in(c, 0.05 + 0.03 * i)
            out.append(Layer(f"flow{i}", s, lin(xs), lin(ys), scale=_scl(pin["scale"], 1.4), alpha=pin["alpha"], z=7))
        return out
    out = []                                                # alone: coins drop into a pile
    spots = [(-34, 0), (34, 0), (0, -26), (-70, 0), (70, 0)]
    for i, (dx, dy) in enumerate(spots):
        u = min(0.82, c.u0 + 0.07 * i)
        end = c.gy - 30 + dy
        out.append(Layer(f"coin{i}", s, hold(c.x + dx * 1.3), Track(((0.0, end - 330), (u, end - 330), (min(1.0, u + 0.12), end))),
                         scale=hold(1.3), alpha=Track(fade(u, u + 0.03)), z=6 + i))
    return out


def bank(c: Ctx) -> list[Layer]:
    stone, stone_d, wall = (242, 238, 228), (204, 208, 220), (172, 184, 206)
    acc_l, acc_d = _mix(c.accent, WHITE, 0.45), _mix(c.accent, INK, 0.25)

    def draw(d, k):
        _rrect(d, k, (2, 166, 208, 179), 3, fill=stone_d, outline=INK, width=3.5)          # steps
        _rrect(d, k, (10, 156, 200, 168), 3, fill=stone, outline=INK, width=3.5)
        _rrect(d, k, (24, 74, 186, 150), 2, fill=wall, outline=INK, width=3.5)             # shaded wall behind the columns
        _rrect(d, k, (94, 100, 116, 160), 11, fill=(132, 94, 64), outline=INK, width=3)    # arched door
        _line(d, k, (105, 104), (105, 150), (104, 72, 48), 2)
        _circle(d, k, (110, 130), 1.8, fill=YELLOW)
        for x in (56, 144):                                                                 # windows, in the gaps between columns
            _rrect(d, k, (x, 96, x + 10, 128), 5, fill=(120, 170, 220), outline=INK, width=2.5)
        _rrect(d, k, (16, 148, 194, 157), 2, fill=stone, outline=INK, width=3.5)           # platform
        for x in (30, 72, 118, 160):                                                        # columns
            _rrect(d, k, (x, 80, x + 20, 148), 2, fill=stone, outline=INK, width=3.5)
            for fx in (7, 13):
                _line(d, k, (x + fx, 86), (x + fx, 142), stone_d, 2.5)
            _rrect(d, k, (x - 4, 143, x + 24, 150), 2, fill=stone, outline=INK, width=3)
            _rrect(d, k, (x - 5, 72, x + 25, 81), 2, fill=stone, outline=INK, width=3.5)
        _rrect(d, k, (14, 60, 196, 73), 2, fill=stone, outline=INK, width=3.5)             # beam with dentils
        for x in range(22, 190, 12):
            _rrect(d, k, (x, 64, x + 6, 69), 1, fill=stone_d)
        _rrect(d, k, (6, 52, 204, 61), 2, fill=acc_d, outline=INK, width=3.5)              # cornice
        _polyw(d, k, [(12, 52), (105, 8), (198, 52)], fill=c.accent, width=4)              # roof
        _polyw(d, k, [(38, 47), (105, 18), (172, 47)], fill=acc_l, outline=None)
        _circle(d, k, (105, 36), 9, fill=YELLOW, outline=INK, width=3)                     # a coin emblem, no lettering
        _polyw(d, k, _star_pts(105, 36.5, 4.5, 2), fill=(222, 160, 34), outline=None)
    arrow = spr(("up_arrow", c.accent2), (60, 70), (30, 35), lambda d, k: (
        _line(d, k, (30, 58), (30, 14), c.accent2, 12), _line(d, k, (10, 34), (30, 12), c.accent2, 12), _line(d, k, (50, 34), (30, 12), c.accent2, 12)))
    ay = c.gy - 215
    sgn = -1 if c.trend >= 0 else 1
    return [Layer("bank", spr(("bank2", c.accent), (210, 180), (105, 180), draw), hold(c.x), hold(c.gy), **_in(c), z=5),
            Layer("rate", arrow, hold(c.x), Track(join(((0.0, ay),), wiggle(ay, sgn * 10 * c.energy, 3, _end(c.u0, 0.15), 1.0, 6))),
                  rot=hold(0.0 if c.trend >= 0 else 180.0), scale=Track(pop(c.u0 + 0.1, c.u0 + 0.2)), alpha=Track(fade(c.u0 + 0.1, c.u0 + 0.16)), z=6)]


def basket(c: Ctx) -> list[Layer]:
    def draw(d, k):
        wick, wick_d = (205, 150, 90), (160, 108, 60)
        d.arc((35 * k, 5 * k, 135 * k, 95 * k), 180, 360, fill=INK, width=int(11 * k))     # handle
        d.arc((35 * k, 5 * k, 135 * k, 95 * k), 180, 360, fill=wick_d, width=int(5 * k))
        _polyw(d, k, [(15, 60), (155, 60), (135, 146), (35, 146)], fill=wick, width=4.5)
        for y in (82, 104, 126):                                                            # woven rows
            x0, x1 = 15 + (y - 60) * 20 / 86 + 4, 155 - (y - 60) * 20 / 86 - 4
            _line(d, k, (x0, y), (x1, y), wick_d, 3.5)
        for x in (50, 85, 120):
            _line(d, k, (x, 64), (x - 10 + (x - 85) // 6, 142), wick_d, 3)
        _rrect(d, k, (10, 54, 160, 66), 6, fill=wick_d, outline=INK, width=4)              # rim
    items = [("bread", (230, 180, 100)), ("apple", (220, 70, 70)), ("bottle", (120, 190, 240))]
    out = [Layer("basket", spr(("basket2",), (170, 150), (85, 150), draw), hold(c.x), hold(c.gy), **_in(c), z=6)]
    for i, (name, col) in enumerate(items):
        s = spr(("item", name), (50, 50), (25, 25), lambda d, k, col=col, name=name: (
            _rrect(d, k, (14, 4, 36, 46), 6, fill=col, outline=INK, width=3) if name == "bottle"
            else _circle(d, k, (25, 25), 18, fill=col, outline=INK, width=3)))
        u = min(0.85, c.u0 + 0.10 * (i + 1))
        x = c.x - 38 + 38 * i
        out.append(Layer(name, s, hold(x), Track(((0.0, c.gy - 320), (u, c.gy - 320), (_end(u, 0.14), c.gy - 112))),
                         alpha=Track(fade(u, u + 0.03)), z=5))
    return out


def tag(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _polyw(d, k, [(8, 50), (34, 16), (120, 16), (120, 84), (34, 84)], fill=c.accent2, width=4)
        _polyw(d, k, [(20, 50), (40, 26), (110, 26), (110, 74), (40, 74)], fill=_mix(c.accent2, WHITE, 0.55), outline=None)
        _circle(d, k, (36, 50), 8, fill=WHITE, outline=INK, width=3)                      # punched hole
        _curve(d, k, [(36, 50), (20, 34), (6, 30)], INK, 2.5)                             # string
        _line(d, k, (60, 40), (100, 40), _mix(c.accent2, INK, 0.3), 6)                    # blank lines (no price text)
        _line(d, k, (60, 60), (90, 60), _mix(c.accent2, INK, 0.3), 6)
    low, high = c.gy - 110, c.gy - 290
    ys = [low, (low + high) / 2, high] if c.trend >= 0 else [high, (low + high) / 2, low]
    steps = [(0.0, ys[0]), (c.u0, ys[0])]
    for i in (1, 2):
        u = min(0.97, c.u0 + 0.22 * i)
        steps += [(u, ys[i - 1]), (min(1.0, u + 0.1) if u + 0.1 < 1.0 else 1.0, ys[i])]
    return [Layer("tag", spr(("tag2", c.accent2), (130, 100), (65, 50), draw), hold(c.x), Track(join(steps)),
                  rot=Track(join(((0.0, 0.0),), wiggle(0.0, 6 * c.energy, 3, c.u0 + 0.05, 1.0, 6))),
                  scale=_scl(_in(c)["scale"], 1.4), alpha=_in(c)["alpha"], z=6)]


def bars_up(c: Ctx) -> list[Layer]:
    hs = [60, 100, 150, 210] if c.trend >= 0 else [210, 150, 100, 60]

    def bar(h, color):
        def draw(d, k):
            _rrect(d, k, (2, 2, 68, h - 1), 8, fill=color, outline=INK, width=4)
            _rrect(d, k, (46, 6, 64, h - 5), 5, fill=_mix(color, INK, 0.18))           # shaded side
            _line(d, k, (14, 14), (14, max(16, h - 14)), _mix(color, WHITE, 0.45), 5)  # light edge
        return spr(("bar2", h, color), (70, h), (35, h), draw)
    base = spr(("bars_base",), (340, 12), (170, 6), lambda d, k: _line(d, k, (6, 6), (334, 6), INK, 8))
    arrow = spr(("trend_arrow", c.accent2), (60, 70), (30, 35), lambda d, k: (
        _line(d, k, (30, 58), (30, 14), c.accent2, 12), _line(d, k, (10, 34), (30, 12), c.accent2, 12), _line(d, k, (50, 34), (30, 12), c.accent2, 12)))
    out = [Layer("base", base, hold(c.x), hold(c.gy), alpha=Track(fade(c.u0, c.u0 + 0.04)), z=4)]
    for i, h in enumerate(hs):
        u = min(0.8, c.u0 + 0.07 * i)
        out.append(Layer(f"bar{i}", bar(h, c.accent if i == 3 else GREY), hold(c.x - 112 + 75 * i), hold(c.gy),
                         sy=Track(((0.0, 0.0), (u, 0.0), (_end(u, 0.14), 1.0))), z=5))
    u = min(0.85, c.u0 + 0.36)
    out.append(Layer("arrow", arrow, hold(c.x + 113 if c.trend >= 0 else c.x - 112), hold(c.gy - (hs[3 if c.trend >= 0 else 0]) - 40),
                     rot=hold(0.0 if c.trend >= 0 else 180.0), scale=Track(pop(u, u + 0.1, 1.3)), alpha=Track(fade(u, u + 0.05)), z=6))
    return out


# ------------------------------------------------------------------ nature
def _animal_color(c: Ctx) -> tuple:
    return (160, 170, 186) if c.variant == "elephant" else (196, 142, 92)


def animal(c: Ctx) -> list[Layer]:
    col, big = _animal_color(c), c.variant == "elephant"
    body = spr(("body", col), (170, 100), (85, 50), lambda d, k: _ell(d, k, (10, 10, 160, 90), fill=col, outline=INK, width=5))

    def head_draw(d, k):
        _circle(d, k, (40, 40), 28, fill=col, outline=INK, width=5)
        _circle(d, k, (48, 34), 4, fill=INK)
        if big:
            _line(d, k, (62, 46), (72, 90), col, 14)
            _ell(d, k, (6, 18, 34, 60), fill=(140, 150, 168), outline=INK, width=4)
        else:
            _poly(d, k, [(24, 18), (30, -2), (38, 16)], fill=col, outline=INK)
    head = spr(("head", col, big), (80, 100), (14, 60), head_draw)
    leg = spr(("leg", col), (26, 80), (13, 6), lambda d, k: _rrect(d, k, (4, 2, 22, 76), 8, fill=col, outline=INK, width=4))
    tail = spr(("tail", col), (40, 40), (4, 20), lambda d, k: _line(d, k, (4, 20), (34, 8), INK, 6))
    x_a, x_b = c.x0 + 130, c.x1 - 130
    if c.partners:                     # v4: with company it walks inside its own slot, never through the other objects
        half = max(40.0, c.slot_w / 2 - 135)
        x_a, x_b = c.x - half, c.x + half
    path = sample(lambda f: x_a + (x_b - x_a) * f, c.u0, 1.0, 30)
    by = c.gy - 108
    cycles = max(3.0, 9 * (1.0 - c.u0))
    n = int(cycles * 8)
    swing = lambda ph: Track(join(((0.0, 0.0),), sample(lambda f: 26 * math.sin(2 * math.pi * (cycles * f + ph)), c.u0, 1.0, n)), ease=False)
    bob = Track(join(((0.0, by),), sample(lambda f: by + 5 * abs(math.sin(2 * math.pi * cycles * f)), c.u0, 1.0, n)), ease=False)
    al = Track(fade(c.u0, c.u0 + 0.05))
    out = [Layer("body", body, lin(path), bob, alpha=al, z=6), Layer("head", head, offset(path, 80), offset(tuple((u, v) for u, v in bob.keys), -22), alpha=al,
                                                                    rot=Track(join(((0.0, 0.0),), wiggle(0.0, 5, cycles, c.u0, 1.0, 8))), z=7),
           Layer("tail", tail, offset(path, -82), offset(tuple((u, v) for u, v in bob.keys), -18), alpha=al,
                 rot=Track(join(((0.0, 0.0),), wiggle(0.0, 22, cycles * 1.5, c.u0, 1.0, 8))), z=5)]
    for i, (dx, ph, z) in enumerate(((55, 0.0, 7), (38, 0.5, 5), (-38, 0.5, 7), (-55, 0.0, 5))):
        out.append(Layer(f"leg{i}", leg, offset(path, dx), offset(tuple((u, v) for u, v in bob.keys), 38), rot=swing(ph), alpha=al, z=z))
    return out


def bird(c: Ctx) -> list[Layer]:
    body = spr(("bird",), (110, 60), (55, 30), lambda d, k: (
        _ell(d, k, (4, 12, 80, 50), fill=c.accent, outline=INK, width=4), _circle(d, k, (80, 26), 14, fill=c.accent, outline=INK, width=4),
        _poly(d, k, [(92, 22), (108, 28), (92, 34)], fill=YELLOW, outline=INK), _circle(d, k, (84, 22), 3, fill=INK)))
    wing = spr(("wing", c.accent2), (70, 60), (35, 52), lambda d, k: _poly(d, k, [(35, 52), (5, 6), (65, 12)], fill=c.accent2, outline=INK))
    x_a, x_b = c.x0 + 80, c.x1 - 80
    path = sample(lambda f: x_a + (x_b - x_a) * f, c.u0, 1.0, 30)
    wave = lambda f: c.gy - 300 + 45 * math.sin(2 * math.pi * 1.5 * f)
    ys = sample(wave, c.u0, 1.0, 30)
    flaps = max(4.0, 14 * (1.0 - c.u0))
    flap = Track(join(((0.0, 0.0),), sample(lambda f: 32 * math.sin(2 * math.pi * flaps * f), c.u0, 1.0, int(flaps * 8))), ease=False)
    al = Track(fade(c.u0, c.u0 + 0.05))
    return [Layer("bird", body, lin(path), lin(ys), scale=hold(1.4), alpha=al, z=6),
            Layer("wing", wing, offset(path, -3), offset(ys, -11), scale=hold(1.4), rot=flap, alpha=al, z=7)]


def fish(c: Ctx) -> list[Layer]:
    def lake(d, k):                                    # soft edges: rings of growing opacity, no box
        for i in range(44):
            _ell(d, k, (i * 9.5, i * 2.0, 940 - i * 9.5, 190 - i * 0.7), fill=(70, 150, 225, int(175 * min(1.0, (i + 1) / 22))))
    pond = spr(("pond",), (940, 190), (470, 190), lake)
    body = spr(("fish",), (120, 70), (60, 35), lambda d, k: (
        _ell(d, k, (10, 12, 100, 58), fill=(240, 150, 60), outline=INK, width=4), _circle(d, k, (84, 30), 4, fill=INK)))
    tail = spr(("fish_tail",), (50, 60), (4, 30), lambda d, k: _poly(d, k, [(4, 30), (46, 6), (46, 54)], fill=(240, 150, 60), outline=INK))
    x_a, x_b = c.cx - 330, c.cx + 330
    path = sample(lambda f: x_a + (x_b - x_a) * f, c.u0, 1.0, 30)
    ys = sample(lambda f: c.gy - 100 + 36 * math.sin(2 * math.pi * 2.0 * f), c.u0, 1.0, 30)
    wag = Track(join(((0.0, 0.0),), sample(lambda f: 22 * math.sin(2 * math.pi * 9 * (1 - c.u0) * f), c.u0, 1.0, 60)), ease=False)
    al = Track(fade(c.u0, c.u0 + 0.05))
    return [Layer("pond", pond, hold(c.cx), hold(c.gy), alpha=Track(fade(c.u0, c.u0 + 0.06)), z=3),
            Layer("fish", body, lin(path), lin(ys), scale=hold(1.4), alpha=al, z=6),
            Layer("tail", tail, offset(path, -72), lin(ys), scale=hold(1.4), rot=wag, alpha=al, z=5)]


def tree(c: Ctx) -> list[Layer]:
    leaf_d, leaf, leaf_l = (52, 130, 76), (74, 166, 96), (118, 196, 120)

    def draw(d, k):
        _polyw(d, k, [(70, 258), (74, 150), (96, 150), (102, 258)], fill=BROWN, width=4)   # trunk with a root flare
        _curve(d, k, [(85, 200), (106, 176), (118, 160)], BROWN, 7)                       # a branch
        _curve(d, k, [(82, 236), (84, 214)], _mix(BROWN, INK, 0.3), 2.5)
        crown = [((85, 86), 62), ((44, 128), 42), ((126, 128), 42), ((85, 132), 46), ((62, 70), 36), ((110, 74), 36)]
        _blob(d, k, crown, leaf_d, width=4)
        for (x, y), r in ((((85, 80), 50)), (((52, 122), 32)), (((118, 122), 32)), (((66, 66), 26)), (((106, 70), 26))):
            _circle(d, k, (x, y - 4), r - 4, fill=leaf)
        for (x, y), r in ((((70, 56), 14)), (((52, 106), 10)), (((100, 52), 9)), (((88, 100), 8))):
            _circle(d, k, (x, y), r, fill=leaf_l)
        for x, y in ((40, 140), (120, 146), (96, 118)):                                     # a few fruits
            _circle(d, k, (x, y), 6, fill=(232, 84, 80), outline=INK, width=2)
    u1 = _end(c.u0, 0.38)
    return [Layer("tree", spr(("tree2",), (170, 260), (85, 260), draw), hold(c.x), hold(c.gy),
                  scale=Track(((0.0, 0.03), (c.u0, 0.05), (u1, 1.0))), alpha=Track(fade(c.u0, c.u0 + 0.04)),
                  rot=Track(join(((0.0, 0.0),), wiggle(0.0, 1.6 * c.energy, 3, _end(u1, 0.02), 1.0, 8))), z=5)]


def sprout(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _line(d, k, (55, 146), (55, 60), GREEN, 8)
        _ell(d, k, (8, 50, 56, 88), fill=(110, 190, 110), outline=INK, width=3)
        _ell(d, k, (54, 36, 102, 74), fill=(110, 190, 110), outline=INK, width=3)
    soil = spr(("soil",), (150, 40), (75, 40), lambda d, k: _ell(d, k, (0, 10, 150, 46), fill=(120, 84, 56), outline=INK, width=4))
    flower = spr(("flower", c.accent2), (60, 60), (30, 30), lambda d, k: (
        [_circle(d, k, (30 + 17 * math.cos(a), 30 + 17 * math.sin(a)), 11, fill=c.accent2, outline=INK, width=2) for a in [i * math.pi * 2 / 5 for i in range(5)]],
        _circle(d, k, (30, 30), 9, fill=YELLOW, outline=INK, width=2)))
    u1 = _end(c.u0, 0.4)
    uf = min(0.9, u1 + 0.02)
    return [Layer("soil", soil, hold(c.x), hold(c.gy + 6), alpha=Track(fade(c.u0, c.u0 + 0.04)), z=4),
            Layer("sprout", spr(("sprout",), (110, 150), (55, 150), draw), hold(c.x), hold(c.gy),
                  scale=Track(((0.0, 0.02), (c.u0, 0.05), (u1, 1.35))), alpha=Track(fade(c.u0, c.u0 + 0.04)),
                  rot=Track(join(((0.0, 0.0),), wiggle(0.0, 3 * c.energy, 3, uf, 1.0, 8))), z=5),
            Layer("flower", flower, hold(c.x), hold(c.gy - 128), scale=Track(pop(uf, uf + 0.1, 1.4)), alpha=Track(fade(uf, uf + 0.04)), z=6)]


def sun(c: Ctx) -> list[Layer]:
    disc = spr(("sun",), (120, 120), (60, 60), lambda d, k: _circle(d, k, (60, 60), 44, fill=YELLOW, outline=INK, width=5))
    rays = spr(("sun_rays",), (260, 260), (130, 130), lambda d, k: [
        _line(d, k, (130 + 62 * math.cos(a), 130 + 62 * math.sin(a)), (130 + 96 * math.cos(a), 130 + 96 * math.sin(a)), (250, 190, 60), 9)
        for a in [i * math.pi / 6 for i in range(12)]])
    y = c.gy - 350
    return [Layer("rays", rays, hold(c.x), hold(y), rot=Track(((0.0, 0.0), (1.0, 70.0)), ease=False), scale=_pulse(c, 0.06, 3), alpha=Track(fade(c.u0, c.u0 + 0.06)), z=3),
            Layer("sun", disc, hold(c.x), hold(y), **_in(c), z=4)]


def _drop_sprite():
    return spr(("drop",), (30, 46), (15, 23), lambda d, k: (_circle(d, k, (15, 31), 13, fill=SKY, outline=INK, width=3),
                                                           _poly(d, k, [(15, 2), (4, 26), (26, 26)], fill=SKY)))


def _rain(c: Ctx, x_lo: float, x_hi: float, y_top: float, n: int = 7) -> list[Layer]:
    s, out = _drop_sprite(), []
    for i in range(n):
        u = min(0.85, c.u0 + 0.025 * i)
        x = x_lo + (x_hi - x_lo) * ((i * 0.618) % 1.0)
        period = 0.20 + 0.01 * (i % 3)
        out.append(Layer(f"drop{i}", s, hold(x), lin(periodic(u, period, lambda p: y_top + (c.gy - 20 - y_top) * p, 12)),
                         alpha=lin(periodic(u, period, _rain_alpha, 12)), z=6))
    return out


def drop(c: Ctx) -> list[Layer]:
    return _rain(c, c.x - c.slot_w * 0.4, c.x + c.slot_w * 0.4, c.gy - 420)


def cloud(c: Ctx) -> list[Layer]:
    col = (168, 178, 198) if c.rain else (250, 252, 255)
    shade = _mix(col, (120, 132, 160), 0.28)

    def draw(d, k):
        puffs = [((60, 62), 34), ((100, 48), 42), ((142, 62), 32), ((80, 74), 26), ((124, 76), 24)]
        for cc, r in puffs:
            _circle(d, k, cc, r + 4, fill=INK)
        _rrect(d, k, (36, 56, 174, 100), 22, fill=INK)
        _rrect(d, k, (40, 60, 170, 96), 18, fill=shade)                                    # darker underside
        for cc, r in puffs:
            _circle(d, k, (cc[0], cc[1] - 3), r - 3, fill=col)
        _curve(d, k, [(70, 44), (84, 30), (102, 24)], WHITE if not c.rain else _mix(col, WHITE, 0.5), 5)
    s = spr(("cloud2", col), (200, 110), (100, 70), draw)
    xs = sample(lambda f: c.x - 70 + 140 * f, c.u0, 1.0, 12)
    y = c.gy - 380
    out = [Layer("cloud", s, lin(xs), hold(y), scale=Track(pop(c.u0, c.u0 + 0.12, 1.1)), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=7)]
    if c.rain:
        out += _rain(Ctx(**{**c.__dict__, "u0": min(0.85, c.u0 + 0.12)}), c.x - 90, c.x + 90, y + 40)
    return out


# ------------------------------------------------------------------ space
def planet(c: Ctx) -> list[Layer]:
    cx, cy = c.cx, c.gy - 250
    rx, ry = min(330.0, (c.x1 - c.x0) / 2 - 80), 95.0
    core = spr(("sun_core",), (120, 120), (60, 60), lambda d, k: (_circle(d, k, (60, 60), 46, fill=(250, 190, 60, 110)), _circle(d, k, (60, 60), 34, fill=YELLOW, outline=INK, width=5)))
    orbit = spr(("orbit", int(rx), int(ry)), (int(2 * rx + 12), int(2 * ry + 12)), (int(rx + 6), int(ry + 6)),
                lambda d, k: _ell(d, k, (6, 6, 2 * rx + 6, 2 * ry + 6), outline=(255, 255, 255, 150), width=3))
    earthlike = c.variant == "earth"
    inner = spr(("planet_in", earthlike, c.accent), (60, 60), (30, 30), lambda d, k: (
        _circle(d, k, (30, 30), 26, fill=(70, 140, 220) if earthlike else c.accent, outline=INK, width=4),
        [_poly(d, k, pts, fill=(96, 180, 100)) for pts in ([(16, 22), (26, 16), (28, 28), (18, 32)], [(34, 34), (44, 30), (42, 42)])] if earthlike else None))
    outer = spr(("planet_out", c.accent2), (110, 70), (55, 35), lambda d, k: (
        _circle(d, k, (55, 35), 24, fill=c.accent2, outline=INK, width=4), _ell(d, k, (2, 26, 108, 46), outline=(250, 235, 200), width=5)))
    out = [Layer("orbit", orbit, hold(cx), hold(cy), alpha=Track(fade(c.u0, c.u0 + 0.06)), z=2),
           Layer("core", core, hold(cx), hold(cy), scale=_scl(_pulse(c, 0.05, 3), 1.5), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=4)]
    for name, sp, k_r, turns, phase in (("inner", inner, 0.52, 2.6, 0.1), ("outer", outer, 1.0, 1.2, 0.55)):
        pin = _in(c, 0.05)
        ang = lambda f, t=turns, p=phase: 2 * math.pi * (p + t * f)
        n = int(turns * 28)
        out.append(Layer(name, sp, lin(sample(lambda f: cx + rx * k_r * math.cos(ang(f)), c.u0, 1.0, n)),
                         lin(sample(lambda f: cy + ry * k_r * math.sin(ang(f)), c.u0, 1.0, n)),
                         scale=_scl(pin["scale"], 1.6), alpha=pin["alpha"], z=5))
    return out


def rocket(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _rrect(d, k, (14, 30, 56, 110), 12, fill=WHITE, outline=INK, width=4)
        _poly(d, k, [(14, 34), (35, 0), (56, 34)], fill=c.accent, outline=INK)
        _circle(d, k, (35, 62), 10, fill=(120, 190, 240), outline=INK, width=3)
        _poly(d, k, [(14, 86), (0, 120), (14, 108)], fill=c.accent2, outline=INK)
        _poly(d, k, [(56, 86), (70, 120), (56, 108)], fill=c.accent2, outline=INK)
    flame = spr(("flame",), (40, 60), (20, 0), lambda d, k: _poly(d, k, [(8, 0), (32, 0), (20, 56)], fill=(250, 160, 50), outline=INK))
    a = math.atan2(c.x1 - c.x0 - 260, 340)
    h = (math.sin(a), -math.cos(a))
    p0, p1 = (c.x0 + 130, c.gy - 50), (c.x1 - 140, c.gy - 400)
    xs = sample(lambda f: p0[0] + (p1[0] - p0[0]) * f, c.u0, 1.0, 20)
    ys = sample(lambda f: p0[1] + (p1[1] - p0[1]) * f, c.u0, 1.0, 20)
    rot = -math.degrees(a)
    return [Layer("rocket", spr(("rocket", c.accent, c.accent2), (70, 120), (35, 70), draw), lin(xs), lin(ys), scale=hold(1.5), rot=hold(rot), alpha=Track(fade(c.u0, c.u0 + 0.04)), z=6),
            Layer("flame", flame, offset(xs, -h[0] * 90), offset(ys, -h[1] * 90), rot=hold(rot),
                  scale=_scl(Track(join(((0.0, 0.0),), wiggle(1.0, 0.3, 14, _end(c.u0, 0.02), 1.0, 6))), 1.5), alpha=Track(fade(c.u0, c.u0 + 0.04)), z=5)]


# ------------------------------------------------------------------ city, weather, tech, ideas
def building(c: Ctx) -> list[Layer]:
    specs = [(0.12, 90, 170), (0.36, 112, 240), (0.60, 84, 135), (0.84, 100, 200)]
    out = []
    for i, (fx, w, h) in enumerate(specs):
        def draw(d, k, w=w, h=h):
            _rrect(d, k, (2, 2, w - 2, h - 1), 6, fill=(108, 122, 154), outline=INK, width=4)
            for yy in range(18, h - 22, 30):
                for xx in range(14, w - 24, 26):
                    _rrect(d, k, (xx, yy, xx + 14, yy + 16), 2, fill=(250, 226, 140))
        u = min(0.8, c.u0 + 0.06 * i)
        out.append(Layer(f"b{i}", spr(("building", w, h), (w, h), (w // 2, h), draw), hold(c.x0 + (c.x1 - c.x0) * fx), hold(c.gy),
                         sy=Track(((0.0, 0.02), (u, 0.02), (_end(u, 0.14), 1.0))), z=3))
    return out


def flood(c: Ctx) -> list[Layer]:
    def draw(d, k):
        col = (50, 120, 205, 195)
        _rrect(d, k, (0, 40, 1100, 220), 6, fill=col)
        for x in range(10, 1100, 46):
            _circle(d, k, (x, 40), 18, fill=col)
    ripple = spr(("ripple",), (120, 30), (60, 15), lambda d, k: _ell(d, k, (4, 4, 116, 26), outline=(255, 255, 255, 190), width=3))
    u1 = _end(c.u0, 0.7)
    out = [Layer("water", spr(("flood",), (1100, 220), (550, 220), draw), hold(c.cx), hold(c.gy),
                 sy=Track(((0.0, 0.04), (c.u0, 0.04), (u1, 1.0))), alpha=Track(fade(c.u0, c.u0 + 0.04)), z=8)]
    for i, fx in enumerate((0.2, 0.5, 0.78)):
        u = min(0.9, u1 * 0.9 + 0.03 * i)
        out.append(Layer(f"ripple{i}", ripple, hold(c.x0 + (c.x1 - c.x0) * fx), hold(c.gy - 170 + 6 * i),
                         scale=lin(periodic(u, 0.14, lambda p: 0.5 + 1.0 * p)), alpha=lin(periodic(u, 0.14, lambda p: _rain_alpha(p))), z=9))
    return out


def chip(c: Ctx) -> list[Layer]:
    def draw(d, k):
        for i in range(5):
            p = 34 + 16 * i
            for a, b in (((p, 6), (p, 24)), ((p, 106), (p, 124)), ((6, p), (24, p)), ((106, p), (124, p))):
                _line(d, k, a, b, GREY, 5)
        _rrect(d, k, (24, 24, 106, 106), 10, fill=(40, 70, 90), outline=c.accent, width=5)
        _rrect(d, k, (46, 46, 84, 84), 6, fill=c.accent)
    ring = spr(("chip_ring", c.accent), (200, 200), (100, 100), lambda d, k: _circle(d, k, (100, 100), 94, outline=c.accent + (200,), width=4))
    y = c.gy - 240
    out = [Layer("chip", spr(("chip", c.accent), (130, 130), (65, 65), draw), hold(c.x), hold(y), scale=_scl(_pulse(c, 0.05, 4), 1.6), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=5)]
    for i in range(2):
        u = min(0.88, c.u0 + 0.08 + 0.12 * i)
        out.append(Layer(f"ring{i}", ring, hold(c.x), hold(y), scale=lin(periodic(u, 0.24, lambda p: 0.8 + 1.4 * p)), alpha=lin(periodic(u, 0.24, lambda p: 0.7 * (1 - p))), z=4))
    return out


def signal(c: Ctx) -> list[Layer]:
    node = spr(("node", c.accent), (110, 90), (55, 90), lambda d, k: (
        _rrect(d, k, (6, 4, 104, 66), 10, fill=(40, 70, 90), outline=c.accent, width=5), _rrect(d, k, (22, 18, 88, 52), 4, fill=c.accent),
        _rrect(d, k, (30, 70, 80, 86), 4, fill=GREY, outline=INK, width=3)))
    pkt = spr(("packet", c.accent2), (26, 26), (13, 13), lambda d, k: _rrect(d, k, (2, 2, 24, 24), 5, fill=c.accent2, outline=INK, width=3))
    xa, xb, y = c.x - 250, c.x + 250, c.gy - 100
    pin = _in(c)
    out = [Layer("src", node, hold(xa), hold(c.gy), scale=_scl(pin["scale"], 1.6), alpha=pin["alpha"], z=5),
           Layer("dst", node, hold(xb), hold(c.gy), scale=_scl(pin["scale"], 1.6), alpha=pin["alpha"], z=5)]
    for i in range(4):
        u = min(0.85, c.u0 + 0.06 + 0.03 * i)
        out.append(Layer(f"pkt{i}", pkt, lin(periodic(u, 0.26, lambda p: xa + (xb - xa) * p, 12)), lin(periodic(u, 0.26, lambda p: y - 70 * math.sin(math.pi * p) - 22 * i, 12)),
                         scale=hold(1.6), alpha=lin(periodic(u, 0.26, _rain_alpha, 12)), z=6))
    return out


def book(c: Ctx) -> list[Layer]:
    """v4: a real open book - coloured hard cover, curved pages with text lines, a spine and a ribbon - instead of two
    loose sheets of paper (which read as 'documents'). It opens on the narrator's word, then breathes gently."""
    cover = _mix(c.accent, (60, 70, 110), 0.25)
    paper, edge = (255, 252, 242), (226, 218, 198)

    def half(left: bool):
        def draw(d, k):
            sgn = -1 if left else 1
            ox = 112 if left else 0                                   # the spine is at x = ox
            def X(v):                                                 # v: distance from the spine
                return ox + sgn * v
            _polyw(d, k, [(X(0), 18), (X(108), 10), (X(108), 132), (X(0), 140)], fill=cover, outline=INK, width=5)
            for j, col in ((10, edge), (5, edge)):                    # page block edges under the top page
                _polyw(d, k, [(X(2), 12 + j * 0.4), (X(100 - j * 0.2), 6 + j), (X(100 - j * 0.2), 124 + j * 0.3),
                              (X(2), 132 + j * 0.2)], fill=col, outline=None)
            top = [(X(2), 10)] + [(X(2 + 96 * t / 8), 10 - 8 * math.sin(math.pi * t / 8) - 2 * t / 8) for t in range(1, 9)]
            _polyw(d, k, top + [(X(98), 122), (X(2), 130)], fill=paper, outline=INK, width=4)
            for i, yy in enumerate((30, 46, 62, 78, 94, 110)):
                ln = 70 if i % 3 != 2 else 46
                _line(d, k, (X(16), yy), (X(16 + ln), yy - 2), (150, 158, 176), 4)
            _line(d, k, (X(1), 12), (X(1), 130), _mix(edge, INK, 0.25), 3)   # gutter shade
            if not left:
                _polyw(d, k, [(70, 0), (82, 0), (82, 34), (76, 28), (70, 34)], fill=RED_RIBBON, outline=INK, width=3)
        return spr(("book_half", left, cover), (114, 146), (112 if left else 2, 140), draw)

    sc = max(1.0, min(1.35, c.slot_w * 0.95 / 230))                  # never wider than its slot
    u1 = _end(c.u0, 0.25)
    y = c.gy - 30
    al = Track(fade(c.u0, c.u0 + 0.04))
    breathe = Track(join(((0.0, sc),), wiggle(sc, 0.025 * sc * c.energy, 2.0, u1, 1.0, 8)))
    out = [Layer("book_l", half(True), hold(c.x), hold(y), scale=breathe, rot=Track(((0.0, -70.0), (c.u0, -70.0), (u1, 4.0))), alpha=al, z=5),
           Layer("book_r", half(False), hold(c.x), hold(y), scale=breathe, rot=Track(((0.0, 70.0), (c.u0, 70.0), (u1, -4.0))), alpha=al, z=5)]
    return out


def bulb(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _circle(d, k, (70, 70), 56, fill=YELLOW, outline=INK, width=6)
        _polyw(d, k, [(44, 104), (96, 104), (92, 122), (48, 122)], fill=YELLOW, outline=None)   # glass neck
        _line(d, k, (46, 108), (46, 120), INK, 5)
        _line(d, k, (94, 108), (94, 120), INK, 5)
        _circle(d, k, (70, 70), 40, fill=_mix(YELLOW, WHITE, 0.35))                          # glow inside the glass
        _curve(d, k, [(36, 62), (40, 44), (54, 32)], WHITE, 6)                               # reflection
        _curve(d, k, [(60, 118), (60, 88)], (150, 120, 60), 3.5)                             # wires + coiled filament
        _curve(d, k, [(80, 118), (80, 88)], (150, 120, 60), 3.5)
        _curve(d, k, [(60, 88), (63, 79), (66, 88), (70, 79), (74, 88), (77, 79), (80, 88)], (230, 120, 30), 3.5)
        _rrect(d, k, (46, 120, 94, 152), 6, fill=GREY, outline=INK, width=5)                 # threaded base
        for y in (130, 140):
            _line(d, k, (50, y), (90, y), (110, 120, 140), 3)
        _rrect(d, k, (56, 152, 84, 172), 7, fill=(110, 120, 140), outline=INK, width=5)
    body = spr(("bulb2",), (140, 190), (70, 95), draw)
    rays = spr(("bulb_rays", c.accent2), (260, 260), (130, 130), lambda d, k: [
        _line(d, k, (130 + 78 * math.cos(a), 130 + 78 * math.sin(a)), (130 + 108 * math.cos(a), 130 + 108 * math.sin(a)), c.accent2, 8)
        for a in [i * math.pi / 4 for i in range(8)]])
    y = c.gy - 190
    return [Layer("rays", rays, hold(c.x), hold(y - 5), rot=Track(((0.0, 0.0), (1.0, 40.0)), ease=False), scale=_pulse(c, 0.07, 3), alpha=Track(fade(c.u0 + 0.1, c.u0 + 0.16)), z=4),
            Layer("bulb", body, hold(c.x), hold(y), scale=_pulse(c, 0.05, 3), alpha=Track(fade(c.u0, c.u0 + 0.05)), z=5)]


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class ObjectInfo:
    build: object
    wide: bool = False             # uses the whole stage (walks / flies / orbits / floods across it)
    ground: bool = True            # stands on the ground line (False: drawn in the sky)
    motion: str = ""               # what the content-aware movement is (for reports and tests)


OBJECTS: dict[str, ObjectInfo] = {
    "moon": ObjectInfo(moon, ground=False, motion="drifts across the night sky"),
    "star": ObjectInfo(star, ground=False, motion="twinkles"),
    "bed": ObjectInfo(bed, motion="a sleeper's Zs float up"),
    "brain": ObjectInfo(brain, ground=False, motion="pulses, ideas spark"),
    "clock": ObjectInfo(clock, ground=False, motion="hands turn"),
    "heart": ObjectInfo(heart, ground=False, motion="beats"),
    "coin": ObjectInfo(coin, motion="circulates (with a partner) / falls into a pile"),
    "bank": ObjectInfo(bank, motion="rate arrow bobs"),
    "basket": ObjectInfo(basket, motion="goods drop in"),
    "tag": ObjectInfo(tag, ground=False, motion="price steps up or down"),
    "bars_up": ObjectInfo(bars_up, motion="bars grow one after another"),
    "animal": ObjectInfo(animal, wide=True, motion="walks, legs swing"),
    "bird": ObjectInfo(bird, wide=True, ground=False, motion="flies, wings flap"),
    "fish": ObjectInfo(fish, wide=True, motion="swims, tail wags"),
    "tree": ObjectInfo(tree, motion="grows, then sways"),
    "sprout": ObjectInfo(sprout, motion="sprouts, then blooms"),
    "sun": ObjectInfo(sun, ground=False, motion="rays turn"),
    "drop": ObjectInfo(drop, motion="drops fall"),
    "cloud": ObjectInfo(cloud, ground=False, motion="drifts and rains"),
    "planet": ObjectInfo(planet, wide=True, ground=False, motion="planets orbit the sun"),
    "earth": ObjectInfo(lambda c: planet(Ctx(**{**c.__dict__, "variant": "earth"})), wide=True, ground=False, motion="the Earth orbits the sun"),
    "rocket": ObjectInfo(rocket, wide=True, ground=False, motion="flies up"),
    "building": ObjectInfo(building, wide=True, motion="the city rises"),
    "flood": ObjectInfo(flood, wide=True, motion="water rises"),
    "chip": ObjectInfo(chip, ground=False, motion="pulses, rings spread"),
    "signal": ObjectInfo(signal, motion="data packets travel"),
    "book": ObjectInfo(book, motion="opens"),
    "bulb": ObjectInfo(bulb, ground=False, motion="lights up"),
}


# v2: more objects (modules/visual_engine/objects_more.py), so less common topics still get a meaningful picture
from modules.visual_engine.objects_more import MORE  # noqa: E402

for _key, (_build, _wide, _ground, _motion) in MORE.items():
    OBJECTS[_key] = ObjectInfo(_build, wide=_wide, ground=_ground, motion=_motion)

# history and landscape (modules/visual_engine/objects_heritage.py)
from modules.visual_engine.objects_heritage import HERITAGE  # noqa: E402

for _key, (_build, _wide, _ground, _motion) in HERITAGE.items():
    OBJECTS[_key] = ObjectInfo(_build, wide=_wide, ground=_ground, motion=_motion)
