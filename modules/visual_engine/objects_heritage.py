"""History and landscape objects drawn by code: mountain / fire / river / sword / pottery / temple / stele / drum.

The AI object designer drew these badly (a mountain that read as a tent, water as an eye, a sword as an arrow), so
they are fixed drawings now. Same conventions as objects_more.py (sprites in 1x units, Layer tracks over the scene
fraction, everything starts at ctx.u0). No text is drawn. Colours and sizes: our own choice.
"""
from __future__ import annotations

import math

from modules.video.animation import INK, WHITE, YELLOW, Layer, Track, _circle, _line, _rrect, hold
from modules.visual_engine.objects import Ctx, _curve, _ell, _in, _mix, _polyw, lin, periodic, sample, spr
from modules.visual_engine.objects_more import _alpha, _puffs, _sparkles

ROCK, SNOW = (112, 138, 122), (244, 248, 252)
WOOD = (140, 94, 60)
STONE, STONE_D = (170, 174, 178), (112, 116, 124)
CLAY, CLAY_D = (196, 112, 72), (140, 74, 50)
BRONZE, BRONZE_D, BRONZE_L = (176, 128, 62), (120, 84, 40), (224, 184, 110)
BLUE, BLUE_L = (66, 146, 214), (176, 220, 248)
ROOF = (176, 62, 48)


def _still(c: Ctx, name: str, size, draw) -> Layer:
    """One sprite standing on the ground at the object's slot, popping in."""
    return Layer(name, spr((name,), size, (size[0] // 2, size[1]), draw), hold(c.x), hold(c.gy), **_in(c), z=5)


def mountain(c: Ctx) -> list[Layer]:
    def draw(d, k):
        for peak, base, col in (((78, 66), (6, 156), _mix(ROCK, WHITE, 0.22)), ((196, 14), (80, 314), ROCK)):
            x, y = peak
            left, right = base
            _polyw(d, k, [(left, 196), (x, y), (right, 196)], fill=col, width=5)
            _polyw(d, k, [(x, y + 4), (right - 6, 193), (x + 14, 193)], fill=_mix(col, INK, 0.18), outline=None)
            fl, fr = (left - x) * 0.27, (right - x) * 0.27
            h = (196 - y) * 0.27
            _polyw(d, k, [(x, y), (x + fr, y + h), (x + fr * 0.45, y + h * 0.78), (x, y + h * 1.12),
                          (x + fl * 0.5, y + h * 0.76), (x + fl, y + h)], fill=SNOW, width=4)
    return [_still(c, "mountain", (320, 200), draw)]


def _flame(color, w: float, h: float):
    def draw(d, k):
        cx = 70
        pts = [(cx, 170 - h), (cx + w * 0.22, 170 - h * 0.62), (cx + w * 0.5, 170 - h * 0.72), (cx + w * 0.5, 170 - h * 0.28),
               (cx + w * 0.25, 170), (cx - w * 0.25, 170), (cx - w * 0.5, 170 - h * 0.32), (cx - w * 0.36, 170 - h * 0.66),
               (cx - w * 0.18, 170 - h * 0.5)]
        _polyw(d, k, pts, fill=color, width=4 if w > 60 else 0, outline=INK if w > 60 else None)
    return spr(("flame", color, w, h), (140, 180), (70, 170), draw)


def fire(c: Ctx) -> list[Layer]:
    def logs(d, k):
        for a, b in (((18, 18), (162, 48)), ((18, 48), (162, 18))):
            _line(d, k, a, b, INK, 26)
            _line(d, k, a, b, WOOD, 17)
        for x in (44, 90, 136):
            _ell(d, k, (x - 22, 40, x + 22, 64), fill=STONE, outline=INK, width=4)
    pin = _in(c)
    out = []
    for i, (col, w, h) in enumerate((((232, 84, 38), 130, 160), ((250, 150, 40), 86, 116), ((255, 222, 90), 48, 70))):
        sway = lin(periodic(c.u0, 0.11 + 0.02 * i, lambda p: 1.0 + 0.12 * c.energy * math.sin(2 * math.pi * p), 8))
        out.append(Layer(f"flame{i}", _flame(col, w, h), hold(c.x), hold(c.gy - 26), scale=pin["scale"], sy=sway,
                         alpha=pin["alpha"], z=5 + i))
    out.append(Layer("logs", spr(("fire_logs",), (180, 66), (90, 66), logs), hold(c.x), hold(c.gy), **pin, z=9))
    out += _puffs(c, c.x, c.gy - 190, min(0.9, c.u0 + 0.1), n=3, dx=22, rise=80, col=(206, 210, 218), name="fire_smoke", r=10, z=4)
    return out


def river(c: Ctx) -> list[Layer]:
    def bank(d, k):
        _ell(d, k, (6, 22, 304, 146), fill=(134, 190, 112), outline=INK, width=4.5)                  # meadow
        left = [(150, 26), (118, 52), (170, 82), (96, 112), (70, 143)]                                # winding water
        right = [(230, 139), (190, 118), (232, 80), (166, 52), (176, 26)]
        _polyw(d, k, left + right, fill=BLUE, width=4.5)
        _curve(d, k, [(160, 34), (146, 52), (186, 76)], BLUE_L, 5)
        for x, y in ((50, 76), (76, 52), (262, 96), (250, 62)):                                       # bushes
            _ell(d, k, (x - 16, y - 12, x + 16, y + 10), fill=(72, 140, 82), outline=INK, width=3)
    def wave(d, k):
        _curve(d, k, [(4, 14), (16, 5), (30, 14)], WHITE, 4)
        _curve(d, k, [(30, 14), (44, 23), (56, 14)], WHITE, 4)
    out = [_still(c, "river", (310, 150), bank)]
    w = spr(("river_wave",), (60, 28), (30, 14), wave)
    for i, (dx, dy) in enumerate(((8, -96), (30, -66), (-16, -34), (22, -20))):
        u = min(0.9, c.u0 + 0.1 + 0.03 * i)
        out.append(Layer(f"wave{i}", w, lin(periodic(u, 0.3, lambda p, dx=dx: c.x + dx - 14 + 28 * p, 10)), hold(c.gy + dy),
                         alpha=_alpha(u, 0.3, lambda p: math.sin(math.pi * p), 10), z=6))
    return out


def sword(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _polyw(d, k, [(60, 6), (76, 34), (74, 168), (46, 168), (44, 34)], fill=(208, 218, 232), width=5)       # blade
        _line(d, k, (60, 24), (60, 164), (128, 140, 162), 4)
        _rrect(d, k, (14, 168, 106, 186), 7, fill=YELLOW, outline=INK, width=4.5)                              # cross-guard
        _rrect(d, k, (49, 186, 71, 228), 4, fill=WOOD, outline=INK, width=4)                                    # grip
        for y in (196, 208, 218):
            _line(d, k, (50, y), (70, y - 6), INK, 3)
        _circle(d, k, (60, 236), 12, fill=YELLOW, outline=INK, width=4)                                         # pommel
    pin = _in(c)
    bob = lin(sample(lambda f: c.gy - 8 - 8 * c.energy * abs(math.sin(2 * math.pi * 1.5 * f)), c.u0, 1.0, 30))
    out = [Layer("sword", spr(("sword",), (120, 252), (60, 252), draw), hold(c.x), bob, **pin, z=5)]
    out += _sparkles(c, [(c.x + 34, c.gy - 236), (c.x - 40, c.gy - 170)], WHITE)
    return out


def pottery(c: Ctx) -> list[Layer]:
    def draw(d, k):
        body = [(66, 20), (134, 20), (126, 54), (158, 84), (174, 126), (160, 170), (132, 196), (68, 196), (40, 170),
                (26, 126), (42, 84), (74, 54)]
        _polyw(d, k, body, fill=CLAY, width=5)
        _rrect(d, k, (58, 8, 142, 26), 8, fill=CLAY_D, outline=INK, width=4)
        for y, x0, x1 in ((96, 38, 162), (150, 34, 166)):
            _line(d, k, (x0, y), (x1, y), CLAY_D, 7)
        for x in range(46, 150, 24):                                              # zigzag pattern between the bands
            _line(d, k, (x, 136), (x + 12, 110), (250, 226, 180), 5)
            _line(d, k, (x + 12, 110), (x + 24, 136), (250, 226, 180), 5)
        _curve(d, k, [(54, 94), (42, 128), (56, 164)], _mix(CLAY, WHITE, 0.45), 7)
    out = [_still(c, "pottery", (200, 200), draw)]
    out += _sparkles(c, [(c.x + 82, c.gy - 170), (c.x - 84, c.gy - 120)], WHITE)
    return out


def temple(c: Ctx) -> list[Layer]:
    def roof(d, k, y, half, h):
        _polyw(d, k, [(150 - half - 22, y - 12), (150 - half, y), (150 + half, y), (150 + half + 22, y - 12),
                      (150 + half * 0.6, y - h), (150 - half * 0.6, y - h)], fill=ROOF, width=4.5)
        _line(d, k, (150 - half * 0.6, y - h), (150 + half * 0.6, y - h), YELLOW, 6)

    def draw(d, k):
        _rrect(d, k, (30, 210, 270, 228), 3, fill=STONE, outline=INK, width=4)                      # steps
        _rrect(d, k, (50, 194, 250, 212), 3, fill=STONE, outline=INK, width=4)
        _rrect(d, k, (68, 128, 232, 194), 2, fill=(240, 218, 176), outline=INK, width=4)            # hall
        for x in (76, 108, 180, 212):
            _rrect(d, k, (x, 128, x + 12, 194), 2, fill=ROOF, outline=INK, width=3)
        _rrect(d, k, (132, 148, 168, 194), 16, fill=(110, 70, 48), outline=INK, width=4)            # door
        roof(d, k, 132, 104, 36)
        _rrect(d, k, (104, 68, 196, 96), 2, fill=(240, 218, 176), outline=INK, width=4)             # upper floor
        roof(d, k, 72, 68, 34)
        _circle(d, k, (150, 26), 9, fill=YELLOW, outline=INK, width=3)
    return [_still(c, "temple", (300, 228), draw)]


def stele(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _rrect(d, k, (30, 14, 150, 190), 50, fill=STONE, outline=INK, width=5)                      # slab, round top
        _rrect(d, k, (30, 100, 150, 190), 2, fill=STONE, outline=INK, width=5)
        _rrect(d, k, (34, 92, 146, 186), 0, fill=STONE)
        _circle(d, k, (90, 52), 18, outline=STONE_D, width=5)                                       # carved sun
        for i, y in enumerate(range(90, 178, 18)):                                                  # carved lines, no letters
            for x in range(48, 130, 22):
                _line(d, k, (x, y + (i % 2) * 3), (x + 13, y), STONE_D, 5)
        _rrect(d, k, (10, 186, 170, 216), 8, fill=STONE_D, outline=INK, width=4.5)                  # base
    return [_still(c, "stele", (180, 216), draw)]


def drum(c: Ctx) -> list[Layer]:
    """A bronze drum (flared top, waist, foot) with the star of its face; rings spread when it sounds."""
    def draw(d, k):
        _polyw(d, k, [(24, 50), (196, 50), (206, 84), (168, 120), (170, 150), (196, 190), (24, 190), (50, 150), (52, 120),
                      (14, 84)], fill=BRONZE, width=5)
        for y, x0, x1 in ((84, 18, 202), (120, 54, 166), (166, 36, 184)):
            _line(d, k, (x0, y), (x1, y), BRONZE_D, 6)
        _ell(d, k, (24, 20, 196, 78), fill=BRONZE_L, outline=INK, width=5)
        _ell(d, k, (54, 30, 166, 68), outline=BRONZE_D, width=4)
        pts = [(110 + (r := (34 if i % 2 == 0 else 9)) * math.cos(math.pi * i / 8), 49 + r * 0.42 * math.sin(math.pi * i / 8))
               for i in range(16)]
        _polyw(d, k, pts, fill=BRONZE_D, outline=None)

    def ring(d, k):
        _ell(d, k, (4, 4, 236, 96), outline=BRONZE_L, width=5)
    out = [_still(c, "drum", (220, 196), draw)]
    r = spr(("drum_ring",), (240, 100), (120, 50), ring)
    for i in range(2):
        u = min(0.9, c.u0 + 0.12 + 0.09 * i)
        out.append(Layer(f"ring{i}", r, hold(c.x), hold(c.gy - 148), scale=lin(periodic(u, 0.2, lambda p: 0.7 + 0.8 * p, 10)),
                         alpha=_alpha(u, 0.2, lambda p: 0.8 * (1 - p), 10), z=4))
    return out


HERITAGE = {
    "mountain": (mountain, False, True, "rises from the ground"),
    "fire": (fire, False, True, "flames flicker, smoke rises"),
    "river": (river, False, True, "waves move along the water"),
    "sword": (sword, False, True, "floats, the blade glints"),
    "pottery": (pottery, False, True, "a patterned jar glints"),
    "temple": (temple, False, True, "stands, tiered roofs"),
    "stele": (stele, False, True, "a carved stone stands"),
    "drum": (drum, False, True, "sound rings spread from the bronze drum"),
}
