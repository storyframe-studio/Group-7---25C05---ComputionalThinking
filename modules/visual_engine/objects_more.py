"""Step 3 (v2) - more objects, so topics outside the first six domains still get a picture that MEANS something.

  car        drives in, brakes, idles (wheels turn with the distance, exhaust puffs); variant "sport" = a low red supercar
  gauge      speedometer: the needle sweeps up, overshoots and trembles at speed
  gear       two meshing gears turning in opposite directions (engine, machine, mechanism)
  sound      a speaker with sound waves spreading out; variant "music" adds rising notes
  phone      a smartphone; notification bubbles pop out and float up
  house      a house; smoke curls up from the chimney, windows glow
  trophy     a cup on a podium; sparkles twinkle around it (win, success)
  magnifier  a magnifying glass sweeping over the stage (search, curiosity, discovery)
  camera     a camera that clicks: flash bursts, the body kicks a little
  food       a steaming bowl with chopsticks on a small table
  plane      an airliner flying across the sky, leaving a trail
  gem        a faceted diamond floating and rocking, sparkles (luxury, rare, precious)
  shield     a shield with a check mark; protective rings spread (safety, security)
  battery    a battery charging cell by cell; a lightning bolt pulses (energy, electricity)

Same building blocks and conventions as objects.py (sprites in 1x units drawn with factor k, Layer tracks over the
scene fraction u, every object starts at ctx.u0). No text is drawn. Colours and sizes: our own choice (assumption).
"""
from __future__ import annotations

import math

from modules.video.animation import (GREY, INK, WHITE, YELLOW, Layer, Track, _circle, _line, _rrect, fade, hold,
                                     join, pop, wiggle)
from modules.visual_engine.objects import (Ctx, _blob, _curve, _ell, _end, _in, _mix, _poly, _polyw, _pulse, _rain_alpha,
                                           _scl, _star_pts, lin, offset, periodic, sample, spr)

RED = (222, 58, 58)
GLASS = (150, 205, 240)
METAL = (196, 204, 218)
METAL_D = (128, 140, 162)
GOLD, GOLD_D, GOLD_L = YELLOW, (222, 160, 34), (255, 236, 160)


def _alpha(u: float, period: float, fn, spc: int = 10) -> Track:
    """Opacity of a repeating effect: invisible before u (lin() would otherwise hold the first value from u=0)."""
    return lin(join(((0.0, 0.0), (max(1e-4, u - 1e-3), 0.0)), periodic(u, period, fn, spc)))


def _appear(c: Ctx, span: float = 0.05) -> Track:
    return Track(fade(c.u0, c.u0 + span))


def _sparkle_sprite(color=WHITE):
    return spr(("sparkle", color), (40, 40), (20, 20), lambda d, k: _polyw(d, k, _star_pts(20, 20, 18, 5, 4), fill=color, width=2.5))


def _sparkles(c: Ctx, spots, color=WHITE, period: float = 0.16, z: int = 8) -> list[Layer]:
    """Little four-point stars that grow and vanish in turn around an object."""
    s, out = _sparkle_sprite(color), []
    for i, (x, y) in enumerate(spots):
        u = min(0.9, c.u0 + 0.08 + 0.05 * i)
        out.append(Layer(f"spark{i}", s, hold(x), hold(y), scale=lin(periodic(u, period, lambda p: 0.2 + 0.9 * math.sin(math.pi * p), 10)),
                         alpha=_alpha(u, period, lambda p: math.sin(math.pi * p), 10), z=z))
    return out


def _puffs(c: Ctx, x: float, y: float, u: float, n: int = 3, dx: float = -10, rise: float = 60, col=(232, 236, 244),
           period: float = 0.18, name: str = "puff", r: float = 14, z: int = 4) -> list[Layer]:
    """Smoke / steam / exhaust: soft circles that rise, grow and fade, one after another."""
    s = spr((name, col, r), (int(2 * r + 8), int(2 * r + 8)), (int(r + 4), int(r + 4)),
            lambda d, k: _circle(d, k, (r + 4, r + 4), r, fill=col, outline=_mix(col, INK, 0.25), width=2))
    out = []
    for i in range(n):
        ui = min(0.95, u + period * i / n)
        out.append(Layer(f"{name}{i}", s, lin(periodic(ui, period, lambda p: x + dx * p, 10)), lin(periodic(ui, period, lambda p: y - rise * p, 10)),
                         scale=lin(periodic(ui, period, lambda p: 0.5 + 0.9 * p, 10)), alpha=_alpha(ui, period, lambda p: 0.9 * (1 - p), 10), z=z))
    return out


# ------------------------------------------------------------------ transport
def _car_body(sport: bool, col: tuple):
    dark, light = _mix(col, INK, 0.28), _mix(col, WHITE, 0.5)

    def draw(d, k):
        if sport:                                    # low wedge: long bonnet, cabin pushed back, spoiler
            body = [(8, 86), (10, 66), (30, 58), (92, 50), (134, 28), (196, 24), (246, 46), (300, 54), (313, 68), (311, 86)]
            glass = [(140, 34), (192, 31), (226, 48), (122, 50)]
        else:                                        # a family car: taller cabin, two windows
            body = [(8, 86), (10, 60), (26, 54), (84, 50), (112, 22), (204, 22), (238, 50), (300, 56), (313, 70), (311, 86)]
            glass = [(118, 28), (158, 28), (158, 50), (96, 50)]
        _polyw(d, k, body, fill=col, width=5)
        _polyw(d, k, [(12, 74), (309, 74), (311, 86), (8, 86)], fill=dark, outline=None)            # shaded sill
        _polyw(d, k, glass, fill=GLASS, width=4)
        if not sport:
            _polyw(d, k, [(166, 28), (200, 28), (226, 50), (166, 50)], fill=GLASS, width=4)
        _line(d, k, (glass[0][0] + 10, glass[0][1] + 4), (glass[3][0] + 20, glass[3][1] - 4), WHITE, 3)  # reflection
        _line(d, k, (172, 54), (168, 82), dark, 3)                                                    # door line
        _rrect(d, k, (148, 58, 162, 62), 2, fill=dark)                                                # handle
        _polyw(d, k, [(290, 58), (309, 63), (307, 71), (292, 69)], fill=(255, 244, 196), width=3)       # headlight
        _rrect(d, k, (8, 62, 20, 72), 3, fill=(255, 92, 80), outline=INK, width=3)                    # tail light
        _curve(d, k, [(40, 61), (96, 54), (128, 38)], light, 4)                                        # shine on the body
        if sport:
            _line(d, k, (26, 50), (30, 58), INK, 4)                                                    # spoiler
            _rrect(d, k, (6, 42, 50, 50), 3, fill=dark, outline=INK, width=3)
            for i in range(3):                                                                         # side air intakes
                _line(d, k, (198 + 9 * i, 60), (190 + 9 * i, 72), INK, 3)
        for x in (80, 240):                                                                            # wheel arches (top half)
            d.pieslice(tuple(v * k for v in (x - 35, 51, x + 35, 121)), 180, 360, fill=INK)
    return spr(("car_body", sport, col), (320, 100), (160, 86), draw)


def _wheel():
    def draw(d, k):
        _circle(d, k, (32, 32), 30, fill=INK)
        _circle(d, k, (32, 32), 19, fill=METAL, outline=METAL_D, width=3)
        for i in range(5):
            a = 2 * math.pi * i / 5
            _line(d, k, (32, 32), (32 + 15 * math.cos(a), 32 + 15 * math.sin(a)), METAL_D, 4)
        _circle(d, k, (32, 32), 6, fill=(90, 100, 120))
    return spr(("wheel",), (64, 64), (32, 32), draw)


def car(c: Ctx) -> list[Layer]:
    sport = c.variant == "sport"
    S = 1.1 if c.partners else 1.25                                        # smaller when it shares the stage
    col = RED if sport else c.accent
    body, wheel = _car_body(sport, col), _wheel()
    x_e = c.x if c.partners else c.cx + 30                                # with company: stop in its own slot
    x_e = min(max(x_e, c.x0 + 200), c.x1 - 200)                           # ...but never off the stage (camera zooms in)
    x_s = min(c.x0 + 150, x_e - 220)
    u1 = _end(c.u0, 0.3)
    dec = lambda f: x_s + (x_e - x_s) * (1 - (1 - f) ** 2)                 # brakes: fast in, slow at the end
    xs = sample(dec, c.u0, u1, 18)
    yb = c.gy - 30 * S
    idle = max(6.0, 40 * (1.0 - u1))
    rumble = Track(join(((0.0, yb),), wiggle(yb, 1.4 * c.energy, idle, _end(u1, 0.01), 1.0, 4)), ease=False)
    spin = lin(sample(lambda f: -math.degrees((dec(f) - x_s) / (30 * S)), c.u0, u1, 18))
    al = _appear(c, 0.04)
    lines = spr(("speed_lines",), (150, 60), (75, 30), lambda d, k: [_line(d, k, (10 + 20 * i, 10 + 20 * i), (140 - 10 * i, 10 + 20 * i), (255, 255, 255), 5) for i in range(3)])
    out = [Layer("car", body, lin(xs), rumble, scale=hold(S), alpha=al, z=6)]
    for i, dx in enumerate((-80, 80)):
        out.append(Layer(f"wheel{i}", wheel, offset(xs, dx * S), rumble, rot=spin, scale=hold(S), alpha=al, z=7))
    out.append(Layer("speed", lines, offset(xs, -250 * S), hold(yb - 40),
                     alpha=Track(((0.0, 0.0), (c.u0, 0.0), (c.u0 + 0.03, 0.85), (max(c.u0 + 0.04, u1 - 0.06), 0.85), (u1 + 0.02, 0.0))), z=5))
    out += _puffs(c, x_e - 168 * S, yb + 14, _end(u1, 0.02), n=3, dx=-45, rise=34, col=(214, 218, 228), period=0.16, name="exhaust", r=11, z=5)
    return out


def gauge(c: Ctx) -> list[Layer]:
    def dial(d, k):
        _circle(d, k, (100, 100), 96, fill=(46, 54, 72), outline=INK, width=5)
        for a0, a1, col in ((180, 250, (90, 190, 110)), (250, 310, YELLOW), (310, 360, RED)):         # green, yellow, red zone
            d.arc(tuple(v * k for v in (22, 22, 178, 178)), a0, a1, fill=col, width=int(12 * k))
        for i in range(10):
            a = math.radians(180 + 20 * i)
            _line(d, k, (100 + 64 * math.cos(a), 100 + 64 * math.sin(a)), (100 + 72 * math.cos(a), 100 + 72 * math.sin(a)), WHITE, 3)
        _rrect(d, k, (70, 128, 130, 146), 5, fill=(70, 80, 102))                                       # blank display (no digits)
    needle = spr(("needle",), (24, 90), (12, 78), lambda d, k: (_poly(d, k, [(12, 4), (18, 78), (6, 78)], fill=(255, 110, 70), outline=INK),
                                                              _circle(d, k, (12, 78), 9, fill=INK)))
    y = c.gy - 230
    u1 = _end(c.u0, 0.25)
    sweep = ((0.0, 95.0), (c.u0 + 0.04, 95.0), (u1, -78.0), (_end(u1, 0.04), -62.0))
    tremble = wiggle(-66.0, 4 * c.energy, max(4.0, 24 * (1.0 - u1)), _end(u1, 0.06), 1.0, 4)
    pin = _in(c)
    return [Layer("dial", spr(("dial",), (200, 200), (100, 100), dial), hold(c.x), hold(y), scale=_scl(pin["scale"], 1.1), alpha=pin["alpha"], z=5),
            Layer("needle", needle, hold(c.x), hold(y), rot=Track(join(sweep, tremble)), scale=hold(1.1), alpha=Track(fade(c.u0 + 0.04, c.u0 + 0.07)), z=6)]


def _gear_pts(cx, cy, r_out, r_in, n):
    T, pts = 2 * math.pi / n, []
    for i in range(n):
        a = T * i
        for r, da in ((r_in, -0.30), (r_out, -0.16), (r_out, 0.16), (r_in, 0.30)):
            pts.append((cx + r * math.cos(a + da * T), cy + r * math.sin(a + da * T)))
    return pts


def _gear_sprite(r: float, n: int, col: tuple):
    size = int(2 * r + 12)
    m = size / 2

    def draw(d, k):
        _polyw(d, k, _gear_pts(m, m, r, r - 13, n), fill=col, width=4)
        _circle(d, k, (m, m), r * 0.55, fill=_mix(col, WHITE, 0.3), outline=INK, width=3)
        _circle(d, k, (m, m), r * 0.18, fill=(60, 70, 90), outline=INK, width=3)
    return spr(("gear", r, n, col), (size, size), (int(m), int(m)), draw)


def gear(c: Ctx) -> list[Layer]:
    big_r, small_r, nb, ns = 70.0, 44.0, 12, 8
    big, small = _gear_sprite(big_r, nb, _mix(c.accent, METAL, 0.45)), _gear_sprite(small_r, ns, _mix(c.accent2, METAL, 0.35))
    bx, by = c.x - 34, c.gy - 200
    dist, a = big_r + small_r - 10, math.radians(-32)
    sx, sy = bx + dist * math.cos(a), by + dist * math.sin(a)
    turns = 1.4 * c.energy
    u_s = _end(c.u0, 0.06)
    rot_b = Track(((0.0, 0.0), (u_s, 0.0), (1.0, -360.0 * turns)), ease=False)
    rot_s = Track(((0.0, 180.0 / ns), (u_s, 180.0 / ns), (1.0, 180.0 / ns + 360.0 * turns * nb / ns)), ease=False)
    pin = _in(c)
    return [Layer("gear_big", big, hold(bx), hold(by), rot=rot_b, scale=pin["scale"], alpha=pin["alpha"], z=5),
            Layer("gear_small", small, hold(sx), hold(sy), rot=rot_s, scale=pin["scale"], alpha=pin["alpha"], z=6)]


# ------------------------------------------------------------------ everyday things
def sound(c: Ctx) -> list[Layer]:
    def box(d, k):
        _rrect(d, k, (4, 4, 96, 156), 14, fill=(62, 70, 92), outline=INK, width=5)
        _circle(d, k, (50, 44), 20, fill=(40, 46, 62), outline=GREY, width=4)                        # tweeter
        _circle(d, k, (50, 44), 7, fill=GREY)
        _circle(d, k, (50, 108), 34, fill=(40, 46, 62), outline=c.accent, width=5)                   # woofer
        _circle(d, k, (50, 108), 14, fill=_mix(c.accent, INK, 0.2))
        _line(d, k, (14, 16), (14, 140), _mix((62, 70, 92), WHITE, 0.25), 3)
    out = [Layer("speaker", spr(("speaker", c.accent), (100, 160), (50, 160), box), hold(c.x - 60), hold(c.gy),
                 scale=_pulse(c, 0.03, 10, 0.08), alpha=_appear(c), z=5)]
    cx, cy = c.x - 60 + 30, c.gy - 52
    for i in range(3):
        R = 60
        wave = spr(("wave", c.accent2), (2 * R + 12, 2 * R + 12), (R + 6, R + 6),
                   lambda d, k, R=R: d.arc(tuple(v * k for v in (6, 6, 2 * R + 6, 2 * R + 6)), -40, 40, fill=c.accent2, width=int(8 * k)))
        u = min(0.9, c.u0 + 0.05 + 0.06 * i)
        out.append(Layer(f"wave{i}", wave, hold(cx), hold(cy), scale=lin(periodic(u, 0.18, lambda p: 0.7 + 1.5 * p, 10)),
                         alpha=_alpha(u, 0.18, lambda p: max(0.0, 1 - p) * min(1.0, p * 8), 10), z=4))
    if c.variant == "music":
        note = spr(("note", c.accent), (40, 60), (20, 30), lambda d, k: (_ell(d, k, (4, 38, 24, 54), fill=c.accent, outline=INK, width=3),
                                                                          _line(d, k, (22, 46), (22, 8), INK, 4), _line(d, k, (22, 8), (36, 16), INK, 4)))
        for i in range(2):
            u = min(0.9, c.u0 + 0.12 + 0.1 * i)
            out.append(Layer(f"note{i}", note, lin(periodic(u, 0.3, lambda p, i=i: cx + 60 + 50 * i + 20 * math.sin(2 * math.pi * p), 12)),
                             lin(periodic(u, 0.3, lambda p: cy - 40 - 160 * p, 12)), alpha=_alpha(u, 0.3, lambda p: math.sin(math.pi * p), 12), z=6))
    return out


def phone(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _rrect(d, k, (4, 4, 116, 216), 20, fill=(40, 46, 62), outline=INK, width=5)
        _rrect(d, k, (14, 22, 106, 196), 8, fill=_mix(c.accent, WHITE, 0.72))
        cols = (c.accent, c.accent2, (90, 190, 110), (250, 170, 70), (120, 150, 240), (230, 100, 140))
        for i in range(6):                                                                          # app icons
            x, y = 26 + 30 * (i % 3), 38 + 32 * (i // 3)
            _rrect(d, k, (x, y, x + 22, y + 22), 6, fill=cols[i], outline=INK, width=2)
        _rrect(d, k, (24, 110, 96, 136), 6, fill=WHITE, outline=GREY, width=2)                      # a message card
        _line(d, k, (32, 120), (84, 120), GREY, 4)
        _line(d, k, (32, 128), (66, 128), GREY, 4)
        _rrect(d, k, (46, 10, 74, 15), 2, fill=(70, 78, 98))                                        # speaker slit
        _rrect(d, k, (44, 202, 76, 207), 2, fill=GREY)                                              # home bar
    y = c.gy - 190
    pin = _in(c)
    out = [Layer("phone", spr(("phone", c.accent, c.accent2), (120, 220), (60, 110), draw), hold(c.x), hold(y),
                 rot=Track(join(((0.0, 0.0),), wiggle(0.0, 4 * c.energy, 2.5, _end(c.u0, 0.1), 1.0, 8))), scale=_scl(pin["scale"], 1.1), alpha=pin["alpha"], z=5)]
    bubble = spr(("notif", c.accent2), (90, 44), (45, 22), lambda d, k: (_rrect(d, k, (3, 3, 87, 41), 14, fill=WHITE, outline=INK, width=3),
                                                                      _circle(d, k, (22, 22), 9, fill=c.accent2), _line(d, k, (38, 18), (74, 18), GREY, 4),
                                                                      _line(d, k, (38, 28), (62, 28), GREY, 4)))
    for i in range(3):
        u = min(0.9, c.u0 + 0.1 + 0.07 * i)
        side = 1 if i % 2 == 0 else -1
        out.append(Layer(f"notif{i}", bubble, lin(periodic(u, 0.24, lambda p, s=side: c.x + s * (70 + 20 * p), 10)),
                         lin(periodic(u, 0.24, lambda p: y - 60 - 120 * p, 10)), scale=lin(periodic(u, 0.24, lambda p: min(1.0, 0.3 + p * 4), 10)),
                         alpha=_alpha(u, 0.24, lambda p: min(1.0, p * 8, (1 - p) * 3), 10), z=6))
    return out


def house(c: Ctx) -> list[Layer]:
    wall, wall_d = (246, 232, 206), (222, 200, 166)
    roof, roof_d = c.accent, _mix(c.accent, INK, 0.3)

    def draw(d, k):
        _rrect(d, k, (150, 20, 174, 74), 2, fill=(170, 110, 84), outline=INK, width=4)             # chimney
        _rrect(d, k, (24, 82, 196, 196), 3, fill=wall, outline=INK, width=4.5)                    # walls
        _rrect(d, k, (24, 180, 196, 196), 2, fill=wall_d, outline=INK, width=3)
        _polyw(d, k, [(8, 92), (110, 12), (212, 92)], fill=roof, width=5)                          # roof
        _line(d, k, (30, 84), (110, 22), _mix(roof, WHITE, 0.35), 4)
        _rrect(d, k, (92, 122, 128, 196), 4, fill=(150, 100, 66), outline=INK, width=4)           # door
        _circle(d, k, (120, 162), 3, fill=YELLOW)
        for x in (42, 148):                                                                         # windows (lit)
            _rrect(d, k, (x, 108, x + 34, 144), 4, fill=(255, 222, 120), outline=INK, width=4)
            _line(d, k, (x + 17, 110), (x + 17, 142), INK, 3)
            _line(d, k, (x + 2, 126), (x + 32, 126), INK, 3)
        _rrect(d, k, (100, 50, 120, 70), 10, fill=(255, 222, 120), outline=INK, width=3)          # attic window
    out = [Layer("house", spr(("house", roof), (220, 200), (110, 200), draw), hold(c.x), hold(c.gy), **_in(c), z=5)]
    out += _puffs(c, c.x + 52, c.gy - 186, _end(c.u0, 0.08), n=3, dx=18, rise=90, period=0.24, name="smoke", r=13, col=(196, 202, 214), z=4)
    return out


def trophy(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _rrect(d, k, (14, 196, 166, 236), 6, fill=c.accent, outline=INK, width=4.5)               # podium
        _line(d, k, (24, 206), (156, 206), _mix(c.accent, WHITE, 0.4), 4)
        _rrect(d, k, (46, 172, 134, 196), 5, fill=(110, 80, 60), outline=INK, width=4)            # base
        _rrect(d, k, (78, 128, 102, 174), 4, fill=GOLD_D, outline=INK, width=4)                   # stem
        d.arc(tuple(v * k for v in (14, 28, 64, 92)), 90, 270, fill=INK, width=int(11 * k))       # handles
        d.arc(tuple(v * k for v in (14, 28, 64, 92)), 90, 270, fill=GOLD_D, width=int(5 * k))
        d.arc(tuple(v * k for v in (116, 28, 166, 92)), 270, 90, fill=INK, width=int(11 * k))
        d.arc(tuple(v * k for v in (116, 28, 166, 92)), 270, 90, fill=GOLD_D, width=int(5 * k))
        _polyw(d, k, [(40, 18), (140, 18), (134, 70), (114, 116), (90, 130), (66, 116), (46, 70)], fill=GOLD, width=5)   # cup
        _polyw(d, k, _star_pts(90, 62, 18, 8), fill=GOLD_D, outline=None)
        _curve(d, k, [(56, 30), (58, 62), (72, 98)], GOLD_L, 6)                                    # shine
    pin = _in(c)
    out = [Layer("trophy", spr(("trophy", c.accent), (180, 240), (90, 240), draw), hold(c.x), hold(c.gy), scale=pin["scale"], alpha=pin["alpha"], z=5)]
    out += _sparkles(c, [(c.x - 70, c.gy - 230), (c.x + 78, c.gy - 200), (c.x + 30, c.gy - 262), (c.x - 92, c.gy - 150)], WHITE)
    return out


def magnifier(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _line(d, k, (110, 110), (156, 156), INK, 22)                                              # handle
        _line(d, k, (112, 112), (154, 154), (140, 92, 60), 13)
        _circle(d, k, (70, 70), 56, fill=(210, 236, 255, 110))                                    # see-through lens
        _circle(d, k, (70, 70), 56, outline=INK, width=13)
        _circle(d, k, (70, 70), 52, outline=_mix(c.accent, METAL, 0.4), width=6)
        d.arc(tuple(v * k for v in (32, 32, 108, 108)), 200, 250, fill=WHITE, width=int(6 * k))
    y0 = c.gy - 220
    amp = min(90.0, max(30.0, c.slot_w * 0.25))                     # v4: the sweep stays inside the stage
    xc = min(max(c.x - 20, c.x0 + 70 + amp), c.x1 - 100 - amp)
    xs = sample(lambda f: xc + amp * math.sin(2 * math.pi * 1.1 * f), c.u0, 1.0, 40)
    ys = sample(lambda f: y0 + 34 * math.sin(2 * math.pi * 2.2 * f), c.u0, 1.0, 40)
    pin = _in(c)
    return [Layer("magnifier", spr(("magnifier", c.accent), (170, 170), (70, 70), draw), lin(xs), lin(ys),
                  rot=Track(join(((0.0, 0.0),), wiggle(0.0, 8, 1.1, c.u0, 1.0, 10))), scale=_scl(pin["scale"], 1.1), alpha=pin["alpha"], z=7)]


def camera(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _rrect(d, k, (40, 8, 92, 30), 6, fill=(62, 70, 92), outline=INK, width=4)                # top bump
        _rrect(d, k, (4, 24, 176, 124), 16, fill=(62, 70, 92), outline=INK, width=5)
        _rrect(d, k, (4, 50, 176, 98), 2, fill=(84, 92, 116))                                       # grip band
        _circle(d, k, (96, 74), 42, fill=METAL, outline=INK, width=5)                              # lens barrel
        _circle(d, k, (96, 74), 28, fill=(34, 44, 70), outline=INK, width=3)
        _circle(d, k, (96, 74), 14, fill=_mix(c.accent, (34, 44, 70), 0.5))
        _circle(d, k, (88, 66), 6, fill=WHITE)
        _rrect(d, k, (140, 34, 166, 50), 4, fill=(255, 244, 196), outline=INK, width=3)          # flash window
        _rrect(d, k, (16, 14, 34, 24), 3, fill=RED, outline=INK, width=2)                          # shutter button
    flash = spr(("flash",), (120, 120), (60, 60), lambda d, k: _polyw(d, k, _star_pts(60, 60, 56, 14, 8), fill=(255, 250, 220), outline=None))
    y = c.gy - 200
    u = _end(c.u0, 0.08)
    kick = lin(periodic(u, 0.22, lambda p: 1.1 * (1.0 + 0.06 * max(0.0, 1 - p * 6)), 12))
    return [Layer("camera", spr(("camera", c.accent), (180, 130), (90, 70), draw), hold(c.x), hold(y),
                  scale=Track(join(pop(c.u0, c.u0 + 0.12, 1.2), kick.keys)), alpha=_appear(c), z=5),
            Layer("flash", flash, hold(c.x + 63), hold(y - 28), scale=lin(periodic(u, 0.22, lambda p: 0.4 + 1.6 * min(1.0, p * 8), 12)),
                  alpha=_alpha(u, 0.22, lambda p: max(0.0, 1 - p * 5), 12), z=6)]


def food(c: Ctx) -> list[Layer]:
    def table(d, k):
        _rrect(d, k, (4, 4, 216, 22), 6, fill=(176, 122, 80), outline=INK, width=4)
        for x in (24, 184):
            _rrect(d, k, (x, 20, x + 14, 92), 4, fill=(150, 100, 66), outline=INK, width=4)

    def bowl(d, k):
        _blob(d, k, [((54, 54), 22), ((84, 46), 26), ((114, 54), 22), ((84, 60), 24)], (250, 232, 180), width=3)  # rice / noodles
        for x, y in ((62, 46), (84, 36), (104, 46), (90, 56)):
            d.arc(tuple(v * k for v in (x - 8, y - 6, x + 8, y + 6)), 200, 340, fill=(220, 190, 120), width=int(3 * k))
        _circle(d, k, (66, 58), 7, fill=(110, 190, 110), outline=INK, width=2)                    # herbs
        _circle(d, k, (106, 60), 6, fill=(230, 100, 80), outline=INK, width=2)
        d.chord(tuple(v * k for v in (14, 2, 154, 126)), 0, 180, fill=c.accent, outline=INK, width=int(5 * k))  # bowl
        _rrect(d, k, (12, 60, 156, 70), 5, fill=_mix(c.accent, WHITE, 0.35), outline=INK, width=4)  # rim
        d.arc(tuple(v * k for v in (34, 40, 134, 118)), 30, 80, fill=_mix(c.accent, WHITE, 0.5), width=int(5 * k))
        _line(d, k, (120, 54), (170, 6), (160, 110, 70), 6)                                        # chopsticks
        _line(d, k, (128, 58), (176, 16), (160, 110, 70), 6)
    out = [Layer("table", spr(("table",), (220, 96), (110, 96), table), hold(c.x), hold(c.gy), alpha=_appear(c, 0.04), z=4),
           Layer("bowl", spr(("bowl", c.accent), (180, 130), (84, 130), bowl), hold(c.x), hold(c.gy - 92), **_in(c), z=5)]
    steam = spr(("steam",), (30, 70), (15, 35), lambda d, k: _curve(d, k, [(15, 66), (6, 48), (22, 30), (10, 8)], (255, 255, 255), 5))
    for i, dx in enumerate((-30, 0, 30)):
        u = min(0.9, c.u0 + 0.08 + 0.05 * i)
        out.append(Layer(f"steam{i}", steam, hold(c.x + dx), lin(periodic(u, 0.2, lambda p: c.gy - 190 - 50 * p, 10)),
                         alpha=_alpha(u, 0.2, lambda p: 0.9 * math.sin(math.pi * p), 10), z=6))
    return out


def plane(c: Ctx) -> list[Layer]:
    def draw(d, k):
        _polyw(d, k, [(70, 44), (40, 4), (58, 4), (104, 44)], fill=c.accent, width=4)            # tail fin
        _polyw(d, k, [(120, 52), (96, 96), (124, 96), (176, 56)], fill=_mix(c.accent, INK, 0.2), width=4)   # far wing
        _rrect(d, k, (30, 36, 236, 70), 17, fill=WHITE, outline=INK, width=5)                   # fuselage
        _polyw(d, k, [(236, 40), (256, 53), (236, 66)], fill=WHITE, width=4)                    # nose
        _polyw(d, k, [(232, 44), (248, 52), (232, 52)], fill=GLASS, outline=None)               # cockpit
        for x in range(80, 220, 18):
            _circle(d, k, (x, 50), 4.5, fill=GLASS, outline=INK, width=2)
        _line(d, k, (40, 62), (230, 62), c.accent, 4)                                            # stripe
        _polyw(d, k, [(126, 58), (100, 112), (132, 112), (180, 60)], fill=c.accent, width=4)    # near wing
    x_a, x_b = c.x0 + 90, c.x1 - 90
    path = sample(lambda f: x_a + (x_b - x_a) * f, c.u0, 1.0, 30)
    ys = sample(lambda f: c.gy - 250 - 100 * f + 18 * math.sin(2 * math.pi * 1.2 * f), c.u0, 1.0, 30)
    al = _appear(c)
    dot = spr(("trail",), (24, 24), (12, 12), lambda d, k: _circle(d, k, (12, 12), 9, fill=(255, 255, 255)))
    out = [Layer("plane", spr(("plane", c.accent), (260, 116), (140, 58), draw), lin(path), lin(ys), rot=hold(6.0), scale=hold(1.1), alpha=al, z=6)]
    for i in range(4):                                                                             # a fading trail behind it
        out.append(Layer(f"trail{i}", dot, offset(path, -150 - 34 * i), offset(ys, 10 + 4 * i), scale=hold(1.0 - 0.18 * i),
                         alpha=Track(fade(c.u0 + 0.02, c.u0 + 0.06 + 0.02 * i)), z=5))
    return out


def gem(c: Ctx) -> list[Layer]:
    t1, t2, t3 = (196, 240, 255), (120, 206, 240), (70, 160, 220)

    def draw(d, k):
        top = [(40, 10), (100, 10), (130, 44), (10, 44)]
        _polyw(d, k, top, fill=t1, width=4.5)
        _polyw(d, k, [(10, 44), (130, 44), (70, 140)], fill=t2, width=4.5)
        for pts, col in (([(40, 10), (56, 44), (10, 44)], t2), ([(100, 10), (130, 44), (84, 44)], t2),
                         ([(56, 44), (84, 44), (70, 140)], t1), ([(10, 44), (56, 44), (70, 140)], t3)):
            _polyw(d, k, pts, fill=col, outline=INK, width=2.5)
        _line(d, k, (40, 10), (56, 44), INK, 2.5)
        _line(d, k, (100, 10), (84, 44), INK, 2.5)
        _polyw(d, k, top + [top[0]], fill=None, width=4.5)
        _line(d, k, (48, 18), (60, 18), WHITE, 4)
    y = c.gy - 240
    pin = _in(c)
    ys = Track(join(((0.0, y),), wiggle(y, 10, 2.0, _end(c.u0, 0.1), 1.0, 8)))
    out = [Layer("gem", spr(("gem",), (140, 150), (70, 75), draw), hold(c.x), ys, rot=Track(join(((0.0, 0.0),), wiggle(0.0, 7, 2.0, _end(c.u0, 0.1), 1.0, 8))),
                 scale=_scl(pin["scale"], 1.2), alpha=pin["alpha"], z=6)]
    out += _sparkles(c, [(c.x - 72, y - 60), (c.x + 70, y - 30), (c.x + 40, y + 70), (c.x - 60, y + 40)], WHITE, period=0.14)
    return out


def shield(c: Ctx) -> list[Layer]:
    col = _mix(c.accent, (60, 130, 220), 0.4)

    def draw(d, k):
        pts = [(70, 4), (132, 26), (128, 92), (70, 150), (12, 92), (8, 26)]
        _polyw(d, k, pts, fill=col, width=5.5)
        _polyw(d, k, [(70, 18), (118, 36), (115, 88), (70, 134), (25, 88), (22, 36)], fill=_mix(col, WHITE, 0.25), outline=None)
        _polyw(d, k, [(70, 18), (118, 36), (115, 88), (70, 134)], fill=_mix(col, INK, 0.08), outline=None)   # darker half
        _line(d, k, (44, 78), (64, 100), WHITE, 12)                                                 # check mark
        _line(d, k, (64, 100), (102, 54), WHITE, 12)
    ring = spr(("shield_ring", col), (220, 220), (110, 110), lambda d, k: _circle(d, k, (110, 110), 104, outline=col + (210,), width=5))
    y = c.gy - 230
    out = [Layer("shield", spr(("shield", col), (140, 156), (70, 78), draw), hold(c.x), hold(y), scale=_scl(_pulse(c, 0.04, 3), 1.15), alpha=_appear(c), z=6)]
    for i in range(2):
        u = min(0.88, c.u0 + 0.1 + 0.12 * i)
        out.append(Layer(f"ring{i}", ring, hold(c.x), hold(y), scale=lin(periodic(u, 0.24, lambda p: 0.75 + 0.9 * p)),
                         alpha=_alpha(u, 0.24, lambda p: 0.8 * (1 - p)), z=5))
    return out


def battery(c: Ctx) -> list[Layer]:
    green = (90, 196, 110)

    def shell(d, k):
        _rrect(d, k, (4, 4, 196, 96), 16, fill=(52, 60, 80), outline=INK, width=6)
        _rrect(d, k, (196, 32, 214, 68), 5, fill=GREY, outline=INK, width=4)                     # terminal
        _line(d, k, (20, 16), (180, 16), (90, 100, 124), 4)
    cell = spr(("cell", green), (40, 70), (20, 35), lambda d, k: _rrect(d, k, (3, 3, 37, 67), 6, fill=green, outline=_mix(green, INK, 0.4), width=2))
    bolt = spr(("bolt",), (60, 90), (30, 45), lambda d, k: _polyw(d, k, [(34, 4), (8, 50), (28, 50), (22, 86), (52, 36), (32, 36)], fill=YELLOW, width=4))
    y = c.gy - 220
    pin = _in(c)
    out = [Layer("battery", spr(("battery",), (220, 100), (105, 50), shell), hold(c.x), hold(y), scale=_scl(pin["scale"], 1.15), alpha=pin["alpha"], z=5)]
    u = _end(c.u0, 0.1)
    for i in range(4):                                                                             # cells light up one by one, then again
        lo = i / 4.0
        out.append(Layer(f"cell{i}", cell, hold(c.x + (-66 + 44 * i) * 1.15), hold(y), scale=hold(1.15),
                         alpha=_alpha(u, 0.3, lambda p, lo=lo: 1.0 if p >= lo * 0.8 else 0.0, 20), z=6))
    out.append(Layer("bolt", bolt, hold(c.x), hold(y - 92), scale=Track(join(pop(c.u0 + 0.06, c.u0 + 0.16, 1.3), wiggle(1.0, 0.1, 4, _end(c.u0, 0.17), 1.0, 8))),
                     alpha=Track(fade(c.u0 + 0.06, c.u0 + 0.1)), z=7))
    return out


# name -> (builder, wide, ground, motion). Registered into objects.OBJECTS (see the end of objects.py).
MORE = {
    "car": (car, True, True, "drives in, brakes, idles; wheels turn, exhaust puffs"),
    "gauge": (gauge, False, False, "speedometer needle sweeps up and trembles"),
    "gear": (gear, False, False, "two gears mesh and turn"),
    "sound": (sound, False, True, "sound waves spread from a speaker"),
    "phone": (phone, False, False, "notifications pop out and float up"),
    "house": (house, False, True, "smoke curls from the chimney"),
    "trophy": (trophy, False, True, "sparkles twinkle around the cup"),
    "magnifier": (magnifier, False, False, "sweeps over the stage, searching"),
    "camera": (camera, False, False, "clicks: the flash bursts"),
    "food": (food, False, True, "steam rises from the bowl"),
    "plane": (plane, True, False, "flies across, leaving a trail"),
    "gem": (gem, False, False, "floats, rocks and sparkles"),
    "shield": (shield, False, False, "protective rings spread"),
    "battery": (battery, False, False, "charges cell by cell"),
}
