"""Step 3 (v3) - NEW objects for unusual topics: an AI designs the shape, code draws and animates it.

The fixed menu (objects.py + objects_more.py, ~40 objects) cannot show every topic: a video about guitars, volcanoes
or coffee machines used to get the domain's default objects (coins, charts...). Here an LLM DESIGNS a missing object
as a small SVG (modules/ai/object_designer.py) and this module turns it into a normal Visual Engine object:

  parse_svg      a SAFE subset of SVG -> flat primitives (polygons / polylines in a 200 x 200 canvas)
                 <circle> <ellipse> <rect> <polygon> <polyline> <line> <path> (M L H V C S Q T A Z) and <g>,
                 with transform (translate / scale / rotate / matrix) and fill / stroke / style attributes.
                 Everything else (text, images, scripts, links, filters...) is ignored: nothing in the SVG can run.
  normalise      the drawing is fitted into the canvas (an LLM often draws too small or off-centre); a ground object
                 stands on the bottom edge, so it stands on the ground line like the hand-drawn objects
  render         the same look as the hand-drawn objects: flat colours, a bold dark outline around every filled
                 shape (the LLM's own stroke colours are ignored for filled shapes), round joints
  MOTIONS        the movement comes from a FIXED library chosen by name (bob, swing, spin, pulse, float, shake,
                 grow, drive, fly, steam, sparkle, glow) - the model never writes code or keyframes
  register       adds the object to objects.OBJECTS under the key "x_<name>", so the engine, the picker check and
                 the renderer treat it like any other object

A design that is not usable (unparsable, too few shapes, too small, too many points) is rejected: the scene keeps the
menu objects, exactly as before. No text is ever drawn.
ASSUMPTIONS (our own choices, not measured): the limits below, the outline widths and the motion amplitudes.
"""
from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

from modules.video.animation import INK, WHITE, Layer, Track, fade, hold, join, pop, wiggle
from modules.visual_engine.objects import OBJECTS, Ctx, ObjectInfo, _end, _in, _mix, lin, periodic, spr

CANVAS = 200.0                     # the design is fitted into a CANVAS x CANVAS box
PAD = 6.0
MAX_SVG_CHARS = 14000
MAX_PRIMS = 90
MAX_POINTS = 9000
MIN_PRIMS = 2
MIN_EXTENT = 0.30                  # the raw drawing must span at least 30 % of its viewBox in one direction
OUTLINE = 4.2                      # bold outline of a filled shape (canvas units)
OUTLINE_SMALL = 2.6                # ... of a small detail
SMALL_AREA = 0.015                 # a shape smaller than this share of the canvas is a "detail"
TINY_AREA = 0.0025                 # ... and smaller than this has no outline at all (highlights, dots)
PREFIX = "x_"

MOTIONS = {                        # name -> (wide, ground, what it does)   (the menu shown to the LLM)
    "bob": (False, True, "appears, then bobs gently (most still objects)"),
    "swing": (False, True, "rocks from its base like a pendulum (signs, plants, bells)"),
    "spin": (False, False, "turns round and round (wheels, fans, discs, coins)"),
    "pulse": (False, False, "beats bigger and smaller (hearts, alarms, buttons)"),
    "float": (False, False, "hovers in the air (balloons, sky things, icons)"),
    "shake": (False, True, "vibrates (engines, machines, phones ringing, volcanoes)"),
    "grow": (False, True, "grows up from the ground (plants, buildings, towers, mountains)"),
    "drive": (True, True, "drives in from the side and stops (vehicles on the ground)"),
    "fly": (True, False, "flies across the sky (aircraft, flying things)"),
    "steam": (False, True, "steam or smoke rises from its top (hot drinks, food, chimneys, volcanoes)"),
    "sparkle": (False, True, "sparkles twinkle around it (precious, new, special things)"),
    "glow": (False, False, "a soft light glows around it (lamps, fire, screens, the sun)"),
}
DEFAULT_MOTION = "bob"

_NAMED = {
    "black": (0, 0, 0), "white": (255, 255, 255), "red": (222, 58, 58), "green": (84, 170, 98), "blue": (70, 130, 220),
    "yellow": (250, 205, 70), "orange": (245, 150, 50), "purple": (150, 90, 200), "pink": (246, 168, 188),
    "brown": (160, 112, 70), "grey": (150, 160, 175), "gray": (150, 160, 175), "silver": (196, 204, 218),
    "gold": (232, 182, 50), "cyan": (90, 200, 230), "navy": (40, 60, 120), "beige": (240, 225, 195),
    "darkgreen": (40, 110, 60), "lightblue": (170, 210, 245), "darkgray": (90, 98, 112), "darkgrey": (90, 98, 112),
    "lightgray": (210, 215, 222), "lightgrey": (210, 215, 222), "tan": (210, 180, 140), "maroon": (128, 30, 40),
    "teal": (40, 150, 150), "skyblue": (135, 200, 240), "lime": (150, 220, 80), "violet": (190, 120, 230),
}


class GlyphError(ValueError):
    """The SVG cannot be turned into a usable object."""


@dataclass
class Prim:
    pts: list                      # [(x, y)] in canvas units after normalise
    closed: bool
    fill: Optional[tuple]
    stroke: Optional[tuple]
    width: float = 0.0
    stroked: bool = False          # the SVG asked for a stroke on a filled shape (outline kept, in INK)


@dataclass
class Glyph:
    name: str
    prims: list
    motion: str = DEFAULT_MOTION
    ground: bool = True
    info: dict = field(default_factory=dict)
    outline: bool = True          # False: the drawing brings its own lines (library pictures)

    @property
    def key(self) -> str:
        return key_for(self.name)

    @property
    def top(self) -> float:
        """Highest point of the drawing in canvas units (steam and sparkles start there)."""
        return min((y for p in self.prims for _, y in p.pts), default=0.0)


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return s[:32]


def key_for(name: str) -> str:
    return PREFIX + slug(name)


# ------------------------------------------------------------------ colours, numbers, transforms
def parse_color(v) -> Optional[tuple]:
    """'#rgb' | '#rrggbb' | 'rgb(r,g,b)' | a basic name -> (r, g, b); None for 'none'/'transparent'; unknown -> grey."""
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("none", "transparent", ""):
        return None
    if s.startswith("url("):
        return (150, 160, 175)                                   # gradients are not drawn: a neutral flat colour
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", s)
    if m:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    m = re.fullmatch(r"rgba?\(\s*([\d.]+%?)\s*,\s*([\d.]+%?)\s*,\s*([\d.]+%?)(?:\s*,\s*[\d.]+)?\s*\)", s)
    if m:
        out = []
        for g in m.groups():
            out.append(int(min(255, float(g[:-1]) * 2.55 if g.endswith("%") else float(g))))
        return tuple(out)
    return _NAMED.get(s, (150, 160, 175))


_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _nums(s) -> list:
    return [float(x) for x in _NUM.findall(str(s or ""))]


def _f(el, name, default=0.0) -> float:
    v = _nums(el.get(name))
    return v[0] if v else default


def _mat_mul(a, b):
    """Affine matrices (a, b, c, d, e, f) as in SVG: x' = a x + c y + e, y' = b x + d y + f.  Returns a*b."""
    return (a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],
            a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
            a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5])


ID = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def parse_transform(s) -> tuple:
    m = ID
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", str(s or "")):
        a = _nums(args)
        if name == "matrix" and len(a) == 6:
            t = tuple(a)
        elif name == "translate" and a:
            t = (1, 0, 0, 1, a[0], a[1] if len(a) > 1 else 0)
        elif name == "scale" and a:
            t = (a[0], 0, 0, a[1] if len(a) > 1 else a[0], 0, 0)
        elif name == "rotate" and a:
            r = math.radians(a[0])
            t = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
            if len(a) >= 3:
                t = _mat_mul(_mat_mul((1, 0, 0, 1, a[1], a[2]), t), (1, 0, 0, 1, -a[1], -a[2]))
        elif name == "skewX" and a:
            t = (1, 0, math.tan(math.radians(a[0])), 1, 0, 0)
        elif name == "skewY" and a:
            t = (1, math.tan(math.radians(a[0])), 0, 1, 0, 0)
        else:
            continue
        m = _mat_mul(m, t)
    return m


def _apply(m, pts) -> list:
    return [(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]) for x, y in pts]


def _scale_of(m) -> float:
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) or 1.0


# ------------------------------------------------------------------ geometry
def _ellipse_pts(cx, cy, rx, ry, n=40) -> list:
    return [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _rrect_pts(x, y, w, h, rx, ry) -> list:
    rx, ry = min(max(rx, 0), w / 2), min(max(ry, 0), h / 2)
    if rx <= 0 or ry <= 0:
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    out = []
    for cx, cy, a0 in ((x + w - rx, y + ry, -90), (x + w - rx, y + h - ry, 0), (x + rx, y + h - ry, 90), (x + rx, y + ry, 180)):
        for i in range(7):
            a = math.radians(a0 + 15 * i)
            out.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return out


def _bez(p0, p1, p2, p3, n=10) -> list:
    return [((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0],
             (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
            for t in (i / n for i in range(1, n + 1))]


def _arc(p0, rx, ry, phi, large, sweep, p1) -> list:
    """SVG elliptical arc (endpoint parameterisation, SVG 1.1 F.6.5) sampled as points after p0."""
    if rx == 0 or ry == 0 or p0 == p1:
        return [p1]
    rx, ry = abs(rx), abs(ry)
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    lam = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    k = math.sqrt(max(0.0, num / den)) if den else 0.0
    if large == sweep:
        k = -k
    cx1, cy1 = k * rx * y1 / ry, -k * ry * x1 / rx
    cx, cy = c * cx1 - s * cy1 + (p0[0] + p1[0]) / 2, s * cx1 + c * cy1 + (p0[1] + p1[1]) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = ang(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dt = ang((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    n = max(4, int(abs(dt) / (math.pi / 12)))
    out = []
    for i in range(1, n + 1):
        t = t1 + dt * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        out.append((c * x - s * y + cx, s * x + c * y + cy))
    return out


_TOK = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_path(d: str) -> list:
    """Path data -> [(points, closed)] (one entry per subpath)."""
    toks = _TOK.findall(d or "")
    subs, cur, start = [], [], (0.0, 0.0)
    x = y = 0.0
    cmd, i = None, 0
    last_c = last_q = None

    def flush(closed):
        nonlocal cur
        if len(cur) >= 2:
            subs.append((cur, closed))
        cur = []

    def num():
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    flush(True)
                x, y = start
                last_c = last_q = None
                continue
        elif cmd is None:
            i += 1
            continue
        rel = cmd.islower()
        C = cmd.upper()
        try:
            if C == "M":
                flush(False)
                nx, ny = num(), num()
                x, y = (x + nx, y + ny) if rel else (nx, ny)
                start, cur = (x, y), [(x, y)]
                cmd = "l" if rel else "L"                       # following pairs are line-tos
                last_c = last_q = None
            elif C == "L":
                nx, ny = num(), num()
                x, y = (x + nx, y + ny) if rel else (nx, ny)
                cur.append((x, y))
                last_c = last_q = None
            elif C == "H":
                nx = num()
                x = x + nx if rel else nx
                cur.append((x, y))
                last_c = last_q = None
            elif C == "V":
                ny = num()
                y = y + ny if rel else ny
                cur.append((x, y))
                last_c = last_q = None
            elif C in "CS":
                if C == "C":
                    a = (num(), num())
                    a = (x + a[0], y + a[1]) if rel else a
                else:
                    a = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
                b, e = (num(), num()), (num(), num())
                if rel:
                    b, e = (x + b[0], y + b[1]), (x + e[0], y + e[1])
                if not cur:
                    cur = [(x, y)]
                cur += _bez((x, y), a, b, e)
                last_c, last_q = b, None
                x, y = e
            elif C in "QT":
                if C == "Q":
                    q = (num(), num())
                    q = (x + q[0], y + q[1]) if rel else q
                else:
                    q = (2 * x - last_q[0], 2 * y - last_q[1]) if last_q else (x, y)
                e = (num(), num())
                if rel:
                    e = (x + e[0], y + e[1])
                a = (x + 2 / 3 * (q[0] - x), y + 2 / 3 * (q[1] - y))
                b = (e[0] + 2 / 3 * (q[0] - e[0]), e[1] + 2 / 3 * (q[1] - e[1]))
                if not cur:
                    cur = [(x, y)]
                cur += _bez((x, y), a, b, e)
                last_q, last_c = q, None
                x, y = e
            elif C == "A":
                rx, ry, phi, large, sweep = num(), num(), num(), num(), num()
                e = (num(), num())
                if rel:
                    e = (x + e[0], y + e[1])
                if not cur:
                    cur = [(x, y)]
                cur += _arc((x, y), rx, ry, phi, bool(large), bool(sweep), e)
                x, y = e
                last_c = last_q = None
            else:
                i += 1
        except (IndexError, ValueError):
            break
    flush(False)
    return subs


# ------------------------------------------------------------------ SVG -> primitives
def _style(el, inherited: dict) -> dict:
    st = dict(inherited)
    for k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "display", "visibility"):
        if el.get(k) is not None:
            st[k] = el.get(k)
    for part in str(el.get("style") or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip().lower()
            if k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "display", "visibility"):
                st[k] = v.strip()
    return st


def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""


def _clean_svg(text: str) -> str:
    s = str(text or "")
    a = s.lower().find("<svg")
    b = s.lower().rfind("</svg>")
    if a < 0:
        raise GlyphError("no <svg> element")
    s = s[a:b + 6] if b > a else s[a:]
    if len(s) > MAX_SVG_CHARS:
        raise GlyphError(f"SVG too long ({len(s)} characters)")
    if re.search(r"<!(DOCTYPE|ENTITY)", s, re.I):
        raise GlyphError("SVG with a DOCTYPE/ENTITY is not accepted")
    return s


def parse_svg(text: str) -> tuple[list, tuple]:
    """(raw primitives [(points, closed, fill, stroke, width, stroked)], viewBox (x, y, w, h)). Raises GlyphError."""
    try:
        root = ET.fromstring(_clean_svg(text))
    except ET.ParseError as exc:
        raise GlyphError(f"unreadable SVG ({exc})") from None
    if _tag(root) != "svg":
        raise GlyphError("the root element is not <svg>")
    vb = _nums(root.get("viewBox"))
    if len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
        box = tuple(vb)
    else:
        w, h = _f(root, "width", CANVAS), _f(root, "height", CANVAS)
        box = (0.0, 0.0, w if w > 0 else CANVAS, h if h > 0 else CANVAS)
    out: list = []

    def walk(el, m, st, depth):
        if depth > 12 or len(out) > MAX_PRIMS * 2:
            return
        tag = _tag(el)
        if tag in ("defs", "clippath", "mask", "pattern", "lineargradient", "radialgradient", "symbol", "text", "title",
                   "desc", "metadata", "style", "script", "image", "foreignobject", "use", "a", "filter", "marker"):
            return
        st = _style(el, st)
        if st.get("display") == "none" or st.get("visibility") == "hidden":
            return
        try:
            if float(_nums(st.get("opacity", "1"))[0] if _nums(st.get("opacity", "1")) else 1) < 0.08:
                return
        except (IndexError, ValueError):
            pass
        m = _mat_mul(m, parse_transform(el.get("transform")))
        shapes = []
        if tag == "circle":
            r = _f(el, "r")
            if r > 0:
                shapes.append((_ellipse_pts(_f(el, "cx"), _f(el, "cy"), r, r), True))
        elif tag == "ellipse":
            rx, ry = _f(el, "rx"), _f(el, "ry")
            if rx > 0 and ry > 0:
                shapes.append((_ellipse_pts(_f(el, "cx"), _f(el, "cy"), rx, ry), True))
        elif tag == "rect":
            w, h = _f(el, "width"), _f(el, "height")
            if w > 0 and h > 0:
                rx = _f(el, "rx", -1)
                ry = _f(el, "ry", -1)
                rx, ry = (ry if rx < 0 else rx), (rx if ry < 0 else ry)
                shapes.append((_rrect_pts(_f(el, "x"), _f(el, "y"), w, h, max(rx, 0), max(ry, 0)), True))
        elif tag in ("polygon", "polyline"):
            v = _nums(el.get("points"))
            pts = list(zip(v[0::2], v[1::2]))
            if len(pts) >= 2:
                shapes.append((pts, tag == "polygon"))
        elif tag == "line":
            shapes.append(([(_f(el, "x1"), _f(el, "y1")), (_f(el, "x2"), _f(el, "y2"))], False))
        elif tag == "path":
            shapes += parse_path(el.get("d", ""))
        fill = parse_color(st.get("fill", "black"))
        stroke = parse_color(st.get("stroke"))
        sw = (_nums(st.get("stroke-width")) or [1.0])[0] * _scale_of(m)
        for pts, closed in shapes:
            pts = _apply(m, pts)
            f = fill if (closed or len(pts) > 2) else None
            if f is None and stroke is None:
                continue
            out.append((pts, closed or f is not None, f, stroke, sw, stroke is not None))
        if tag in ("svg", "g"):
            for ch in el:
                walk(ch, m, st, depth + 1)

    walk(root, ID, {}, 0)
    return out, box


def _area(pts) -> float:
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2


def normalise(raw: list, box: tuple, ground: bool) -> list:
    """Fit the drawing into the canvas (keeps its proportions); a ground object stands on the bottom edge."""
    if len(raw) < MIN_PRIMS:
        raise GlyphError(f"only {len(raw)} usable shape(s)")
    if len(raw) > MAX_PRIMS:
        raw = raw[:MAX_PRIMS]
    if sum(len(r[0]) for r in raw) > MAX_POINTS:
        raise GlyphError("the drawing has too many points")
    xs = [x for r in raw for x, _ in r[0]]
    ys = [y for r in raw for _, y in r[0]]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    if max(w / box[2], h / box[3]) < MIN_EXTENT:
        raise GlyphError("the drawing is too small")
    if w <= 0 or h <= 0:
        raise GlyphError("the drawing is flat")
    k = (CANVAS - 2 * PAD) / max(w, h)
    ox = (CANVAS - w * k) / 2
    oy = (CANVAS - PAD - h * k) if ground else (CANVAS - h * k) / 2
    prims = []
    for pts, closed, fill, stroke, sw, stroked in raw:
        q = [(round(ox + (x - x0) * k, 2), round(oy + (y - y0) * k, 2)) for x, y in pts]
        prims.append(Prim(q, closed, fill, stroke, min(16.0, max(2.0, sw * k)), stroked))
    if not any(p.fill for p in prims):
        if all(p.stroke is None for p in prims):
            raise GlyphError("nothing to draw")
    return prims


def make_glyph(name: str, svg: str, motion: str = DEFAULT_MOTION, ground: Optional[bool] = None,
               outline: bool = True) -> Glyph:
    """Validated glyph from an SVG (an LLM design or a library picture). Raises GlyphError."""
    if not slug(name):
        raise GlyphError("no name")
    motion = str(motion or "").strip().lower()
    motion = motion if motion in MOTIONS else DEFAULT_MOTION
    if ground is None:
        ground = MOTIONS[motion][1]
    if motion in ("fly", "float", "spin", "pulse", "glow"):
        ground = False
    raw, box = parse_svg(svg)
    prims = normalise(raw, box, bool(ground))
    colours = {p.fill for p in prims if p.fill}
    digest = hashlib.sha1(f"{motion}|{ground}|{svg}".encode("utf-8", "replace")).hexdigest()[:12]
    return Glyph(str(name).strip()[:40], prims, motion, bool(ground),
                 {"shapes": len(prims), "colours": len(colours), "motion": motion, "hash": digest},
                 outline)


# ------------------------------------------------------------------ drawing
def _dark(c) -> bool:
    return c is not None and (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 60


def draw_glyph(g: Glyph):
    """`draw(d, k)` for make_sprite: flat fills, bold INK outlines, round joints (the look of objects.py)."""
    full = CANVAS * CANVAS

    def draw(d, k):
        for p in g.prims:
            P = [(x * k, y * k) for x, y in p.pts]
            if p.closed and p.fill is not None and len(P) >= 3:
                d.polygon(P, fill=p.fill)
                a = _area(p.pts) / full
                width = 0.0 if (a < TINY_AREA and not p.stroked) else (OUTLINE_SMALL if a < SMALL_AREA else OUTLINE)
                if p.stroked and p.stroke is not None and not _dark(p.stroke) and a < SMALL_AREA:
                    width = min(width or OUTLINE_SMALL, OUTLINE_SMALL)
                if not g.outline:
                    width = OUTLINE_SMALL if p.stroked and p.stroke is not None else 0.0
                if width:
                    d.line(P + [P[0], P[1]], fill=INK, width=max(1, int(width * k)), joint="curve")
            elif p.stroke is not None and len(P) >= 2:
                col = INK if _dark(p.stroke) else p.stroke
                pts = P + [P[0]] if p.closed else P
                wpx = max(1, int(p.width * k))
                d.line(pts, fill=col, width=wpx, joint="curve")
                r = wpx / 2
                for x, y in (pts[0], pts[-1]):
                    d.ellipse((x - r, y - r, x + r, y + r), fill=col)
    return draw


# ------------------------------------------------------------------ motion
def _size(c: Ctx, wide: bool) -> float:
    if wide:
        return 1.2
    return max(0.78, min(1.25, c.slot_w * 0.9 / CANVAS))


def build_layers(g: Glyph, c: Ctx) -> list[Layer]:
    from modules.visual_engine.objects_more import _puffs, _sparkles        # helpers shared with the v2 objects
    wide = MOTIONS[g.motion][0]
    S = _size(c, wide)
    e = c.energy
    centre_pivot = g.motion in ("spin", "pulse", "float", "glow", "fly") or not g.ground
    pivot = (100, 100) if centre_pivot else (100, 200)
    sprite = spr(("glyph", g.key, g.info.get("hash", len(g.prims)), centre_pivot), (200, 200), pivot, draw_glyph(g))
    half = CANVAS * S / 2
    if centre_pivot:
        base_y = c.gy - half - 4 if g.ground else c.gy - 250
    else:
        base_y = c.gy
    top_y = (base_y - (CANVAS - g.top) * S) if not centre_pivot else (base_y - (CANVAS / 2 - g.top) * S)
    pin = _in(c)
    scale = Track(tuple((u, v * S) for u, v in pin["scale"].keys), ease=pin["scale"].ease)
    alpha = pin["alpha"]
    x, y, rot = hold(c.x), hold(base_y), hold(0.0)
    out: list[Layer] = []
    m = g.motion
    if m in ("bob", "steam", "sparkle"):
        y = Track(join(((0.0, base_y),), wiggle(base_y, -5 * e, 3, _end(c.u0, 0.12), 1.0, 10)))
    elif m == "swing":
        rot = Track(join(((0.0, 0.0),), wiggle(0.0, 5 * e, 2.5, _end(c.u0, 0.1), 1.0, 10)))
    elif m == "spin":
        u1 = _end(c.u0, 0.06)
        rot = Track(((0.0, 0.0), (u1, 0.0), (1.0, -300.0 * e * (1.0 - u1))), ease=False)
    elif m == "pulse":
        scale = Track(join(tuple((u, v * S) for u, v in pop(c.u0, c.u0 + 0.12, 1.12)),
                           wiggle(S, 0.07 * S * e, 4, _end(c.u0, 0.15), 1.0, 8)))
    elif m == "float":
        y = Track(join(((0.0, base_y),), wiggle(base_y, 12 * e, 2, _end(c.u0, 0.08), 1.0, 10)))
    elif m == "shake":
        x = Track(join(((0.0, c.x),), wiggle(c.x, 3.5 * e, 14, _end(c.u0, 0.12), 1.0, 6)))
    elif m == "grow":
        u1 = _end(c.u0, 0.25)
        scale = Track(((0.0, 0.0), (c.u0, 0.0), (u1, S * 1.04), (_end(u1, 0.04), S)))
        alpha = Track(fade(c.u0, c.u0 + 0.02))
        rot = Track(join(((0.0, 0.0),), wiggle(0.0, 2 * e, 2, _end(u1, 0.05), 1.0, 10)))
    elif m == "drive":
        start = c.x0 - 260 if c.x < c.cx else c.x1 + 260
        stop = c.cx
        u1 = _end(c.u0, 0.18)
        x = Track(((0.0, start), (c.u0, start), (u1, stop)))
        y = Track(join(((0.0, base_y),), wiggle(base_y, -1.5 * e, 10, _end(u1, 0.02), 1.0, 6)))
        scale, alpha = hold(S), Track(fade(c.u0, c.u0 + 0.02))
        rot = Track(((0.0, 0.0), (c.u0, 0.0), (_end(c.u0, 0.12), 0.0), (_end(c.u0, 0.17), 3.0), (_end(u1, 0.05), 0.0)))
    elif m == "fly":
        x = Track(((0.0, c.x0 - 200), (c.u0, c.x0 - 200), (1.0, c.x1 + 120)), ease=False)
        y = Track(join(((0.0, base_y),), wiggle(base_y, 14 * e, 2, c.u0, 1.0, 10)))
        scale, alpha = hold(S), Track(fade(c.u0, c.u0 + 0.02))
        rot = Track(join(((0.0, 0.0),), wiggle(0.0, 3, 2, c.u0, 1.0, 10)))
    if m == "glow":
        r = int(CANVAS * 0.62)
        halo_col = _mix(tuple(c.accent[:3]), WHITE, 0.72)
        halo = spr(("glyph_halo", halo_col), (2 * r, 2 * r), (r, r),
                   lambda d, k: d.ellipse((0, 0, 2 * r * k, 2 * r * k), fill=halo_col))
        out.append(Layer(f"{g.key}_halo", halo, hold(c.x), hold(base_y), scale=Track(join(((0.0, 0.0), (c.u0, 0.0)),
                         wiggle(S, 0.08 * S * e, 3, _end(c.u0, 0.06), 1.0, 8))),
                         alpha=lin(join(((0.0, 0.0), (c.u0, 0.0)), periodic(_end(c.u0, 0.04), 0.33, lambda p: 0.45 + 0.25 * math.sin(2 * math.pi * p), 10))), z=4))
    out.append(Layer(g.key, sprite, x, y, rot=rot, scale=scale, alpha=alpha, z=5))
    if m == "steam":
        out += _puffs(c, c.x + 6, top_y - 6, _end(c.u0, 0.08), n=3, dx=12, rise=90, period=0.22, name="glyph_steam", r=16, z=4)
    elif m == "sparkle":
        w = CANVAS * S / 2
        out += _sparkles(c, [(c.x - w * 0.8, top_y + 30), (c.x + w * 0.85, top_y + 60), (c.x + w * 0.3, top_y - 12),
                             (c.x - w * 0.95, base_y - 50)])
    return out


# ------------------------------------------------------------------ registry
def register(g: Glyph, source: str = "AI-designed") -> str:
    """Make the glyph a Visual Engine object (objects.OBJECTS). Returns its key ("x_<name>")."""
    wide, _, what = MOTIONS[g.motion]
    OBJECTS[g.key] = ObjectInfo(lambda c, g=g: build_layers(g, c), wide=wide, ground=g.ground,
                                motion=f"{source} '{g.name}': {what.split(' (')[0]}")
    return g.key


def is_custom(key: str) -> bool:
    return str(key).startswith(PREFIX)
