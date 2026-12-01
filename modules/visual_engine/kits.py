"""Step 2 - the visual kit of a domain: backdrop, whether a presenter figure stands in the scene, and the pool of
objects used when the narration of a scene names nothing the engine can draw (or to avoid a repeated picture).

Pools are lookup tables (fixed mapping, report Part 3 "pattern -> lookup table"). Backdrops are drawn by code
with a seeded random generator: the same scene gives the same picture, but different scenes of one video get
different skylines, stars and hills, so even a scene with the same objects does not look identical.
"""
from __future__ import annotations

import random
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from modules.video.animation import GROUND_Y
from modules.video.composer import Style
from modules.video.fonts import get_font

POOLS: dict[str, tuple[str, ...]] = {
    "sleep": ("moon", "bed", "brain", "clock", "heart", "star"),
    "economy": ("coin", "bank", "basket", "tag", "bars_up"),
    "nature": ("tree", "sprout", "animal", "sun", "cloud", "bird", "fish"),
    "space": ("planet", "rocket", "moon", "star", "earth"),
    "weather": ("cloud", "building", "flood", "drop", "earth"),
    "tech": ("chip", "signal", "bars_up", "rocket", "book", "phone"),
    "transport": ("car", "gauge", "gear", "battery", "plane"),
    "generic": ("bulb", "book", "bars_up", "clock", "brain", "sprout", "tree", "heart", "signal", "magnifier", "trophy"),
}
# (gradient top, gradient bottom, ground colour, dark?)  -- dark backdrops use light header text
LOOK = {
    "sleep": ((96, 108, 184), (205, 192, 232), (92, 88, 156), False),
    "economy": ((255, 247, 226), (246, 232, 196), (214, 194, 154), False),
    "nature": ((176, 220, 248), (232, 246, 226), (112, 176, 96), False),
    "space": ((10, 12, 36), (34, 26, 70), (28, 30, 60), True),
    "weather": ((140, 160, 190), (204, 214, 230), (98, 106, 122), False),
    "tech": ((14, 34, 50), (26, 66, 84), (20, 48, 62), True),
    "transport": ((196, 222, 244), (240, 236, 224), (126, 130, 142), False),
}
SUB_TOP = 600                                  # the subtitle band starts here (720p); nothing is drawn below it


def is_dark(domain: str) -> bool:
    return LOOK.get(domain, (0, 0, 0, False))[3]


def _gradient(st: Style, top, bottom) -> Image.Image:
    w, h = st.size
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = np.broadcast_to(np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t, (h, w, 3)).astype(np.uint8)
    return Image.fromarray(arr)


def _header(img: Image.Image, st: Style, facet: str, index: int, total: int, accent: tuple, dark: bool) -> None:
    w = st.size[0]
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, int(w * (index + 1) / max(1, total)), 8), fill=accent)
    chip = facet.replace("_", " ").upper()
    f = get_font(24, True)
    cw = int(f.getlength(chip)) + 40
    d.rounded_rectangle((st.margin, 34, st.margin + cw, 76), 21, fill=accent)
    d.text((st.margin + 20, 40), chip, font=f, fill=st.white)
    counter = f"{index + 1} / {total}"
    d.text((w - st.margin - get_font(24).getlength(counter), 42), counter, font=get_font(24),
           fill=(200, 210, 230) if dark else (90, 100, 120))


AI_CROP = 0.86                                 # share of the AI picture's width kept, so the crop can move per video
AI_TINT = 0.07                                 # how much the AI picture leans towards the scene's accent colour
AI_VEIL = 0.14                                 # a light veil over the picture so the figure and the objects stand out
AI_GROUND_ALPHA = 225                          # the code-drawn ground strip over the AI picture (feet stand on it)


def ai_backdrop(art: Image.Image, st: Style, accent: tuple, variant: int) -> tuple[Image.Image, bool]:
    """The AI picture fitted behind a scene: (RGB image of st.size, dark?). Variation by code only, no new request:
    the crop slides and the picture may be mirrored per video (`variant`), and it is tinted a little towards the
    scene's accent colour. Then it is softened (less colour, less contrast, slight blur) so the figure and the
    objects in front stay the clearest things on screen."""
    w, h = st.size
    src = art.convert("RGB")
    if variant % 2:
        src = ImageOps.mirror(src)
    sw, sh = src.size
    cw = min(sw, int(sh * w / h / 0.98), int(sw * AI_CROP))
    chh = int(cw * h / w)
    if chh > sh:                                                # a very wide picture: keep the full height
        chh, cw = sh, int(sh * w / h)
    x0 = int((sw - cw) * ((variant // 2) % 7) / 6)
    y0 = int((sh - chh) * 0.6)
    img = src.crop((x0, y0, x0 + cw, y0 + chh)).resize((w, h), Image.LANCZOS)
    img = ImageEnhance.Color(img).enhance(0.82)
    img = ImageEnhance.Contrast(img).enhance(0.85)
    img = img.filter(ImageFilter.GaussianBlur(1.1))
    img = Image.blend(img, Image.new("RGB", (w, h), tuple(accent[:3])), AI_TINT)
    img = Image.blend(img, Image.new("RGB", (w, h), (255, 255, 255)), AI_VEIL)
    top = np.asarray(img.crop((0, 0, w, 110)).convert("L"), dtype=np.float32).mean()
    return img, bool(top < 110)


def backdrop_variant(text: str) -> int:
    """A stable number per input (topic + claims): the same input gives the same background framing."""
    return zlib.crc32(" ".join(str(text).split()).lower().encode("utf-8")) % 1000


def palette_look(palette) -> tuple:
    """(sky top, sky bottom, ground) from the AI object picker -> a LOOK entry (dark? from the sky's brightness)."""
    top, bottom, ground = (tuple(int(v) for v in c[:3]) for c in palette)
    return top, bottom, ground, (0.299 * top[0] + 0.587 * top[1] + 0.114 * top[2]) < 110


def draw_backdrop(domain: str, st: Style, facet: str, scene_id: int, index: int, total: int, accent: tuple,
                  art: Image.Image | None = None, variant: int = 0, palette=None) -> Image.Image:
    """Background, header and ground of one scene. Never touches the subtitle band.

    art: an AI background (modules/ai/backdrops.py). It replaces the code-drawn sky and skyline; the ground strip,
    the header and the subtitle band are still drawn by code, so the figure stands on the same line as always.
    palette: (sky top, sky bottom, ground) chosen for THIS topic by the AI object picker; it replaces the domain's
    colours (an unusual topic no longer gets the generic grey-blue look)."""
    rnd = random.Random(scene_id * 7919 + index * 104729 + len(domain))
    w, _ = st.size
    top, bottom, ground, dark = LOOK.get(domain, (st.bg_top, st.bg_bottom, (176, 186, 208), False))
    if palette is not None:
        top, bottom, ground, dark = palette_look(palette)
    img = _gradient(st, top, bottom)
    d = ImageDraw.Draw(img, "RGBA")
    if art is not None:
        pic, dark = ai_backdrop(art, st, accent, variant)
        img.paste(pic.crop((0, 0, w, SUB_TOP)), (0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle((0, GROUND_Y, w, SUB_TOP - 1), fill=ground + (AI_GROUND_ALPHA,))
        d.line((0, SUB_TOP, w, SUB_TOP), fill=ground + (255,), width=1)          # row SUB_TOP: exactly as without art
        d.line((0, GROUND_Y + 1, w, GROUND_Y + 1), fill=(255, 255, 255, 110), width=3)
        _header(img, st, facet, index, total, accent, dark)
        return img
    if domain in ("sleep", "space"):
        for _ in range(45 if domain == "sleep" else 140):
            x, y, r = rnd.randrange(w), rnd.randrange(110, 360 if domain == "sleep" else 560), rnd.choice((1, 1, 2, 3))
            d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, rnd.choice((120, 170, 230))))
    elif domain in ("economy", "weather"):
        col = (232, 218, 184, 255) if domain == "economy" else (118, 132, 158, 255)
        x = 0
        while x < w:
            bw, bh = rnd.randrange(60, 130), rnd.randrange(90, 250 if domain == "economy" else 300)
            d.rectangle((x, GROUND_Y - bh, x + bw, GROUND_Y), fill=col)
            x += bw + rnd.randrange(4, 30)
    elif domain == "nature":
        for _ in range(3):
            cx, cw = rnd.randrange(w), rnd.randrange(260, 480)
            d.ellipse((cx - cw, GROUND_Y - rnd.randrange(60, 130), cx + cw, GROUND_Y + 200), fill=(120 + rnd.randrange(30), 190, 120, 255))
        for _ in range(3):
            x, y = rnd.randrange(w), rnd.randrange(130, 260)
            d.ellipse((x, y, x + 110, y + 34), fill=(255, 255, 255, 150))
    elif domain == "transport":                  # distant hills and roadside poles; the ground strip is the road
        for _ in range(3):
            cx, cw = rnd.randrange(w), rnd.randrange(300, 520)
            d.ellipse((cx - cw, GROUND_Y - rnd.randrange(70, 150), cx + cw, GROUND_Y + 220), fill=(168 + rnd.randrange(20), 196, 160, 255))
        x = rnd.randrange(40, 160)
        while x < w:
            d.rectangle((x, GROUND_Y - 150, x + 5, GROUND_Y), fill=(150, 156, 170, 255))
            d.line((x - 18, GROUND_Y - 146, x + 23, GROUND_Y - 146), fill=(150, 156, 170, 255), width=4)
            x += rnd.randrange(260, 380)
    elif domain == "tech":
        for x in range(0, w, 60):
            d.line((x, 100, x, GROUND_Y), fill=(255, 255, 255, 22), width=1)
        for y in range(100, GROUND_Y, 60):
            d.line((0, y, w, y), fill=(255, 255, 255, 22), width=1)
    elif palette is not None:                    # a topic palette on the generic kit: soft distant hills in its colours
        hill = tuple(int(a * 0.55 + b * 0.45) for a, b in zip(bottom, ground))
        for _ in range(3):
            cx, cw = rnd.randrange(w), rnd.randrange(300, 520)
            d.ellipse((cx - cw, GROUND_Y - rnd.randrange(60, 140), cx + cw, GROUND_Y + 40), fill=hill + (255,))
    if domain != "space":
        d.rectangle((0, GROUND_Y, w, SUB_TOP), fill=ground + (255,))
        d.line((0, GROUND_Y + 1, w, GROUND_Y + 1), fill=(255, 255, 255, 90), width=3)
        if domain == "transport":                # lane markings
            for x in range(-rnd.randrange(0, 80), w, 120):
                d.rectangle((x, GROUND_Y + 30, x + 60, GROUND_Y + 36), fill=(245, 245, 240, 230))
    else:
        d.rectangle((0, SUB_TOP - 40, w, SUB_TOP), fill=ground + (255,))
    _header(img, st, facet, index, total, accent, dark)
    return img
