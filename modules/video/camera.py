"""Virtual camera for the ANIMATION format: push-in, pull-out, pan, shake, and a different framing per scene.

The camera does not change what is drawn; it changes which part of the drawn frame we look at. `LayerRenderer`
composites the scene (backdrop + layers) as before and then calls `CameraPlan.apply`, which crops a box of the
STAGE (the band between the header and the subtitle band) and scales it back to the full stage size. The header
(progress bar, facet chip, counter) and the subtitle band are never moved, so subtitles stay readable and
`check_animation` still finds the subtitle band untouched. Subtitles are burned in later by render.py, after this.

  CameraPlan   kind + zoom at the start / end of the scene + the point the camera moves towards (anchor)
  kinds        static     no movement (zoom stays at z0, which may already be > 1: a "medium shot")
               push_in    zoom in slowly towards the anchor (the figure, or the prop)
               pull_out   zoom out from the anchor to the wide shot (used for the summary)
               pan        the zoom stays the same, the view slides from the figure to the prop
  shake        a short decaying shake at "impact" moments: the figure lands a jump, is surprised, cheers or gets
               an idea (StickmanLayer.impacts). Deterministic: the same scene gives the same frames.
  cut framing  `plan_camera` alternates wide / medium starting framing between scenes, so a cut from one scene
               to the next also changes the shot size, like an edited video.
  fast cuts    optional (`punch_in`): at most one hard cut inside a scene, when a picture appears or at a pause of
               the narration - wide before it, closer on a picture after. The close shot never slices a picture; the
               figure may be framed from the waist up. Scenes without such a moment are not cut.

ASSUMPTIONS (our own choices, not measured): zoom range 1.0-1.18, shake amplitude 6 px x energy for 0.35 s at
14 Hz, the 24 px feather at the top of the stage, and the rule table in `plan_camera`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from PIL import Image


def smooth(f: float) -> float:
    """Ease in and out (same curve as animation.smooth; kept here so animation.py can import this module)."""
    return f * f * (3.0 - 2.0 * f)


ENABLED = True                          # module switch: False = every scene is filmed with a static wide shot
KINDS = ("static", "push_in", "pull_out", "pan")
Z_WIDE, Z_MEDIUM, Z_CLOSE = 1.0, 1.10, 1.18
MIN_SHOT_S = 2.0                        # fast cuts: neither side of the cut is shorter than this (assumption)
CUT_ZOOM, MIN_CUT_ZOOM = 1.4, 1.18      # fast cuts: closest zoom, and the least that still reads as a new shot
CUT_MARGIN = 20                         # fast cuts: air around the framed picture, px
SHAKE_S, SHAKE_HZ, SHAKE_PX = 0.35, 14.0, 6.0
FEATHER_PX = 24                         # the zoomed stage blends into the fixed header over this many rows
MAX_ZOOM = 1.6
PAN_S = 0.80                            # connected scenes: the stage of a new place pans in over this long


def pan_s(duration_s: float) -> float:
    return min(PAN_S, 0.4 * duration_s)


@dataclass(frozen=True)
class CameraPlan:
    kind: str = "static"
    z0: float = 1.0                     # zoom at the start and at the end of the scene (1 = the whole stage)
    z1: float = 1.0
    ax0: float = 640.0                  # anchor (frame pixels) at the start / end: the zoom keeps this point still
    ay0: float = 400.0
    ax1: float = 640.0
    ay1: float = 400.0
    shake: float = 1.0                  # shake strength (0 = never shake)
    impacts: tuple = field(default_factory=tuple)     # seconds; filled by the renderer from the layers

    shots: tuple = field(default_factory=tuple)       # fast cuts: (CameraPlan before the cut, CameraPlan after it)
    cut_s: float = 0.0                                # ... and when the cut happens, seconds into the scene
    settle_in: float = 0.0                            # connected scenes: wide at the start / end of the scene, the
    settle_out: float = 0.0                           # ... zoom comes in / goes back over this many seconds
    hold_in: float = 0.0                              # ... and stays wide this long first (a new place pans in)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown camera kind {self.kind!r}; known: {', '.join(KINDS)}")
        for z in (self.z0, self.z1):
            if not 1.0 <= z <= MAX_ZOOM:
                raise ValueError(f"zoom must be in [1, {MAX_ZOOM}], got {z}")

    # ---- where the camera looks at time t
    def state(self, t: float, dur: float) -> tuple[float, float, float, float, float]:
        z, ax, ay, dx, dy = self._shot(t, dur)
        w = 1.0
        if self.settle_in > 0:
            w = min(w, smooth(min(1.0, max(0.0, (t - self.hold_in) / self.settle_in))))
        if self.settle_out > 0:                                   # fully wide from the last frames on
            w = min(w, smooth(min(1.0, max(0.0, (dur - t - 0.05) / self.settle_out))))
        return 1.0 + (z - 1.0) * w, ax, ay, dx * w, dy * w

    def _shot(self, t: float, dur: float) -> tuple[float, float, float, float, float]:
        """(zoom, anchor x, anchor y, shake dx, shake dy) at time t of a scene of `dur` seconds."""
        if self.shots:
            i = 0 if t < self.cut_s else 1
            start, length = (0.0, self.cut_s) if i == 0 else (self.cut_s, dur - self.cut_s)
            local = tuple(x - start for x in self.impacts)
            return replace(self.shots[i], impacts=local, shake=self.shake)._shot(t - start, length)
        f = smooth(min(1.0, max(0.0, t / max(dur, 1e-6))))
        if self.kind == "static":
            f = 0.0
        z = self.z0 + (self.z1 - self.z0) * f
        ax = self.ax0 + (self.ax1 - self.ax0) * f
        ay = self.ay0 + (self.ay1 - self.ay0) * f
        dx = dy = 0.0
        if self.shake > 0:
            for t0 in self.impacts:
                k = t - t0
                if 0.0 <= k < SHAKE_S:
                    decay = (1.0 - k / SHAKE_S) ** 2
                    amp = SHAKE_PX * self.shake * decay
                    dx += amp * math.sin(2 * math.pi * SHAKE_HZ * k + t0 * 7.0)
                    dy += amp * 0.7 * math.cos(2 * math.pi * SHAKE_HZ * 1.3 * k + t0 * 3.0)
        return z, ax, ay, dx, dy

    def box(self, t: float, dur: float, region: tuple[int, int, int, int],
            depth: float = 1.0) -> tuple[float, float, float, float]:
        """The crop box (x0, y0, x1, y1) inside `region` = (left, top, right, bottom) of the stage.
        depth (parallax): how much a plane follows the camera, 1 = fully, 0 = not at all."""
        L, T, R, B = region
        w, h = R - L, B - T
        z, ax, ay, dx, dy = self.state(t, dur)
        z, dx, dy = 1.0 + (z - 1.0) * depth, dx * depth, dy * depth
        if dx or dy:
            z = max(z, 1.0 + 2.2 * (abs(dx) + abs(dy)) / min(w, h))   # a little extra zoom so a shake never shows an edge
        bw, bh = w / z, h / z
        ax, ay = min(R, max(L, ax)), min(B, max(T, ay))
        x0 = ax - (ax - L) / z + dx                               # zoom about the anchor: it keeps its place on screen
        y0 = ay - (ay - T) / z + dy
        x0 = min(R - bw, max(L, x0))
        y0 = min(B - bh, max(T, y0))
        return x0, y0, x0 + bw, y0 + bh

    def moves(self) -> bool:
        return bool(self.shots) or self.kind != "static" or self.z0 != 1.0 or (self.shake > 0 and bool(self.impacts))

    def film(self, img: Image.Image, t: float, dur: float, region: tuple[int, int, int, int],
             depth: float = 1.0) -> Optional[Image.Image]:
        """The stage of `img` as the camera sees it, sized like `region`; None when it sees the whole stage."""
        x0, y0, x1, y1 = self.box(t, dur, region, depth)
        L, T, R, B = region
        if abs(x0 - L) < 0.05 and abs(y0 - T) < 0.05 and abs(x1 - R) < 0.05 and abs(y1 - B) < 0.05:
            return None
        return img.resize((R - L, B - T), Image.BILINEAR, box=(x0, y0, x1, y1))

    def apply(self, img: Image.Image, t: float, dur: float, region: tuple[int, int, int, int],
              depth: float = 1.0) -> Image.Image:
        """Film `img` (the composited scene) through the camera. Returns a new image; outside the stage region
        nothing changes."""
        stage = self.film(img, t, dur, region, depth)
        if stage is None:
            return img
        out = img.copy()
        out.paste(stage, region[:2])
        feather(out, img, region)
        return out


def feather(out: Image.Image, orig: Image.Image, region: tuple[int, int, int, int]) -> None:
    """Soften the seam between the filmed stage of `out` and the fixed header above, using the unfilmed `orig`."""
    L, T, R, B = region
    if T > 0 and FEATHER_PX > 0:
        n = min(FEATHER_PX, B - T)
        mask = Image.linear_gradient("L").resize((R - L, n)).point(lambda v: 255 - v)
        out.paste(orig.crop((L, T, R, T + n)), (L, T), mask)


# ------------------------------------------------------------------ rules: which shot for which scene
IMPACT_ACTIONS = ("surprised", "jump", "cheer", "idea", "angry")


def plan_camera(index: int, role: str, energy: float, fx: float, cx: float, gy: float, *,
                pose: str = "point", actor: bool = True) -> CameraPlan:
    """The shot of one scene, by fixed rules (no AI, deterministic).

      hook     push_in towards the figure, starting wide (the opening "who is talking")
      summary  pull_out from a medium shot to the wide shot (the closing "the whole picture")
      body     cycles push_in towards the prop / pan figure -> prop / push_in towards the figure, and the
               starting framing alternates medium / wide, so two consecutive scenes never share a shot
      no figure  push_in towards the objects only
    The anchor's height is the figure's chest (gy - 150) or the middle of the props (gy - 120).
    """
    if not ENABLED:
        return CameraPlan(shake=0.0)
    fig = (float(fx), float(gy) - 150.0)
    prop = (float(cx), float(gy) - 120.0)
    shake = 1.0 * energy
    lively = energy > 1.0
    if not actor:
        z0 = Z_MEDIUM if index % 2 else Z_WIDE
        return CameraPlan("push_in", z0, z0 + (0.08 if lively else 0.06), *prop, *prop, shake=0.0)
    if role == "hook":
        return CameraPlan("push_in", Z_WIDE, Z_CLOSE if lively else Z_MEDIUM, *fig, *fig, shake=shake)
    if role == "summary":
        return CameraPlan("pull_out", Z_MEDIUM + 0.04, Z_WIDE, *fig, *prop, shake=shake)
    start = Z_MEDIUM if index % 2 == 1 else Z_WIDE
    step = index % 3
    if pose == "think" or step == 2:                          # thinking reads best close on the face
        return CameraPlan("push_in", start, start + 0.08, *fig, *fig, shake=shake)
    if step == 0:
        return CameraPlan("push_in", start, start + 0.07, *prop, *prop, shake=shake)
    z = max(start, Z_MEDIUM)
    return CameraPlan("pan", z, z, *fig, *prop, shake=shake)


def _centre(target: float, lo: float, hi: float, z: float) -> float:
    """The anchor that puts `target` in the middle of a zoom-z crop of [lo, hi] (CameraPlan.box clamps it)."""
    return target if z <= 1.0 else lo + (target - lo - (hi - lo) / (2 * z)) / (1 - 1 / z)


def _close_shot(boxes: list, i: int, region: tuple[int, int, int, int]) -> Optional[CameraPlan]:
    """A still close shot of boxes[i] that slices none of the boxes (it widens until each is wholly in or out),
    or None when that shot would hardly be closer than the wide one."""
    left, top, right, bottom = region
    x0, y0, x1, y1 = boxes[i]
    while True:
        z = min(CUT_ZOOM, (right - left) / (x1 - x0 + 2 * CUT_MARGIN), (bottom - top) / (y1 - y0 + 2 * CUT_MARGIN))
        if z < MIN_CUT_ZOOM:
            return None
        ax = min(right, max(left, _centre((x0 + x1) / 2, left, right, z)))
        ay = min(bottom, max(top, _centre((y0 + y1) / 2, top, bottom, z)))
        shot = CameraPlan("static", z, z, ax, ay, ax, ay)
        a, b, c, d = shot.box(0.0, 1.0, region)
        cut = [q for q in boxes if q[0] < c and q[2] > a and q[1] < d and q[3] > b
               and not (q[0] >= a and q[1] >= b and q[2] <= c and q[3] <= d)]
        if not cut:
            return shot
        x0, y0 = min(x0, *(q[0] for q in cut)), min(y0, *(q[1] for q in cut))
        x1, y1 = max(x1, *(q[2] for q in cut)), max(y1, *(q[3] for q in cut))


def punch_in(plan: CameraPlan, dur: float, items: Sequence[tuple],
             region: tuple[int, int, int, int] = (0, 100, 1280, 600), breaks: Sequence[float] = ()) -> CameraPlan:
    """Fast cuts: at most one hard cut per scene, and only at a moment of the narration: a picture has just appeared
    (the narrator has just named it), else a pause between clauses (`breaks`). Wide shot before, a closer shot of a
    picture on screen after. items = [(appear_s, box)], appear_s None = the figure (framed along, never the subject).
    No suitable moment or no room to get closer: the scene keeps its plan."""
    if not ENABLED:
        return plan
    left, top, right, bottom = region
    seen = [(t, (max(left, a), max(top, b), min(right, c), min(bottom, d))) for t, (a, b, c, d) in items]
    seen = [(t, q) for t, q in seen if q[0] < q[2] and q[1] < q[3]]
    boxes = [q for _, q in seen]
    pictures = sorted((t, i) for i, (t, _) in enumerate(seen) if t is not None)
    moments = pictures + [(b, i) for b in breaks for t, i in reversed(pictures) if t <= b]     # newest first
    for t, i in moments:
        if MIN_SHOT_S <= t <= dur - MIN_SHOT_S:
            shot = _close_shot(boxes, i, region)
            if shot is not None:
                return replace(plan, shots=(CameraPlan(), replace(shot, shake=plan.shake)), cut_s=t)
    return plan


def stage_region(size: tuple[int, int], header_h: int, sub_h: int) -> tuple[int, int, int, int]:
    """The part of the frame the camera films: below the header, above the subtitle band."""
    w, h = size
    return 0, int(header_h), int(w), int(h - sub_h)


def collect_impacts(layers: Sequence, dur: float) -> tuple:
    """Impact moments (seconds) announced by the layers (StickmanLayer.impacts)."""
    out: list[float] = []
    for layer in layers:
        fn = getattr(layer, "impacts", None)
        if callable(fn):
            out += list(fn(dur))
    return tuple(sorted(out))


def with_impacts(plan: Optional[CameraPlan], impacts: tuple) -> Optional[CameraPlan]:
    if plan is None:
        return None
    return replace(plan, impacts=tuple(impacts))
