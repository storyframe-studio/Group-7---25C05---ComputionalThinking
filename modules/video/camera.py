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
CUT_S = 2.2                             # fast cuts: aimed length of one shot (assumption)
CUT_FIGURE, CUT_PROP = 1.4, 1.15        # fast cuts: zoom of the close shot on the figure / on the objects
SHAKE_S, SHAKE_HZ, SHAKE_PX = 0.35, 14.0, 6.0
FEATHER_PX = 24                         # the zoomed stage blends into the fixed header over this many rows
MAX_ZOOM = 1.6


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

    focus: tuple = field(default_factory=tuple)       # (figure point, objects point), for fast cuts
    shots: tuple = field(default_factory=tuple)       # fast cuts: equal-length CameraPlans, hard cuts between them

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown camera kind {self.kind!r}; known: {', '.join(KINDS)}")
        for z in (self.z0, self.z1):
            if not 1.0 <= z <= MAX_ZOOM:
                raise ValueError(f"zoom must be in [1, {MAX_ZOOM}], got {z}")

    # ---- where the camera looks at time t
    def state(self, t: float, dur: float) -> tuple[float, float, float, float, float]:
        """(zoom, anchor x, anchor y, shake dx, shake dy) at time t of a scene of `dur` seconds."""
        if self.shots:
            length = max(dur, 1e-6) / len(self.shots)
            i = min(len(self.shots) - 1, max(0, int(t / length)))
            local = tuple(x - i * length for x in self.impacts)
            return replace(self.shots[i], impacts=local, shake=self.shake).state(t - i * length, length)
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

    def box(self, t: float, dur: float, region: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        """The crop box (x0, y0, x1, y1) inside `region` = (left, top, right, bottom) of the stage."""
        L, T, R, B = region
        w, h = R - L, B - T
        z, ax, ay, dx, dy = self.state(t, dur)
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

    def apply(self, img: Image.Image, t: float, dur: float, region: tuple[int, int, int, int]) -> Image.Image:
        """Film `img` (RGB, the composited scene) through the camera. Returns a new image; outside the
        stage region nothing changes."""
        x0, y0, x1, y1 = self.box(t, dur, region)
        L, T, R, B = region
        if abs(x0 - L) < 0.05 and abs(y0 - T) < 0.05 and abs(x1 - R) < 0.05 and abs(y1 - B) < 0.05:
            return img
        stage = img.resize((R - L, B - T), Image.BILINEAR, box=(x0, y0, x1, y1))
        out = img.copy()
        out.paste(stage, (L, T))
        if T > 0 and FEATHER_PX > 0:                              # soften the seam with the fixed header above
            n = min(FEATHER_PX, B - T)
            orig = img.crop((L, T, R, T + n))
            mask = Image.linear_gradient("L").resize((R - L, n)).point(lambda v: 255 - v)
            out.paste(orig, (L, T), mask)
        return out


# ------------------------------------------------------------------ rules: which shot for which scene
IMPACT_ACTIONS = ("surprised", "jump", "cheer", "idea", "angry")


def _plan(index: int, role: str, energy: float, fx: float, cx: float, gy: float, *,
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


def plan_camera(index: int, role: str, energy: float, fx: float, cx: float, gy: float, *,
                pose: str = "point", actor: bool = True) -> CameraPlan:
    """The shot of one scene (rules in `_plan`), with the two points fast cuts may look at."""
    plan = _plan(index, role, energy, fx, cx, gy, pose=pose, actor=actor)
    if not ENABLED:
        return plan
    objects = (float(cx), float(gy) - 120.0)
    return replace(plan, focus=((float(fx), float(gy) - 190.0) if actor else objects, objects))


def _centre(target: float, lo: float, hi: float, z: float) -> float:
    """The anchor that puts `target` in the middle of a zoom-z crop of [lo, hi] (CameraPlan.box clamps it)."""
    return target if z <= 1.0 else lo + (target - lo - (hi - lo) / (2 * z)) / (1 - 1 / z)


def fast_cuts(plan: CameraPlan, index: int, dur: float,
              region: tuple[int, int, int, int] = (0, 100, 1280, 600)) -> CameraPlan:
    """Film the scene as several shots: wide, close on the figure, closer on the objects. Each scene starts the
    cycle one step later. A scene too short for two shots, or without focus points, keeps its plan."""
    n = round(dur / CUT_S)
    if n < 2 or not plan.focus:
        return plan
    figure, objects = plan.focus
    cycle = ((Z_WIDE, objects), (CUT_FIGURE, figure), (CUT_PROP, objects))
    shots = []
    for k in range(n):
        z, (x, y) = cycle[(index + k) % len(cycle)]
        left, top, right, bottom = region
        x, y = _centre(x, left, right, z), _centre(y, top, bottom, z)
        x, y = min(right, max(left, x)), min(bottom, max(top, y))
        shots.append(CameraPlan("push_in", z, z + 0.04, x, y, x, y, shake=plan.shake))
    return replace(plan, shots=tuple(shots))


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
