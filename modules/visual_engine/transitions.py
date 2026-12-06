"""Connected scenes (ANIMATION, Style.connected): neighbouring scenes of one PLACE play as one stage.

  same place    old objects are pushed out at the end of a scene, the first new object is pulled in at the start
                of the next one; an object that is in both scenes stays and slides to its new spot
  new place     the old stage pans out and the new one pans in (render.pan)

Everything happens inside the scenes' own durations, so the narration and the subtitles keep their timing.
Design: docs/superpowers/specs/2026-12-05-scene-transitions-design.md.  The numbers are ASSUMPTIONS (our choice).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from modules.video.animation import Layer, smooth
from modules.video.camera import PAN_S
from modules.video.stickman import VISIT_S

MOVE_S = 0.9              # the push at the end / the pull at the start of a scene ...
MOVE_SHARE = 0.3          # ... but never more than this share of a short scene
CAMERA_IN_S = 0.4         # the camera leaves the wide shot over this long
STEP_PX = 70.0            # the figure steps this far towards the objects while pushing
OFF_PX = 260.0            # how far past the frame edge an object goes
VISIT_PX = 90.0           # the walk to a named object: at most this far ...
VISIT_ROOM = 130.0        # ... ending at least this far short of the objects' area ...
VISIT_MIN_PX = 40.0       # ... and not at all when there is room for less than this
PUSH_EVERY = 4            # the figure pushes / pulls at one in this many joins where objects leave
VISIT_GAP = 3             # walks to an object: at least this many scenes apart ...
RUN_MAX = 4               # a place plays at most this many scenes on one view; then the stage pans to a new view of it
VISIT_MAX = 4             # ... and at most this many in a video
EARLY_S = 0.4             # a new object is pulled in only when its word comes this early (within quality.SYNC_TOL_S)
READY_U = 0.25            # a kept / pulled object skips its own entrance: it is shown as it is this far later


def move_s(duration_s: float) -> float:
    return min(MOVE_S, MOVE_SHARE * duration_s)


@dataclass(frozen=True)
class Link:
    """How a scene joins its neighbours."""
    entering: bool = False                          # same place as the scene before: pull the new objects in
    leaving: bool = False                           # same place as the scene after: push the old objects out
    pan: int = 0                                    # new place: +1 / -1 = the side the new stage comes from
    keep_out: frozenset = frozenset()               # objects the next scene shows too: they do not leave
    push: bool = False                              # the figure pushes at the end (something leaves)
    pull: bool = False                              # ... and at the start (the scene before ended pushing)
    may_visit: bool = False                         # one of the few scenes where the figure walks to an object
    from_x: Mapping[str, float] = field(default_factory=dict)      # objects of the scene before: where they stood


class Moved:
    """A track (callable of u) with a changed time or value; objects only ever call their tracks."""

    def __init__(self, track, fn):
        self.track, self.fn = track, fn

    def __call__(self, u: float) -> float:
        return self.fn(self.track, u)


def _held(layer: Layer, u_ready: float) -> Layer:
    def hold(track):
        return Moved(track, lambda tr, u: tr(max(u, u_ready)))

    return replace(layer, **{n: hold(getattr(layer, n)) for n in ("x", "y", "rot", "scale", "sy", "alpha")})


def move_object(layers: Sequence[Layer], link: Link, key: str, x: float, u0: float, duration_s: float,
                s: int, width: int, pulled: bool) -> list[Layer]:
    """The layers of one object with its way in and out of the scene. s: +1 = the figure stands on the left, so
    objects come from and go to the right."""
    D, m = duration_s, move_s(duration_s)
    off = (width - x + OFF_PX) if s > 0 else -(x + OFF_PX)
    start = None
    if link.entering and key in link.from_x:                  # x: where it stands in this scene
        start = link.from_x[key] - x
    elif pulled:
        start = off
    out = []
    for layer in layers:
        if start is not None:
            layer = _held(layer, u0 + READY_U)
            layer = replace(layer, x=Moved(layer.x, lambda tr, u, d=start: tr(u) + d * (1.0 - smooth(min(1.0, u * D / m)))))
        if link.leaving and key not in link.keep_out:
            def gone(u):
                return min(1.0, max(0.0, (u * D - (D - m * 0.7)) / (m * 0.65)))     # after the figure reached them

            layer = replace(layer, x=Moved(layer.x, lambda tr, u: tr(u) + off * smooth(gone(u))),
                            alpha=Moved(layer.alpha, lambda tr, u: tr(u) * (1.0 - gone(u) ** 3)))
        out.append(layer)
    return out


def plan_visit(figure, named_s, edge: float, duration_s: float, link: Link) -> None:
    """Let the figure walk to the first object the narration names (named_s, seconds; None = none is named), once.
    edge: the near edge of the objects' area. No visit when the scene is too short, the room too small, or the
    figure already walks or jumps then."""
    if named_s is None:
        return
    s = figure.stage.s
    stride = min(VISIT_PX, (edge - figure.stage.fx) * s - VISIT_ROOM)
    first = (PAN_S if link.pan else move_s(duration_s)) + 0.2
    last = duration_s - move_s(duration_s) - 0.2 - VISIT_S
    if stride < VISIT_MIN_PX or last < first:
        return
    start = min(last, max(first, named_s))
    busy = any(b.action in ("walk", "run", "jump") and b.t0 < start + VISIT_S and b.t1 > start
               for b in figure.beats(duration_s))
    if not busy:
        figure.visit, figure.visit_px = start, stride


def runs(places: Sequence) -> list:
    """The place of every scene, with its run: a place that lasts longer than RUN_MAX scenes is cut into runs."""
    out, n = [], 0
    for i, p in enumerate(places):
        n = n + 1 if i and places[i - 1] == p else 0
        out.append((p, n // RUN_MAX))
    return out


def link_scenes(scenes: Sequence, groups: Sequence, st) -> None:
    """Set `.link` on every TopicScene of a video. groups: the place of each scene, in order."""
    pushed, leaves, walks = False, 0, []
    gap = max(VISIT_GAP, len(scenes) // VISIT_MAX)
    for i, ts in enumerate(scenes):
        entering = i > 0 and groups[i] == groups[i - 1]
        leaving = i + 1 < len(scenes) and groups[i] == groups[i + 1]
        keep_out = frozenset(scenes[i + 1].objects) if leaving else frozenset()
        goes = leaving and bool(set(ts.objects) - keep_out)
        push = goes and leaves % PUSH_EVERY == 0
        leaves += goes
        visit = (i > 0 and len(walks) < VISIT_MAX and (not walks or i - walks[-1] >= gap)
                 and any(c.word_index is not None for c in ts.choices))
        if visit:
            walks.append(i)
        ts.link = Link(
            entering=entering, leaving=leaving, push=push, pull=entering and pushed, keep_out=keep_out, may_visit=visit,
            pan=0 if i == 0 or entering else (-1 if scenes[i - 1].mirror else 1),
            from_x={key: x + scenes[i - 1].placed(j, st)[1] for j, (key, x) in
                    enumerate(zip(scenes[i - 1].objects, scenes[i - 1].slots(st)))} if entering else {})
        pushed = push
