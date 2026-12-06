"""Keeps every object in its own lane: clear of the figures and of its neighbours (shift first, shrink only if needed)."""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

from modules.video.animation import Layer

FIGURE_ROOM = 130.0        # px kept free on each side of a figure's feet (ASSUMPTION: arm stretched)
SECOND_ROOM_PX = 70.0      # the smaller, quieter second figure needs less
EDGE = 10.0                # frame margin
LANE_SLACK = 10.0          # an object may reach this far into the next slot
CONNECTOR = 2.0            # wider than this many lanes: it links the slots (flows, travel), so only the figures bound it
MIN_SCALE = 0.45
SOLID = 100                # sprite alpha that counts as the object (faint glows do not)


def clear_area(fx: Optional[float], second_x: Optional[float], width: int) -> tuple[float, float]:
    """The x range objects may use. fx / second_x: where the presenter / the second figure stand (None: not there)."""
    lo, hi = EDGE, width - EDGE
    for x, room in ((fx, FIGURE_ROOM), (second_x, SECOND_ROOM_PX)):
        if x is None:
            continue
        if x < width / 2:
            lo = max(lo, x + room)
        else:
            hi = min(hi, x - room)
    return lo, hi


def extent(layers: Sequence[Layer], u_from: float) -> Optional[tuple[float, float]]:
    """(left, right) of what the layers show from u_from to the end of the scene."""
    lo, hi = [], []
    for layer in layers:
        box = layer.sprite.getchannel("A").point(lambda v: 255 if v > SOLID else 0).getbbox()
        if box is None:
            continue
        half = layer.sprite.width / 2
        for k in range(25):
            u = u_from + (1.0 - u_from) * k / 24
            s = layer.scale(u)
            if layer.alpha(u) < 0.4 or s < 0.1:
                continue
            lo.append(layer.x(u) + (box[0] - half) * s)
            hi.append(layer.x(u) + (box[2] - half) * s)
    return (min(lo), max(hi)) if lo else None


def placement(found: Optional[tuple], slot: tuple[float, float], area: tuple[float, float]) -> tuple[float, float, float]:
    """(centre, shift, scale) that brings an object seen at `found` into its slot, inside `area`."""
    if found is None:
        return 0.0, 0.0, 1.0
    lo, hi = found
    width, centre = max(1.0, hi - lo), (lo + hi) / 2
    left, right = max(area[0], slot[0] - LANE_SLACK), min(area[1], slot[1] + LANE_SLACK)
    if width >= CONNECTOR * (right - left):
        left, right = area
    scale = max(MIN_SCALE, min(1.0, (right - left) / width))
    half = width * scale / 2
    return centre, min(max(centre, left + half), right - half) - centre, scale


class _Map:
    """A track mapped linearly (picklable, unlike a closure over a loop variable)."""

    def __init__(self, track, k: float, c: float):
        self.track, self.k, self.c = track, k, c

    def __call__(self, u: float) -> float:
        return self.track(u) * self.k + self.c

    @property
    def keys(self):
        """The key points, mapped (code that reshapes a track reads them)."""
        return tuple((u, v * self.k + self.c) for u, v in self.track.keys)

    def __getattr__(self, name):                  # anything else a Track has (ease ...)
        return getattr(self.track, name)


def place(layers: Sequence[Layer], where: tuple[float, float, float], ground: float) -> list[Layer]:
    centre, shift, k = where
    if shift == 0.0 and k == 1.0:
        return list(layers)
    return [replace(layer, x=_Map(layer.x, k, centre * (1 - k) + shift), y=_Map(layer.y, k, ground * (1 - k)),
                    scale=_Map(layer.scale, k, 0.0)) for layer in layers]
