"""Objects stay clear of the figures and of each other; one presenter while the stage pans."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from modules.video import render
from modules.video.composer import Style
from modules.video.stickman import StickmanLayer
from modules.visual_engine import layout
from modules.visual_engine.engine import GROUND_Y, OBJECTS, Choice
from test_transitions import AUDIO, D, PLACES, figure, video

ONE_PLACE_THEN_NEW = PLACES


def scene_with(keys, second=False, connected=False):
    composed, st = video(connected=connected)
    ts = list(composed.values())[0]
    ts.choices = [Choice(k, None) for k in keys]
    ts.second = ("listener", []) if second else None
    ts.mirror = False
    ts._built.clear()
    return ts, st


def boxes(ts, st):
    ts.build_layers(D, AUDIO, st)
    return [layout.extent(layers, 0.7) for _, layers in ts._pictures[(round(D, 3), round(AUDIO, 3))]]


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("second", [False, True])
def test_no_object_covers_a_figure(n, second):
    keys = sorted(OBJECTS)
    bad = []
    for key in keys:
        others = [k for k in ("tree", "house", "sun") if k != key][:n - 1]
        ts, st = scene_with([key, *others], second)
        lo_lim, hi_lim = layout.clear_area(figure(ts, st).stage.fx, 1280 - 200 if second else None, 1280)
        lo, hi = boxes(ts, st)[0]
        if lo < lo_lim - 6 or (second and hi > hi_lim + 6):
            bad.append((key, round(lo), round(hi)))
    assert not bad


@pytest.mark.parametrize("keys", [["train", "clock"], ["rocket", "phone"], ["moon", "star", "bed"], ["fire", "food", "house"]])
def test_neighbours_do_not_overlap(keys):
    keys = [k for k in keys if k in OBJECTS]
    ts, st = scene_with(keys)
    found = boxes(ts, st)
    for (_, a_hi), (b_lo, _) in zip(found, found[1:]):
        assert a_hi - b_lo <= 24, found


def test_an_object_that_fits_is_left_alone():
    ts, st = scene_with(["tree"])
    assert ts.placed(0, st)[1:] == (0.0, 1.0)


def test_a_kept_object_starts_where_it_stood():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    for a, b in zip(scenes, scenes[1:]):
        for key, x in b.link.from_x.items():
            i = a.objects.index(key)
            assert x == pytest.approx(a.slots(st)[i] + a.placed(i, st)[1])


@pytest.mark.parametrize("parallax", [False, True])
def test_one_presenter_while_the_stage_pans(monkeypatch, parallax):
    composed, st = video(locations=PLACES, parallax=parallax)
    scenes = list(composed.values())
    old = scenes[2].make_renderer(D, AUDIO, 2, st)
    new = scenes[3].make_renderer(D, AUDIO, 3, st)
    painted = []
    real = StickmanLayer.paint

    def spy(self, img, u, t, dur):
        if self.name == "stickman":
            painted.append(self.pose_at(t, dur)[1])
        real(self, img, u, t, dur)

    monkeypatch.setattr(StickmanLayer, "paint", spy)
    link = scenes[3].link
    before, split = old.frame(D, presenter=False), old.split(D, presenter=False)
    assert painted == []
    out = render.joined(before, split, new, 0.4, 0.4 / 0.8, link.pan, st)
    assert out.shape == (720, 1280, 3) and len(painted) == 1


def test_the_presenter_keeps_one_side_all_video():
    composed, st = video(locations=PLACES)
    assert len({figure(t, st).stage.fx for t in composed.values()}) == 1
