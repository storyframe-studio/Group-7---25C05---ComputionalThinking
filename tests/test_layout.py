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


# ------------------------------------------------------------------ wave 3
def test_a_long_place_is_split_into_runs_of_four_with_a_new_view_and_a_pan():
    from core.models import Scene
    from modules.visual_engine import analyse_topic, compose_topic_scenes
    texts = [f"The market sells bread and fish on day {i} for the town." for i in range(10)]
    scenes = [Scene(scene_id=i, narration=t, explain_pattern="example", importance=0.7, facet="science")
              for i, t in enumerate(texts)]
    st = Style(connected=True)
    from PIL import Image
    art = Image.linear_gradient("L").rotate(90).resize((2000, 600)).convert("RGB")      # changes along x
    composed = list(compose_topic_scenes(scenes, analyse_topic("market", texts), st, backdrop=art,
                                         locations={i: "valley" for i in range(10)}).values())
    stage = slice(st.header_h, 600)
    base = [np.asarray(c.base)[stage] for c in composed]
    assert all(np.array_equal(base[0], b) for b in base[:4])
    assert all(np.array_equal(base[4], b) for b in base[4:8])
    assert not np.array_equal(base[0], base[4]) and not np.array_equal(base[4], base[8])
    assert [c.link.pan != 0 for c in composed] == [i in (4, 8) for i in range(10)]
    assert [c.link.entering for c in composed] == [i not in (0, 4, 8) for i in range(10)]


def test_the_pond_has_soft_edges_not_a_box():
    from modules.visual_engine.objects import Ctx, fish
    c = Ctx(x=800, gy=GROUND_Y, u0=0.1, accent=(1, 2, 3), accent2=(4, 5, 6), x0=520, x1=1180)
    pond = next(l for l in fish(c) if l.name == "pond").sprite.getchannel("A")
    box = pond.point(lambda v: 255 if v > 0 else 0).getbbox()
    a = np.asarray(pond).astype(int)[box[1]:box[3], box[0]:box[2]]
    row = a[a.shape[0] // 2]
    assert a.max() > 110                                             # still clearly water in the middle
    assert np.abs(np.diff(row)).max() < 40                           # no hard edge anywhere along the row
    assert np.abs(np.diff(a[:, a.shape[1] // 2])).max() < 40


def test_a_stone_tool_has_a_ready_made_picture():
    from modules.visual_engine import library
    assert library.find("stone tool") is not None


def test_the_prompts_ask_for_self_contained_sentences_and_exact_pictures():
    from modules.ai import reader, storyboard
    assert "on its own" in reader.SYSTEM
    assert "SAME thing" in storyboard.SYSTEM


def test_a_placed_object_can_still_pulse_when_the_figure_presents_it():
    from modules.visual_engine.engine import _pulse_layers
    from modules.visual_engine.objects import Ctx
    c = Ctx(x=800, gy=GROUND_Y, u0=0.1, accent=(1, 2, 3), accent2=(4, 5, 6), x0=520, x1=1180)
    for key in OBJECTS:
        placed = layout.place(OBJECTS[key].build(c), (800.0, -120.0, 0.6), GROUND_Y)
        pulsed = _pulse_layers(placed, 0.5)
        assert all(abs(p.scale(0.5) - l.scale(0.5) * 1.14) < 0.05 * max(1, l.scale(0.5)) for p, l in zip(pulsed, placed)), key


def test_backdrops_are_asked_for_in_side_view_not_from_above():
    from modules.ai.backdrops import backdrop_prompt
    p = backdrop_prompt("nature", "an ancient valley with a river")
    assert "eye level" in p and "horizontal horizon" in p and "no top-down view" in p
