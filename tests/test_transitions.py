"""Connected scenes (ANIMATION): one backdrop per place, the figure stays, objects are pushed out / pulled in."""
from __future__ import annotations

import numpy as np
import pytest

from core.models import Scene
from modules.video import camera as cam
from modules.video import render
from modules.video.animation import check_animation
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, compose_topic_scenes
from modules.visual_engine import transitions as tr
from modules.visual_engine.quality import SYNC_TOL_S, QualityReport, check_sync
from ui import runner, storage

TEXTS = ["Money is kept in the bank for the future.",
         "The bank lends coins to the market every day.",
         "Prices of the basket rise when money grows.",
         "A tree grows slowly under the warm sun."]
D, AUDIO = 7.0, 6.5


def video(connected=True, locations=None, parallax=False):
    scenes = [Scene(scene_id=i, narration=t, explain_pattern="example", importance=0.7, facet="science")
              for i, t in enumerate(TEXTS)]
    st = Style(connected=connected, parallax=parallax)
    return compose_topic_scenes(scenes, analyse_topic("money", TEXTS), st, locations=locations), st


PLACES = {0: "bank", 1: "bank", 2: "bank", 3: "field"}


def test_off_by_default_and_nothing_is_linked():
    assert Style().connected is False
    composed, _ = video(connected=False)
    assert all(c.link is None for c in composed.values())
    assert [c.mirror for c in composed.values()] == [False, True, False, True]


def test_one_place_keeps_its_backdrop_and_the_figures_side():
    composed, st = video(locations=PLACES)
    a, b, c, d = composed.values()
    stage = slice(st.header_h, None)
    assert np.array_equal(np.asarray(a.base)[stage], np.asarray(b.base)[stage])
    assert np.array_equal(np.asarray(a.base)[stage], np.asarray(c.base)[stage])
    assert not np.array_equal(np.asarray(c.base)[stage], np.asarray(d.base)[stage])
    assert a.mirror == b.mirror == c.mirror
    assert [x.plan.enter for x in composed.values()] == ["walk", "stand", "stand", "stand"]


def test_links_follow_the_places():
    composed, _ = video(locations=PLACES)
    links = [c.link for c in composed.values()]
    assert [x.entering for x in links] == [False, True, True, False]
    assert [x.leaving for x in links] == [True, True, False, False]
    assert [x.pan != 0 for x in links] == [False, False, False, True]


def test_without_places_the_whole_video_is_one_place():
    composed, _ = video()
    assert [c.link.pan for c in composed.values()] == [0, 0, 0, 0]
    assert [c.link.entering for c in composed.values()] == [False, True, True, True]


def objects_at(ts, st, t):
    """{object: mean x of its visible layers} at second t."""
    ts.build_layers(D, AUDIO, st)
    out = {}
    key = (round(D, 3), round(AUDIO, 3))
    for choice, (_, layers) in zip(ts.choices, ts._pictures[key]):
        seen = [l.x(t / D) for l in layers if l.alpha(t / D) > 0.05 and l.scale(t / D) > 0.05]
        out[choice.key] = float(np.mean(seen)) if seen else None
    return out


def early_new(ts, st):
    """New objects of an entering scene that are named right at its start (or never named)."""
    ts.build_layers(D, AUDIO, st)
    return [e["object"] for e in ts.sync_log
            if e["object"] not in ts.link.from_x and (e["mention_s"] is None or e["mention_s"] <= SYNC_TOL_S)]


def test_old_objects_leave_and_an_early_named_new_one_is_pulled_in():
    composed, st = video()
    scenes = list(composed.values())
    first, second = next((a, b) for a, b in zip(scenes, scenes[1:])
                         if b.link.entering and set(a.objects) - set(b.objects) and early_new(b, st))
    leaving = [k for k in first.objects if k not in second.objects]
    end = objects_at(first, st, D)
    assert all(end[k] is None for k in leaving)                  # gone by the end of the scene
    new = early_new(second, st)[0]
    early, settled = objects_at(second, st, 0.15), objects_at(second, st, 2.5)
    assert early[new] is not None
    s = -1 if second.mirror else 1
    assert (early[new] - settled[new]) * s > 100                 # comes from the side away from the figure


def test_an_object_of_both_scenes_stays_and_slides_to_its_new_place():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    pairs = [(a, b, k) for a, b in zip(scenes, scenes[1:]) if b.link.entering for k in a.objects if k in b.objects]
    assert pairs, "the texts must share an object"
    a, b, key = pairs[0]
    assert objects_at(a, st, D)[key] is not None
    i = b.objects.index(key)
    moved = b.link.from_x[key] - (b.slots(st)[i] + b.placed(i, st)[1])  # how far it has to slide (into its lane)
    start, settled = objects_at(b, st, 0.0)[key], objects_at(b, st, 2.5)[key]
    assert start - settled == pytest.approx(moved, abs=40)


def figure(ts, st):
    return next(l for l in ts.build_layers(D, AUDIO, st) if hasattr(l, "paint"))


def test_the_figure_pushes_at_the_end_and_pulls_at_the_start_without_jumping():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    a, b = next((a, b) for a, b in zip(scenes, scenes[1:]) if a.link.push)
    s = -1 if a.mirror else 1
    pa, xa = figure(a, st).pose_at(D, D)
    pb, xb = figure(b, st).pose_at(0.0, D)
    assert (xa - figure(a, st).stage.fx) * s == pytest.approx(tr.STEP_PX)
    assert xb == pytest.approx(xa)
    for name in ("sh_f", "el_f", "sh_b", "el_b", "lean"):
        assert getattr(pb, name) == pytest.approx(getattr(pa, name), abs=0.01), name
    later = figure(b, st).pose_at(1.0, D)[1]                     # pulled back home, before any visit
    assert later == pytest.approx(figure(b, st).stage.fx)


def test_the_camera_is_wide_at_both_ends():
    plan = cam.CameraPlan("static", 1.2, 1.2, 300, 400, 300, 400, settle_in=0.4, settle_out=1.0)
    region = (0, 100, 1280, 600)
    assert plan.box(0.0, 6.0, region) == pytest.approx(region)
    assert plan.box(6.0, 6.0, region) == pytest.approx(region)
    assert plan.box(3.0, 6.0, region) == pytest.approx(cam.CameraPlan("static", 1.2, 1.2, 300, 400, 300, 400).box(3.0, 6.0, region))


def test_pan_slides_the_stage_and_leaves_header_and_subtitles():
    st = Style()
    old = np.full((720, 1280, 3), 10, np.uint8)
    new = np.full((720, 1280, 3), 200, np.uint8)
    mid = render.pan(old, new, 0.5, 1, st)
    assert (mid[:100] == 105).all() and (mid[600:] == 200).all()     # the header strip dissolves with the pan
    assert (mid[300, :600] == 10).all() and (mid[300, 700:] == 200).all()
    back = render.pan(old, new, 0.5, -1, st)
    assert (back[300, :600] == 200).all() and (back[300, 700:] == 10).all()
    assert np.array_equal(render.pan(old, new, 1.0, 1, st), new)


@pytest.mark.parametrize("parallax", [False, True])
def test_connected_scenes_stay_out_of_the_subtitle_band(parallax):
    from dataclasses import replace
    composed, st = video(locations=PLACES, parallax=parallax)
    for ts in composed.values():
        assert check_animation(ts, replace(st, fast_cuts=True)) == []


def test_fast_cuts_do_not_frame_objects_that_have_left():
    from dataclasses import replace
    composed, st = video(locations=PLACES)
    r = next(iter(composed.values())).make_renderer(D, AUDIO, 0, replace(st, fast_cuts=True))
    assert all(box[2] <= 1280 for _, box in r._items())


@pytest.mark.parametrize("on", [True, False])
def test_the_choice_reaches_the_renderer_and_the_video_id(monkeypatch, tmp_path, on):
    seen = {}

    def fake_make_video(*args, **kw):
        seen["style"] = kw["style"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "make_video", fake_make_video)
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    key = storage.project_key
    monkeypatch.setattr(storage, "project_key", lambda *a: (seen.__setitem__("parts", a), key(*a))[1])
    p = runner.GenParams(topic="Why do we need sleep", instructions="", reference="", source="demo", pack="sleep",
                         fmt="ANIMATION", t_target=90, budget=None, voice_id="en-jenny", speed=1.0,
                         engine_kind="silent", allow_online=False, subtitles="short", topic_aware=True,
                         language="en", connected=on)
    with pytest.raises(RuntimeError, match="stop here"):
        runner.generate(p)
    assert seen["style"].connected is on
    assert ("connected" in seen["parts"]) is on


def test_the_figure_only_pushes_when_something_leaves_and_only_pulls_after_a_push():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    for i, ts in enumerate(scenes):
        goes = ts.link.leaving and bool(set(ts.objects) - ts.link.keep_out)
        came = i > 0 and figure(scenes[i - 1], st).push_s > 0
        assert figure(ts, st).push_s == 0 or goes, i
        assert (figure(ts, st).pull_s > 0) is came, i
    assert any(figure(t, st).push_s > 0 for t in scenes)
    assert any(t.link.leaving and figure(t, st).push_s == 0 for t in scenes)


# ------------------------------------------------------------------ phase 2
def test_the_head_follows_the_objects_at_a_join():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    a, b = next((a, b) for a, b in zip(scenes, scenes[1:]) if a.link.push)
    assert figure(a, st).pose_at(D, D)[0].peek == pytest.approx(1.0)
    assert figure(b, st).pose_at(0.0, D)[0].peek == pytest.approx(1.0)
    assert figure(b, st).pose_at(1.0, D)[0].peek == 0.0


def walk_of(ts, st):
    f = figure(ts, st)
    ts_x = [(k / 20, *f.pose_at(k / 20, D)) for k in range(int(D * 20) + 1)]
    return f, ts_x


def test_the_figure_walks_to_a_named_object_once_and_backs_away_again():
    composed, st = video(locations=PLACES)
    walkers = [t for t in list(composed.values())[1:] if figure(t, st).visit is not None]
    assert walkers
    for ts in walkers:
        f, frames = walk_of(ts, st)
        s, start, home = f.stage.s, f.visit, f.stage.fx
        assert start >= transitions_move(D) and start + tr.VISIT_S <= D - transitions_move(D)
        assert max((x - home) * s for t, _, x in frames if start <= t <= start + tr.VISIT_S) == pytest.approx(f.visit_px, abs=1)
        assert f.pose_at(start + tr.VISIT_S + 0.01, D)[1] == pytest.approx(home)
        assert 0 < f.visit_px <= tr.VISIT_PX
        edge = min(ts.region(st)) if s > 0 else max(ts.region(st))
        assert (edge - (home + s * f.visit_px)) * s >= tr.VISIT_ROOM            # it stops short of the objects


def transitions_move(d):
    return tr.move_s(d)


def test_no_visit_in_a_short_scene_or_without_connected_scenes():
    composed, st = video(locations=PLACES)
    for ts in composed.values():
        fig = next(l for l in ts.build_layers(3.0, 2.8, st) if hasattr(l, "paint"))
        assert fig.visit is None
    plain, st = video(connected=False)
    assert all(figure(t, st).visit is None for t in plain.values())


def test_the_camera_waits_wide_while_a_new_place_pans_in():
    composed, st = video(locations=PLACES)
    new_place = list(composed.values())[3]
    r = new_place.make_renderer(D, AUDIO, 3, st)
    region = r.region
    assert r.camera.box(tr.PAN_S, D, region) == pytest.approx(region)


def test_with_parallax_the_far_scenery_pans_slower_than_the_stage():
    st = Style(parallax=True)
    header = np.full((720, 1280, 3), 7, np.uint8)

    def split(far_x, front_x):
        back = np.zeros((720, 1280, 3), np.uint8)
        back[200:210, far_x:far_x + 10] = 255                        # a mark on the far scenery
        front = np.zeros((720, 1280, 4), np.uint8)
        front[400:410, front_x:front_x + 10] = (255, 0, 0, 255)      # and one on the stage
        return back, front

    out = render.pan_planes(split(800, 800), split(100, 100), header, 0.5, 1, st)
    assert (out[:100] == 7).all() and (out[600:] == 7).all()
    far = np.where(out[205, :, 1] > 60)[0]
    far = far[far > 450]                                             # the mark of the OLD scenery (the new one is left of it)
    stage = np.where((out[405, :, 0] > 200) & (out[405, :, 1] < 60))[0]
    assert 800 - far.min() == pytest.approx(0.4 * 640, abs=2)        # 0.4 of the way the stage went
    assert 800 - stage.min() == 640
    end = render.pan_planes(split(800, 800), split(100, 100), header, 1.0, 1, st)
    assert (end[205, 100:110] == 255).all() and (end[405, 100:110, 0] == 255).all()


def test_the_split_frame_stacks_up_to_the_frame():
    composed, st = video(locations=PLACES, parallax=True)
    r = list(composed.values())[3].make_renderer(D, AUDIO, 3, st)
    back, front = r.split(0.2)
    a = front[..., 3:].astype(np.float32) / 255
    stacked = back * (1 - a) + front[..., :3] * a
    assert np.abs(stacked[100:600] - r.frame(0.2)[100:600].astype(np.float32)).max() <= 4
    flat, st = video(locations=PLACES)
    assert list(flat.values())[3].make_renderer(D, AUDIO, 3, st).split(0.2) is None


def test_while_it_moves_the_face_stays_on_the_objects_and_it_backs_away_slowly():
    from modules.video.stickman import VISIT_STEPS, joints
    composed, st = video(locations=PLACES)
    ts = next(t for t in list(composed.values())[1:] if figure(t, st).visit is not None)
    f = figure(ts, st)
    there, stay, back = VISIT_STEPS
    assert back > there                                              # backing away takes longer than going
    s = f.stage.s
    for k in range(int(tr.VISIT_S * 20)):
        pose, x = f.pose_at(f.visit + k / 20, D)
        assert pose.gaze >= 0 and pose.peek >= 0, k                  # never looks away behind
        j = joints(pose, x, f.stage.gy, s)
        assert (j["head"][0] - j["hip"][0]) * s > -8, k              # nor leans the head back
    mid = f.pose_at(f.visit + there + stay + back / 2, D)[0]
    assert mid.peek == pytest.approx(1.0) and mid.gaze == pytest.approx(1.0)
    xs = [f.pose_at(f.visit + there + stay + back * i / 10, D)[1] for i in range(11)]
    assert all((b - a) * s <= 0 for a, b in zip(xs, xs[1:]))         # steadily backwards


# ------------------------------------------------------------------ wave 1: calmer, in sync, one background
def long_video(n=16, sentences=TEXTS):
    texts = [sentences[i % len(sentences)] for i in range(n)]
    scenes = [Scene(scene_id=i, narration=t, explain_pattern="example", importance=0.7, facet="science")
              for i, t in enumerate(texts)]
    st = Style(connected=True)
    return list(compose_topic_scenes(scenes, analyse_topic("money", texts), st).values()), st


@pytest.mark.parametrize("n", [8, 16, 30])
def test_walks_are_rare_and_spread_out(n):
    scenes, _ = long_video(n)
    at = [i for i, t in enumerate(scenes) if t.link.may_visit]
    assert at and len(at) <= 4 and 0 not in at
    assert all(b - a >= 3 for a, b in zip(at, at[1:]))
    assert all(figure(t, Style(connected=True)).visit is None for t in scenes if not t.link.may_visit)


def test_the_figure_pushes_about_one_leaving_join_in_four():
    scenes, _ = long_video()
    leaving = [t for t in scenes if t.link.leaving and set(t.objects) - t.link.keep_out]
    pushing = [t for t in leaving if t.link.push]
    assert len(pushing) == (len(leaving) + 3) // 4


def test_connected_objects_never_appear_long_before_their_word():
    scenes, st = long_video()
    for ts in scenes:
        ts.build_layers(D, AUDIO, st)
    report = QualityReport()
    check_sync(scenes, report)
    assert report.ok, report.problems


def test_with_nothing_to_pull_the_figure_just_steps_back():
    from modules.video.stickman import PULL
    scenes, st = long_video(sentences=[TEXTS[0], "Later on the people saw a tree under the warm sun."])
    pairs = [(a, b) for a, b in zip(scenes, scenes[1:]) if a.link.push]
    empty = [b for _, b in pairs if not early_new(b, st)]
    assert empty
    for b in empty:
        f = figure(b, st)
        assert f.pull_empty
        pose, x = f.pose_at(f.pull_s * 0.6, D)
        assert abs(pose.el_f - PULL["el_f"]) > 5 or abs(pose.sh_f - PULL["sh_f"]) > 5
        assert (x - f.stage.fx) * f.stage.s < tr.STEP_PX


def test_with_parallax_the_header_strip_dissolves_too():
    st = Style(parallax=True)
    pair = (np.zeros((720, 1280, 3), np.uint8), np.zeros((720, 1280, 4), np.uint8))
    new = np.full((720, 1280, 3), 200, np.uint8)
    old = np.full((720, 1280, 3), 10, np.uint8)
    for side in (1, -1):
        out = render.pan_planes(pair, pair, new, 0.5, side, st, before=old)
        assert (out[:100] == 105).all() and (out[600:] == 200).all()
