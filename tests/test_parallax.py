"""2.5D depth (parallax) of the ANIMATION format: background planes, camera per depth, drawing on a transparent layer."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.models import Scene
from modules.video import camera as cam
from modules.video.composer import Style, over
from modules.visual_engine import analyse_topic, engine, kits
from ui import runner, storage

REGION = (0, 100, 1280, 600)
DOMAINS = ("sleep", "economy", "nature", "space", "weather", "tech", "transport", "generic")
PALETTE = ((200, 220, 240), (240, 230, 220), (120, 140, 100))


def diff(a, b) -> np.ndarray:
    return np.abs(np.asarray(a, np.int16)[..., :3] - np.asarray(b, np.int16)[..., :3])


def art() -> Image.Image:
    return Image.fromarray(np.random.default_rng(1).integers(0, 255, (576, 1024, 3), np.uint8))


# ------------------------------------------------------------------ 3.1 planes
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("picture, palette", [(None, None), (None, PALETTE), (art(), None)])
def test_the_planes_stack_up_to_the_flat_backdrop(domain, picture, palette):
    st = Style()
    args = (domain, st, "science", 3, 1, 5, st.accent("science"))
    flat = kits.draw_backdrop(*args, art=picture, variant=3, palette=palette)
    planes = kits.draw_planes(*args, art=picture, variant=3, palette=palette)
    assert [d for _, d in planes] == [0.0, 0.4, 1.0]
    stacked = planes[0][0].convert("RGBA")
    for img, _ in planes[1:]:
        stacked.alpha_composite(img)
    # the header is not part of any plane: it is only on the flat backdrop, which never moves
    assert diff(stacked, flat)[st.header_h:].max() <= 1


def test_buildings_and_poles_reach_below_the_ground_line():
    st = Style()
    for domain in ("economy", "weather", "transport"):
        far = kits.draw_planes(domain, st, "science", 3, 1, 5, st.accent("science"))[1][0]
        alpha = np.asarray(far)[..., 3]
        assert alpha[kits.SUB_TOP - 5].max() == 255, domain


# ------------------------------------------------------------------ 3.2 camera
def test_depth_scales_zoom_and_shake():
    plan = cam.CameraPlan("static", 1.2, 1.2, 300, 400, 300, 400, impacts=(1.0,))
    for t in (0.5, 1.05):
        assert plan.box(t, 4.0, REGION, depth=1.0) == plan.box(t, 4.0, REGION)
        assert plan.box(t, 4.0, REGION, depth=0.0) == pytest.approx(REGION)
    near, far = plan.box(0.5, 4.0, REGION), plan.box(0.5, 4.0, REGION, depth=0.4)
    assert REGION[0] < far[0] < near[0]
    assert near[2] - near[0] < far[2] - far[0] < 1280


# ------------------------------------------------------------------ 3.3 transparent layer
@pytest.mark.parametrize("xy", [(10, 10), (-8, -6), (45, 45), (-100, 0)])
def test_over_a_transparent_layer_matches_pasting_on_the_background(xy):
    background = Image.new("RGB", (60, 60), (200, 100, 50))
    first = Image.new("RGBA", (30, 30), (0, 0, 255, 128))
    second = Image.new("RGBA", (20, 20), (0, 255, 0, 90))
    direct = background.copy()
    over(direct, first, xy)
    over(direct, second, (xy[0] + 5, xy[1] + 5))
    layer = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    over(layer, first, xy)
    over(layer, second, (xy[0] + 5, xy[1] + 5))
    stacked = background.convert("RGBA")
    stacked.alpha_composite(layer)
    assert diff(direct, stacked).max() <= 3
    pasted = background.copy()                                   # on an RGB frame nothing changes: plain paste
    pasted.paste(first, xy, first)
    pasted.paste(second, (xy[0] + 5, xy[1] + 5), second)
    assert diff(direct, pasted).max() == 0


# ------------------------------------------------------------------ 3.4 frames
def compose(parallax: bool, domain_text: str = "Money moves from the bank to the market, and prices rise."):
    scene = Scene(scene_id=0, narration=domain_text, explain_pattern="example", importance=0.7, facet="science")
    st = Style(parallax=parallax)
    ts = engine.compose_topic_scene(scene, scene.narration, analyse_topic("money", [scene.narration]), st)
    return ts, st


def renderers(plan=None):
    out = []
    for on in (False, True):
        ts, st = compose(on)
        r = ts.make_renderer(7.0, 6.5, 0, st)
        if plan is not None:
            r.camera = plan
        out.append(r)
    return out


def test_parallax_is_off_by_default():
    assert Style().parallax is False
    assert compose(False)[0].planes == ()
    assert len(compose(True)[0].planes) == 3


def test_with_a_still_camera_the_frame_is_the_same():
    old, new = renderers(cam.CameraPlan())
    for t in (0.0, 1.0, 3.5, 7.0):
        d = diff(old.frame(t), new.frame(t))
        assert d.max() <= 4 and d.mean() < 0.5, t


def test_on_zoom_the_far_scenery_moves_less_than_the_stage():
    plan = cam.CameraPlan("static", 1.3, 1.3, 640, 400, 640, 400)
    old, new = renderers(plan)
    a, b = old.frame(3.5), new.frame(3.5)
    assert diff(a[150:300], b[150:300]).max() > 20               # far scenery: not zoomed as much
    assert diff(a[590:598], b[590:598]).max() <= 4               # below the zoomed ground line (y ~582): as before
    assert np.array_equal(a[:100], b[:100]) and np.array_equal(a[600:], b[600:])


def test_check_animation_finds_nothing_with_parallax_and_fast_cuts():
    from modules.video.animation import check_animation
    ts, st = compose(True)
    assert check_animation(ts, replace(st, fast_cuts=True)) == []


# ------------------------------------------------------------------ 3.5 the option
@pytest.mark.parametrize("on", [True, False])
def test_the_choice_reaches_the_renderer_and_the_video_id(monkeypatch, tmp_path, on):
    seen = {}

    def fake_make_video(*args, **kw):
        seen["style"], seen["id"] = kw["style"], args[2].stem
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "make_video", fake_make_video)
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    key = storage.project_key
    monkeypatch.setattr(storage, "project_key", lambda *a: (seen.__setitem__("parts", a), key(*a))[1])
    p = runner.GenParams(topic="Why do we need sleep", instructions="", reference="", source="demo", pack="sleep",
                         fmt="ANIMATION", t_target=90, budget=None, voice_id="en-jenny", speed=1.0,
                         engine_kind="silent", allow_online=False, subtitles="short", topic_aware=True,
                         language="en", parallax=on)
    with pytest.raises(RuntimeError, match="stop here"):
        runner.generate(p)
    assert seen["style"].parallax is on
    assert ("parallax" in seen["parts"]) is on
