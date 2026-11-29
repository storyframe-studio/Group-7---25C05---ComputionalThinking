"""Tests of the virtual camera (modules/video/camera.py) and of the stick figure v2 additions in stickman.py:
new faces, new actions, hats, secondary motion (wind-up, settle, breathing) and impact moments."""
import numpy as np
import pytest
from PIL import Image

from core.models import Scene
from modules.video import camera as cam
from modules.video.animation import GROUND_Y, AnimatedScene, LayerRenderer, Stage, check_animation, compose_animation_scene
from modules.video.composer import Style
from modules.video.motion_planner import MotionPlan
from modules.video.stickman import (ACTIONS, ANTIC_S, EXPRESSIONS, HATS, SETTLE_S, Beat, Ctx, hat_for, impact_times,
                                    secondary, stickman_layer)

ST = Style()
REGION = cam.stage_region(ST.size, ST.header_h, ST.sub_h)


def stage(s=1, energy=1.0):
    return Stage(fx=300 if s == 1 else 980, cx=840, s=s, gy=GROUND_Y, accent=(80, 140, 255), accent2=(255, 170, 60),
                 energy=energy)


def scene(pattern="cause_effect", sid=0):
    return Scene(scene_id=sid, narration="Some narration, and then a little more.", explain_pattern=pattern,
                 importance=0.5, facet="science", claim_ids=[f"C{sid}"])


def checker():
    """A frame with a fine pattern everywhere, so any camera movement changes pixels."""
    arr = np.indices((ST.size[1], ST.size[0])).sum(axis=0) % 7 * 30
    return Image.fromarray(np.stack([arr] * 3, axis=2).astype(np.uint8))


# ------------------------------------------------------------------ camera plan
def test_bad_plans_are_rejected():
    with pytest.raises(ValueError):
        cam.CameraPlan("dolly")
    with pytest.raises(ValueError):
        cam.CameraPlan("push_in", 0.8, 1.0)


def test_push_in_zooms_towards_the_anchor_and_keeps_it_in_place():
    p = cam.CameraPlan("push_in", 1.0, 1.2, 300, 400, 300, 400, shake=0.0)
    x0, y0, x1, y1 = p.box(0.0, 8.0, REGION)
    assert (x0, y0, x1, y1) == pytest.approx(REGION)                       # starts wide
    x0, y0, x1, y1 = p.box(8.0, 8.0, REGION)
    assert (x1 - x0) == pytest.approx((REGION[2] - REGION[0]) / 1.2)
    sx = (300 - x0) / (x1 - x0) * (REGION[2] - REGION[0])                  # where the anchor lands on screen
    assert sx == pytest.approx(300, abs=0.5)


def test_crop_box_never_leaves_the_stage():
    for kind, z0, z1 in (("push_in", 1.0, 1.6), ("pull_out", 1.6, 1.0), ("pan", 1.3, 1.3)):
        p = cam.CameraPlan(kind, z0, z1, 0, 0, 1280, 720, impacts=(1.0, 3.0))
        for t in np.linspace(0, 8, 41):
            x0, y0, x1, y1 = p.box(float(t), 8.0, REGION)
            assert x0 >= REGION[0] - 1e-6 and y0 >= REGION[1] - 1e-6
            assert x1 <= REGION[2] + 1e-6 and y1 <= REGION[3] + 1e-6


def test_shake_is_short_decays_and_is_deterministic():
    p = cam.CameraPlan(impacts=(2.0,))
    assert p.state(1.9, 8)[3:] == (0.0, 0.0)
    near = abs(p.state(2.03, 8)[3]) + abs(p.state(2.03, 8)[4])
    assert near > 0.5
    assert p.state(2.0 + cam.SHAKE_S + 0.01, 8)[3:] == (0.0, 0.0)
    assert p.state(2.03, 8) == p.state(2.03, 8)
    assert cam.CameraPlan(impacts=(2.0,), shake=0.0).state(2.03, 8)[3:] == (0.0, 0.0)


def test_apply_leaves_header_and_subtitle_band_untouched():
    img = checker()
    p = cam.CameraPlan("push_in", 1.0, 1.3, 640, 400, 640, 400, impacts=(3.0,))
    out = np.asarray(p.apply(img, 3.05, 8.0, REGION))
    src = np.asarray(img)
    assert np.array_equal(out[:REGION[1]], src[:REGION[1]])
    assert np.array_equal(out[REGION[3]:], src[REGION[3]:])
    assert not np.array_equal(out[REGION[1] + 40:REGION[3]], src[REGION[1] + 40:REGION[3]])
    assert out.shape == src.shape


def test_static_wide_shot_changes_nothing():
    img = checker()
    assert np.array_equal(np.asarray(cam.CameraPlan().apply(img, 2.0, 8.0, REGION)), np.asarray(img))


def test_rules_give_different_shots_to_neighbouring_scenes():
    plans = [cam.plan_camera(i, "hook" if i == 0 else "summary" if i == 5 else "body", 1.0, 300, 840, GROUND_Y)
             for i in range(6)]
    assert plans[0].kind == "push_in" and plans[0].z0 == 1.0                # opening: from wide towards the figure
    assert plans[-1].kind == "pull_out" and plans[-1].z1 == 1.0             # closing: back to the whole picture
    for a, b in zip(plans, plans[1:]):
        assert (a.kind, a.z0, a.ax1) != (b.kind, b.z0, b.ax1)
    assert cam.plan_camera(2, "body", 1.0, 300, 840, GROUND_Y, actor=False).shake == 0.0


def test_switch_off_gives_a_static_shot(monkeypatch):
    monkeypatch.setattr(cam, "ENABLED", False)
    p = cam.plan_camera(0, "hook", 1.4, 300, 840, GROUND_Y)
    assert p.kind == "static" and p.z0 == 1.0 and p.shake == 0.0


# ------------------------------------------------------------------ camera in the renderer
def test_animated_scene_gets_a_camera_and_still_passes_its_checks():
    for i, pat in enumerate(("cause_effect", "comparison", "analogy", "trend")):
        cs = compose_animation_scene(scene(pat, i), "claim", ST, i, 4)
        assert isinstance(cs.camera, cam.CameraPlan)
        assert check_animation(cs, ST) == []                                # subtitle band untouched, scene moves


def test_renderer_collects_impacts_from_the_figure():
    lay = stickman_layer(stage(), "point", script=[Beat("walk", 0, 1, x_to=300), Beat("talk", 1, 2), Beat("surprised", 2, 4)])
    plan = MotionPlan(1, "body", "point", "x", 1.0, False)
    sc = AnimatedScene(1, plan, Image.new("RGB", ST.size, (236, 240, 248)), [lay], camera=cam.CameraPlan("push_in", 1.0, 1.1))
    r = LayerRenderer(sc, 4.0, ST)
    assert r.camera.impacts == pytest.approx((2.1,))


def test_camera_frames_are_deterministic():
    a = compose_animation_scene(scene(), "claim", ST, 0, 4).make_renderer(6.0, 6.0, 0, ST)
    b = compose_animation_scene(scene(), "claim", ST, 0, 4).make_renderer(6.0, 6.0, 0, ST)
    for t in (0.0, 2.2, 5.9):
        assert np.array_equal(a.frame(t), b.frame(t))


# ------------------------------------------------------------------ stick figure v2
@pytest.mark.parametrize("name", ["laugh", "angry", "nervous", "smug"])
def test_new_actions_show_their_face(name):
    face = {"laugh": "laugh", "angry": "angry", "nervous": "sweat", "smug": "smirk"}[name]
    p = ACTIONS[name](1.0, 3.0, 1.0, Ctx())
    assert p.expr == face and p.expr in EXPRESSIONS and p.kn_f >= 0 and p.kn_b >= 0


@pytest.mark.parametrize("hat", HATS)
@pytest.mark.parametrize("expr", ["neutral", "angry", "smirk", "laugh", "sweat"])
def test_every_face_and_hat_draws_inside_its_canvas(hat, expr):
    lay = stickman_layer(stage(), "point", script=[Beat("idle", 0, 4)], hat=hat, mood=expr)
    img = Image.new("RGB", ST.size, (236, 240, 248))
    lay.paint(img, 0.5, 2.0, 4.0)
    arr = np.asarray(img)
    assert (arr != (236, 240, 248)).any()
    assert np.array_equal(arr[ST.size[1] - ST.sub_h:], np.full_like(arr[ST.size[1] - ST.sub_h:], (236, 240, 248)))


def test_hat_adds_pixels_above_the_head():
    plain, hatted = (Image.new("RGB", ST.size, (236, 240, 248)) for _ in range(2))
    stickman_layer(stage(), "point", script=[Beat("idle", 0, 4)]).paint(plain, 0.5, 2.0, 4.0)
    stickman_layer(stage(), "point", script=[Beat("idle", 0, 4)], hat="top_hat").paint(hatted, 0.5, 2.0, 4.0)
    top = lambda im: int(np.argmax((np.asarray(im) != (236, 240, 248)).any(axis=(1, 2))))
    assert top(hatted) < top(plain) - 20


def test_bad_hat_or_mood_is_rejected():
    with pytest.raises(ValueError):
        stickman_layer(stage(), "point", hat="crown")
    with pytest.raises(ValueError):
        stickman_layer(stage(), "point", mood="sleepy")


def test_hat_table():
    assert hat_for("economy") == "top_hat" and hat_for("sleep") == "nightcap" and hat_for("unknown") == "none"
    assert all(hat_for(d) in HATS for d in ("space", "nature", "weather", "tech", "generic"))


def test_mood_replaces_only_the_neutral_face():
    lay = stickman_layer(stage(), "point", script=[Beat("talk", 0, 2), Beat("surprised", 2, 4)], mood="smirk")
    assert lay.pose_at(1.0, 4.0)[0].expr == "smirk"
    assert lay.pose_at(3.0, 4.0)[0].expr == "surprised"


def test_wind_up_before_a_big_gesture():
    beats = [Beat("talk", 0, 2), Beat("wave", 2, 4)]
    before = secondary(beats, 2.0 - ANTIC_S / 2, 1.0)
    assert before["sh_f"] < -5 and before["kn_f"] > 3                      # arm pulls back, knees dip
    assert secondary(beats, 1.0, 1.0)["sh_f"] == 0.0


def test_settle_after_walking_then_calm():
    beats = [Beat("walk", 0, 1.2, x_to=300), Beat("talk", 1.2, 5)]
    assert abs(secondary(beats, 1.25, 1.0)["lean"]) > 3
    assert abs(secondary(beats, 1.2 + SETTLE_S + 0.1, 1.0)["lean"]) < 1e-9


def test_breathing_only_while_standing():
    beats = [Beat("walk", 0, 2, x_to=300), Beat("talk", 2, 6)]
    assert secondary(beats, 1.0, 1.0)["dy"] == 0.0
    assert any(abs(secondary(beats, t, 1.0)["dy"]) > 0.5 for t in (3.0, 3.5, 4.0, 4.5))


def test_impact_times():
    beats = [Beat("walk", 0, 1, x_to=300), Beat("jump", 1, 3.3), Beat("angry", 3.3, 5), Beat("talk", 5, 6)]
    t = impact_times(beats, 6.0)
    assert t == pytest.approx([1.88, 2.98, 3.65])
