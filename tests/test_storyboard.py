"""v4 phase 1: the AI storyboard plans objects + gestures + faces in ONE call, and code keeps the plan consistent."""
import json

from core.models import Scene
from modules.ai.net import AIError
from modules.ai.storyboard import check_beats, plan_storyboard, resolve_targets
from modules.video.composer import Style
from modules.video.stickman import Beat, StickmanLayer, beats_from_directions, stickman_layer
from modules.video.animation import Stage, GROUND_Y
from modules.visual_engine import analyse_topic, compose_topic_scenes
from modules.visual_engine.engine import AIM_AIR, AIM_GROUND

ST = Style()


class FakeLLM:
    name = "fake"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.answer


def sc(text, i):
    return Scene(scene_id=i, narration=text, explain_pattern="example", importance=0.7, facet="science")


SCENES = [sc("Vì sao con người có thể kể chuyện và tưởng tượng?", 0),
          sc("Bàn tay linh hoạt có thể cầm đá và buộc dây để chế tạo công cụ", 1),
          sc("Một cuốn sách giữ lại ý tưởng cho người đọc hôm nay", 2)]

ANSWER = json.dumps({
    "domain": "generic", "setting": "a quiet prehistoric valley with a cave and tall grass under a soft sky",
    "sky": ["#a8d0f0", "#eef4f8"], "ground": "#9aa3b0",
    "scenes": [
        {"scene": 0, "emotion": "curious", "objects": [{"key": "bulb", "word": 9}],
         "beats": [{"word": 0, "action": "wave", "face": "happy"}, {"word": 6, "action": "think"}]},
        {"scene": 1, "emotion": "proud",
         "objects": [{"new": "stone tool", "word": 9}, {"new": "rope", "word": 11}],
         "beats": [{"word": 0, "action": "talk"}, {"word": 6, "action": "present", "face": "happy", "target": "stone tool"},
                   {"word": 11, "action": "point", "face": "dizzy", "target": "rope"}]},
        {"scene": 2, "emotion": "happy", "objects": [{"key": "book", "word": 2}],
         "beats": [{"word": 0, "action": "present"}, {"word": 6, "action": "fly"}, {"word": 7, "action": "nod"}]},
    ]})


def test_one_call_plans_objects_gestures_and_faces():
    llm = FakeLLM(ANSWER)
    b = plan_storyboard(llm, SCENES, "trí khôn con người")
    assert b.ok and len(llm.calls) == 1
    assert b.picks[0] == [("bulb", 9)]
    assert b.moods == {0: "think", 1: "smirk", 2: "happy"}                   # emotion -> resting face
    assert b.directions[0][1] == ("think", 6, "think", None)                 # no face given: the scene's emotion
    # the stone tool appears when it is PRESENTED (word 6), not later at word 9
    assert ("stone tool", 6) in b.new[1] and ("rope", 11) in b.new[1]
    assert b.directions[1][1] == ("present", 6, "happy", "stone tool")
    assert b.directions[1][2] == ("point", 11, "smirk", "rope")              # unknown face "dizzy" -> mood
    assert b.directions[2][0] == ("present", 0, "happy", "book")             # no target: aims at the scene's object
    assert b.picks[2] == [("book", 0)]                                       # ... which then appears at word 0
    assert any("unknown action 'fly'" in r for r in b.info["rejected"])
    assert b.setting.startswith("a quiet prehistoric valley") and b.palette is not None


def test_a_failing_storyboard_gives_no_plan_and_a_note():
    b = plan_storyboard(FakeLLM(exc=AIError("offline")), SCENES, "x")
    assert not b.ok and not b.directions and b.info["notes"]
    assert not plan_storyboard(FakeLLM("not json at all"), SCENES, "x").ok


def test_a_point_without_objects_is_kept_and_aims_at_what_is_shown():
    beats, why, first = check_beats([{"word": 0, "action": "point"}], 5, [], "neutral")
    assert beats == [("point", 0, "neutral", None)] and first == {}


def test_targets_of_new_objects_become_their_registered_keys():
    d = {1: [("present", 6, "happy", "stone tool"), ("point", 11, "smirk", "telescope"), ("point", 2, None, "book")]}
    out = resolve_targets(d, {"stone tool": "x_stone_tool"})
    assert out[1] == [("present", 6, "happy", "x_stone_tool"), ("point", 11, "smirk", None), ("point", 2, None, "book")]


def test_the_plan_comes_first_and_the_figure_aims_at_its_objects():
    prof = analyse_topic("Vì sao con người có trí khôn?", [s.narration for s in SCENES])
    picks = {1: [("bulb", 2), ("tree", 9)]}                                  # bulb flies, the tree stands on the ground
    dirs = {1: [("talk", 0, "neutral", None), ("present", 2, "happy", "bulb"), ("point", 9, "think", "tree")]}
    comp = compose_topic_scenes(SCENES, prof, ST, directions=dirs, picks=picks, moods={1: "smirk"}, plan_first=True)
    ts = comp[1]
    assert ts.objects[:2] == ("bulb", "tree") and ts.mood == "smirk"
    fd = ts._figure_directions()
    assert fd[1] == ("present", 2, "happy", AIM_AIR) and fd[2] == ("point", 9, "think", AIM_GROUND)
    layers = ts.build_layers(8.0, 7.5, ST)
    fig = next(l for l in layers if isinstance(l, StickmanLayer))
    assert fig.mood == "smirk"
    beats = fig.beats(8.0)
    assert any(b.action == "present" and b.expr == "happy" and b.aim == AIM_AIR for b in beats)
    # the presented object pops a little when the figure shows it
    bulb = [l for l in layers if not isinstance(l, StickmanLayer) and "bulb" in l.name]
    assert any(max(v for _, v in l.scale.keys) > 1.12 for l in bulb)


def test_a_beat_face_overrides_the_action_face_and_aim_raises_the_hand():
    st = Stage(fx=300, cx=800, s=1, gy=GROUND_Y, accent=(200, 80, 80), accent2=(80, 80, 200), energy=1.0)
    plain = stickman_layer(st, "point", narration="a b c d e f g h", audio_s=6.0,
                           script=[Beat("point", 0.0, 6.0)])
    aimed = stickman_layer(st, "point", narration="a b c d e f g h", audio_s=6.0,
                           script=[Beat("point", 0.0, 6.0, expr="surprised", aim=20.0)])
    p0, _ = plain.pose_at(3.0, 6.0)
    p1, _ = aimed.pose_at(3.0, 6.0)
    assert p1.expr == "surprised" and p1.sh_f > p0.sh_f + 15


def test_old_two_value_directions_still_work():
    beats = beats_from_directions([("point", 1), ("idea", 6)], "một hai ba bốn năm sáu bảy tám chín", 6.0, 8.0, 300)
    assert [b.action for b in beats][:3] == ["walk", "talk", "point"] or [b.action for b in beats][:2] == ["walk", "point"]
    assert all(b.expr is None and b.aim == 0.0 for b in beats)
