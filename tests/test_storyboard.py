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


# ------------------------------------------------------------------ v4 phase 2: one background per place
from modules.ai.storyboard import check_locations
from modules.video.render import CROSSFADE_S, LOCATION_FADE_S, fade_lengths
from PIL import Image

LOCS = [{"id": "cave", "setting": "a quiet prehistoric cave entrance in a green valley", "sky": ["#a8d0f0", "#eef4f8"],
         "ground": "#9aa3b0"},
        {"id": "Village Square", "setting": "a small wooden village with thatched huts and a dirt path"},
        {"id": "library", "setting": "a calm modern library with tall bookshelves and big windows"},
        {"id": "extra", "setting": "a fourth place that is over the limit of three"}]


def _info():
    return {"rejected": [], "fixed": []}


def test_locations_are_cleaned_and_every_scene_gets_one():
    info = _info()
    raw = {0: "cave", 1: "cave", 2: "village_square", 3: "mars", 4: "library", 5: None}
    locs, where = check_locations({"locations": LOCS}, raw, [0, 1, 2, 3, 4, 5], info)
    assert list(locs) == ["cave", "village_square", "library"]              # at most 3, ids slugged
    assert locs["cave"][1] is not None and locs["village_square"][1] is None  # colours optional
    assert where == {0: "cave", 1: "cave", 2: "village_square", 3: "village_square", 4: "library", 5: "library"}
    assert any("mars" in f for f in info["fixed"])


def test_a_one_scene_detour_is_merged_and_unused_places_dropped():
    info = _info()
    locs, where = check_locations({"locations": LOCS[:3]}, {0: "cave", 1: "library", 2: "cave"}, [0, 1, 2], info)
    assert set(where.values()) == {"cave"} and list(locs) == ["cave"]
    assert any("detour" in f for f in info["fixed"])


def test_old_answers_with_one_setting_still_give_one_place():
    data = {"setting": "a calm modern library with tall bookshelves", "sky": ["#ffffff", "#eeeeee"], "ground": "#999999"}
    locs, where = check_locations(data, {}, [0, 1], _info())
    assert list(locs) == ["main"] and where == {0: "main", 1: "main"}
    assert check_locations({"locations": [{"id": "x", "setting": "ruộng lúa"}]}, {}, [0], _info()) == ({}, {})


def test_storyboard_returns_places_and_scenes_use_their_own_background():
    ans = json.loads(ANSWER)
    ans["locations"] = LOCS[:2]
    for item, loc in zip(ans["scenes"], ("cave", "cave", "village_square")):
        item["location"] = loc
    b = plan_storyboard(FakeLLM(json.dumps(ans)), SCENES, "x")
    assert b.scene_location == {0: "cave", 1: "cave", 2: "village_square"} and len(b.locations) == 2
    assert b.setting == LOCS[0]["setting"]                                   # the first place is the video's setting
    prof = analyse_topic("x", [s.narration for s in SCENES])
    cave, village = Image.new("RGB", (1024, 576), (40, 120, 40)), Image.new("RGB", (1024, 576), (150, 90, 40))
    comp = compose_topic_scenes(SCENES, prof, ST, scene_backdrops={0: cave, 1: cave, 2: village},
                                locations=b.scene_location)
    px = [comp[i].base.getpixel((640, 200)) for i in range(3)]
    assert px[0] == px[1] and px[2] != px[0] and px[2][0] > px[0][0]         # the village scene shows the village
    assert fade_lengths([comp[i] for i in range(3)]) == [CROSSFADE_S, CROSSFADE_S, LOCATION_FADE_S]


def test_make_video_draws_one_background_per_place(tmp_path):
    from modules.ai.backdrops import BackdropService
    from modules.pipeline.sample_claims import get_sample_claims
    from modules.video.make_video import make_video
    from modules.video.voice import make_engine
    from modules.voice_library.library import builtin_library
    from tests.test_backdrops import FakeProvider

    class Board:
        name = "fake-board"

        def complete(self, system, user):
            assert system.startswith("You are the storyboard artist")
            n = 30
            return json.dumps({"domain": "generic", "locations": LOCS[:1] + LOCS[2:3], "scenes": [
                {"scene": i, "location": "cave" if i < 3 else "library", "emotion": "curious",
                 "objects": [{"key": "bulb", "word": 0}], "beats": [{"word": 0, "action": "talk"}]} for i in range(n)]})

    voice = builtin_library().default("en")
    engine = make_engine("silent", voice, 1.0, False, voice.planning_wpm(1.0))
    prov = FakeProvider()
    res = make_video("Make a 90-second animated video about how libraries began", get_sample_claims("sleep"), "unused.mp4",
                     engine=engine, voice=voice, render=False, director=Board(),
                     backdrops=BackdropService(prov, tmp_path))
    assert res.ok, res.error
    sb = res.report["storyboard"]
    assert sb["backgrounds"] == {"cave": "ai", "library": "ai"}
    prompts = [p for _, p in prov.calls]
    assert len(prompts) == 2                                                 # one picture per place, no more
    assert any("cave" in p for p in prompts) and any("library" in p for p in prompts)


# ------------------------------------------------------------------ v4 phase 4: the second figure
import numpy as np
from modules.ai.storyboard import MAX_REACTIONS, check_second, limit_second
from modules.video.stickman import SECOND_KINDS


def test_second_figure_is_validated():
    raw = {"kind": "Child", "reactions": [{"word": 6, "action": "nod", "face": "happy"},
                                          {"word": 7, "action": "nod"},                      # same action again: dropped
                                          {"word": 2, "action": "point"},                    # listeners never point
                                          {"word": 99, "action": "laugh"},                   # outside the narration
                                          {"word": 4, "action": "think", "face": "dizzy"},
                                          {"word": 9, "action": "laugh"}, {"word": 11, "action": "idea"},
                                          {"word": 12, "action": "cheer"}]}
    kind, reacts = check_second(raw, 14, "neutral")
    assert kind == "child" and len(reacts) == MAX_REACTIONS
    assert reacts[0] == ("think", 4, "neutral") and reacts[1] == ("nod", 6, "happy")      # sorted, bad face -> mood
    assert check_second({"kind": "alien", "reactions": []}, 5, "happy") == ("listener", [])
    assert check_second("yes", 5, "happy") is None and check_second(None, 5, "happy") is None


def test_second_figures_are_limited_and_never_in_a_row():
    second = {i: ("child", []) for i in range(10)}
    info = {"fixed": [], "rejected": []}
    limit_second(second, list(range(10)), info)
    assert sorted(second) == [0, 2, 4, 6]                                       # alternate scenes, 40 % at most
    assert len(info["fixed"]) == 6


def test_storyboard_parses_the_second_figure():
    ans = json.loads(ANSWER)
    ans["scenes"][1]["second"] = {"kind": "student", "reactions": [{"word": 8, "action": "surprised", "face": "surprised"}]}
    b = plan_storyboard(FakeLLM(json.dumps(ans)), SCENES, "x")
    assert b.second == {1: ("student", [("surprised", 8, "surprised")])} and b.info["second"] == {"1": "student"}


def _two(second):
    prof = analyse_topic("x", [s.narration for s in SCENES])
    comp = compose_topic_scenes(SCENES, prof, ST, picks={1: [("book", 2), ("bulb", 5), ("tree", 8)]}, plan_first=True,
                                seconds={1: second} if second else None)
    return comp[1]


def test_the_second_figure_stands_opposite_the_presenter_and_makes_room():
    alone, duo = _two(None), _two(("child", [("nod", 3, "happy")]))
    assert len(duo.objects) == 2 and len(alone.objects) == 3                    # room for the listener
    a, b = alone.region(ST), duo.region(ST)
    assert b[1] < a[1] or b[0] > a[0]
    layers = duo.build_layers(8.0, 7.5, ST)
    figs = [l for l in layers if l.name in ("stickman", "stickman2")]
    assert [l.name for l in figs] == ["stickman", "stickman2"] or [l.name for l in figs] == ["stickman2", "stickman"]
    one, two = {l.name: l for l in figs}["stickman"], {l.name: l for l in figs}["stickman2"]
    assert one.stage.s == -two.stage.s                                          # they face each other
    assert abs(one.stage.fx - two.stage.fx) > 600
    assert two.silent and two.size == SECOND_KINDS["child"][0] and two.hat == "cap"
    assert two.spans(7.5) == [] and one.spans(7.5) != []                        # the listener never moves its mouth
    assert any(b.action == "nod" for b in two.beats(8.0))


def test_a_wide_object_or_no_actor_cancels_the_second_figure():
    prof = analyse_topic("x", [s.narration for s in SCENES])
    comp = compose_topic_scenes(SCENES, prof, ST, picks={1: [("animal", 2)]}, plan_first=True,
                                seconds={1: ("child", [])})
    assert comp[1].second is None and all(l.name != "stickman2" for l in comp[1].build_layers(8.0, 7.5, ST))


def test_a_child_is_smaller_and_keeps_its_feet_on_the_ground():
    st = Stage(fx=900, cx=700, s=-1, gy=GROUND_Y, accent=(200, 80, 80), accent2=(80, 80, 200), energy=1.0)

    def feet(size):
        lay = stickman_layer(st, "think", narration="a b c d e f", audio_s=5.0, directions=[("idle", 0, None)],
                             enter="stand", silent=True, size=size)
        img = Image.new("RGBA", (1280, 720), (255, 255, 255, 255))
        lay.paint(img, 1.0, 2.0, 6.0)
        a = np.asarray(img.convert("L")) < 200
        ys = np.where(a.any(axis=1))[0]
        return ys.min(), ys.max()
    top1, bot1 = feet(1.0)
    top2, bot2 = feet(0.72)
    assert abs(bot1 - bot2) <= 3                                                # same ground line
    assert (bot2 - top2) < 0.85 * (bot1 - top1)


# --- v4: broken JSON from free models, people-less domains, Vietnamese keyword look-alikes -----------------------------

def test_extract_json_repairs_the_usual_model_mistakes():
    from modules.ai.reader import _extract_json
    assert _extract_json('{"a":[{"x":1}{"x":2}],"b":"hi"}') == {"a": [{"x": 1}, {"x": 2}], "b": "hi"}   # missing comma
    assert _extract_json('{"a":[1,2,],"b":{"c":3,}}') == {"a": [1, 2], "b": {"c": 3}}                    # trailing commas
    assert _extract_json('{"a":"he said "hi" ok","b":2}')["b"] == 2                                      # stray quotes
    cut = _extract_json('{"scenes":[{"scene":0,"beats":[{"action":"point","word":3},{"action":"smi')
    assert cut["scenes"][0]["beats"][0]["action"] == "point"                                            # cut off answer
    assert _extract_json('```json\n{"a":1,\n"b":"x"\n"c":2}\n```') == {"a": 1, "b": "x", "c": 2}


def test_storyboard_asks_again_when_the_first_answer_is_unusable():
    class Flaky:
        name = "flaky"
        calls = 0

        def complete(self, system, user):
            Flaky.calls += 1
            return "no json at all" if Flaky.calls == 1 else '{"scenes": []}'
    from modules.ai.storyboard import plan_storyboard
    plan_storyboard(Flaky(), [Scene(scene_id=0, narration="Xin chào các bạn.")], "chủ đề")
    assert Flaky.calls == 2


def test_every_domain_gets_a_stick_figure():
    from modules.visual_engine.topic import ACTOR_DOMAINS, DOMAINS
    assert set(DOMAINS) <= set(ACTOR_DOMAINS)


def test_country_and_revolution_are_not_water_and_internet():
    from modules.visual_engine.topic import find_concepts
    text = "Sau Cách mạng tháng Tám, ông trở về nước và giành độc lập cho đất nước."
    assert not [k for k, _ in find_concepts(text) if k in ("drop", "signal")]
    assert ("drop", 0) in find_concepts("nước sôi làm nắp nồi rung")
    assert ("signal", 0) in find_concepts("mạng internet rất nhanh")


def test_storyboard_does_not_ask_again_when_the_provider_is_out_of_quota():
    class Quota:
        name = "quota"
        calls = 0

        def complete(self, system, user):
            Quota.calls += 1
            raise AIError("HTTP 429 quota exceeded")
    from modules.ai.storyboard import plan_storyboard
    res = plan_storyboard(Quota(), [Scene(scene_id=0, narration="Xin chào các bạn.")], "chủ đề")
    assert Quota.calls == 1 and not res.ok
