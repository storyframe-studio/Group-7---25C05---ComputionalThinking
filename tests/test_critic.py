"""v4 phase 3: a vision model reviews one frame per scene; code validates the fixes and applies them once."""
import json

from core.models import Scene
from modules.ai.critic import MAX_ADD, MAX_FIXES, render_frames, review_scenes
from modules.ai.llm import FallbackLLM, GeminiLLM, PollinationsLLM, supports_vision
from modules.ai.net import AIError
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, compose_topic_scenes
from PIL import Image
import io

ST = Style()


class Seer:
    name = "fake-seer"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def complete(self, system, user):
        raise AssertionError("text only")

    def complete_vision(self, system, parts):
        self.calls.append(parts)
        if self.exc:
            raise self.exc
        return self.answer


class Blind:
    name = "blind"

    def complete(self, system, user):
        return "{}"


def sc(i, t):
    return Scene(scene_id=i, narration=t, explain_pattern="example", importance=0.7, facet="science")


SCENES = [sc(0, "Một cuốn sách giữ lại ý tưởng"), sc(1, "Người thợ đan giỏ tre"), sc(2, "Kết thúc bằng lời chào")]
SHOWN = {0: ["book"], 1: ["house", "sound"], 2: ["bulb"]}
FRAMES = {i: b"\xff\xd8jpeg%d" % i for i in range(3)}


def test_vision_support_is_detected():
    assert supports_vision(Seer()) and not supports_vision(Blind())
    assert supports_vision(GeminiLLM(api_key="k")) and supports_vision(PollinationsLLM())
    assert supports_vision(FallbackLLM([Blind(), Seer()])) and callable(FallbackLLM([Blind()]).complete_vision)


def test_one_call_sends_every_scene_and_picture_in_order():
    llm = Seer(json.dumps({"scenes": [{"scene": i, "score": 5} for i in range(3)]}))
    r = review_scenes(llm, SCENES, FRAMES, SHOWN)
    assert r.ok and len(llm.calls) == 1 and not r.changes
    parts = llm.calls[0]
    assert [p for p in parts if isinstance(p, bytes)] == [FRAMES[0], FRAMES[1], FRAMES[2]]
    assert "Người thợ đan giỏ tre" in parts[3] and "house, sound" in parts[3]
    assert r.info["mean_score"] == 5.0


def test_only_weak_scenes_get_validated_fixes():
    ans = {"scenes": [
        {"scene": 0, "score": 5},
        {"scene": 1, "score": 2, "problem": "basket is said, house is shown", "remove": ["house", "castle"],
         "add_new": ["Woven Basket!", "second"], "face": "happy"},
        {"scene": 2, "score": 3, "remove": ["bulb"], "face": "dizzy"}]}
    r = review_scenes(Seer(json.dumps(ans)), SCENES, FRAMES, SHOWN)
    assert r.ok and r.remove == {1: ["house"], 2: []} or r.remove == {1: ["house"]}
    assert r.add_new == {1: ["woven basket"]}                       # one name, cleaned
    assert r.face == {1: "happy"}                                   # "dizzy" is not an expression
    assert 2 not in r.remove                                        # the last object stays when nothing replaces it
    assert any("castle" in x for x in r.info["rejected"]) and any("dizzy" in x for x in r.info["rejected"])
    assert r.problems[1].startswith("basket")


def test_fix_budget_is_limited_to_the_worst_scenes():
    scenes = [sc(i, f"scene {i}") for i in range(8)]
    shown = {i: ["bulb", "book"] for i in range(8)}
    ans = {"scenes": [{"scene": i, "score": 1 + (i % 3), "remove": ["bulb"], "add_new": [f"thing {i}"]} for i in range(8)]}
    r = review_scenes(Seer(json.dumps(ans)), scenes, {i: b"x" for i in range(8)}, shown)
    assert len(r.remove) <= MAX_FIXES and len({n for v in r.add_new.values() for n in v}) <= MAX_ADD


def test_failures_give_no_review_and_a_note():
    for llm in (Seer(exc=AIError("quota")), Seer("not json"), Blind()):
        r = review_scenes(llm, SCENES, FRAMES, SHOWN)
        assert not r.ok and not r.changes and r.info["notes"]
    half = Seer(json.dumps({"scenes": [{"scene": 0, "score": 1, "remove": ["book"]}]}))
    r = review_scenes(half, SCENES, FRAMES, SHOWN)
    assert not r.ok and not r.changes                                # fewer than half the scenes: ignored


def test_frames_are_small_jpegs_of_each_scene():
    prof = analyse_topic("x", [s.narration for s in SCENES])
    comp = compose_topic_scenes(SCENES, prof, ST)
    from core.models import TimelineEntry
    entries = [TimelineEntry(scene_id=i, start_s=i * 6.0, duration_s=6.0, audio_duration_s=5.5) for i in range(3)]
    fr = render_frames(comp, entries, ST)
    assert set(fr) == {0, 1, 2}
    im = Image.open(io.BytesIO(fr[0]))
    assert im.format == "JPEG" and im.size == (640, 360)


def test_exclude_drops_an_object_but_never_empties_a_scene():
    prof = analyse_topic("x", [s.narration for s in SCENES])
    base = compose_topic_scenes(SCENES, prof, ST, picks={0: [("book", 1), ("bulb", 3)]}, plan_first=True)
    assert base[0].objects[:2] == ("book", "bulb")
    cut = compose_topic_scenes(SCENES, prof, ST, picks={0: [("book", 1), ("bulb", 3)]}, plan_first=True,
                               exclude={0: ["bulb"]})
    assert "bulb" not in cut[0].objects and "book" in cut[0].objects
    all_gone = compose_topic_scenes(SCENES, prof, ST, picks={0: [("book", 1)]}, plan_first=True,
                                    exclude={0: list(base[0].objects)})
    assert all_gone[0].objects                                      # the scene still has something to show


def test_make_video_applies_the_critic_once(tmp_path):
    from modules.pipeline.sample_claims import get_sample_claims
    from modules.video.make_video import make_video
    from modules.video.voice import make_engine
    from modules.voice_library.library import builtin_library

    class Both(Seer):
        name = "both"

        def __init__(self):
            super().__init__()
            self.n_text = 0

        def complete(self, system, user):
            if system.startswith("You are the storyboard artist"):
                return json.dumps({"domain": "generic", "scenes": [
                    {"scene": i, "emotion": "curious", "objects": [{"key": "bulb", "word": 0}, {"key": "book", "word": 2}],
                     "beats": [{"word": 0, "action": "talk"}]} for i in range(40)]})
            self.n_text += 1
            return json.dumps({"designs": []})

        def complete_vision(self, system, parts):
            self.calls.append(parts)
            n = sum(isinstance(p, bytes) for p in parts)
            ids = [int(p.split("\n")[0].split()[1]) for p in parts if isinstance(p, str) and p.startswith("SCENE ")]
            return json.dumps({"scenes": [{"scene": i, "score": 2 if k == 0 else 5, "problem": "bulb is off-topic",
                                            "remove": ["bulb"], "face": "worried" if k == 0 else ""}
                                           for k, i in enumerate(ids)]})

    voice = builtin_library().default("en")
    engine = make_engine("silent", voice, 1.0, False, voice.planning_wpm(1.0))
    llm = Both()
    res = make_video("Make a 90-second animated video about how books spread ideas", get_sample_claims("sleep"),
                     "unused.mp4", engine=engine, voice=voice, render=False, director=llm, glyph_cache=tmp_path)
    assert res.ok, res.error
    assert len(llm.calls) == 1                                        # ONE vision call, no loop
    crit = res.report["critic"]
    assert crit["applied"] and crit["fixes"]["face"]
    first = res.report["visual_engine"]["scenes"][0]
    assert "bulb" not in first["objects"] and "book" in first["objects"]
