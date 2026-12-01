"""AI-designed objects (glyphs.py + object_designer.py), the picker's new objects / setting / palette and the
topic background (backdrops setting, kits palette). Fake LLM and fake image provider: no network."""
import json

import pytest
from PIL import Image

from core.models import Scene
from modules.ai.backdrops import BackdropService, backdrop_prompt
from modules.ai.net import AIError
from modules.ai.object_designer import clean_name, design_objects
from modules.ai.object_picker import catalog, clean_palette, clean_setting, pick_objects
from modules.video.animation import GROUND_Y
from modules.video.composer import Style
from modules.visual_engine import glyphs as G
from modules.visual_engine.engine import compose_topic_scenes, select_objects
from modules.visual_engine.kits import SUB_TOP, draw_backdrop
from modules.visual_engine.objects import OBJECTS, Ctx
from modules.visual_engine.topic import analyse_topic

ST = Style()
CUP = ("<svg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'><path d='M40 70 H150 L140 170 Q138 180 128 180 "
       "H62 Q52 180 50 170 Z' fill='#e2574c'/><path d='M150 90 Q185 92 182 120 Q178 148 145 146' fill='none' "
       "stroke='#e2574c' stroke-width='12'/><rect x='40' y='62' width='110' height='16' rx='6' fill='#b8433a'/>"
       "<circle cx='100' cy='120' r='10' fill='white'/></svg>")


class FakeLLM:
    name = "fake"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def complete(self, system, user):
        self.calls += 1
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        return a


def sc(narr, sid=0):
    return Scene(scene_id=sid, narration=narr, explain_pattern="cause_effect", importance=0.6, facet="general")


# ------------------------------------------------------------------ SVG parsing and drawing
def test_svg_is_parsed_fitted_and_stands_on_the_ground():
    g = G.make_glyph("coffee cup", CUP, "steam")
    assert g.key == "x_coffee_cup" and g.motion == "steam" and g.ground
    ys = [y for p in g.prims for _, y in p.pts]
    xs = [x for p in g.prims for x, _ in p.pts]
    assert max(ys) == pytest.approx(G.CANVAS - G.PAD, abs=0.5)          # stands on the bottom edge
    assert min(xs) >= 0 and max(xs) <= G.CANVAS


def test_path_commands_and_transforms():
    subs = G.parse_path("M10 10 h50 v50 H10 Z m80 0 l20 0 c5 5 10 10 0 20 s-10 10 -20 0 q5 -5 10 -10 t10 0 a10 10 0 0 1 20 0")
    assert len(subs) == 2 and subs[0][1] is True and len(subs[1][0]) > 20
    m = G.parse_transform("translate(10 20) rotate(90) scale(2)")
    x, y = G._apply(m, [(1, 0)])[0]
    assert x == pytest.approx(10) and y == pytest.approx(22)
    assert G.parse_color("#abc") == (170, 187, 204) and G.parse_color("rgb(1, 2, 3)") == (1, 2, 3)
    assert G.parse_color("none") is None and G.parse_color("red") == G._NAMED["red"]


@pytest.mark.parametrize("svg", ["", "no svg here", "<svg viewBox='0 0 200 200'><circle cx='5' cy='5' r='2' fill='red'/></svg>",
                                 "<svg viewBox='0 0 200 200'><text x='0' y='10'>HELLO</text></svg>",
                                 "<!DOCTYPE svg [<!ENTITY a 'x'>]><svg><rect width='100' height='100'/></svg>",
                                 "<svg viewBox='0 0 200 200'><rect width='10' height='10'/><rect x='5' width='10' height='10'/></svg>",
                                 "<svg><rect"])
def test_unusable_designs_are_rejected(svg):
    with pytest.raises(G.GlyphError):
        G.make_glyph("thing", svg)


def test_text_images_and_scripts_are_ignored():
    svg = ("<svg viewBox='0 0 200 200'><script>alert(1)</script><text>BRAND</text><image href='x.png'/>"
           "<rect x='20' y='20' width='160' height='160' fill='#336699'/><circle cx='100' cy='100' r='40' fill='#ffcc00'/></svg>")
    g = G.make_glyph("box", svg)
    assert len(g.prims) == 2


def test_unknown_motion_falls_back_and_air_motions_are_not_on_the_ground():
    assert G.make_glyph("cup", CUP, "teleport").motion == G.DEFAULT_MOTION
    assert G.make_glyph("cup", CUP, "float").ground is False


@pytest.mark.parametrize("motion", sorted(G.MOTIONS))
def test_every_motion_builds_visible_layers(motion):
    key = G.register(G.make_glyph(f"cup {motion}", CUP, motion))
    info = OBJECTS[key]
    assert info.wide == G.MOTIONS[motion][0]
    layers = info.build(Ctx(x=640, gy=GROUND_Y, u0=0.1, accent=(80, 120, 220), accent2=(240, 120, 60), slot_w=330))
    main = [l for l in layers if l.name == key][0]
    assert main.alpha(0.0) == 0 and main.alpha(0.9) > 0.9 and main.scale(0.9) > 0.5
    assert main.sprite.getbbox() is not None
    for l in layers:                                                     # nothing reaches the subtitle band
        assert l.y(0.9) < SUB_TOP


# ------------------------------------------------------------------ designer
def test_designer_registers_caches_and_reuses(tmp_path):
    ans = json.dumps({"designs": [{"name": "coffee cup", "motion": "steam", "ground": True, "svg": CUP},
                                  {"name": "volcano", "motion": "steam", "svg": "<svg>bad"}]})
    llm = FakeLLM(ans)
    res = design_objects(llm, ["Coffee cup", "volcano", "coffee cup"], "coffee", cache_dir=tmp_path)
    assert res.keys == {"coffee cup": "x_coffee_cup"} and "x_coffee_cup" in OBJECTS
    assert res.info["rejected"] and res.info["rejected"][0].startswith("volcano")
    assert llm.calls == 1 and list(tmp_path.glob("*coffee_cup.json"))
    again = design_objects(FakeLLM(AIError("down")), ["coffee cup"], cache_dir=tmp_path)
    assert again.keys == {"coffee cup": "x_coffee_cup"} and again.info["cached"] == ["coffee cup"]


def test_designer_never_raises():
    res = design_objects(FakeLLM(AIError("down")), ["guitar"])
    assert res.keys == {} and res.info["notes"]
    assert design_objects(FakeLLM("not json"), ["guitar"]).keys == {}
    assert design_objects(None, ["guitar"]).keys == {}
    assert clean_name("Guitar!") == "guitar" and clean_name("espresso  machine") == "espresso machine"
    assert clean_name("") == "" and clean_name("one two three four five") == ""


# ------------------------------------------------------------------ picker: new objects, setting, palette
def test_picker_returns_new_objects_setting_and_palette():
    ans = json.dumps({"domain": "generic", "setting": "a concert stage with spotlights and amplifiers, no people",
                      "sky": ["#2a2040", "#5a4080"], "ground": "#30283a",
                      "scenes": [{"scene": 0, "objects": [{"new": "Electric Guitar", "word": 1}, {"key": "sound", "word": 3}]},
                                 {"scene": 1, "objects": [{"new": "electric guitar"}, {"new": "drum kit", "word": 0},
                                                          {"new": "amp"}, {"new": "mic"}, {"new": "piano"}]}]})
    res = pick_objects(FakeLLM(ans), [sc("The guitar sounds loud tonight", 0), sc("Drums keep the beat", 1)], "rock music")
    assert res.new[0] == [("electric guitar", 1)]
    assert res.picks[0] == [("sound", 3)]
    from modules.ai.object_picker import MAX_NEW
    assert len(res.info["new_objects"]) == min(5, MAX_NEW)               # 5 names asked, at most MAX_NEW per video
    assert "people" not in res.setting and res.setting.startswith("a concert stage")
    assert res.palette == ((42, 32, 64), (90, 64, 128), (48, 40, 58))


def test_setting_and_palette_cleaning():
    assert clean_setting("a beach") == ""                                # fewer than 3 words
    assert clean_setting("ruộng lúa bậc thang") == ""                    # not English
    assert clean_setting("a quiet library with tall shelves and a crowd of people") == "a quiet library with tall shelves and a of"
    assert clean_palette(["#fff", "#eee"], "#999") is not None
    assert clean_palette(["red", "#eee"], "#999") is None and clean_palette("#fff", "#999") is None


def test_catalog_hides_ai_designed_objects():
    G.register(G.make_glyph("hidden cup", CUP))
    assert all(not c["key"].startswith("x_") for c in catalog())


# ------------------------------------------------------------------ engine + backgrounds
def test_engine_uses_designed_objects_as_in_domain_and_filler():
    key = G.register(G.make_glyph("telescope", CUP, "swing"))
    prof = analyse_topic("Why do astronomers love telescopes?", ["Telescopes collect faint light."])
    ch = select_objects("Telescopes collect faint light.", "", prof, 0, "cause_effect", [], hints=[(key, 0)])
    assert ch[0].key == key
    from dataclasses import replace
    prof2 = replace(prof, concepts=(key,) + prof.concepts)
    comp = compose_topic_scenes([sc("Nothing listed here at all.", 0), sc("Still nothing listed.", 1)], prof2, ST,
                                picks={0: [(key, 1)]})
    assert key in comp[0].objects
    assert comp[0].build_layers(5.0, 4.0, ST)


def test_palette_changes_the_code_drawn_background():
    pal = ((40, 30, 70), (90, 60, 120), (50, 40, 60))
    a = draw_backdrop("generic", ST, "general", 1, 0, 2, (80, 120, 220))
    b = draw_backdrop("generic", ST, "general", 1, 0, 2, (80, 120, 220), palette=pal)
    assert a.getpixel((640, 200)) != b.getpixel((640, 200))
    assert b.getpixel((640, GROUND_Y + 30)) == pal[2]


class FakeImages:
    name, online = "fake-img", True

    def __init__(self, fail_setting=False):
        self.prompts, self.fail_setting = [], fail_setting

    def fetch(self, key, prompt, size, seed):
        self.prompts.append(prompt)
        if self.fail_setting and "race track" in prompt:
            raise AIError("filtered")
        import io
        buf = io.BytesIO()
        Image.new("RGB", (512, 288), (100, 150, 200)).save(buf, "PNG")
        return buf.getvalue()


def test_backdrop_uses_the_topic_setting_then_falls_back(tmp_path):
    p = FakeImages()
    svc = BackdropService(p, tmp_path)
    assert svc.get("transport", "a race track with grandstands") is not None
    assert p.prompts[-1].startswith("a race track with grandstands")
    assert backdrop_prompt("transport", "") .startswith("an empty open highway")
    p2 = FakeImages(fail_setting=True)
    svc2 = BackdropService(p2, tmp_path / "b")
    assert svc2.get("transport", "a race track with grandstands") is not None     # domain picture instead
    assert "highway" in p2.prompts[-1]


# ------------------------------------------------------------------ wiring: make_video (dry run, silent voice)
class RouterLLM:
    """Answers the picker and the designer; anything else (the AI director) gets an empty answer."""
    name = "fake-router"

    def __init__(self):
        self.seen = []

    def complete(self, system, user):
        if system.startswith("You choose the pictures"):
            self.seen.append("picker")
            return json.dumps({"domain": "generic", "setting": "a cosy music shop with wooden shelves and soft lamps",
                               "sky": ["#f6e3c8", "#fff6ea"], "ground": "#b98a6a",
                               "scenes": [{"scene": i, "objects": [{"new": "electric guitar", "word": 0}]} for i in range(30)]})
        if system.startswith("You are an illustrator"):
            self.seen.append("designer")
            return json.dumps({"designs": [{"name": "electric guitar", "motion": "swing", "svg": CUP}]})
        self.seen.append("other")
        return "{}"


def test_make_video_designs_new_objects_and_shows_them(tmp_path):
    from modules.pipeline.sample_claims import get_sample_claims
    from modules.video.make_video import make_video
    from modules.video.voice import make_engine
    from modules.voice_library.library import builtin_library
    voice = builtin_library().default("en")
    engine = make_engine("silent", voice, 1.0, False, voice.planning_wpm(1.0))
    llm = RouterLLM()
    res = make_video("Make a 90-second animated video about why people love electric guitars", get_sample_claims("sleep"),
                     "unused.mp4", engine=engine, voice=voice, render=False, director=llm, glyph_cache=tmp_path)
    assert res.ok, res.error
    assert "designer" in llm.seen and llm.seen.count("designer") == 1
    rep = res.report
    assert rep["object_picker"]["designer"]["designed"] == ["electric guitar"]
    scenes = rep["visual_engine"]["scenes"]
    assert sum("x_electric_guitar" in s["objects"] for s in scenes) >= len(scenes) // 2
    assert list(tmp_path.glob("*electric_guitar.json"))
