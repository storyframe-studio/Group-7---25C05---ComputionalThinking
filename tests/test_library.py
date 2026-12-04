"""Ready-made OpenMoji pictures (visual_engine/library.py)."""
import json

import pytest

from modules.ai.object_designer import design_objects
from modules.visual_engine import glyphs as G, library
from modules.visual_engine.objects import OBJECTS
from modules.visual_engine.topic import analyse_topic


@pytest.mark.parametrize("name,key", [("map", "x_om_world_map"), ("Bow", "x_om_bow_and_arrow"), ("dragons", "x_om_dragon"),
                                      ("old telescope", "x_om_telescope"), ("workshop", "x_om_factory")])
def test_find_by_name_alias_plural_and_head_noun(name, key):
    assert library.find(name) == key and key in OBJECTS
    assert OBJECTS[key].motion.startswith("OpenMoji")


@pytest.mark.parametrize("name", ["", "blue green algae", "steering wheel", "river bank"])
def test_find_gives_none_rather_than_a_wrong_picture(name):
    assert library.find(name) is None


def test_every_listed_picture_loads():
    index = json.loads((library.FOLDER / "index.json").read_text(encoding="utf-8"))
    assert len(index) > 300
    for code, e in index.items():
        svg = (library.FOLDER / f"{code}.svg").read_text(encoding="utf-8")
        assert e["motion"] in G.MOTIONS
        G.make_glyph(e["names"][0], svg, e["motion"], outline=False)
    names = [n for e in index.values() for n in e["names"]]
    assert len(names) == len(set(names))


def test_designer_uses_the_library_and_leaves_unknown_names_out():
    res = design_objects(None, ["dragon", "theremin"])
    assert res.keys == {"dragon": "x_om_dragon"} and res.info["library"] == ["dragon"]
    assert "theremin" in res.info["notes"][0]


def test_prehistory_is_not_money():
    assert "coin" not in analyse_topic("Thời tiền sử ở Việt Nam", ["Người tiền sử sống trong hang."]).concepts


@pytest.mark.parametrize("name,key", [("engine", "x_om_gear"), ("armchair", "x_om_couch_and_lamp"),
                                      ("crowd", "x_om_busts_in_silhouette")])
def test_added_aliases(name, key):
    assert library.find(name) in (key, "x_om_" + name)


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("text", ["car factory x y z", "think about it now please"])
def test_the_camera_zoom_never_cuts_the_stage_content(index, text):
    from core.models import Scene
    from modules.video.composer import Style
    from modules.visual_engine.engine import compose_topic_scenes
    st = Style()
    scenes = [Scene(scene_id=i, narration=text, explain_pattern="example", importance=0.6, facet="general")
              for i in range(6)]
    comp = compose_topic_scenes(scenes, analyse_topic("cars", ["a car"]), st)[index]
    x0, x1 = comp.region(st)
    fx = st.size[0] - 300 if comp.mirror else 300
    for t in (0.0, 2.0, 4.0, 6.0):
        left, _, right, _ = comp.camera_plan(index, st).box(t, 6.0, (0, 80, 1280, 600))
        assert left <= min(x0, fx - 100) + 0.5 and right >= max(x1, fx + 100) - 0.5
