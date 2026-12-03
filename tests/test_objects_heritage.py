"""History / landscape objects: fixed drawings replace the weak AI designs."""
import json

import pytest

from modules.ai.object_designer import BUILTIN, design_objects
from modules.video.animation import GROUND_Y
from modules.visual_engine.objects import OBJECTS, Ctx
from modules.visual_engine.objects_heritage import HERITAGE
from modules.visual_engine.topic import CONCEPTS, find_concepts


@pytest.mark.parametrize("key", sorted(HERITAGE))
def test_registered_drawable_and_hidden_before_its_word(key):
    assert key in OBJECTS and len(CONCEPTS[key][1]) >= 5 and key in BUILTIN
    layers = OBJECTS[key].build(Ctx(x=640, gy=GROUND_Y, u0=0.5, accent=(200, 0, 0), accent2=(0, 0, 200)))
    assert layers and all(l.sprite.getbbox() for l in layers)
    for layer in layers:
        assert min(layer.alpha(0.3), layer.scale(0.3), layer.sy(0.3)) <= 0.01, layer.name


@pytest.mark.parametrize("text,key", [("Những ngọn núi xanh ngắt", "mountain"), ("mang theo lửa trại", "fire"),
                                      ("xây dựng các kênh rạch", "river"), ("người thợ đang rèn kiếm", "sword"),
                                      ("bày bán đồ gốm", "pottery"), ("đền thờ và tháp chuông", "temple"),
                                      ("được khắc trên đá", "stele"), ("tiếng trống đồng", "drum")])
def test_vietnamese_keywords(text, key):
    assert key in [k for k, _ in find_concepts(text)]


@pytest.mark.parametrize("text", ["Chúng ta tìm kiếm câu trả lời", "Công ty đền bù thiệt hại", "Căn phòng còn trống",
                                  "Tên lửa bay lên"])
def test_ambiguous_syllables_do_not_match(text):
    assert not {k for k, _ in find_concepts(text)} & set(HERITAGE)


def test_designer_uses_the_fixed_drawing_without_calling_the_ai():
    class Never:
        name = "never"

        def complete(self, system, user):
            raise AssertionError("must not be called")
    res = design_objects(Never(), ["mountain", "Water", "bell tower"])
    assert res.keys == {"mountain": "mountain", "water": "river", "bell tower": "temple"}
    assert res.info["builtin"] == ["mountain", "water", "bell tower"] and not res.info["notes"]
    json.dumps(res.info)
