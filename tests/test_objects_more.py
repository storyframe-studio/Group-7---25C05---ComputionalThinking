"""v2 objects, the wider lexicon and the AI object picker (unusual topics get meaningful pictures)."""
import json

import pytest

from core.models import Scene
from modules.ai.net import AIError
from modules.ai.object_picker import pick_objects
from modules.video.animation import GROUND_Y
from modules.video.composer import Style
from modules.visual_engine.engine import compose_topic_scenes, select_objects
from modules.visual_engine.objects import OBJECTS, Ctx
from modules.visual_engine.objects_more import MORE
from modules.visual_engine.topic import analyse_topic, find_concepts, trend_of

ST = Style()
CAR_CLAIMS = ["Tiếng động cơ gầm lên, thân xe bóng loáng lướt qua.",
              "Động cơ phát ra âm thanh trầm vang, còn chiếc xe tăng tốc nhanh.",
              "Với nhiều người, siêu xe còn tượng trưng cho sự giàu có."]


def sc(narr, sid=1):
    return Scene(scene_id=sid, narration=narr, explain_pattern="cause_effect", importance=0.6, facet="general")


class FakeLLM:
    name = "fake"

    def __init__(self, answer):
        self.answer = answer

    def complete(self, system, user):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_every_new_object_is_registered_and_has_keywords():
    from modules.visual_engine.topic import CONCEPTS
    for key in MORE:
        assert key in OBJECTS and key in CONCEPTS and len(CONCEPTS[key][1]) >= 5


def test_supercar_topic_is_transport_with_cars_not_money():
    prof = analyse_topic("Vì sao nhiều người thích siêu xe?", CAR_CLAIMS)
    assert prof.domain == "transport" and "sport" in prof.tags and prof.concepts[0] == "car"
    comp = compose_topic_scenes([sc(t, i) for i, t in enumerate(CAR_CLAIMS)], prof, ST)
    shown = {k for s in comp.values() for k in s.objects}
    assert "car" in shown and not shown & {"coin", "bank", "basket", "tag", "bars_up"}


def test_speed_up_is_not_a_rising_trend_and_bicycle_is_not_a_car():
    assert trend_of("chiếc xe tăng tốc nhanh") == 0
    keys = [k for k, _ in find_concepts("chiếc xe tăng tốc nhanh")]
    assert "gauge" in keys and "bars_up" not in keys
    assert "car" not in [k for k, _ in find_concepts("Tôi đi xe đạp tới trường")]


def test_exact_keywords_do_not_match_longer_words():
    assert "car" not in [k for k, _ in find_concepts("My career in caring")]
    assert "car" in [k for k, _ in find_concepts("Cars are fast")]


def test_sport_variant_reaches_the_car():
    prof = analyse_topic("siêu xe", CAR_CLAIMS)
    comp = compose_topic_scenes([sc("Thân xe thấp và lớp sơn đỏ.", 1)], prof, ST)
    comp[1].build_layers(6.0, 5.0, ST)
    assert comp[1].tags == ("sport",)


def test_car_drives_in_and_stops_wheels_turn():
    c = Ctx(x=640, gy=GROUND_Y, u0=0.1, accent=(10, 10, 10), accent2=(20, 20, 20), variant="sport")
    layers = {l.name: l for l in OBJECTS["car"].build(c)}
    car = layers["car"]
    assert car.x(0.5) - car.x(0.1) > 200 and car.x(0.9) == pytest.approx(car.x(0.6))
    assert layers["wheel0"].rot(0.5) != layers["wheel0"].rot(0.1)


def test_hints_add_objects_the_keywords_miss():
    prof = analyse_topic("coffee", ["A strange topic."])
    ch = [c.key for c in select_objects("Nothing listed here at all.", "", prof, 0, "cause_effect", [], hints=[("food", 2), ("gear", None)])]
    assert {"food", "gear"} <= set(ch)


def test_picker_keeps_valid_objects_and_drops_bad_ones():
    scenes = [sc("The espresso machine heats water", 1), sc("Then you drink it", 2)]
    ans = json.dumps({"domain": "tech", "scenes": [
        {"scene": 1, "objects": [{"key": "gear", "word": 2}, {"key": "unicorn", "word": 0}, {"key": "food", "word": 99}]},
        {"scene": 2, "objects": [{"key": "car", "word": 0}, {"key": "plane", "word": 1}]},
        {"scene": 7, "objects": [{"key": "gem", "word": 0}]}]})
    res = pick_objects(FakeLLM(ans), scenes, "coffee")
    assert res.domain == "tech"
    assert res.picks[1] == [("gear", 2), ("food", None)]
    assert res.picks[2] == [("car", 0)]                                   # one wide object only
    assert 7 not in res.picks and any("unicorn" in r for r in res.info["rejected"])


def test_picker_never_raises():
    res = pick_objects(FakeLLM(AIError("down")), [sc("x", 1)])
    assert res.picks == {} and res.info["notes"]
    res = pick_objects(FakeLLM("not json"), [sc("x", 1)])
    assert res.picks == {}


@pytest.mark.parametrize("key", sorted(MORE))
def test_new_objects_are_invisible_before_they_appear(key):
    c = Ctx(x=640, gy=GROUND_Y, u0=0.5, accent=(200, 0, 0), accent2=(0, 0, 200), partners=(900.0,))
    for layer in OBJECTS[key].build(c):
        assert min(layer.alpha(0.3), layer.scale(0.3), layer.sy(0.3)) <= 0.01, f"{key}.{layer.name} shows before u0"
