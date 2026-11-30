"""AI backgrounds behind the code-drawn figure (modules/ai/backdrops.py + kits.ai_backdrop + wiring). A fake provider: no network."""
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from modules.ai.backdrops import BACKDROP_SCENES, BackdropService, backdrop_prompt
from modules.ai.net import AIError
from modules.video.animation import GROUND_Y
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, compose_topic_scenes
from modules.visual_engine.kits import SUB_TOP, ai_backdrop, backdrop_variant, draw_backdrop

ST = Style()


def picture(w=1024, h=1024) -> Image.Image:
    img = Image.new("RGB", (w, h), (120, 170, 220))
    d = ImageDraw.Draw(img)
    d.rectangle((0, int(h * 0.7), w, h), fill=(110, 160, 90))
    for i in range(8):                                                   # a skyline that is NOT symmetric
        d.rectangle((40 + i * 110, int(h * 0.7) - 60 - 30 * i, 120 + i * 110, int(h * 0.7)), fill=(90 + 15 * i, 90, 110))
    return img


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class FakeProvider:
    name, online = "fake-image", True

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def fetch(self, key, prompt, size, seed):
        self.calls.append((key, prompt))
        if self.fail:
            raise AIError("offline", True)
        return png(picture())


# ------------------------------------------------------------------ prompts and the service
def test_prompts_are_people_free_and_fixed_per_domain():
    for dom in BACKDROP_SCENES:
        p = backdrop_prompt(dom)
        assert "no people" in p and "no text" in p and p == backdrop_prompt(dom)
    assert backdrop_prompt("unknown") == backdrop_prompt("generic")


def test_one_request_per_domain_then_disk_cache_for_later_videos(tmp_path):
    prov = FakeProvider()
    a = BackdropService(prov, tmp_path)
    assert a.get("economy") is not None and a.get("economy") is not None
    assert len(prov.calls) == 1                                         # same video: asked once
    b = BackdropService(prov, tmp_path)                                  # a later video
    assert b.get("economy") is not None and len(prov.calls) == 1 and b.used["economy"] == "cache"
    b.get("sleep")
    assert len(prov.calls) == 2                                          # another topic: one new picture


def test_failures_never_raise_and_trip_the_breaker(tmp_path):
    prov = FakeProvider(fail=True)
    svc = BackdropService(prov, tmp_path)
    assert svc.get("economy") is None and svc.get("economy") is None and len(prov.calls) == 1
    assert svc.get("sleep") is None and svc.get("nature") is None
    assert len(prov.calls) == 2 and any("twice" in e for e in svc.errors)


# ------------------------------------------------------------------ compositing
def test_ai_backdrop_varies_by_input_but_is_deterministic():
    art = picture()
    a, _ = ai_backdrop(art, ST, (200, 80, 60), 0)
    b, _ = ai_backdrop(art, ST, (200, 80, 60), 0)
    c, _ = ai_backdrop(art, ST, (200, 80, 60), 5)
    assert a.size == ST.size and np.array_equal(np.asarray(a), np.asarray(b))
    assert np.abs(np.asarray(a, int) - np.asarray(c, int)).mean() > 3          # another input: another framing
    assert backdrop_variant("Inflation and savings") == backdrop_variant("  inflation  AND savings ")


def test_backdrop_with_art_keeps_ground_header_and_subtitle_band():
    art = picture()
    plain = np.asarray(draw_backdrop("economy", ST, "household", 1, 0, 6, (0, 140, 180)))
    with_art = np.asarray(draw_backdrop("economy", ST, "household", 1, 0, 6, (0, 140, 180), art=art, variant=3))
    assert with_art.shape == (720, 1280, 3)
    assert np.array_equal(with_art[SUB_TOP:], plain[SUB_TOP:])                  # subtitle band untouched
    assert np.abs(with_art[200:GROUND_Y - 10].astype(int) - plain[200:GROUND_Y - 10]).mean() > 10   # the sky really changed
    assert np.array_equal(with_art[:8, :100], plain[:8, :100])                 # the progress bar of the header is still drawn


def test_engine_scenes_use_the_backdrop_and_still_render():
    prof = analyse_topic("inflation", ["Savers lose money when inflation is higher than the interest rate of the bank."])
    from core.models import Scene
    scenes = [Scene(scene_id=i + 1, claim_ids=[f"C{i}"], narration="Savers lose money when inflation is higher than the interest rate.",
                    facet="household", layout="cutout", explain_pattern="cause_effect") for i in range(2)]
    art = picture()
    with_art = compose_topic_scenes(scenes, prof, ST, backdrop=art, variant=4)
    plain = compose_topic_scenes(scenes, prof, ST)
    a, b = with_art[1].base, plain[1].base
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    frame = with_art[1].make_renderer(6.0, 5.5, 0, ST).frame(3.0)
    assert frame.shape == (720, 1280, 3)
