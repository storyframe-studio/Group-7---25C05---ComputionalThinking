"""Auto duration, background fallback and the automatic AI settings of ANIMATION. No network: silent / fake engines."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from modules.ai.images import FallbackImage, make_image_provider
from modules.ai.net import AIError
from modules.pipeline.sample_claims import get_sample_claims
from modules.video.make_video import make_video
from modules.video.voice import SilentEngine
from modules.voice_library.library import builtin_library
from ui.duration import estimate_seconds, requested_seconds

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.parametrize("topic, seconds, clamped", [
    ("Tạo video về giấc ngủ dài 80 giây", 80, False),
    ("Make a 100 second video about inflation", 100, False),
    ("Tạo video 30 giây về lạm phát", 60, True),
    ("Tạo video về lạm phát dài 3 phút", 120, True),
    ("Vì sao giá cả tăng?", None, False),
    ("Tạo video 60 về hành trình chinh phục thế giới công nghệ của Apple", 60, False),      # unit left out
    ("Make a video 90 about why we sleep", 90, False),
    ("Video 45 về giấc ngủ", 60, True),
    ("Tạo video 360 về Apple", None, False),                  # not a plausible length
    ("Tạo video 100 sự thật về mèo", None, False),            # a count, not a length
    ("Tạo video về iPhone 15", None, False),
])
def test_requested_seconds(topic, seconds, clamped):
    got, was_clamped, _ = requested_seconds(topic)
    assert (got, was_clamped) == (seconds, clamped)


def test_estimate_follows_the_word_count_within_60_120():
    assert estimate_seconds(["word " * 220], 165.0) == 80
    assert estimate_seconds(["word " * 20], 165.0) == 60
    assert estimate_seconds(["word " * 900], 165.0) == 120
    assert estimate_seconds([], 165.0) == 90


@pytest.mark.parametrize("true_wpm", [140.0, 230.0])
def test_auto_duration_follows_the_measured_voice_and_keeps_the_script(true_wpm, tmp_path):
    claims = get_sample_claims("sleep")
    spoken = sum(len(c.text.split()) for c in claims) * 60.0 / true_wpm + 0.3 * len(claims)
    res = make_video("Why do we sleep?", claims, tmp_path / "v.mp4", engine=SilentEngine(wpm=true_wpm),
                     voice=builtin_library().default("en"), render=False, auto_duration=True)
    assert res.ok, res.error
    expected = min(120.0, max(60.0, spoken))
    assert res.pipeline.timeline.t_target == pytest.approx(expected, rel=0.03)
    if 60 <= spoken <= 120:
        assert len(res.pipeline.selection.claims) == len(claims)


class _Fake:
    online = True

    def __init__(self, name, answer):
        self.name, self.answer, self.calls = name, answer, 0

    def fetch(self, key, prompt, size, seed):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_fallback_uses_the_second_provider_and_stops_asking_a_failed_first_one():
    first, second = _Fake("cloudflare-image", AIError("429 quota")), _Fake("pollinations-image", b"img")
    chain = FallbackImage([first, second])
    assert chain.fetch("k", "p", (8, 8), 1) == b"img" and chain.fetch("k", "p", (8, 8), 1) == b"img"
    assert first.calls == 1 and chain.last == "pollinations-image"


def test_fallback_raises_when_every_provider_fails():
    chain = FallbackImage([_Fake("a", AIError("x")), _Fake("b", AIError("y"))])
    for _ in range(2):
        with pytest.raises(AIError):
            chain.fetch("k", "p", (8, 8), 1)


def test_auto_backdrop_without_cloudflare_keys_is_pollinations_only(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert [p.name for p in make_image_provider("auto").providers] == ["pollinations-image"]


def _step4(fmt, topic="Why do we sleep?"):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.session_state["topic"] = topic
    at.session_state["source"] = "demo"
    at.session_state["fmt"] = fmt
    at.session_state["engine"] = "silent"
    at.session_state["step"] = 4
    at.run()
    assert not at.exception
    return at


def _labels(at):
    return [w.label for kind in (at.radio, at.toggle, at.checkbox, at.slider) for w in kind]


def test_animation_hides_the_ai_choices_and_requires_consent():
    labels = _labels(_step4("ANIMATION"))
    for gone in ("Duration (seconds)", "AI reads my input", "AI director (stick figure gestures + objects)",
                 "AI background (stick figure scenes)", "AI picture of each claim", "Topic-aware visuals",
                 "Use AI (recommended)"):
        assert gone not in labels
    assert any(x.startswith("I agree") for x in labels)


def test_animation_starts_with_automatic_ai_and_keeps_the_infographic_choice(monkeypatch):
    from ui import runner                      # only the job is checked: no real (online) generation
    jobs = []
    monkeypatch.setattr(runner, "generate", lambda job, **k: jobs.append(job) or runner.Outcome(False, error="stub"))
    at = _step4("ANIMATION", "Tạo video về giấc ngủ dài 80 giây")
    at.checkbox(key="w_ai_online").check().run()
    at.button(key="create_video").click().run()
    job = jobs[0]
    assert (job.ai_read, job.ai_director, job.ai_backdrop, job.ai_image, job.topic_aware) == ("auto", "auto", "auto", "off", True)
    assert (job.t_target, job.auto_duration) == (80, False)
    assert at.session_state["ai_read"] == "off"


def test_infographic_keeps_its_ai_switch_and_has_no_duration_slider():
    labels = _labels(_step4("INFOGRAPHIC"))
    assert "Use AI (recommended)" in labels and "Duration (seconds)" not in labels
