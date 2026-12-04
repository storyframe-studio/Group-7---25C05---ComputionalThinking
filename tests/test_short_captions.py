"""Short captions: 1-3 words at a time burned into the picture; the .srt cues stay as before."""
import numpy as np
import pytest

from modules.video.composer import Style
from modules.video.subtitles import Cue, cue_band, short_cues
from ui import runner, storage

TEXT = "Sailors carried oil, because a thin film calms breaking waves. Why?"


def test_short_cues_keep_every_word_and_the_timing():
    out = short_cues([Cue(TEXT, 2.0, 8.0)])
    assert " ".join(c.text for c in out) == TEXT
    assert all(1 <= len(c.text.split()) <= 3 for c in out)
    assert out[0].start_s == 2.0 and out[-1].end_s == 8.0
    assert all(a.end_s == b.start_s and a.start_s < a.end_s for a, b in zip(out, out[1:]))


def test_short_cues_break_at_punctuation():
    assert [c.text for c in short_cues([Cue("Stop, look at me. Go", 0, 1)])] == ["Stop,", "look at me.", "Go"]


def test_short_band_has_no_dark_box():
    _, full = cue_band("calms the waves")
    _, short = cue_band("calms the waves", short=True)
    assert short.shape == full.shape == (Style().sub_h, Style().size[0], 1)
    assert short[0, 0, 0] == 0 and full[0, 0, 0] > 0 and np.any(short == 1)


def test_short_mode_reaches_the_renderer_without_a_second_track(monkeypatch, tmp_path):
    seen = {}

    def fake_make_video(*args, **kw):
        seen.update({k: kw[k] for k in ("burn_subtitles", "soft_subtitles", "short_captions")})
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "make_video", fake_make_video)
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    p = runner.GenParams(topic="Why do we need sleep", instructions="", reference="", source="demo", pack="sleep",
                         fmt="INFOGRAPHIC", t_target=90, budget=None, voice_id="en-jenny", speed=1.0,
                         engine_kind="silent", allow_online=False, subtitles="short", topic_aware=True, language="en")
    with pytest.raises(RuntimeError, match="stop here"):
        runner.generate(p)
    assert seen == {"burn_subtitles": True, "soft_subtitles": False, "short_captions": True}
