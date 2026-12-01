"""Edge voice -> Google voice fallback (voice.FallbackEngine, voice.GTTSEngine). Fakes only: no network."""
import wave
from pathlib import Path

import pytest

from modules.providers import edge_tts_provider as edge
from modules.video import voice as V
from modules.video.voice import FallbackEngine, GTTSEngine, SilentEngine, VoiceError, VoiceRecorder


class Flaky:
    """An 'Edge' engine that works `ok_calls` times, then sends no audio."""
    normalised = True
    name = "edge-fake"

    def __init__(self, ok_calls=0):
        self.ok_calls, self.calls = ok_calls, 0
        self.inner = SilentEngine()

    def synthesize(self, text, dest_stem):
        self.calls += 1
        if self.calls > self.ok_calls:
            raise edge.TTSUnavailable("voice 'Hoài My': TTS request failed (NoAudioReceived: No audio was received.) "
                                      "If other voices work, choose another voice.")
        return self.inner.synthesize(text, dest_stem)


class Backup(SilentEngine):
    def __init__(self, fail=False):
        super().__init__(wpm=160)
        self.name, self.fail, self.calls = "gtts-fake", fail, 0

    def synthesize(self, text, dest_stem):
        self.calls += 1
        if self.fail:
            raise VoiceError("Google voice (gTTS) failed: offline")
        return super().synthesize(text, dest_stem.with_name(dest_stem.name + "_g"))


def test_no_audio_switches_to_the_fallback_for_good(tmp_path):
    p, b = Flaky(ok_calls=0), Backup()
    eng = FallbackEngine(p, b)
    rec = VoiceRecorder(eng, tmp_path)
    assert rec(("Một con quạ biết dùng que lấy thức ăn.",)) > 0
    assert rec(("Câu thứ hai.",)) > 0
    assert p.calls == 1 and b.calls == 2                       # sticky: Edge is not asked again
    assert eng.switched and eng.name == "edge-fake"
    assert "whole narration" in eng.note and "If other voices work" not in eng.reason


def test_switch_in_the_middle_is_reported(tmp_path):
    eng = FallbackEngine(Flaky(ok_calls=2), Backup())
    rec = VoiceRecorder(eng, tmp_path)
    for t in ("Một.", "Hai.", "Ba."):
        rec((t,))
    assert eng.primary_ok == 2 and "part 3" in eng.note


def test_edge_working_means_no_note(tmp_path):
    eng = FallbackEngine(Flaky(ok_calls=99), Backup())
    VoiceRecorder(eng, tmp_path)(("Xin chào các bạn.",))
    assert not eng.switched and eng.note == ""


def test_both_failing_gives_one_clear_error(tmp_path):
    eng = FallbackEngine(Flaky(), Backup(fail=True))
    with pytest.raises(edge.TTSUnavailable, match="fallback Google voice failed too"):
        VoiceRecorder(eng, tmp_path)(("Xin chào.",))


def test_make_engine_wraps_edge_with_the_fallback(monkeypatch):
    from modules.voice_library.library import builtin_library
    pytest.importorskip("gtts")
    monkeypatch.setattr(edge, "is_available", lambda: True)
    voice = builtin_library().default("vi")
    eng = V.make_engine("edge", voice, 1.0, allow_online=True)
    assert isinstance(eng, FallbackEngine) and isinstance(eng.fallback, GTTSEngine)
    assert eng.fallback.language == "vi" and eng.name.startswith("edge-")
    monkeypatch.setattr(V, "EDGE_FALLBACK", False)
    assert isinstance(V.make_engine("edge", voice, 1.0, allow_online=True), V.EdgeEngine)


def test_gtts_engine_converts_to_the_normalised_wav(tmp_path, monkeypatch):
    gtts = pytest.importorskip("gtts")
    try:
        V.find_ffmpeg()
    except V.FFmpegMissing:
        pytest.skip("no ffmpeg")

    class FakeGTTS:
        def __init__(self, text, lang):
            assert lang == "vi" and text

        def save(self, path):                                   # a wav saved as .mp3: FFmpeg reads it by content
            V.write_silence(Path(path), 1.2)

    monkeypatch.setattr(gtts, "gTTS", FakeGTTS)
    eng = GTTSEngine("vi", speed=1.0)
    out = eng.synthesize("Xin chào​ các bạn", tmp_path / "x")
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, V.SAMPLE_RATE)
        assert w.getnframes() / w.getframerate() == pytest.approx(1.2 / GTTSEngine.GTTS_TEMPO, abs=0.08)


def test_make_video_finishes_and_reports_the_google_voice():
    from modules.pipeline.sample_claims import get_sample_claims
    from modules.video.make_video import make_video
    from modules.voice_library.library import builtin_library
    eng = FallbackEngine(Flaky(ok_calls=0), Backup())
    res = make_video("Make a 90-second animated video about sleep", get_sample_claims("sleep"), "unused.mp4", engine=eng,
                     voice=builtin_library().default("en"), render=False)
    assert res.ok, res.error
    assert res.report["voice_fallback"]["used"] and any("Google voice" in n for n in res.report["notes"])
