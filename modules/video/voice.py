"""Voice-over for the video: speech engines, a recorder that plugs into `run_pipeline(tts=...)`.

`run_pipeline` accepts any callable `tts(sentences) -> seconds`. `VoiceRecorder` is such a callable
that really synthesises the scene narration, caches the audio and returns its REAL duration, so the
Timeline Assembler works on measured audio instead of the simulated MockTTS.

Engines (all write or produce a speech file for a text):
  SilentEngine   no sound, duration from a words-per-minute rule. Offline, deterministic: for tests
                 and for checking the video without audio.
  Pyttsx3Engine  the operating system voice (SAPI5 on Windows). Offline: the text never leaves the PC.
                 Vietnamese works only if a Vietnamese system voice is installed.
  EdgeEngine     Microsoft Edge neural voices via the `edge-tts` package (the voice library's voices).
                 ONLINE: the narration text is sent to a Microsoft service, so it must be switched on
                 explicitly (see make_video `allow_online`).
  GTTSEngine     Google Translate voice via `gTTS` (ONLINE). Only the fallback of an Edge voice
                 (FallbackEngine): when Microsoft sends no audio, the video is still made, with a note.

NOT verified against the live services while this was written (no network in the build environment).
Unit tests cover the recorder with SilentEngine and a fake engine.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional, Protocol, Sequence

import numpy as np

from modules.providers import edge_tts_provider as edge
from modules.voice_library.library import VoiceProfile

SAMPLE_RATE = 44100
EDGE_FALLBACK = True                     # an Edge voice falls back to the Google voice (gTTS) when Edge gives no audio


class FFmpegMissing(RuntimeError):
    pass


class VoiceError(RuntimeError):
    pass


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise FFmpegMissing("FFmpeg not found. Install it, or run:  pip install imageio-ffmpeg") from None


# ------------------------------------------------------------------ wav helpers (44.1 kHz, mono, 16 bit)
def write_silence(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.zeros(int(round(seconds * SAMPLE_RATE)), np.int16).tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise VoiceError(f"{path} is not 44.1 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.clip(samples, -32768, 32767).astype(np.int16).tobytes())


def run_ffmpeg(args: Sequence[str], ffmpeg: Optional[str] = None) -> None:
    cmd = [ffmpeg or find_ffmpeg(), "-y", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise VoiceError(f"ffmpeg failed: {proc.stderr.strip()[:400]}")


# ------------------------------------------------------------------ engines
class SpeechEngine(Protocol):
    name: str
    normalised: bool            # True: the produced file is already a 44.1 kHz mono 16-bit wav

    def synthesize(self, text: str, dest_stem: Path) -> Path: ...


class SilentEngine:
    """Silence whose length follows words / wpm + a pause (the same rule as MockTTS without noise)."""
    normalised = True

    def __init__(self, wpm: float = 165.0, pause_s: float = 0.3):
        self.wpm, self.pause_s = wpm, pause_s
        self.name = f"silent-{wpm:g}-{pause_s:g}"

    def synthesize(self, text: str, dest_stem: Path) -> Path:
        path = dest_stem.with_suffix(".wav")
        write_silence(path, len(text.split()) * 60.0 / self.wpm + self.pause_s)
        return path


class Pyttsx3Engine:
    """Operating-system voice through `pyttsx3` (offline). `speed` scales the default rate.

    Every text is spoken by a SEPARATE short-lived process (system_tts_worker.py) with a timeout, because
    pyttsx3 hangs when it is used from Streamlit's script thread or reused after an interrupted rerun.
    On Windows, if pyttsx3 fails, the built-in System.Speech (PowerShell) is tried before giving up."""
    normalised = False
    TIMEOUT_S = 60.0

    def __init__(self, speed: float = 1.0, voice_hint: Optional[str] = None):
        import importlib.util
        if importlib.util.find_spec("pyttsx3") is None and sys.platform != "win32":
            raise VoiceError("pyttsx3 is not installed: pip install pyttsx3")
        self.speed, self.voice_hint = speed, voice_hint
        self.name = f"pyttsx3-{speed:g}-{voice_hint or 'default'}"

    def _run_pyttsx3(self, text: str, path: Path) -> Optional[str]:
        """None when the wav was written, else a short reason."""
        worker = Path(__file__).with_name("system_tts_worker.py")
        req = json.dumps({"text": text, "path": str(path), "speed": self.speed, "voice_hint": self.voice_hint})
        try:
            proc = subprocess.run([sys.executable, str(worker)], input=req.encode("utf-8"), capture_output=True,
                                  timeout=self.TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return f"pyttsx3 did not finish within {self.TIMEOUT_S:g} s"
        if proc.returncode != 0:
            return "pyttsx3: " + (proc.stderr.decode("utf-8", "replace").strip()[-300:] or f"exit code {proc.returncode}")
        return None if path.exists() and path.stat().st_size > 0 else "pyttsx3 produced an empty file"

    def _run_powershell(self, text: str, path: Path) -> Optional[str]:
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            return "PowerShell not found"
        rate = max(-10, min(10, int(round((self.speed - 1.0) * 8))))
        script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.Rate = {rate}; $s.SetOutputToWaveFile($env:TTS_OUT); $s.Speak($env:TTS_TEXT); $s.Dispose()")
        env = {**os.environ, "TTS_OUT": str(path), "TTS_TEXT": text}
        try:
            proc = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                                  timeout=self.TIMEOUT_S, env=env)
        except subprocess.TimeoutExpired:
            return f"System.Speech did not finish within {self.TIMEOUT_S:g} s"
        if proc.returncode != 0:
            return "System.Speech: " + (proc.stderr.decode("utf-8", "replace").strip()[-300:] or f"exit code {proc.returncode}")
        return None if path.exists() and path.stat().st_size > 0 else "System.Speech produced an empty file"

    def synthesize(self, text: str, dest_stem: Path) -> Path:
        text = text.strip()
        if not text:
            raise VoiceError("there is no text to read aloud")
        path = dest_stem.with_suffix(".sys.wav")
        path.unlink(missing_ok=True)
        reasons = []
        for attempt in (self._run_pyttsx3, self._run_powershell if sys.platform == "win32" else None):
            if attempt is None:
                continue
            why = attempt(text, path)
            if why is None:
                return path
            reasons.append(why)
            path.unlink(missing_ok=True)
        raise VoiceError("the system voice produced no audio (" + "; ".join(reasons) + "). "
                         "Choose 'Edge neural voice' or 'Silent' instead.")


class EdgeEngine:
    """A voice of the voice library through `edge-tts`. ONLINE: sends the narration text."""
    normalised = False

    def __init__(self, voice: VoiceProfile, speed: float = 1.0, pitch_hz: int = 0):
        self.voice, self.speed, self.pitch_hz = voice, speed, int(pitch_hz)
        self.name = f"edge-{voice.engine_voice}-{edge.rate_string(speed)}" + (f"-{edge.pitch_string(pitch_hz)}" if self.pitch_hz else "")

    def synthesize(self, text: str, dest_stem: Path) -> Path:
        edge._require_package()
        text = edge.clean_text(text)
        if not text:
            raise edge.TTSUnavailable("there is no text to read aloud")
        try:
            return edge.save_speech(text, self.voice.engine_voice, dest_stem.with_suffix(".mp3"), self.speed, self.pitch_hz)
        except edge.TTSUnavailable as exc:
            raise edge.TTSUnavailable(f"voice '{self.voice.name}' ({self.voice.engine_voice}): {exc} "
                                      f"If other voices work, choose another voice. "
                                      f"Text sent ({len(text)} characters): {text[:90]!r}") from exc


class GTTSEngine:
    """Google Translate voice through the `gTTS` package (Vietnamese and English). ONLINE: sends the narration text
    to Google. Used only as the FALLBACK of an Edge voice (FallbackEngine): Microsoft's service sometimes answers
    with no audio at all ("NoAudioReceived"), most often from cloud servers such as Streamlit Community Cloud.
    The mp3 is converted to the normalised wav here; `speed` and GTTS_TEMPO are applied with FFmpeg (atempo),
    because gTTS itself only has "normal" and "slow"."""
    normalised = True
    ATTEMPTS = 3
    GTTS_TEMPO = 1.12                  # gTTS reads slower than the Edge voices (assumption, not measured)

    def __init__(self, language: str, speed: float = 1.0, ffmpeg: Optional[str] = None):
        import importlib.util
        if importlib.util.find_spec("gtts") is None:
            raise VoiceError("the 'gTTS' package is not installed: pip install gTTS")
        self.language, self.speed, self._ffmpeg = language, speed, ffmpeg
        self.name = f"gtts-{language}-{speed:g}"

    def synthesize(self, text: str, dest_stem: Path) -> Path:
        import time
        from gtts import gTTS
        text = edge.clean_text(text)
        if not text:
            raise VoiceError("there is no text to read aloud")
        mp3, wav = dest_stem.with_suffix(".gtts.mp3"), dest_stem.with_suffix(".gtts.wav")
        last = None
        for i in range(self.ATTEMPTS):
            try:
                gTTS(text, lang=self.language).save(str(mp3))
                if mp3.exists() and mp3.stat().st_size > 0:
                    break
                last = "empty file"
            except Exception as exc:                 # gTTSError, network errors
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (i + 1))
        else:
            raise VoiceError(f"Google voice (gTTS) failed: {last}")
        tempo = max(0.5, min(2.0, self.speed * self.GTTS_TEMPO))
        run_ffmpeg(["-i", str(mp3), *(["-filter:a", f"atempo={tempo:.4f}"] if abs(tempo - 1) > 1e-3 else []),
                    "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(wav)], self._ffmpeg)
        mp3.unlink(missing_ok=True)
        return wav


class FallbackEngine:
    """An Edge voice that switches to a fallback voice (GTTSEngine) when the Edge service gives no audio, instead of
    stopping the whole video. The switch is STICKY: after the first failure every later text goes straight to the
    fallback (no more waiting for retries). `name` stays the Edge voice's name, so the audio already made with
    Edge keeps matching its measured length (the recorder caches by engine name).
    `note` explains the switch for the report ('' while Edge works)."""

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self.switched = False
        self.primary_ok = 0                      # texts read by the Edge voice before the switch
        self.reason = ""
        self._last = primary

    @property
    def normalised(self) -> bool:
        return self._last.normalised

    @property
    def note(self) -> str:
        if not self.switched:
            return ""
        where = ("for the whole narration" if self.primary_ok == 0 else
                 f"from narration part {self.primary_ok + 1} on (the first {self.primary_ok} kept the Edge voice)")
        return (f"Voice: the Edge voice gave no audio ({self.reason[:160]}), so the Google voice (gTTS, online) "
                f"was used {where}.")

    def synthesize(self, text: str, dest_stem: Path) -> Path:
        if not self.switched:
            try:
                out = self.primary.synthesize(text, dest_stem)
                self._last = self.primary
                self.primary_ok += 1
                return out
            except edge.TTSUnavailable as exc:
                self.switched, self.reason = True, str(exc).split(" If other voices work")[0]
        try:
            out = self.fallback.synthesize(text, dest_stem)
        except VoiceError as exc:
            raise edge.TTSUnavailable(f"{self.reason} The fallback Google voice failed too ({exc}). "
                                      "Check the internet connection of the server, or choose 'Silent'.") from exc
        self._last = self.fallback
        return out


# ------------------------------------------------------------------ recorder
class VoiceRecorder:
    """Callable `tts(sentences) -> seconds` for `run_pipeline`, plus the audio files behind it.

    `tempo` (N3 of the report) makes the narration faster/slower: the returned duration is the raw
    duration divided by tempo and `mix_path` applies the same factor to the audio with FFmpeg."""

    def __init__(self, engine: SpeechEngine, out_dir: Path, ffmpeg: Optional[str] = None):
        self.engine, self.out_dir, self._ffmpeg = engine, Path(out_dir), ffmpeg
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tempo = 1.0
        self.calls = 0                     # real synthesis calls (cache misses)

    @property
    def ffmpeg(self) -> str:
        if self._ffmpeg is None:
            self._ffmpeg = find_ffmpeg()
        return self._ffmpeg

    @staticmethod
    def text_of(sentences: Sequence[str]) -> str:
        return " ".join(sentences)

    def _stem(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.engine.name}|{text}".encode("utf-8")).hexdigest()[:14]
        return self.out_dir / key

    def raw_path(self, sentences: Sequence[str]) -> Path:
        """Normalised wav (44.1 kHz mono) of the narration; synthesised on first use."""
        text = self.text_of(sentences)
        wav = self._stem(text).with_suffix(".norm.wav")
        if wav.exists() and wav.stat().st_size > 0:
            return wav
        produced = self.engine.synthesize(text, self._stem(text))
        self.calls += 1
        if self.engine.normalised:
            produced.replace(wav)
        else:
            run_ffmpeg(["-i", str(produced), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                       self.ffmpeg)
        return wav

    def __call__(self, sentences: tuple[str, ...]) -> float:
        return wav_seconds(self.raw_path(sentences)) / self.tempo

    def mix_path(self, sentences: Sequence[str]) -> Path:
        """The wav to place on the timeline: the raw audio, sped up or down by `tempo`."""
        raw = self.raw_path(sentences)
        if abs(self.tempo - 1.0) < 1e-6:
            return raw
        out = raw.with_name(raw.stem + f".t{self.tempo:.3f}.wav")
        if not out.exists():
            run_ffmpeg(["-i", str(raw), "-filter:a", f"atempo={self.tempo:.4f}", "-ar", str(SAMPLE_RATE),
                        "-ac", "1", "-c:a", "pcm_s16le", str(out)], self.ffmpeg)
        return out


def build_audio_track(entries, recorder: VoiceRecorder, out_wav: Path, total_s: float) -> Path:
    """Place every scene's narration at its start time in one 44.1 kHz mono wav of `total_s` seconds."""
    from modules.voice_segmenter.segmenter import split_sentences
    buf = np.zeros(int(round(total_s * SAMPLE_RATE)) + SAMPLE_RATE, np.float32)
    for e in entries:
        clip = read_wav(recorder.mix_path(tuple(split_sentences(e.narration))))
        a = int(round(e.start_s * SAMPLE_RATE))
        n = min(len(clip), int(round(e.duration_s * SAMPLE_RATE)), len(buf) - a)   # never spill into the next scene
        buf[a:a + n] += clip[:n]
    write_wav(out_wav, buf[: int(round(total_s * SAMPLE_RATE))])
    return out_wav


def make_engine(kind: str, voice: Optional[VoiceProfile] = None, speed: float = 1.0,
                allow_online: bool = False, planning_wpm: float = 165.0, pitch_hz: int = 0) -> SpeechEngine:
    """kind: "silent" | "system" | "edge" | "auto" (system voice when pyttsx3 exists, else silent).

    Privacy (report R7 / AI tool policy): "edge" sends the narration text to an online service, so it
    is refused unless `allow_online` is set explicitly. "auto" never goes online.
    `pitch_hz` (voice casting, modules/voice_library/casting.py) only changes the Edge voices."""
    if kind == "silent":
        return SilentEngine(wpm=planning_wpm)
    if kind == "system":
        return Pyttsx3Engine(speed, voice_hint=voice.name if voice else None)
    if kind == "edge":
        if not allow_online:
            raise VoiceError("the 'edge' voice sends the narration text to an online service: "
                             "pass allow_online=True (CLI: --allow-online) to confirm")
        if voice is None:
            raise VoiceError("the 'edge' engine needs a voice from the voice library")
        if not edge.is_available():
            raise edge.TTSUnavailable("the 'edge-tts' package is not installed: pip install edge-tts")
        primary = EdgeEngine(voice, speed, pitch_hz)
        if not EDGE_FALLBACK:
            return primary
        try:                                         # Microsoft may send no audio (cloud servers): Google voice instead
            return FallbackEngine(primary, GTTSEngine(voice.language, speed))
        except VoiceError:                           # gTTS not installed: Edge only, as before
            return primary
    if kind == "auto":
        try:
            return make_engine("system", voice, speed)
        except VoiceError:
            return SilentEngine(wpm=planning_wpm)
    raise VoiceError(f"unknown voice engine {kind!r}; choose silent, system, edge or auto")