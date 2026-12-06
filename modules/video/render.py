"""Renders the video: frames drawn by code, piped to FFmpeg with the audio track.
INFOGRAPHIC scenes use `SceneRenderer` below; ANIMATION scenes use the cut-out `LayerRenderer`
(modules/video/animation.py). Both give `frame(t)` and `dur`, so the rest of the loop is shared.

Render modes of the infographic profile (report 4(b)):
  STATIC  the finished frame, no motion
  PAN     slow zoom (Ken Burns); the zoom only enlarges text, so labels never get smaller than drawn
  REVEAL  elements fade in one by one, each when the narrator reaches its part (proportional to the
          words of each part, report 5.4)
Between scenes the first 0.3 s cross-fades from the previous scene (profile transition "fade").
Subtitles are drawn after the zoom (they never move) and also muxed as a soft track.
Everything is deterministic: the same timeline, scenes and audio give the same frames.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np
from PIL import Image

from modules.video.camera import pan_s
from modules.video.composer import ComposedScene, Style
from modules.video.subtitles import Cue, cue_band, make_cues, short_cues, to_srt
from modules.video.voice import VoiceRecorder, build_audio_track, find_ffmpeg
from modules.visual_engine.kits import FAR_DEPTH

FADE_IN_S = 0.45          # reveal fade of one element
LEAD_S = 0.15             # first element appears this long after the scene starts
CROSSFADE_S = 0.30        # transition between scenes
LOCATION_FADE_S = 0.70    # v4 phase 2: a longer, softer transition when the next scene is in another place
ZOOM_END = 1.07           # PAN: zoom goes from 1.0 to this
JOIN_FADE_S = 0.15        # connected scenes of one place: the stage already matches, only soften the join
# ANIMATION frames are drawn by this many threads (Pillow releases the GIL while it works). The cap is an ASSUMPTION:
# a hosted server may report far more CPUs than the app may use.
RENDER_THREADS = max(1, min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))


class RenderError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ output quality
@dataclass(frozen=True)
class Quality:
    """How the finished file is encoded. Scenes are always DRAWN at the Style size (1280x720: every layout, font
    size and the S15 label checks are defined in those pixels); a different `size` only rescales at encode time."""
    key: str
    label: str
    size: tuple[int, int]
    crf: int                   # x264 constant rate factor: lower = better picture, bigger file
    preset: str                # x264 speed preset: slower = smaller file for the same picture
    note: str


QUALITY_PROFILES: dict[str, Quality] = {q.key: q for q in (
    Quality("draft", "Draft", (854, 480), 28, "veryfast", "480p: smallest file, quickest to make. Good for checking the script and timing."),
    Quality("standard", "Standard", (1280, 720), 20, "veryfast", "720p: the project default (the same settings the videos had before this option existed)."),
    Quality("high", "High", (1920, 1080), 16, "medium", "1080p, higher bitrate: the best picture and the slowest render. Scenes are drawn at 720p "
                                                       "and scaled up, so it looks smoother but shows no extra detail."),
)}
DEFAULT_QUALITY = "standard"


def quality_profile(key: str) -> Quality:
    try:
        return QUALITY_PROFILES[key]
    except KeyError:
        raise RenderError(f"unknown video quality {key!r}; choose one of {', '.join(QUALITY_PROFILES)}") from None


def video_args(q: Quality, source_size: tuple[int, int]) -> list[str]:
    """FFmpeg arguments for the video stream: a rescale when the output size differs from the drawn size, then x264."""
    scale = [] if tuple(q.size) == tuple(source_size) else ["-vf", f"scale={q.size[0]}:{q.size[1]}:flags=lanczos"]
    return scale + ["-c:v", "libx264", "-preset", q.preset, "-crf", str(q.crf), "-pix_fmt", "yuv420p"]


class SceneRenderer:
    """Frames of one scene as uint8 arrays (HxWx3), without subtitles."""

    def __init__(self, cs: ComposedScene, mode: str, duration_s: float, audio_s: float, index: int,
                 st: Style = Style()):
        from modules.video.composer import static_frame
        self.cs, self.mode, self.dur, self.index, self.st = cs, mode, duration_s, index, st
        self.full = static_frame(cs)
        self.starts = self._reveal_starts(audio_s) if mode == "REVEAL" else [0.0] * len(cs.elements)
        self._cache: dict[tuple, np.ndarray] = {}

    def _reveal_starts(self, audio_s: float) -> list[float]:
        words = [max(1, e.words) for e in self.cs.elements]
        total, cum, out = sum(words), 0, []
        span = max(0.5, audio_s - LEAD_S - 0.3)
        for w in words:
            out.append(min(LEAD_S + span * cum / total, max(0.0, self.dur - FADE_IN_S)))
            cum += w
        return out

    def _composite(self, alphas: tuple[float, ...]) -> np.ndarray:
        if all(a >= 1.0 for a in alphas):
            return self.full
        key = tuple(round(a, 2) for a in alphas)
        if key in self._cache:
            return self._cache[key]
        out = self.cs.base_arr.copy()
        for el, a in zip(self.cs.elements, alphas):
            if a <= 0:
                continue
            h, w = el.alpha.shape[:2]
            reg = out[el.y:el.y + h, el.x:el.x + w].astype(np.float32)
            al = el.alpha * a
            out[el.y:el.y + h, el.x:el.x + w] = (reg * (1 - al) + el.rgb * al).astype(np.uint8)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = out
        return out

    def _zoom(self, arr: np.ndarray, t: float) -> np.ndarray:
        W, H = self.st.size
        z = 1.0 + (ZOOM_END - 1.0) * min(1.0, t / max(self.dur, 1e-6))
        w, h = W / z, H / z
        ax, ay = (0.25, 0.35) if self.index % 2 == 0 else (0.75, 0.35)
        x0, y0 = (W - w) * ax, (H - h) * ay
        img = Image.fromarray(arr).resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + w, y0 + h))
        return np.asarray(img)

    def frame(self, t: float) -> np.ndarray:
        if self.mode == "REVEAL":
            arr = self._composite(tuple(min(1.0, max(0.0, (t - s) / FADE_IN_S)) for s in self.starts))
        else:
            arr = self.full
        return self._zoom(arr, t) if self.mode == "PAN" else arr


def probe_duration(path: Path, ffmpeg: Optional[str] = None) -> float:
    """Duration of a media file in seconds (parsed from `ffmpeg -i`, so ffprobe is not required)."""
    proc = subprocess.run([ffmpeg or find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RenderError(f"cannot read the duration of {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def fade_lengths(scenes: list) -> list:
    """Cross-fade (s) into each scene: LOCATION_FADE_S when the storyboard moves to another place, else CROSSFADE_S."""
    out = []
    for i, cs in enumerate(scenes):
        loc = getattr(cs, "location", None)
        prev = getattr(scenes[i - 1], "location", None) if i else None
        out.append(LOCATION_FADE_S if (i and loc and prev and loc != prev) else CROSSFADE_S)
    return out


def scene_frames(renderer, n: int, fps: int, pool: Optional[ThreadPoolExecutor], threads: int):
    """The first n frames of one scene, in order. With a pool they are drawn in parallel, a small batch at a time,
    so that only a few finished frames wait in memory."""
    def draw(k: int):
        return renderer.frame(k / fps)

    if pool is None:
        yield from map(draw, range(n))
        return
    batch = 2 * threads
    for start in range(0, n, batch):
        yield from pool.map(draw, range(start, min(n, start + batch)))


def pan(old: np.ndarray, new: np.ndarray, f: float, side: int, st: Style) -> np.ndarray:
    """The stage part way (f in 0..1) of a pan from `old` to `new`; side +1: the new one comes from the right.
    The header strip dissolves; the subtitle band is that of `new`."""
    if f >= 1.0:
        return new
    top, bottom, w = st.header_h, st.size[1] - st.sub_h, st.size[0]
    e = f * f * (3.0 - 2.0 * f)
    off = int(round(w * e))
    out = new.copy()
    _dissolve_header(out, old, e, top)
    if side > 0:
        out[top:bottom] = np.concatenate((old[top:bottom, off:], new[top:bottom, :off]), axis=1)
    else:
        out[top:bottom] = np.concatenate((new[top:bottom, w - off:], old[top:bottom, :w - off]), axis=1)
    return out


def _dissolve_header(out: np.ndarray, old: np.ndarray, e: float, top: int) -> None:
    """The strip above the stage does not slide: the old one fades into the new one, in step with the pan."""
    out[:top] = (old[:top] * (1.0 - e) + out[:top] * e + 0.5).astype(np.uint8)


def pan_planes(old: tuple, new: tuple, header: np.ndarray, f: float, side: int, st: Style,
               before: Optional[np.ndarray] = None) -> np.ndarray:
    """`pan` with parallax. old / new: (far scenery, stage RGBA) of LayerRenderer.split. The stage pans the whole
    width; the far scenery drifts only FAR_DEPTH of it while the old one dissolves into the new one."""
    if side < 0:                                                  # the same pan, mirrored
        mirrored = [tuple(a[:, ::-1] for a in pair) for pair in (old, new)]
        return pan_planes(*mirrored, header[:, ::-1], f, 1, st,
                          None if before is None else before[:, ::-1])[:, ::-1]
    top, bottom, w = st.header_h, st.size[1] - st.sub_h, st.size[0]
    f = min(1.0, max(0.0, f))
    e = f * f * (3.0 - 2.0 * f)
    off, far, reach = int(round(w * e)), int(round(FAR_DEPTH * w * e)), int(round(FAR_DEPTH * w))
    pad = np.pad(old[0][top:bottom], ((0, 0), (0, reach), (0, 0)), mode="reflect")
    gone = pad[:, far:far + w].astype(np.float32)
    pad = np.pad(new[0][top:bottom], ((0, 0), (reach, 0), (0, 0)), mode="reflect")
    come = pad[:, far:far + w].astype(np.float32)
    back = gone * (1 - e) + come * e
    stage = np.concatenate((old[1][top:bottom], new[1][top:bottom]), axis=1)[:, off:off + w]
    a = stage[..., 3:].astype(np.float32) / 255.0
    out = header.copy()
    out[top:bottom] = (back * (1 - a) + stage[..., :3] * a + 0.5).astype(np.uint8)
    if before is not None:
        _dissolve_header(out, before, e, top)
    return out


def joined(before: np.ndarray, before_split: Optional[tuple], r, t: float, part: float, side: int, st: Style) -> np.ndarray:
    """A frame of a pan between two places: the two stages slide without their presenters (before / before_split are
    the old stage without it) and the presenter is drawn once, standing still."""
    new = r.frame(t, presenter=False)
    new_split = r.split(t, presenter=False) if before_split is not None else None
    if new_split is not None:
        out = pan_planes(before_split, new_split, new, part, side, st, before)
    else:
        out = pan(before, new, part, side, st)
    img = Image.fromarray(np.ascontiguousarray(out))
    r.paint_presenter(img, t)
    return np.asarray(img)


def render_video(timeline, composed: Mapping[int, ComposedScene], recorder: VoiceRecorder, out_path: Path,
                 st: Style = Style(), fps: int = 24, burn_subtitles: bool = True, soft_subtitles: bool = True,
                 progress: Optional[Callable[[float, str], None]] = None, quality: str = DEFAULT_QUALITY, short_captions: bool = False) -> dict:
    """Write the MP4. Returns {"frames", "cues", "srt", "quality", "size"}. Raises RenderError with FFmpeg's message."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    entries = timeline.entries
    if not entries:
        raise RenderError("empty timeline")
    q = quality_profile(quality)
    W, H = st.size
    n_total = int(round(timeline.total_s * fps))
    cues: list[Cue] = make_cues(entries)
    srt_path = out_path.with_suffix(".srt")
    srt_path.write_text(to_srt(cues), encoding="utf-8")

    burned = short_cues(cues) if short_captions else cues    # the .srt keeps the full cues

    renderers = []
    fades = fade_lengths([composed[e.scene_id] for e in entries])   # v4: cross-fade length into each scene
    for i, e in enumerate(entries):
        cs = composed[e.scene_id]
        if hasattr(cs, "make_renderer"):                   # ANIMATION: cut-out layers (modules/video/animation.py)
            renderers.append(cs.make_renderer(e.duration_s, e.audio_duration_s, i, st))
        else:                                              # INFOGRAPHIC: STATIC / PAN / REVEAL
            renderers.append(SceneRenderer(cs, e.render_mode.value, e.duration_s, e.audio_duration_s, i, st))
    starts = [int(round(e.start_s * fps)) for e in entries] + [n_total]
    bands: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        audio = build_audio_track(entries, recorder, Path(tmp) / "audio.wav", timeline.total_s)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-", "-i", str(audio)]
        if soft_subtitles:
            cmd += ["-i", str(srt_path)]
        cmd += ["-map", "0:v", "-map", "1:a"] + (["-map", "2:s"] if soft_subtitles else [])
        cmd += video_args(q, (W, H)) + ["-c:a", "aac", "-b:a", "128k"]
        if soft_subtitles:
            cmd += ["-c:s", "mov_text"]
        cmd += ["-movflags", "+faststart", "-t", f"{timeline.total_s:.3f}", str(out_path)]
        err_file = Path(tmp) / "ffmpeg.err"
        pool = ThreadPoolExecutor(RENDER_THREADS) if RENDER_THREADS > 1 else None
        with open(err_file, "wb") as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
            try:
                ci, prev_last = 0, None
                for idx, r in enumerate(renderers):
                    f0, f1 = starts[idx], starts[idx + 1]
                    link = getattr(composed[entries[idx].scene_id], "link", None)       # connected scenes
                    if link is not None and link.entering:
                        fades[idx] = JOIN_FADE_S
                    before = old_split = None                            # a pan: the old stage without its presenter
                    if link is not None and link.pan and idx and hasattr(renderers[idx - 1], "split"):
                        old = renderers[idx - 1]
                        before, old_split = old.frame(old.dur, presenter=False), old.split(old.dur, presenter=False)
                    threaded = pool if hasattr(composed[entries[idx].scene_id], "make_renderer") else None
                    for f, arr in enumerate(scene_frames(r, f1 - f0, fps, threaded, RENDER_THREADS), f0):
                        t = (f - f0) / fps
                        if link is not None and link.pan and prev_last is not None:
                            part = t / pan_s(r.dur)
                            if part < 1.0 and before is not None:
                                arr = joined(before, old_split, r, t, part, link.pan, st)
                            else:
                                arr = pan(prev_last, arr, part, link.pan, st)
                        elif idx > 0 and prev_last is not None and t < fades[idx]:
                            a = t / fades[idx]
                            arr = (prev_last.astype(np.float32) * (1 - a) + arr.astype(np.float32) * a).astype(np.uint8)
                        if burn_subtitles and cues:
                            ta = f / fps
                            while ci < len(burned) and burned[ci].end_s <= ta:
                                ci += 1
                            if ci < len(burned) and burned[ci].start_s <= ta:
                                text = burned[ci].text
                                if text not in bands:
                                    bands[text] = cue_band(text, st, short_captions)
                                rgb, al = bands[text]
                                arr = arr.copy()
                                reg = arr[H - st.sub_h:H].astype(np.float32)
                                arr[H - st.sub_h:H] = (reg * (1 - al) + rgb * al).astype(np.uint8)
                        proc.stdin.write(np.ascontiguousarray(arr).tobytes())
                        if progress and f % fps == 0:
                            progress(f / max(1, n_total), f"scene {idx + 1}/{len(renderers)}")
                    prev_last = r.frame(r.dur)
                proc.stdin.close()
            except BrokenPipeError:
                pass
            finally:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
                if pool is not None:
                    pool.shutdown(cancel_futures=True)
            code = proc.wait()
        if code != 0:
            raise RenderError("ffmpeg failed: " + err_file.read_text(errors="replace").strip()[-600:])
    if progress:
        progress(1.0, "done")
    return {"frames": n_total, "cues": len(cues), "srt": str(srt_path), "quality": q.key, "size": list(q.size)}
