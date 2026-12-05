"""Edit a finished video: change, delete or reorder the narration of its scenes, change voice, speed or subtitles, then
render a NEW video (the original is kept). One scene = one sentence, so the edited list is simply the new material."""
from __future__ import annotations

import streamlit as st

from modules.voice_library.language import detect_language
from modules.voice_library.library import LANGUAGES
from ui import runner
from ui import state as S
from ui.duration import estimate_seconds
from ui.widgets import btn

MIN_SCENES, MAX_SCENES = 6, 30              # the scene segmenter's limits
MIN_WORDS, MAX_WORDS = 8, 24                # modules/video/claims.py: one usable sentence


def moved(lines: list[str], i: int, step: int) -> list[str]:
    out, j = list(lines), i + step
    if 0 <= j < len(out):
        out[i], out[j] = out[j], out[i]
    return out


def deleted(lines: list[str], i: int) -> list[str]:
    return [x for k, x in enumerate(lines) if k != i]


def prepare(lines: list[str]) -> tuple[str, list[str]]:
    """(material text, problems). No problems = every line becomes exactly one scene, in this order."""
    clean, problems, seen = [], [], set()
    for n, line in enumerate(lines, 1):
        line = " ".join(line.split())
        if line and line[-1] not in ".!?…":
            line += "."
        words = len(line.split())
        if not MIN_WORDS <= words <= MAX_WORDS:
            problems.append(f"Scene {n} has {words} words; use {MIN_WORDS}-{MAX_WORDS}.")
        elif [c.text for c in runner.build_claims("text", None, line)] != [line]:
            problems.append(f"Scene {n} must be exactly one sentence.")
        elif line.lower() in seen:
            problems.append(f"Scene {n} repeats an earlier scene.")
        seen.add(line.lower())
        clean.append(line)
    if not MIN_SCENES <= len(clean) <= MAX_SCENES:
        problems.append(f"A video needs at least {MIN_SCENES} and at most {MAX_SCENES} scenes (now {len(clean)}).")
    text = "\n".join(clean)
    if not problems and [c.text for c in runner.build_claims("text", None, text)] != clean:
        problems.append("Start every scene with a capital letter so the sentences stay separate.")
    return text, problems


# ------------------------------------------------------------------------------------------------- panel
def _forget_widgets() -> None:
    for key in [k for k in st.session_state if str(k).startswith("w_edit_line_")]:
        del st.session_state[key]


def _change(op, *args) -> None:
    ed = st.session_state["edit"]
    ed["lines"] = op(ed["lines"], *args)
    _forget_widgets()                                       # the boxes are numbered by position: seed them again


def _sync_line(i: int) -> None:
    st.session_state["edit"]["lines"][i] = st.session_state[f"w_edit_line_{i}"]


def _reset() -> None:
    st.session_state.pop("edit", None)
    _forget_widgets()


def _start(job) -> None:
    st.session_state.update(job=job, gen_state="running", last_outcome=None, view="generate")


def panel(proj: dict) -> None:
    ss = st.session_state
    report, record = proj["report"], proj["record"] or {}
    original = [t.get("narration", "") for t in report.get("timeline", [])]
    options, requested = record.get("options", {}), record.get("requested", {})
    lib, _ = runner.load_voices()
    language = detect_language(" ".join(original)) or "en"
    voices = {v.voice_id: v for v in lib.list(language=language)}
    old_voice = (record.get("voice") or {}).get("id")
    old_voice = old_voice if old_voice in voices else lib.default(language).voice_id
    try:
        old_speed = float(str((record.get("voice") or {}).get("speed", "1")).lstrip("×"))
    except ValueError:
        old_speed = 1.0
    old_speed = min(max(old_speed, 0.75), 1.25)
    old_subs = options.get("subtitles", "burn")
    if ss.get("edit", {}).get("project") != proj["id"]:
        _reset()
        ss["edit"] = {"project": proj["id"], "lines": list(original)}
        for key in ("w_edit_voice", "w_edit_speed", "w_edit_subs"):
            ss.pop(key, None)
    lines = ss["edit"]["lines"]

    st.caption("One box is one scene. The narration and subtitles follow the text. The original video is kept.")
    for i, line in enumerate(lines):
        c_text, c_up, c_down, c_del = st.columns([8, 1, 1, 1])
        ss.setdefault(f"w_edit_line_{i}", line)
        with c_text:
            st.text_area(f"Scene {i + 1}", key=f"w_edit_line_{i}", on_change=_sync_line, args=(i,), height=68)
        with c_up:
            st.button("↑", key=f"edit_up_{i}", on_click=_change, args=(moved, i, -1), disabled=i == 0, help="Move up")
        with c_down:
            st.button("↓", key=f"edit_down_{i}", on_click=_change, args=(moved, i, 1), disabled=i == len(lines) - 1, help="Move down")
        with c_del:
            st.button("✕", key=f"edit_del_{i}", on_click=_change, args=(deleted, i), help="Delete this scene")

    ids = list(voices)
    ss.setdefault("w_edit_voice", old_voice)
    ss.setdefault("w_edit_speed", old_speed)
    ss.setdefault("w_edit_subs", old_subs)
    voice_id = st.selectbox(f"Voice ({LANGUAGES[language]})", ids, key="w_edit_voice", format_func=lambda v: voices[v].name)
    speed = st.slider("Speaking speed", 0.75, 1.25, key="w_edit_speed", step=0.05, format="%.2fx")
    subs = st.radio("Subtitles", list(runner.SUBTITLE_MODES), key="w_edit_subs", format_func=runner.SUBTITLE_MODES.get, horizontal=True)

    animation = report.get("format") == "ANIMATION"
    engine = ss["engine"]
    online = animation or engine == "edge"
    agreed = True
    if online:
        agreed = st.checkbox("I agree to send my text to online services (AI and/or Edge voice)", key="edit_consent")

    text, problems = prepare(lines)
    old_cuts = bool(options.get("fast_cuts", False))
    cuts = animation and st.checkbox("Fast cuts", value=old_cuts, key=f"w_edit_cuts_{proj['id']}")
    old_depth = bool(options.get("parallax", False))
    depth = animation and st.checkbox("2.5D depth (parallax)", value=old_depth, key=f"w_edit_depth_{proj['id']}")
    old_joined = bool(options.get("connected", False))
    joined = animation and st.checkbox("Connected scenes", value=old_joined, key=f"w_edit_joined_{proj['id']}")
    changed = (joined != old_joined or depth != old_depth or cuts != old_cuts or lines != original or voice_id != old_voice or abs(speed - old_speed) > 1e-9 or subs != old_subs)
    seconds = estimate_seconds(lines, voices[voice_id].planning_wpm(speed))
    st.caption(f"About {seconds} s (estimate). Videos must last 60-120 s; no scene is dropped to make it fit.")
    if not (record.get("options", {}).get("ai_image", "off") == "off"):
        st.caption("AI pictures of the original are not reused: the edited video is drawn by code.")
    for p in problems:
        st.error(p)

    job = None
    if not problems:
        ai = "auto" if animation else "off"
        job = runner.GenParams(
            topic=report.get("request", ""), instructions="", reference=text, source="text", pack=None, fmt=report.get("format"),
            t_target=seconds, budget=requested.get("budget"), voice_id=voice_id, speed=float(speed), engine_kind=engine,
            allow_online=agreed and online, subtitles=subs, topic_aware=bool(options.get("topic_aware", True)),
            language=language, quality=options.get("quality", ss["quality"]), ai_online=agreed and animation,
            ai_director=ai, ai_backdrop=ai, fast_cuts=cuts, parallax=depth, connected=joined, auto_duration=True, keep_all=True, content_origin=record.get("content_origin", "user"))
    left, right = st.columns(2)
    with left:
        btn("Undo all changes", key="edit_reset", on_click=_reset)
    with right:
        btn("Render again", icon="play_arrow", key="edit_render", type="primary", on_click=_start, args=(job,),
            disabled=job is None or not changed or not agreed,
            help="Change something first." if not changed else None)
