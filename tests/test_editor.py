"""Editing a finished video (ui/editor.py): the edited scenes are rendered again as a NEW video. Silent voice, no network."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from modules.pipeline.sample_claims import get_sample_claims
from modules.video.make_video import make_video
from modules.video.voice import SilentEngine
from modules.voice_library.library import builtin_library
from ui import editor, runner, storage

APP = str(Path(__file__).resolve().parent.parent / "app.py")
LINES = [c.text for c in get_sample_claims("sleep")]


def test_move_and_delete():
    assert editor.moved(["a", "b", "c"], 0, 1) == ["b", "a", "c"]
    assert editor.moved(["a", "b"], 0, -1) == ["a", "b"] and editor.moved(["a", "b"], 1, 1) == ["a", "b"]
    assert editor.deleted(["a", "b", "c"], 1) == ["a", "c"]


def test_good_script_keeps_every_scene_in_order():
    text, problems = editor.prepare([LINES[1].rstrip("."), *LINES[2:], LINES[0]])
    assert problems == []
    assert [c.text for c in runner.build_claims("text", None, text)] == [*LINES[1:], LINES[0]]


@pytest.mark.parametrize("lines, word", [
    (LINES[:5], "at least 6"),
    (["Too short.", *LINES[:7]], "Scene 1"),
    ([*LINES[:7], LINES[0]], "repeats"),
    ([*LINES[:7], "This first sentence is long enough to count. And this second one is long enough too."], "Scene 8"),
])
def test_bad_script_is_explained(lines, word):
    text, problems = editor.prepare(lines)
    assert any(word in p for p in problems), problems


def test_keep_all_refuses_to_drop_a_scene(tmp_path):
    long = [f"Number {i} shows that the brain sorts new memories while people sleep deeply every single night." for i in range(30)]
    text, _ = editor.prepare(long)
    res = make_video("Why do we sleep?", runner.build_claims("text", None, text), tmp_path / "v.mp4",
                     engine=SilentEngine(wpm=165), voice=builtin_library().default("en"), render=False,
                     auto_duration=True, keep_all=True)
    assert not res.ok and "120" in res.error


def test_studio_renders_an_edited_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    first = runner.generate(runner.GenParams(
        topic="Why do we sleep", instructions="", reference="", source="demo", pack="sleep", fmt="INFOGRAPHIC", t_target=90,
        budget=None, voice_id="en-jenny", speed=1.0, engine_kind="silent", allow_online=False, subtitles="track",
        topic_aware=True, language="en", quality="draft", auto_duration=True, use_cache=False))
    assert first.ok, first.error
    at = AppTest.from_file(APP, default_timeout=600)
    at.session_state["view"], at.session_state["project"], at.session_state["engine"] = "studio", first.project_id, "silent"
    at.run()
    assert not at.exception
    assert at.button(key="edit_render").disabled                    # nothing changed yet
    at.button(key="edit_del_0").click().run()
    assert not at.button(key="edit_render").disabled
    at.button(key="edit_render").click().run()
    assert not at.exception
    new = at.session_state["project"]
    assert new != first.project_id
    old_rep, new_rep = (storage.load_project(p)["report"] for p in (first.project_id, new))
    assert [t["narration"] for t in new_rep["timeline"]] == [t["narration"] for t in old_rep["timeline"]][1:]
