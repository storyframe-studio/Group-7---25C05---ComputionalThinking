"""Step 4 of the New Project flow: the budget the user types is validated and, when needed, confirmed (Streamlit AppTest)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest      # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _step4() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in dict(view="create", step=4, topic="Why do we need sleep, a 90 second video", source="demo", pack="sleep", language="en",
                     fmt="INFOGRAPHIC", engine="silent").items():
        at.session_state[k] = v
    at.run()
    assert not at.exception
    return at


def _create_disabled(at: AppTest) -> bool:
    return [b for b in at.button if b.key == "create_video"][0].disabled


def _type(at: AppTest, text: str) -> None:
    at.text_input(key="w_budget_text").set_value(text).run()
    assert not at.exception


def _confirm_box(at: AppTest):
    return next((c for c in at.checkbox if c.key == "w_budget_confirm"), None)


def test_budget_flow_in_the_ui():
    at = _step4()
    assert not _create_disabled(at)                         # automatic budget: nothing to validate
    at.radio[0].set_value(False).run()                      # "I will set the maximum"
    assert _create_disabled(at)                             # nothing typed yet

    for bad in ("abc", "-4", "0", "60.5", "5000", "1"):     # unusable, or below the cheapest plan
        _type(at, bad)
        assert _create_disabled(at) and _confirm_box(at) is None, bad

    _type(at, "30")                                         # comfortably inside the bounds (17-33 with the cast voice)
    assert not _create_disabled(at) and _confirm_box(at) is None

    _type(at, "18")                                         # tight: needs a confirmation
    box = _confirm_box(at)
    assert box is not None and _create_disabled(at)
    box.check().run()
    assert not _create_disabled(at)                         # confirmed
    _type(at, "19")                                         # another number = another decision
    assert _create_disabled(at) and _confirm_box(at).value is False

    _type(at, "500")                                        # far above the best plan: wasteful, needs a confirmation
    assert _confirm_box(at) is not None and _create_disabled(at)
    _confirm_box(at).check().run()
    assert not _create_disabled(at)
    at.radio[0].set_value(True).run()                       # back to automatic
    assert not _create_disabled(at)
