"""One video = one voice = one language: text that mixes Vietnamese and English is reported (Step 1), not read badly.
Per-sentence check, so loanwords in Vietnamese and Vietnamese names in English are NOT reported."""
import pytest

from modules.pipeline.pipeline import PipelineStatus, run_pipeline
from modules.pipeline.sample_claims import get_sample_claims
from modules.router.router import Request
from modules.scene_segmenter.segmenter import Claim
from modules.voice_library.language import language_mix, mix_level, unit_language
from modules.voice_library.library import builtin_library
from ui import adapters as A

EN = "Inflation happens when the money supply grows faster than the goods and services available in the economy."
VI = "Lạm phát xảy ra khi lượng tiền trong nền kinh tế tăng nhanh hơn lượng hàng hóa và dịch vụ được sản xuất ra."
VI2 = "Khi giá cả tăng liên tục thì sức mua của người dân giảm đi và đời sống trở nên khó khăn hơn nhiều."
EN2 = "Central banks respond by raising interest rates so that borrowing becomes more expensive for everyone."
VI_NOMARK = "tai sao gia ca tang nhanh nhu vay trong nen kinh te hien nay"


@pytest.mark.parametrize("text, expected", [
    (EN, "en"),
    (VI, "vi"),
    ("Công nghệ blockchain và AI đang thay đổi cách các ngân hàng xử lý giao dịch quốc tế mỗi ngày", "vi"),   # loanwords
    ("Nguyễn Du wrote The Tale of Kiều in the early nineteenth century.", "en"),                              # names
    ("Lạm phát xảy ra khi the money supply grows faster than hàng hóa và dịch vụ trong nền kinh tế", "mixed"),
    ("Why does lạm phát happen", "mixed"),
    (VI_NOMARK, None),                                                      # cannot tell: never counted as English
    ("Ba cái", None),                                                       # too short
])
def test_unit_language(text, expected):
    assert unit_language(text) == expected


@pytest.mark.parametrize("sentences, level", [
    ([EN, EN2], None),
    ([VI, VI2], None),
    ([VI_NOMARK, VI_NOMARK], None),                  # Vietnamese without tone marks is not "mixed"
    ([EN, VI], "err"),                               # half and half
    ([EN, EN2, VI], "err"),                          # a third of the text
    ([VI, VI2, EN, EN2], "err"),
    ([VI, VI2, VI, VI2, VI, VI2, VI, VI2, EN], "warn"),   # one English sentence in a long Vietnamese text
    (["Why does lạm phát happen"], "err"),           # mixed inside one sentence
])
def test_mix_level(sentences, level):
    assert mix_level(language_mix(sentences)) == level


def _validate(**kw):
    base = dict(topic="Why do prices rise?", instructions="", reference="", source="text", claims_text=[], voice_language="en",
                ffmpeg_ok=True, ai_reads=True, engine_kind="system")
    base.update(kw)
    return A.validate_inputs(**base)


def test_mixed_material_blocks_step_1_with_one_clear_message():
    msgs = _validate(reference=f"{EN} {VI}", claims_text=[EN, VI], detected_language="vi", voice_language="vi")
    mix = [m for m in msgs if m["title"] == "Please use one language only"]
    assert len(mix) == 1 and mix[0]["level"] == "err" and A.has_blocking(msgs)
    assert "2 sentence(s) in English and 1 in Vietnamese" in mix[0]["text"]


def test_the_message_shows_the_mixed_sentence():
    bad = "Why does lạm phát happen"
    msgs = _validate(topic=bad, reference="")
    assert bad in next(m for m in msgs if m["title"] == "Please use one language only")["text"]


def test_question_in_one_language_and_material_in_another_is_reported():
    msgs = _validate(topic="Tại sao giá cả cứ tăng mãi như vậy trong nền kinh tế?", reference=f"{EN} {EN2}", claims_text=[EN, EN2])
    assert [m["level"] for m in msgs if m["title"] == "Please use one language only"] == ["err"]


def test_a_lone_sentence_in_a_long_text_is_only_a_warning():
    ref = " ".join([VI, VI2] * 4 + [EN])
    msgs = _validate(topic="Tại sao giá cả tăng mãi như vậy", reference=ref, claims_text=[VI], voice_language="vi", detected_language="vi")
    assert [m["level"] for m in msgs if m["title"] == "One sentence is in another language"] == ["warn"]
    assert not A.has_blocking(msgs)


@pytest.mark.parametrize("topic, reference", [
    ("Why do prices rise?", f"{EN} {EN2}"),
    ("Tại sao giá cả tăng mãi như vậy", f"{VI} {VI2}"),
    ("Tai sao gia ca tang nhanh", VI_NOMARK + "."),
    ("Công nghệ AI và blockchain", "Công nghệ blockchain và AI đang thay đổi cách các ngân hàng xử lý giao dịch quốc tế mỗi ngày."),
])
def test_one_language_is_never_reported(topic, reference):
    msgs = _validate(topic=topic, reference=reference, claims_text=[])
    assert not [m for m in msgs if "language" in m["title"].lower()]


def test_extra_instructions_in_another_language_are_not_checked():
    msgs = _validate(topic="Tại sao giá cả tăng mãi như vậy", instructions="Keep a friendly tone, use everyday examples.",
                     reference=f"{VI} {VI2}", claims_text=[VI, VI2], voice_language="vi", detected_language="vi")
    assert not [m for m in msgs if "language" in m["title"].lower()]


def test_demo_source_skips_the_check():
    assert not [m for m in _validate(source="demo", topic="Giấc ngủ") if "language" in m["title"].lower()]


def test_pipeline_stops_on_mixed_claims_even_without_the_ui():
    claims = [Claim(claim_id=f"C{i}", text=t, facet="general", importance=0.5, explain_pattern="cause_effect")
              for i, t in enumerate([EN, VI, EN2, VI2])]
    r = run_pipeline(Request(topic="Make a 90-second infographic video about prices"), claims,
                     voice=builtin_library().get("vi-hoaimy"), voice_speed=1.0)
    assert r.status == PipelineStatus.VOICE_LANGUAGE_MISMATCH and r.scenes == [] and "one language" in r.messages[-1]


def test_a_single_language_pack_still_runs():
    r = run_pipeline(Request(topic="Make a 90-second infographic video about sleep"), get_sample_claims("sleep"),
                     voice=builtin_library().get("en-aria"), voice_speed=1.0)
    assert r.status != PipelineStatus.VOICE_LANGUAGE_MISMATCH


def test_english_sentence_quoting_vietnamese_terms_is_not_mixed():
    text = "He wrote Truyện Kiều in chữ Nôm, a verse novel, and lived near the đồng bằng of the Hồng river all his life."
    assert unit_language(text) != "mixed" and mix_level(language_mix([text, EN])) != "err"
