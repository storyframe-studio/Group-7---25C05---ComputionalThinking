"""Labeled test set for the Output Cache / Reuse Manager (R8). Usage: python -m evaluation.cache_benchmark

HOW THE LABELS WERE MADE. Each case is "a new request" plus the stored topic that SHOULD be reused for it, or None
when no stored topic should be reused. The label follows the MEANING of the questions ("is this the same question,
only worded or formatted differently?"), written BEFORE the benchmark was run, never copied from the program's output.
  * a wrong reuse (returning another question's claims) is the costly error: the user gets a video about something else;
  * a missed reuse only costs one LLM call. The cases therefore include near-misses (same words, other question).
LIMITS: the labels were written by ONE person (an AI assistant, reviewed by nobody yet) in one sitting; the 'dev' and
'test' groups were written in two passes but by the same author, so 'test' is held-out for the threshold, not independent
evidence. The team must review the labels, change the ones it disagrees with, and add its own cases (tag 'team_<name>').
The catalogue is invented for the benchmark; it is not data from real users.

Case fields: id, query (the request text the pipeline would see), expect (catalogue id or None), split ('dev'|'test'),
tags (category: same | wrapper | wording | no_tone_marks | vi | near_miss | number | instruction | limit).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Topics already stored in the cache (all kind "read", no reference text).
CATALOGUE = {
    "inflation_en": "How inflation affects people's daily life",
    "sleep_why_en": "Why do we sleep?",
    "vaccine_en": "How do vaccines work?",
    "photo_en": "How does photography work?",
    "anim_en": "How animation works",
    "infl_vn_en": "Inflation in Vietnam",
    "infl_jp_en": "Inflation in Japan",
    "prices_en": "Why do prices keep rising?",
    "ml_en": "Explain machine learning to beginners",
    "ww2_en": "Causes of World War 2",
    "top5_en": "Top 5 reasons why inflation rises in Vietnam",       # added AFTER the first run, see t21
    "flood_vi": "Vì sao TP.HCM ngập khi mưa lớn?",
    "sleep_health_vi": "Giấc ngủ quan trọng như thế nào với sức khỏe?",
    "inflation_vi": "Lạm phát ảnh hưởng đến đời sống như thế nào?",
}


@dataclass
class Case:
    id: str
    query: str
    expect: str | None
    split: str
    tags: set = field(default_factory=set)


CASES: list[Case] = []


def add(cid, query, expect, split, *tags):
    CASES.append(Case(cid, query, expect, split, set(tags)))


# ------------------------------------------------------------------------------------------------ dev (22)
add("d01_same_text", "How inflation affects people's daily life", "inflation_en", "dev", "same")
add("d02_wrap_infographic", "Make a 90-second infographic video about how inflation affects people's daily life",
    "inflation_en", "dev", "wrapper")
add("d03_wrap_bracket", "[Animation] How inflation affects people's daily life", "inflation_en", "dev", "wrapper")
add("d04_wrap_instructions", "How inflation affects people's daily life. Make it an animation, 60 seconds, low budget",
    "inflation_en", "dev", "wrapper")
add("d05_wording_inflected", "How does inflation affect people in daily life?", "inflation_en", "dev", "wording")
add("d06_wording_reordered", "People's daily life: how inflation affects it", "inflation_en", "dev", "wording")
add("d07_no_question_mark", "Why do we sleep", "sleep_why_en", "dev", "same")
add("d08_wrap_tail_format", "explain why we sleep as an animation", "sleep_why_en", "dev", "wrapper")
add("d09_same_text", "How do vaccines work?", "vaccine_en", "dev", "same")
add("d10_wrap_tail_duration", "How do vaccines work in a 2 minute infographic?", "vaccine_en", "dev", "wrapper")
add("d11_vi_wrapper", "Tạo video hoạt hình 60 giây về lạm phát ảnh hưởng đến đời sống như thế nào",
    "inflation_vi", "dev", "wrapper", "vi")
add("d12_vi_no_tone_marks", "tai sao TP.HCM ngap khi mua lon", "flood_vi", "dev", "no_tone_marks", "vi")
add("d13_vi_no_question_mark", "Vì sao TP.HCM ngập khi mưa lớn", "flood_vi", "dev", "same", "vi")
add("d14_wording_works", "How photography works?", "photo_en", "dev", "wording")
add("d15_format_word_in_topic", "How animation works", "anim_en", "dev", "same", "format_in_topic")
add("d16_format_word_in_topic_wrapped", "Make an animation video about how animation works", "anim_en", "dev",
    "wrapper", "format_in_topic")
add("d17_near_miss_other_machine", "How do airplanes work?", None, "dev", "near_miss")
add("d18_near_miss_country", "Inflation in Germany", None, "dev", "near_miss")
add("d19_near_miss_other_effect", "How inflation affects the stock market", None, "dev", "near_miss")
add("d20_prices_not_inflation", "Why do prices keep rising?", "prices_en", "dev", "same")
add("d21_number_same", "Causes of World War 2", "ww2_en", "dev", "same", "number")
add("d22_number_differs", "Causes of World War 1", None, "dev", "near_miss", "number")

# ----------------------------------------------------------------------------------------------- test (20)
add("t01_wrap_animated", "Make a 2-minute animated video about how vaccines work", "vaccine_en", "test", "wrapper")
add("t02_wrap_explain_tail", "Explain how photography works in an infographic", "photo_en", "test", "wrapper")
add("t03_wording_plural", "How do animations work?", "anim_en", "test", "wording", "format_in_topic")
add("t04_vi_wrapper", "Tạo video hoạt hình về giấc ngủ quan trọng như thế nào với sức khỏe", "sleep_health_vi",
    "test", "wrapper", "vi")
add("t05_vi_no_tone_marks", "giac ngu quan trong nhu the nao voi suc khoe", "sleep_health_vi", "test",
    "no_tone_marks", "vi")
add("t06_vi_wording", "Lạm phát ảnh hưởng tới đời sống như thế nào", "inflation_vi", "test", "wording", "vi")
add("t07_country_same", "Inflation in Vietnam", "infl_vn_en", "test", "same")
add("t08_country_wrapped_picks_right_one", "Make a video about inflation in Japan", "infl_jp_en", "test", "wrapper")
add("t09_near_miss_country", "Inflation in Thailand", None, "test", "near_miss")
add("t10_near_miss_same_subject", "How do vaccines affect the immune system?", None, "test", "near_miss")
add("t11_near_miss_other_angle", "How does machine learning work?", None, "test", "near_miss")
add("t12_same_with_frame", "Explain machine learning to beginners", "ml_en", "test", "same")
add("t13_number_differs", "Causes of World War 1", None, "test", "near_miss", "number")
add("t14_instruction_changes_content", "How does photography work? Focus on teenagers and smartphones", None, "test",
    "instruction")
add("t15_other_language", "Why is sleep important for health?", None, "test", "near_miss")
add("t16_near_miss_other_machine", "How do batteries work?", None, "test", "near_miss")
add("t17_wrap_format_as_tail", "Explain how photography works as an animation", "photo_en", "test", "wrapper")
add("t18_limit_synonym", "Why do humans sleep?", "sleep_why_en", "test", "limit")
add("t19_limit_paraphrase", "What is the reason for sleeping?", "sleep_why_en", "test", "limit")
add("t20_limit_effects_vs_affects", "The effects of inflation on daily life of people", "inflation_en", "test", "limit")

# Added AFTER the first benchmark run (so it is not part of how the threshold was chosen): the first run showed that the
# World-War case is also fixed by a higher threshold (3 shared terms of 5 = 0.6), which would be an accident of the
# key length. This case has a longer key (5 of 7 terms shared = 0.71) and a different number.
add("t21_number_differs_long_key", "Top 10 reasons why inflation rises in Vietnam", None, "test", "near_miss", "number",
    "added_after_first_run")
