"""Apply the 'less repetitive ANIMATION' fixes. Run from the repo root:  py apply_variety_patch.py

1. the figure walks in only on the hook and every ENTER_EVERY-th scene; other scenes start with it already standing
2. the generic domain has a bigger pool of objects, a few more abstract keywords, and the REASON prompt asks for concrete,
   varied sentences
Same rules as the other apply_*_patch.py: every anchor is checked FIRST; if one is missing or ambiguous nothing is written.
Safe to run twice."""
import sys
from pathlib import Path

PATCHES = {
"modules/video/motion_planner.py": [
('ENERGY_HIGH, ENERGY_NORMAL = 1.4, 1.0\n',
 'ENERGY_HIGH, ENERGY_NORMAL = 1.4, 1.0\nENTER_EVERY = 4              # the figure WALKS IN on the hook and on every 4th scene; the others start already standing\n'),
('    mirror: bool\n\n\ndef plan_motion',
 '    mirror: bool\n    enter: str = "walk"       # "walk" (walks in) | "stand" (already there, starts talking)\n\n\ndef plan_motion'),
('energy=ENERGY_HIGH if lively else ENERGY_NORMAL, mirror=index % 2 == 1)',
 'energy=ENERGY_HIGH if lively else ENERGY_NORMAL, mirror=index % 2 == 1,\n                      enter="walk" if index % ENTER_EVERY == 0 else "stand")'),
],
"modules/video/animation.py": [
('mood: Optional[str] = None, hat: str = "none", shadow: Optional[tuple] = None) -> list[Layer]:',
 'mood: Optional[str] = None, hat: str = "none", shadow: Optional[tuple] = None,\n                     enter: str = "walk") -> list[Layer]:'),
('directions=directions, clips=clips, mood=mood, hat=hat, shadow=shadow)]',
 'directions=directions, clips=clips, mood=mood, hat=hat, shadow=shadow, enter=enter)]'),
('directions=directions, clips=clips, shadow=shadow) + PROP_BUILDERS[plan.prop](stage)',
 'directions=directions, clips=clips, shadow=shadow, enter=plan.enter) + PROP_BUILDERS[plan.prop](stage)'),
],
"modules/video/stickman.py": [
('def choreograph(pose: str, dur: float, fx: float, s: int, role: str = "body", energy: float = 1.0) -> list[Beat]:',
 'def choreograph(pose: str, dur: float, fx: float, s: int, role: str = "body", energy: float = 1.0,\n                enter: str = "walk") -> list[Beat]:'),
('    beats = [Beat("walk", 0.0, walk, x_to=fx)]\n    t = walk\n',
 '    beats = [Beat("walk", 0.0, walk, x_to=fx)] if enter == "walk" else []\n'
 '    t = walk if enter == "walk" else (0.5 if dur > 3.0 else 0.0)      # "stand": already there, talks first\n'
 '    if enter != "walk" and t > 0:\n        beats.append(Beat("talk", 0.0, t))\n'),
('def beats_from_directions(directions: Sequence[tuple], narration: str, audio_s: float, dur: float, fx: float) -> list[Beat]:',
 'def beats_from_directions(directions: Sequence[tuple], narration: str, audio_s: float, dur: float, fx: float,\n                          enter: str = "walk") -> list[Beat]:'),
('    walk = min(WALK_IN_PX / WALK_SPEED, 0.4 * dur)\n    times = sync.word_times(',
 '    walk = min(WALK_IN_PX / WALK_SPEED, 0.4 * dur) if enter == "walk" else 0.0\n    times = sync.word_times('),
('    beats = [Beat("walk", 0.0, walk, x_to=fx)]\n    beats += [Beat(a, t, e) for (t, a), e in zip(starts, ends)]',
 '    beats = [Beat("walk", 0.0, walk, x_to=fx)] if enter == "walk" else []\n    beats += [Beat(a, t, e) for (t, a), e in zip(starts, ends)]'),
('    _cache: dict = field(default_factory=dict, repr=False)\n',
 '    enter: str = "walk"                              # "walk" | "stand" (see motion_planner.ENTER_EVERY)\n    _cache: dict = field(default_factory=dict, repr=False)\n'),
('beats = beats_from_directions(self.directions, self.narration, audio, dur, st.fx)',
 'beats = beats_from_directions(self.directions, self.narration, audio, dur, st.fx, enter=self.enter)'),
('beats = choreograph(self.pose_name, dur, st.fx, st.s, self.role, st.energy)',
 'beats = choreograph(self.pose_name, dur, st.fx, st.s, self.role, st.energy, enter=self.enter)'),
('mood: Optional[str] = None, hat: str = "none", shadow: Optional[tuple] = None) -> StickmanLayer:',
 'mood: Optional[str] = None, hat: str = "none", shadow: Optional[tuple] = None,\n                   enter: str = "walk") -> StickmanLayer:'),
('mood=mood, hat=hat, shadow=shadow, seed=seed if seed',
 'mood=mood, hat=hat, shadow=shadow, enter=enter, seed=seed if seed'),
],
"modules/visual_engine/engine.py": [
('energy=base_plan.energy, mirror=base_plan.mirror)',
 'energy=base_plan.energy, mirror=base_plan.mirror, enter=base_plan.enter)'),
('hat=hat_for(self.domain), shadow=FIGURE_SHADOW)',
 'hat=hat_for(self.domain), shadow=FIGURE_SHADOW, enter=self.plan.enter)'),
],
"modules/visual_engine/kits.py": [
('"generic": ("bulb", "book", "bars_up", "clock", "brain"),',
 '"generic": ("bulb", "book", "bars_up", "clock", "brain", "sprout", "tree", "heart", "signal"),'),
],
"modules/visual_engine/topic.py": [
('"học sinh", "học tập", "trường học", "kiến thức"]),',
 '"học sinh", "học tập", "trường học", "kiến thức", "luyện tập", "kỹ năng", "nghiên cứu", "bài học",\n                            "practice", "skill", "research"]),'),
('"nhịp", "giờ", "thói quen"]),',
 '"nhịp", "giờ", "thói quen", "kiên trì", "kiên nhẫn", "mỗi ngày", "patience"]),'),
],
"modules/reason/research.py": [
('''- Each "text" is ONE complete sentence of {lo_w}-{hi_w} words (aim for about 16). No lists, no headings, no questions
  except possibly the first hook.''',
 '''- Each "text" is ONE complete sentence of {lo_w}-{hi_w} words (about 16 on average). Vary the length on purpose, some
  short and punchy, some longer, and vary how sentences begin: never start two sentences in a row with the same word or
  linking phrase, and avoid filler openers such as "Furthermore" or "Ngoài ra". No lists, no headings, no questions
  except possibly the first hook.
- Where an idea can be pictured, name the concrete thing a viewer would see (a clock, a seed, a basket, a book) instead of
  an abstract noun, because the video draws the objects that the sentence names.'''),
('sentences (an everyday example or an analogy a teenager understands), and 1-2 "summary" sentences.',
 'sentences (a concrete everyday scene with a person, a place and something they do or notice, or a vivid analogy a\n  teenager understands; show it, do not just state it), and 1-2 "summary" sentences.'),
],
"tests/test_director.py": [
('compose_topic_scene(sc(0), NARR, prof, ST, 1, 6, directions=[("surprised", 0), ("idea", 4)])',
 'compose_topic_scene(sc(0), NARR, prof, ST, 4, 6, directions=[("surprised", 0), ("idea", 4)])'),
],
}


def main() -> int:
    root = Path(".")
    plan, problems = {}, []
    for rel, edits in PATCHES.items():
        p = root / rel
        if not p.exists():
            problems.append(f"{rel}: file not found (run from the repo root)")
            continue
        text = p.read_text(encoding="utf-8")
        for old, new in edits:
            if new in text:
                continue
            n = text.count(old)
            if n != 1:
                problems.append(f"{rel}: anchor found {n} times (need exactly 1): {old[:70]!r}")
            else:
                text = text.replace(old, new)
        plan[rel] = text
    if problems:
        print("NOTHING WRITTEN. Problems:\n  " + "\n  ".join(problems))
        return 1
    for rel, text in plan.items():
        p = root / rel
        if text != p.read_text(encoding="utf-8"):
            p.write_text(text, encoding="utf-8")
            print("patched          ", rel)
        else:
            print("already patched  ", rel)
    print("Next: py -m pytest -q")
    return 0


if __name__ == "__main__":
    sys.exit(main())
