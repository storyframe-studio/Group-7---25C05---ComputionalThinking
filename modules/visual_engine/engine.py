"""The engine: topic profile + scene -> a drawn, moving, synchronised scene.

  select_objects   which objects explain THIS scene: the concepts its narration mentions (in order), then the objects
                   an AI picker read into the scene (modules/ai/object_picker.py, optional), topped up first from the
                   concepts of the whole video and then from the domain pool, never the same set as the last two scenes
  TopicScene       what `compose_topic_scene` returns. It has the interface that render.py and the report expect
                   from an animated scene (base, layers via make_renderer, plan, layout "cutout:<objects>").
                   Its layers are built when the real durations are known, so each object can appear at the
                   moment the narrator says its word (sync.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from PIL import Image, ImageDraw

from core.models import Scene
from modules.video import animation
from modules.video.camera import pan_s
from modules.video.animation import (GROUND_Y, AnimatedScene, Layer, LayerRenderer, Stage, Track, character_layers)
from modules.video.stickman import hat_for
from modules.video.composer import Style
from modules.video.motion_planner import MotionPlan, plan_motion
from modules.visual_engine import layout, sync, transitions
from modules.visual_engine.kits import POOLS, draw_backdrop, draw_planes
from modules.visual_engine.objects import OBJECTS, Ctx
from modules.visual_engine.topic import CONCEPT_DOMAINS, TopicProfile, find_concepts, trend_of

MAX_OBJECTS = 3
MAX_OBJECTS_WITH_WIDE = 2
RECENT = 2                                       # a scene may not repeat the object set of the last RECENT scenes
STAGE_MARGIN = 100
FILLER_ONLY_WHEN_EMPTY = True                    # v4: no filler object next to an object the narration mentions
SECOND_ROOM = 200                                # v4 phase 4: px the objects give up for the second figure
SECOND_EDGE = 200                                # ... which stands this far from the edge opposite the presenter
AIM_GROUND, AIM_AIR = -12.0, 20.0               # v4: degrees the figure's hand goes down / up to reach an object
SHOW_PULSE = 0.14                                # v4: an object grows this much when the figure presents / points at it
RELAX_REPEAT = True                             # v3: when no fresh object exists, differing from the LAST scene is enough


@dataclass(frozen=True)
class Choice:
    key: str
    word_index: Optional[int]                    # first word of the narration that mentions it (None: filler)


FIGURE_SHADOW = (60, 60, 90, 80)          # RGBA of the presenter's ground shadow

def _wide(keys) -> bool:
    return any(OBJECTS[k].wide for k in keys)


def _domains(key: str, domain: str) -> tuple:
    return CONCEPT_DOMAINS.get(key, (domain,))


def _normalise(found: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Planets bring their own sun; Earth next to 'planet' is the same system."""
    keys = {k for k, _ in found}
    drop = set()
    if keys & {"planet", "earth"}:
        drop.add("sun")
    if {"planet", "earth"} <= keys:
        drop.add("planet")
    if "plane" in keys:                          # one flying thing is enough
        drop.add("bird")
    return [(k, i) for k, i in found if k not in drop]


def select_objects(narration: str, claim_text: str, profile: TopicProfile, index: int, explain_pattern: str,
                   recent: Sequence[tuple], hints: Sequence[tuple] = (), plan_first: bool = False) -> list[Choice]:
    """hints: [(object key, word index or None)] read into this scene by the AI picker. The keyword matches come
    first (deterministic); the hints add what the keyword lists do not know (unusual topics, paraphrases).
    plan_first (v4 storyboard): the hints are a PLAN the figure's gestures refer to, so they come first and are never
    dropped for a keyword match; keyword objects only fill the free places."""
    if plan_first and any(k in OBJECTS for k, _ in hints):
        return _plan_objects(narration or claim_text, profile, hints)
    found = _normalise(find_concepts(narration or claim_text, profile.vietnamese))
    if not found and claim_text and claim_text != narration:
        found = [(k, None) for k, _ in _normalise(find_concepts(claim_text, profile.vietnamese))]
    known = {k for k, _ in found}
    for k, i in hints:
        if k in OBJECTS and k not in known:
            found.append((k, i))
            known.add(k)
    found = _normalise(found)
    # concepts of the video's domain win: two of them are enough, so a stray "rises" cannot add a chart to a sleep scene
    # AI-designed objects (glyphs.py, key "x_...") were drawn for THIS topic: they count as in-domain
    indomain = [h for h in found if profile.domain in _domains(h[0], profile.domain)]
    if profile.domain != "generic" and len(indomain) >= 2:
        found = indomain
    found.sort(key=lambda h: (profile.domain not in _domains(h[0], profile.domain), 9999 if h[1] is None else h[1]))
    chosen = [Choice(k, i) for k, i in found if k in OBJECTS]
    cap = MAX_OBJECTS_WITH_WIDE if _wide([c.key for c in chosen[:MAX_OBJECTS]]) else MAX_OBJECTS
    chosen = sorted(chosen[:MAX_OBJECTS], key=lambda c: 9999 if c.word_index is None else c.word_index)
    while len(chosen) > cap:                                   # keep the wide object, drop the latest other one
        chosen.pop(max(range(len(chosen)), key=lambda i: (not OBJECTS[chosen[i].key].wide, i)))
    # filler: first what the whole video talks about (a car video shows cars, gauges...), then the domain kit
    pool = list(dict.fromkeys([k for k in profile.concepts[:4] if k in OBJECTS] + [k for k in POOLS[profile.domain] if k in OBJECTS]))
    keys = [c.key for c in chosen]
    # v4: a scene that already shows what the narrator says gets NO filler (a filler next to it is noise and made the
    # video's most frequent concept - e.g. the brain - appear in almost every scene). Empty scenes still get two.
    want = 1 if (_wide(keys) or (FILLER_ONLY_WHEN_EMPTY and chosen)) else 2
    if explain_pattern == "trend" and "bars_up" in pool and "bars_up" not in keys and len(chosen) < cap and not _wide(keys):
        chosen.append(Choice("bars_up", None))
    avoid = {k for sig in recent for k in sig}
    i = 0
    while len(chosen) < want and i < 2 * len(pool):             # top up from the domain pool, rotating with the scene index
        k = pool[(index * 2 + i) % len(pool)]
        i += 1
        # v4: a filler is never a wide object - an animal walking through a scene about people reads as "people = animals"
        if k in [c.key for c in chosen] or (k in avoid and i <= len(pool)) or OBJECTS[k].wide:
            continue
        chosen.append(Choice(k, None))
    sig = tuple(sorted(c.key for c in chosen))
    if sig in recent:                                          # same picture as a recent scene: change it
        used = {c.key for c in chosen}
        for k in pool:
            if k in used or k in avoid or OBJECTS[k].wide:
                continue
            if len(chosen) == 1:                               # a lone wide object (a planet system): add a companion
                chosen.append(Choice(k, None))
            else:                                              # swap the last filler (or the last object)
                victim = max(range(len(chosen)), key=lambda j: (chosen[j].word_index is None, j))
                chosen[victim] = Choice(k, None)
            break
    if RELAX_REPEAT and recent and tuple(sorted(c.key for c in chosen)) == recent[-1]:
        used, last = {c.key for c in chosen}, set(recent[-1])
        for k in pool:                                         # every fresh object was used in the last two scenes
            if k in used or k in last or OBJECTS[k].wide:
                continue
            if len(chosen) == 1:
                chosen.append(Choice(k, None))
            else:
                victim = max(range(len(chosen)), key=lambda j: (chosen[j].word_index is None, j))
                chosen[victim] = Choice(k, None)
            break
    return chosen


def _plan_objects(text: str, profile: TopicProfile, hints: Sequence[tuple]) -> list[Choice]:
    """The storyboard's objects first (in its order), then keyword objects while there is room; at most one wide."""
    chosen: list[Choice] = []
    for k, i in list(hints) + [(k, i) for k, i in _normalise(find_concepts(text, profile.vietnamese))]:
        if k not in OBJECTS or any(c.key == k for c in chosen):
            continue
        if OBJECTS[k].wide and _wide([c.key for c in chosen]):
            continue
        chosen.append(Choice(k, i))
    cap = MAX_OBJECTS_WITH_WIDE if _wide([c.key for c in chosen]) else MAX_OBJECTS
    chosen = chosen[:cap]                                       # the plan's objects are first, so they stay
    return sorted(chosen, key=lambda c: 9999 if c.word_index is None else c.word_index)


def _pulse_layers(layers: Sequence[Layer], u: float, amp: float = SHOW_PULSE, span: float = 0.07) -> list[Layer]:
    """The same layers, briefly bigger around u (the figure presents / points at this object)."""
    from dataclasses import replace as _replace
    out = []
    for l in layers:
        tr = l.scale
        us = sorted({k[0] for k in tr.keys} | {min(1.0, max(0.0, u + span * f)) for f in (-1, -0.5, 0, 0.5, 1, 1.6)})
        keys = []
        for x in us:
            d = abs(x - u) / span
            bump = max(0.0, 1.0 - d) ** 2 if x >= u - span else 0.0
            keys.append((x, tr(x) * (1.0 + amp * bump)))
        out.append(_replace(l, scale=Track(tuple(keys), ease=False)))
    return out


def _variant(key: str, narration: str, tags: Sequence[str] = ()) -> str:
    low = narration.lower()
    if key == "animal" and ("elephant" in low or " voi " in f" {low} "):
        return "elephant"
    if key == "car" and "sport" in tags:
        return "sport"
    if key == "sound" and "music" in tags:
        return "music"
    return ""


@dataclass
class TopicScene:
    """A scene of the ANIMATION format drawn by the topic-aware engine (same interface as AnimatedScene)."""
    scene_id: int
    plan: MotionPlan
    base: Image.Image
    claim_text: str
    narration: str
    domain: str
    choices: list[Choice]
    actor: bool
    mirror: bool
    accent: tuple
    accent2: tuple
    trend: int = 1
    vietnamese: bool = False
    layout: str = ""
    requested_layout: Optional[str] = None
    labels: list = field(default_factory=list)                 # nothing is drawn as text
    min_font_used: int = 0
    warnings: list[str] = field(default_factory=list)
    overflow: bool = False
    sync_log: list[dict] = field(default_factory=list)
    directions: Optional[list] = None                          # AI director: [(action, from_word)] for the figure
    clips: Optional[dict] = None                               # mocap clips by action (modules/video/mocap.py)
    tags: tuple = ()                                           # drawing variants of the video (TopicProfile.tags)
    mood: Optional[str] = None                                 # v4 storyboard: the figure's resting face in this scene
    location: Optional[str] = None                             # v4 phase 2: the storyboard place (render: longer fade)
    second: Optional[tuple] = None                             # v4 phase 4: (kind, [(action, word, face)]) of a 2nd figure
    planes: tuple = ()                                         # parallax: the backdrop as layers (kits.draw_planes)
    link: Optional[transitions.Link] = None                    # connected scenes: how it joins its neighbours
    _built: dict = field(default_factory=dict, repr=False)
    _pictures: dict = field(default_factory=dict, repr=False)   # per built key: (appear_s, layers) of each object

    @property
    def objects(self) -> tuple[str, ...]:
        return tuple(c.key for c in self.choices)

    @property
    def signature(self) -> tuple:
        return tuple(sorted(self.objects))

    def region(self, st: Style) -> tuple[float, float]:
        w = st.size[0]
        if not self.actor:
            return STAGE_MARGIN, w - STAGE_MARGIN
        room = SECOND_ROOM if self.second else 0
        return (STAGE_MARGIN + room, w - 520) if self.mirror else (520, w - STAGE_MARGIN - room)

    def slots(self, st: Style) -> list[float]:
        """The x of every object, in the order of `choices`."""
        x0, x1 = self.region(st)
        slot_w = (x1 - x0) / max(1, len(self.choices))
        return [x0 + slot_w * (i + 0.5) for i in range(len(self.choices))]

    def _ctx(self, i: int, u0: float, st: Style) -> Ctx:
        ch, xs, (x0, x1) = self.choices[i], self.slots(st), self.region(st)
        return Ctx(x=xs[i], gy=GROUND_Y, u0=u0, accent=self.accent, accent2=self.accent2, energy=self.plan.energy,
                   slot_w=(x1 - x0) / max(1, len(self.choices)), x0=x0, x1=x1,
                   variant=_variant(ch.key, self.narration, self.tags), trend=self.trend,
                   partners=tuple(x for j, x in enumerate(xs) if j != i),
                   rain=ch.key == "cloud" and self.domain == "weather")

    def placed(self, i: int, st: Style) -> tuple[float, float, float]:
        """(centre, shift, scale) of object i (layout.placement). Measured on a reference build, so it does not
        depend on the scene's length and the next scene knows where a kept object stood."""
        w = st.size[0]
        fx = (w - 300 if self.mirror else 300) if self.actor else None
        second = (SECOND_EDGE if self.mirror else w - SECOND_EDGE) if self.actor and self.second else None
        x, half = self.slots(st)[i], (self.region(st)[1] - self.region(st)[0]) / max(1, len(self.choices)) / 2
        found = layout.extent(OBJECTS[self.choices[i].key].build(self._ctx(i, 0.05, st)), 0.5)
        return layout.placement(found, (x - half, x + half), layout.clear_area(fx, second, w))

    def build_layers(self, duration_s: float, audio_s: float, st: Style) -> list[Layer]:
        key = (round(duration_s, 3), round(audio_s, 3))
        if key in self._built:
            return self._built[key]
        D = max(duration_s, 1e-6)
        times = sync.word_times(self.narration, min(audio_s, duration_s))
        x0, x1 = self.region(st)
        n = max(1, len(self.choices))
        slot_w = (x1 - x0) / n
        xs = self.slots(st)
        link = self.link
        s_side = -1 if self.mirror and self.actor else 1
        pulled = None                                          # connected: the first new object comes with the pull
        if link and link.entering:                             # only one that is named as the scene starts
            pulled = next((i for i, c in enumerate(self.choices) if c.key not in link.from_x
                           and (sync.mention_time(times, c.word_index) or 0.0) <= transitions.EARLY_S), None)
        layers: list[Layer] = []
        self.sync_log = []
        pictures: list = []
        shows = self._shows(times, D)                          # v4: {object key: [u]} when the figure shows it
        for i, ch in enumerate(self.choices):
            tm = sync.mention_time(times, ch.word_index)
            ta = sync.appear_time(tm, D, i)
            kept = bool(link and link.entering and ch.key in link.from_x)
            if kept or i == pulled:
                ta = 0.0                                       # already there / on its way in when the scene starts
            ctx = self._ctx(i, min(sync.LATEST, max(0.03, ta / D)), st)
            built = OBJECTS[ch.key].build(ctx)
            where = self.placed(i, st)                         # in its own lane, clear of the figures
            built = layout.place(built, where, GROUND_Y)
            for u_show in shows.get(ch.key, ()):
                if u_show >= ctx.u0 + 0.02:                    # only once it is on screen
                    built = _pulse_layers(built, u_show)
            if link:
                built = transitions.move_object(built, link, ch.key, xs[i] + where[1], ctx.u0, D, s_side, st.size[0], i == pulled)
            layers += built
            pictures.append((ctx.u0 * D, tuple(built)))
            self.sync_log.append({"object": ch.key, "mention_s": None if tm is None else round(tm, 3),
                                  "appear_s": round(ctx.u0 * D, 3), "word": None if ch.word_index is None else times[ch.word_index][0],
                                  **({"kept": True} if kept else {})})      # on screen since the scene before
        if self.actor:
            s = -1 if self.mirror else 1
            stage = Stage(fx=st.size[0] - 300 if self.mirror else 300, cx=(x0 + x1) / 2, s=s, gy=GROUND_Y,
                          accent=self.accent, accent2=self.accent2, energy=self.plan.energy)
            layers += character_layers(stage, self.plan.pose, role=self.plan.role, narration=self.narration,
                                       audio_s=min(audio_s, duration_s), directions=self._figure_directions(), clips=self.clips,
                                       hat=hat_for(self.domain), shadow=FIGURE_SHADOW, enter=self.plan.enter,
                                       mood=self.mood)
            if link:
                fig, m = layers[-1], transitions.move_s(D)
                fig.step_px = transitions.STEP_PX
                fig.push_s = m if link.push else 0.0
                fig.pull_s = m if link.pull else 0.0
                fig.pull_empty = pulled is None
                named = next((e["appear_s"] for e in self.sync_log if e["word"] is not None), None)
                if link.may_visit:
                    transitions.plan_visit(fig, named, x1 if s < 0 else x0, D, link)
            if self.second:
                layers.append(self._second_figure(stage, st, audio_s, duration_s))
        layers.sort(key=lambda l: l.z)
        self._built[key] = layers
        self._pictures[key] = tuple(pictures)
        return layers

    # ---- v4 phase 4: the second figure
    def _second_figure(self, stage: Stage, st: Style, audio_s: float, duration_s: float) -> Layer:
        """A silent listener on the far side of the objects, facing the presenter. It only reacts (nod, think, laugh...)."""
        from modules.video.stickman import SECOND_KINDS, stickman_layer
        kind, reactions = self.second
        size, hat, color = SECOND_KINDS.get(kind, SECOND_KINDS["listener"])
        n = len(self.narration.split())
        dirs = [tuple(r) for r in reactions] or [("idle", 0, None), ("nod", max(1, n // 2), None)]
        st2 = Stage(fx=SECOND_EDGE if self.mirror else st.size[0] - SECOND_EDGE, cx=stage.cx, s=-stage.s, gy=GROUND_Y,
                    accent=self.accent, accent2=self.accent2, energy=self.plan.energy)
        return stickman_layer(st2, "think", narration=self.narration, audio_s=min(audio_s, duration_s), directions=dirs,
                              mood=self.mood, hat=hat, shadow=FIGURE_SHADOW, enter="stand", silent=True, size=size,
                              color=color, name="stickman2", z=3)

    # ---- v4 storyboard: gestures that show an object
    def _figure_directions(self) -> Optional[list]:
        """Directions for the figure: (action, word) or, from the storyboard, (action, word, face, aim) with the aim
        computed from WHERE the target object is (on the ground: hand lower; in the air: hand higher)."""
        if not self.directions:
            return self.directions
        keys = set(self.objects)
        out = []
        for d in self.directions:
            if len(d) < 4:
                out.append(tuple(d))
                continue
            action, w, face, target = d[0], d[1], d[2], d[3]
            aim = 0.0
            if target in keys:
                aim = AIM_GROUND if OBJECTS[target].ground else AIM_AIR
            out.append((action, w, face, aim))
        return out

    def _shows(self, times, D: float) -> dict:
        out: dict = {}
        for d in self.directions or ():
            if len(d) >= 4 and d[3] in self.objects and d[0] in ("point", "present") and 0 <= d[1] < len(times):
                out.setdefault(d[3], []).append(min(0.97, max(0.0, (times[d[1]][1] + 0.25) / D)))
        return out

    def make_renderer(self, duration_s: float, audio_s: float, index: int, st: Style) -> LayerRenderer:
        layers = self.build_layers(duration_s, audio_s, st)
        words = sync.word_times(self.narration, min(audio_s, duration_s))
        camera, settled = self.camera_plan(index, st), 1.0
        if self.link:                                          # wide at both joins
            m = transitions.move_s(duration_s)
            camera = replace(camera, settle_in=transitions.CAMERA_IN_S,
                             settle_out=m + 0.2 if self.link.leaving else transitions.CAMERA_IN_S,
                             hold_in=pan_s(duration_s) if self.link.pan else 0.0)
            if self.link.leaving:
                settled = max(0.0, 1.0 - m / max(duration_s, 1e-6))
        renderer = LayerRenderer(AnimatedScene(scene_id=self.scene_id, plan=self.plan, base=self.base, layers=layers,
                                               claim_text=self.claim_text, layout=self.layout,
                                               camera=camera, planes=self.planes, settled_u=settled,
                                               pictures=self._pictures[(round(duration_s, 3), round(audio_s, 3))],
                                               breaks=tuple(after[1] for word, after in zip(words, words[1:])
                                                            if word[0][-1] in ",;:")), duration_s, st)
        if st.fast_cuts:
            renderer.cut()
        return renderer

    def camera_plan(self, index: int, st: Style):
        """The shot of this scene (modules/video/camera.py): towards the figure and the objects of this scene."""
        from modules.video.camera import plan_camera
        x0, x1 = self.region(st)
        fx = st.size[0] - 300 if self.mirror else 300
        plan = plan_camera(index, self.plan.role, self.plan.energy, fx, (x0 + x1) / 2, GROUND_Y,
                           pose=self.plan.pose, actor=self.actor)
        zoom = max(plan.z0, plan.z1)
        if not self.actor or zoom <= 1.0:
            return plan
        # a zoom must not cut the figure or the objects: keep both ends of the stage content inside the crop
        w = st.size[0]
        left, right = min(x0, fx - 100), max(x1, fx + 100)
        k = 1.0 - 1.0 / zoom
        lo, hi = (right - w / zoom) / k, left / k
        if lo > hi:                                            # content wider than the crop: centre on it
            lo = hi = (lo + hi) / 2
        return replace(plan, ax0=min(hi, max(lo, plan.ax0)), ax1=min(hi, max(lo, plan.ax1)))


def compose_topic_scene(scene: Scene, claim_text: str, profile: TopicProfile, st: Style = Style(), index: int = 0,
                        total: int = 1, recent: Sequence[tuple] = (), directions: Optional[list] = None, clips: Optional[dict] = None,
                        backdrop: Optional[Image.Image] = None, variant: int = 0, hints: Sequence[tuple] = (),
                        palette: Optional[tuple] = None, mood: Optional[str] = None, plan_first: bool = False,
                        location: Optional[str] = None, exclude: Sequence[str] = (),
                        second: Optional[tuple] = None, anchor: Optional[tuple] = None) -> TopicScene:
    """anchor (connected scenes): (scene_id, index, accent, mirror) of the first scene of this place; its scenery and
    its side of the stage are used."""
    base_plan = plan_motion(scene, index, total)
    choices = select_objects(scene.narration, claim_text, profile, index, scene.explain_pattern, recent, hints,
                             plan_first=plan_first)
    if exclude:                                                # v4 phase 3: the critic found these wrong for this scene
        kept = [c for c in choices if c.key not in exclude]
        choices = kept or choices                              # never leave the scene without a picture
    if second:                                                 # v4 phase 4: room for a second figure: 2 objects, none wide
        if not profile.actor or _wide([c.key for c in choices]):
            second = None
        else:
            choices = choices[:2]
    actor = profile.actor
    plan = MotionPlan(scene_id=scene.scene_id, role=base_plan.role, pose=base_plan.pose if actor else "none",
                      prop="+".join(c.key for c in choices), energy=base_plan.energy, mirror=base_plan.mirror, enter=base_plan.enter)
    if st.connected:                            # the figure stays on stage: it only walks in at the very start
        plan = replace(plan, enter="walk" if index == 0 else "stand",
                       mirror=anchor[3] if anchor else plan.mirror)
    accent, accent2 = st.accent(scene.facet), st.accent(scene.facet, 2)
    look = (profile.domain, st, scene.facet, scene.scene_id, index, total, accent)
    drawn = dict(art=backdrop, variant=variant, palette=palette, scenery=anchor[:3] if anchor else None)
    base = draw_backdrop(*look, **drawn)
    planes = draw_planes(*look, **drawn) if st.parallax else ()
    if actor and animation.RIG != "jointed":    # the jointed figure draws its own shadow, which walks with it
        d = ImageDraw.Draw(base, "RGBA")
        fx = st.size[0] - 300 if plan.mirror else 300
        d.ellipse((fx - 70, GROUND_Y - 2, fx + 70, GROUND_Y + 12), fill=FIGURE_SHADOW)
        planes = ()                             # ... which the planes do not have: that figure stays flat
    trend = trend_of(scene.narration or claim_text) or profile.trend or 1
    return TopicScene(scene_id=scene.scene_id, plan=plan, base=base, claim_text=claim_text, narration=scene.narration,
                      domain=profile.domain, choices=choices, actor=actor, mirror=plan.mirror, accent=accent,
                      accent2=accent2, trend=trend, vietnamese=profile.vietnamese, layout=f"cutout:{plan.prop}",
                      requested_layout=scene.layout, directions=directions, clips=clips, tags=tuple(profile.tags),
                      mood=mood, location=location, second=second, planes=planes)


def compose_topic_scenes(scenes: Sequence[Scene], profile: TopicProfile, st: Style = Style(),
                         directions: Optional[dict] = None, clips: Optional[dict] = None,
                         backdrop: Optional[Image.Image] = None, variant: int = 0,
                         picks: Optional[dict] = None, palette: Optional[tuple] = None,
                         moods: Optional[dict] = None, plan_first: bool = False,
                         scene_backdrops: Optional[dict] = None, scene_palettes: Optional[dict] = None,
                         locations: Optional[dict] = None, exclude: Optional[dict] = None,
                         seconds: Optional[dict] = None) -> dict[int, TopicScene]:
    """All scenes of a video, in order, so a scene can avoid repeating the pictures of the previous ones.
    picks: scene_id -> [(object key, word index)] from the AI object picker (optional); the keys may be AI-designed
    objects (glyphs.py, "x_...").  palette: the topic's (sky top, sky bottom, ground) colours (optional).
    v4 phase 2: scene_backdrops / scene_palettes / locations (scene_id -> picture / colours / place id) give each scene
    the background of ITS place; scenes missing from them use `backdrop` / `palette`."""
    out: dict[int, TopicScene] = {}
    recent: list[tuple] = []
    total = len(scenes)
    groups = [(locations or {}).get(sc.scene_id) for sc in scenes]
    if st.connected:
        groups = transitions.runs(groups)                      # a long place is shown from a new view every few scenes
    anchor = None
    for i, sc in enumerate(scenes):
        if st.connected and (i == 0 or groups[i] != groups[i - 1]):
            side = plan_motion(scenes[0], 0, total).mirror     # one side all video: only the stage pans
            anchor = (sc.scene_id, i, st.accent(sc.facet), side)
        ts = compose_topic_scene(sc, sc.narration, profile, st, i, total, recent, (directions or {}).get(sc.scene_id), clips,
                                 backdrop=(scene_backdrops or {}).get(sc.scene_id, backdrop),
                                 variant=variant + (2 * groups[i][1] if st.connected else 0),
                                 hints=(picks or {}).get(sc.scene_id, ()),
                                 palette=(scene_palettes or {}).get(sc.scene_id, palette), mood=(moods or {}).get(sc.scene_id),
                                 plan_first=plan_first, location=(locations or {}).get(sc.scene_id),
                                 exclude=tuple((exclude or {}).get(sc.scene_id, ())),
                                 second=(seconds or {}).get(sc.scene_id), anchor=anchor)
        out[sc.scene_id] = ts
        recent = (recent + [ts.signature])[-RECENT:]
    if st.connected:
        transitions.link_scenes(list(out.values()), groups, st)
    return out
