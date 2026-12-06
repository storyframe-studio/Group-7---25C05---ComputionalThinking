"""Jointed stick figure for the ANIMATION format: a 2D skeleton, a library of actions and lip-sync.

The older cut-out figure (`animation.character_layers(..., rig="cutout")`) is four rigid sprites: the legs never
move and each arm is one stiff piece. This module draws a figure with real joints, every frame:

  skeleton   hip (root) -> torso -> neck -> head; shoulder -> elbow -> hand; hip -> knee -> foot.
             Angles are in degrees measured from "hanging straight down", positive = towards the side the figure
             faces (s = +1 faces right, s = -1 faces left). forearm angle = shoulder + elbow, shin angle = hip - knee.
             The lowest foot always stands on the ground line, so bending the knees really crouches the figure.
  Pose       one set of joint angles + root offset + face (expression, where the eyes look)
  ACTIONS    action name -> function (t, dur, energy, ctx) -> Pose. t is seconds since the action started.
             idle, talk, walk, run, wave, point, think, idea, shrug, cheer, jump, surprised, nod
  Beat       one step of the choreography: (action, t0, t1) in seconds, plus where the figure walks to.
             `choreograph` turns the Motion Planner's pose (wave / point / think / shrug) and the scene role into
             beats; `script=` lets a caller (later: an AI director) give the beats directly.
             Between two beats the poses are blended for BLEND_S seconds, so there are no jumps.
  lip-sync   the mouth opens and closes once per syllable while a word is spoken (word times from
             visual_engine.sync, the same timing the objects use) and stays closed in the pauses.
  blink      every 2.6-4.4 s (deterministic: the same scene gives the same frames).
  v2         faces: + angry, smirk (half smile), laugh (big laugh), sweat (worried with a sliding sweat drop);
             actions: + laugh, angry, nervous, smug; `mood` = the face used where an action has no face of its own;
             `hat` = a hat for the figure's role (HATS, `hat_for(domain)`);
             secondary motion added on top of every action (`secondary`): a wind-up (anticipation) just before a big
             gesture, a damped settle when the figure stops walking, slow breathing while it stands;
             `impacts(dur)` tells the camera when to shake (landing a jump, surprise, cheer, idea, stomp).
  v3         calmer and more expressive: `talk` no longer waves on a sine wave; it changes hand shape (GESTURES) on
             the ACCENTS of the narration (`accent_times`: phrase starts, long words) and HOLDS it, with a small
             down-beat, nod and eyebrow lift on the stressed word (`emphasis`). Held actions (point, surprised,
             shrug, angry, idle...) reach their pose and stay still instead of trembling. Faces: eyebrows on every
             expression (they lift with `Pose.brow`), eyes that look at the prop (`Pose.gaze`) or drift in small
             held jumps (`eye_drift`), mouths shaped by the expression while talking; new action + face `sad`.

`StickmanLayer` is a `Layer` with a `paint(img, u, t, dur)` method; `LayerRenderer` calls it instead of pasting a
sprite. Everything is drawn by code with Pillow: no network, no GPU, no AI picture.

ASSUMPTIONS (our own choices, not measured): proportions, stride length, syllable count by vowel groups,
blend time, blink interval, wind-up / settle sizes and times, hat shapes and the domain -> hat table.
"""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field, fields, replace
from typing import Callable, Optional, Sequence

from PIL import Image, ImageDraw

from modules.video.animation import INK, WHITE, Layer, Stage, hold, smooth
from modules.video.composer import over

SS = 2                                  # supersampling of the figure canvas
THIGH, SHIN = 56.0, 54.0                # leg = 110 px (the cut-out figure's hip was 106 px above the ground)
TORSO, NECK_HEAD, HEAD_R = 98.0, 34.0, 30.0
SHOULDER_DROP = 10.0                    # shoulders sit this far below the neck, along the torso
UPPER_ARM, FOREARM = 50.0, 46.0
LINE_W, HAND_R = 9.0, 7.0
BLEND_S = 0.28                          # pose blend between two beats
WALK_IN_PX = 260.0                      # the figure walks in from this far off its spot (the cut-out figure slid 260 px)
WALK_SPEED = 210.0                      # px per second while walking in (1.24 s for WALK_IN_PX)
STRIDE_PX = 4 * (THIGH + SHIN) * math.sin(math.radians(26))   # ground covered by one full walk cycle (two steps)

EXPRESSIONS = ("neutral", "happy", "think", "worried", "surprised", "angry", "smirk", "laugh", "sweat", "sad")
ANTIC_S = 0.22                          # wind-up before a big gesture
SETTLE_S = 0.6                          # damped settle after the figure stops walking
SWEAT = (120, 190, 250)
HATS = ("none", "cap", "top_hat", "helmet", "nightcap", "explorer", "rain_hat", "headset", "hard_hat")
HAT_BY_DOMAIN = {"space": "helmet", "economy": "top_hat", "nature": "explorer", "sleep": "nightcap",
                 "weather": "rain_hat", "tech": "headset", "transport": "cap", "generic": "none"}
SHADOW_RX, SHADOW_RY = 70.0, 7.0      # ground shadow under the feet (the same size the backdrop used to bake in)
# v4 phase 4: the SECOND figure of a scene (a listener / learner / helper): kind -> (size, hat, line colour).
# It stands on the far side of the objects, faces the presenter, does not talk (closed mouth) and only reacts.
SECOND_KINDS = {"listener": (1.0, "none", (96, 74, 62)), "child": (0.72, "cap", (70, 96, 150)),
                "student": (0.9, "cap", (70, 110, 90)), "worker": (1.0, "hard_hat", (120, 84, 40)),
                "expert": (1.0, "explorer", (110, 70, 110))}
LISTEN_ACTIONS = ("idle", "nod", "think", "shrug", "surprised", "laugh", "cheer", "sad", "nervous", "smug", "angry",
                  "wave", "jump", "idea")

HAT_ROOM = 40.0                         # extra canvas above the head for a hat


def hat_for(domain: str) -> str:
    """The hat of the presenter for a topic domain (visual_engine.topic): fixed lookup, 'none' when unknown."""
    return HAT_BY_DOMAIN.get(domain, "none")


# ------------------------------------------------------------------ pose
@dataclass(frozen=True)
class Pose:
    lean: float = 0.0                   # torso, + = leans towards the facing side
    head: float = 0.0                   # head tilt relative to the torso
    sh_f: float = 10.0                  # front arm (the arm on the facing side): shoulder, elbow
    el_f: float = 8.0
    sh_b: float = -10.0                 # back arm
    el_b: float = -8.0
    hip_f: float = 11.0                 # legs: hip angle, knee bend (>= 0)
    kn_f: float = 0.0
    hip_b: float = -11.0
    kn_b: float = 0.0
    dx: float = 0.0                     # root offset (px); dy < 0 = in the air
    dy: float = 0.0
    expr: str = "neutral"
    look: float = 0.0                   # eyes: -1 look down .. +1 look up
    gaze: float = 0.0                   # eyes: -1 look back .. +1 look towards the facing side (at the prop)
    brow: float = 0.0                   # eyebrows: + raised (emphasis, interest), - lowered
    peek: float = 0.0                   # connected scenes: 0..1 the face turns further towards the objects


_NUMERIC = tuple(f.name for f in fields(Pose) if f.name != "expr")


def blend(a: Pose, b: Pose, w: float) -> Pose:
    """a -> b with weight w in [0, 1] (the expression switches half way)."""
    w = min(1.0, max(0.0, w))
    vals = {n: getattr(a, n) + (getattr(b, n) - getattr(a, n)) * w for n in _NUMERIC}
    return Pose(**vals, expr=b.expr if w >= 0.5 else a.expr)


def _dir(angle: float, s: int) -> tuple[float, float]:
    """Unit vector of a limb: 0 = straight down, +90 = towards the facing side, 180 = straight up."""
    r = math.radians(angle)
    return s * math.sin(r), math.cos(r)


def joints(pose: Pose, x: float, gy: float, s: int) -> dict[str, tuple[float, float]]:
    """Screen positions of every joint. The lowest foot stands on the ground (gy) unless dy lifts the figure."""
    legs = {}
    for side, hip_a, kn in (("f", pose.hip_f, pose.kn_f), ("b", pose.hip_b, pose.kn_b)):
        kx, ky = _dir(hip_a, s)
        fx, fy = _dir(hip_a - kn, s)
        legs[side] = ((kx * THIGH, ky * THIGH), (kx * THIGH + fx * SHIN, ky * THIGH + fy * SHIN))
    drop = max(legs["f"][1][1], legs["b"][1][1])             # how far the lowest foot is below the hip
    hip = (x + pose.dx, gy - drop + pose.dy)
    tx, ty = s * math.sin(math.radians(pose.lean)), -math.cos(math.radians(pose.lean))
    neck = (hip[0] + tx * TORSO, hip[1] + ty * TORSO)
    ha = math.radians(pose.lean + pose.head)
    head = (neck[0] + s * math.sin(ha) * NECK_HEAD, neck[1] - math.cos(ha) * NECK_HEAD)
    sh = (neck[0] - tx * SHOULDER_DROP, neck[1] - ty * SHOULDER_DROP)
    out = {"hip": hip, "neck": neck, "head": head, "shoulder": sh}
    for side, (knee, foot) in legs.items():
        out[f"knee_{side}"] = (hip[0] + knee[0], hip[1] + knee[1])
        out[f"foot_{side}"] = (hip[0] + foot[0], hip[1] + foot[1])
    for side, sa, ea in (("f", pose.sh_f, pose.el_f), ("b", pose.sh_b, pose.el_b)):
        ux, uy = _dir(sa + pose.lean, s)
        fx, fy = _dir(sa + ea + pose.lean, s)
        elbow = (sh[0] + ux * UPPER_ARM, sh[1] + uy * UPPER_ARM)
        out[f"elbow_{side}"] = elbow
        out[f"hand_{side}"] = (elbow[0] + fx * FOREARM, elbow[1] + fy * FOREARM)
    return out


# ------------------------------------------------------------------ actions
@dataclass(frozen=True)
class Ctx:
    """What an action may need besides time: the walk phase (radians), and lip-sync / talk beats.

    gesture / since / emph come from the ACCENTS of the narration (`accent_times`): gesture = index of the current
    accent (-1 before the first one), since = seconds since that accent's gesture began, emph = 0..1 pulse right on
    the stressed word. They let `talk` change its hand shape on the words instead of waving on a sine wave."""
    phase: float = 0.0
    talking: float = 0.0                # 0..1, how much the narrator is speaking right now
    gesture: int = -1
    since: float = 99.0
    emph: float = 0.0
    seed: int = 0


def _osc(t: float, hz: float, amp: float, off: float = 0.0) -> float:
    return amp * math.sin(2 * math.pi * hz * t + off)


def _bump(f: float) -> float:
    """0 -> 1 -> 0 over f in [0, 1]."""
    return math.sin(math.pi * min(1.0, max(0.0, f)))


def _ease_in(t: float, s: float) -> float:
    """0 -> 1 over s seconds (smooth), then holds 1."""
    return smooth(min(1.0, max(0.0, t / s)))


REST = dict(sh_f=9.0, el_f=12.0, sh_b=-9.0, el_b=-12.0)    # arms hanging relaxed, elbows a little bent


def act_idle(t, dur, e, c):
    """Standing still: a slow weight shift from leg to leg and a calm head. No arm movement of its own."""
    w = math.sin(2 * math.pi * 0.09 * t + 0.8)
    return Pose(lean=0.8 * w, head=1.5 * math.sin(2 * math.pi * 0.07 * t), hip_f=11 + 2.5 * w, hip_b=-11 + 2.5 * w,
                **REST)


# Talk gestures: (front shoulder, front elbow, back shoulder, back elbow, lean, head). Held between two accents.
GESTURES = {
    "rest":  (REST["sh_f"], REST["el_f"], REST["sh_b"], REST["el_b"], 0.0, 0.0),
    "ready": (14.0, 38.0, 2.0, 34.0, 1.0, 0.0),           # both hands loosely in front of the belly, between points
    "open":  (34.0, 58.0, 0.0, 26.0, 3.0, -2.0),          # one palm up towards the viewer: "here is the thing"
    "both":  (30.0, 60.0, -16.0, -34.0, 2.0, -3.0),       # both palms open a little: "all of this"
    "chop":  (42.0, 24.0, 0.0, 26.0, 5.0, 3.0),           # forearm down-forward: a firm point
    "count": (26.0, 98.0, 2.0, 30.0, 1.0, -4.0),          # hand raised, finger up: "first / one thing"
    "back":  (14.0, 34.0, -20.0, -44.0, -1.0, -4.0),      # the other hand opens instead
}
TALK_CYCLE = ("open", "ready", "chop", "both", "ready", "count", "back", "chop")   # no two neighbours are equal
GESTURE_IN_S = 0.32                     # a new hand shape is reached in this time, then held


def _gesture(c: Ctx, i: int) -> tuple:
    if i < 0:
        return GESTURES["ready"]
    return GESTURES[TALK_CYCLE[(c.seed + i) % len(TALK_CYCLE)]]


def act_talk(t, dur, e, c):
    """Explaining: one hand shape per accent of the narration (the shape changes ON the stressed word and is then
    held), a small down-beat of the hand and a nod on that word, eyebrows lift with the emphasis. When the narrator
    pauses, the hands sink back to rest. No continuous waving."""
    k = min(1.25, max(0.5, e)) * (0.25 + 0.75 * c.talking)
    w = smooth(min(1.0, c.since / GESTURE_IN_S))
    a, b = _gesture(c, c.gesture - 1), _gesture(c, c.gesture)
    g = [x + (y - x) * w for x, y in zip(a, b)]
    over = 0.06 * _bump(c.since / 0.5) if c.since < 0.5 else 0.0          # a tiny overshoot when the shape lands
    r = GESTURES["rest"]
    v = [rv + (gv - rv) * k * (1 + over) for rv, gv in zip(r, g)]
    em = c.emph * min(1.0, k)
    return Pose(lean=v[4] + 0.8 * math.sin(2 * math.pi * 0.2 * t) + 1.5 * em, head=v[5] + 4 * em,
                sh_f=v[0] + 4 * em, el_f=v[1] - 12 * em, sh_b=v[2], el_b=v[3], brow=0.7 * em)


def _walk_pose(phase: float, amp: float, lean: float, arm: float, elbow: float, bounce: float) -> Pose:
    sw = math.sin(phase)
    knee_f = max(0.0, math.sin(phase + math.pi / 2)) * amp * 1.5   # the leg that swings forward lifts its knee
    knee_b = max(0.0, math.sin(phase - math.pi / 2)) * amp * 1.5
    return Pose(lean=lean, head=-lean * 0.5, hip_f=amp * sw, kn_f=knee_f, hip_b=-amp * sw, kn_b=knee_b,
                sh_f=-arm * sw, el_f=elbow, sh_b=arm * sw, el_b=elbow,
                dy=-bounce * abs(math.cos(phase)))


def act_walk(t, dur, e, c):
    return _walk_pose(c.phase, 24.0, 4.0, 18.0 * min(1.2, e), 16.0, 3.0)


def act_run(t, dur, e, c):
    return _walk_pose(c.phase, 40.0, 14.0, 46.0 * min(1.2, e), 85.0, 8.0)


def act_wave(t, dur, e, c):
    """Hand up, waving from the elbow (not the whole arm); the head tilts with a warm smile."""
    up = _ease_in(t, 0.35)
    swing = _osc(t, 1.5, 20.0 * min(1.2, e)) * up
    return Pose(expr="happy", lean=-2 * up, head=-6 * up, brow=0.5 * up, sh_f=10 + 108 * up, el_f=8 + (40 + swing) * up,
                sh_b=REST["sh_b"], el_b=REST["el_b"])


def act_point(t, dur, e, c):
    """Reaches out fast with a small overshoot, then holds still; the eyes follow the hand to the prop."""
    up = _ease_in(t, 0.28)
    over = 5.0 * _bump((t - 0.22) / 0.3)
    return Pose(lean=5 * up, head=-4 * up, gaze=1.0 * up, brow=0.4 * up, sh_f=10 + 76 * up + over, el_f=8 - 6 * up,
                sh_b=-10 - 6 * up, el_b=-20 * up, hip_f=11 + 4 * up)


def act_think(t, dur, e, c):
    """Hand to the chin, head tilted, eyes up and away; a slow finger tap after a moment."""
    up = _ease_in(t, 0.45)
    tap = _osc(t, 0.9, 4.0) * _ease_in(t - 0.8, 0.4)
    return Pose(expr="think", look=0.8 * up, gaze=-0.6 * up, lean=-3 * up, head=12 * up,
                sh_f=10 + 30 * up, el_f=8 + 142 * up + tap,                       # hand to the chin
                sh_b=-10 + 26 * up, el_b=-8 + 98 * up)                            # other arm across the belly


def act_idea(t, dur, e, c):
    """'Got it!': eyebrows shoot up, a small hop and one finger up, then it holds."""
    up = _ease_in(t, 0.25)
    hop = _bump(t / 0.45) * 14 * min(1.2, e)
    return Pose(expr="happy", look=0.5 * up, brow=1.0 * up, head=-8 * up, sh_f=10 + 112 * up, el_f=8 + 42 * up,
                sh_b=-10 - 10 * up, el_b=REST["el_b"], dy=-hop)


def act_shrug(t, dur, e, c):
    """One shrug: palms open, shoulders pop up once and the head tilts; then the pose holds."""
    up = _ease_in(t, 0.3)
    pop = _bump(t / 0.55) * 4.0 * min(1.2, e)
    return Pose(expr="worried", brow=0.8 * up, gaze=-0.3 * up, head=14 * up, sh_f=10 + 32 * up + pop, el_f=8 + 92 * up,
                sh_b=-10 - 32 * up - pop, el_b=-8 - 92 * up, dy=-3 * up - pop)


def act_cheer(t, dur, e, c):
    """Arms up in a V, pumping with every hop (the arms move WITH the jump, not on their own)."""
    up = _ease_in(t, 0.3)
    hop_f = abs(math.sin(math.pi * 1.4 * t))
    hop = hop_f * 14 * min(1.2, e) * up
    knee = (1 - hop_f) * 18 * up
    pump = 6.0 * hop_f * up
    return Pose(expr="happy", look=0.4, brow=0.8 * up, sh_f=10 + 120 * up + pump, el_f=8 + 12 * up,
                sh_b=-10 - 120 * up - pump, el_b=-8 - 12 * up,                   # a V of both arms
                kn_f=knee, kn_b=knee, hip_f=11 + knee * 0.6, hip_b=-11 - knee * 0.6, dy=-hop)


def act_jump(t, dur, e, c):
    """Crouch, jump, land (one jump per 1.1 s)."""
    p = (t % 1.1) / 1.1
    if p < 0.3:                                               # crouch
        k = smooth(p / 0.3)
        return Pose(lean=8 * k, sh_f=10 - 30 * k, sh_b=-10 - 30 * k, hip_f=11 + 40 * k, kn_f=70 * k,
                    hip_b=-11 + 30 * k, kn_b=60 * k, brow=0.3 * k)
    if p < 0.8:                                               # in the air
        k = math.sin(math.pi * (p - 0.3) / 0.5)
        return Pose(expr="happy", brow=1.0, sh_f=130, el_f=10, sh_b=-130, el_b=-10, hip_f=20, kn_f=30, hip_b=-5,
                    kn_b=40, dy=-70 * e * k)
    k = 1 - smooth((p - 0.8) / 0.2)                           # land
    return Pose(lean=5 * k, hip_f=11 + 25 * k, kn_f=45 * k, hip_b=-11 + 20 * k, kn_b=40 * k)


def act_surprised(t, dur, e, c):
    """A jolt back with hands up, eyebrows high; then the body relaxes a little and freezes (no trembling)."""
    up = _ease_in(t, 0.15)
    relax = _ease_in(t - 0.6, 0.8)
    return Pose(expr="surprised", look=0.3, brow=1.0, lean=-9 * up + 4 * relax, head=-6 * up + 2 * relax,
                sh_f=10 + 70 * up - 14 * relax, el_f=8 + 60 * up, sh_b=-10 - 70 * up + 14 * relax, el_b=-8 - 60 * up,
                dy=-8 * _bump(t / 0.35))


def act_nod(t, dur, e, c):
    """Two clear nods, then a warm still face."""
    n = abs(math.sin(2 * math.pi * 0.9 * t)) if t < 1.1 else 0.0
    return Pose(expr="happy", head=-4 + 9 * n * min(1.2, e), brow=0.3, **REST)


def act_laugh(t, dur, e, c):
    """Big laugh: head thrown back, one hand on the belly, the body bounces with the laugh."""
    up = _ease_in(t, 0.25)
    shake = _osc(t, 4.5, 2.0 * min(1.2, e)) * up
    return Pose(expr="laugh", look=0.4, brow=0.6 * up, lean=-6 * up + shake * 0.5, head=-12 * up + _osc(t, 2.2, 3.0) * up,
                sh_f=10 + 30 * up, el_f=8 + 25 * up, sh_b=-10 + 26 * up, el_b=-8 + 98 * up,
                kn_f=6 * up, kn_b=6 * up, dy=shake)


def act_angry(t, dur, e, c):
    """Angry: hands on the hips, leaning in, one stomp at the start (an impact for the camera), then heavy breathing."""
    up = _ease_in(t, 0.25)
    stomp = _bump(t / 0.35) if t < 0.35 else 0.0
    huff = math.sin(2 * math.pi * 0.7 * t) * _ease_in(t - 0.4, 0.4)
    return Pose(expr="angry", brow=-0.4 * up, lean=8 * up + 1.5 * huff, head=6 * up, sh_f=10 + 30 * up, el_f=8 - 88 * up,
                sh_b=-10 - 30 * up, el_b=-8 + 88 * up, hip_f=11 + 26 * stomp, kn_f=40 * stomp, dy=-1.2 * max(0.0, huff))


def act_nervous(t, dur, e, c):
    """Nervous: scratches the back of the head, sweating, eyes looking away."""
    up = _ease_in(t, 0.35)
    return Pose(expr="sweat", look=-0.3, gaze=-0.6 * up, lean=-2 * up + _osc(t, 0.4, 1.0), head=8 * up,
                sh_b=-10 - 135 * up, el_b=-8 - (80 + _osc(t, 3.0, 10.0 * min(1.2, e))) * up,   # back arm: behind the head
                sh_f=10 + 8 * up, el_f=8 + 14 * up)


def act_smug(t, dur, e, c):
    """Smug / confident: arms crossed, chin up, a half smile."""
    up = _ease_in(t, 0.35)
    return Pose(expr="smirk", brow=0.2 * up, lean=-3 * up, head=-6 * up, sh_f=10 + 4 * up, el_f=8 - 110 * up,
                sh_b=-10 - 2 * up, el_b=-8 + 112 * up)                              # forearms cross in front of the chest


def act_sad(t, dur, e, c):
    """Sad: slumps slowly, head drops, arms hang limp, eyes down; one slow sigh."""
    up = _ease_in(t, 0.6)
    sigh = _bump((t - 0.7) / 1.2)
    return Pose(expr="sad", look=-0.7 * up, lean=6 * up + 2 * sigh, head=14 * up, sh_f=4, el_f=4, sh_b=-4, el_b=-4,
                kn_f=4 * up, kn_b=4 * up, dy=-1.5 * sigh)


def act_present(t, dur, e, c):
    """'Look at this': the front arm opens towards the object, palm up, the body turns to it and the eyes follow;
    then it holds (v4, storyboard: the figure introduces the object the narrator names)."""
    up = _ease_in(t, 0.32)
    return Pose(lean=7 * up, head=-6 * up, gaze=1.0 * up, brow=0.6 * up, sh_f=10 + 58 * up, el_f=8 + 34 * up,
                sh_b=-10 + 8 * up, el_b=-8 - 14 * up, hip_f=11 + 6 * up, hip_b=-11 + 2 * up)


ACTIONS: dict[str, Callable[[float, float, float, Ctx], Pose]] = {
    "idle": act_idle, "talk": act_talk, "walk": act_walk, "run": act_run, "wave": act_wave, "point": act_point,
    "think": act_think, "idea": act_idea, "shrug": act_shrug, "cheer": act_cheer, "jump": act_jump,
    "surprised": act_surprised, "nod": act_nod,
    "laugh": act_laugh, "angry": act_angry, "nervous": act_nervous, "smug": act_smug, "sad": act_sad,
    "present": act_present,
}
ANTICIPATE = frozenset({"wave", "point", "idea", "cheer", "angry", "jump", "present"})   # big gestures get a wind-up


# ------------------------------------------------------------------ secondary motion (added on top of an action)
def secondary(beats: Sequence["Beat"], t: float, energy: float = 1.0, seed: int = 0) -> dict:
    """Additive joint offsets at time t (degrees / px), so every action feels less mechanical:

      wind-up   ANTIC_S before a big gesture the front arm pulls back, the knees dip, the body leans away
      settle    after a walk / run ends: the body overshoots forward and springs back (damped), knees give
      breathe   while standing: a slow rise and fall of the whole body
    """
    d = {"lean": 0.0, "head": 0.0, "sh_f": 0.0, "el_f": 0.0, "kn_f": 0.0, "kn_b": 0.0, "dy": 0.0}
    moving_now = False
    for i, b in enumerate(beats):
        if b.t0 <= t < b.t1 and b.action in MOVING:
            moving_now = True
        if b.action in ANTICIPATE and i > 0 and b.t0 - ANTIC_S <= t < b.t0 + 0.08 and b.t0 >= ANTIC_S:
            w = _bump((t - (b.t0 - ANTIC_S)) / (ANTIC_S + 0.08)) * min(1.4, energy)
            d["sh_f"] -= 16 * w
            d["el_f"] += 10 * w
            d["lean"] -= 3 * w
            d["head"] += 3 * w
            d["kn_f"] += 12 * w
            d["kn_b"] += 12 * w
        if b.action in MOVING and (i + 1 >= len(beats) or beats[i + 1].action not in MOVING) and b.t1 <= t < b.t1 + SETTLE_S:
            k = t - b.t1
            damp = math.exp(-k / 0.16) * math.cos(2 * math.pi * 2.2 * k)
            d["lean"] += 7 * damp
            d["head"] -= 3 * damp
            d["kn_f"] += 10 * max(0.0, damp)
            d["kn_b"] += 10 * max(0.0, damp)
    if not moving_now:
        d["dy"] += 1.0 * math.sin(2 * math.pi * 0.28 * t + (seed % 10) * 0.6)
    return d


def add_offsets(p: Pose, d: dict) -> Pose:
    """p + d (knees never bend backwards)."""
    vals = {n: getattr(p, n) + d.get(n, 0.0) for n in d}
    vals["kn_f"] = max(0.0, vals.get("kn_f", p.kn_f))
    vals["kn_b"] = max(0.0, vals.get("kn_b", p.kn_b))
    return replace(p, **vals)


# connected scenes: the arm angles and lean of pushing away / pulling in
PUSH = dict(sh_f=82.0, el_f=10.0, sh_b=68.0, el_b=18.0, lean=13.0, head=-6.0, gaze=1.0, hip_f=24.0, kn_f=18.0,
            hip_b=-22.0, kn_b=0.0, dx=0.0, dy=0.0, peek=1.0)
PULL = dict(sh_f=38.0, el_f=96.0, sh_b=18.0, el_b=104.0, lean=-10.0, head=4.0, gaze=1.0, hip_f=20.0, kn_f=0.0,
            hip_b=-16.0, kn_b=14.0, dx=0.0, dy=0.0, peek=1.0)


# connected scenes: one walk to a named object: there, stay, back away (slower than going)
VISIT_STEPS = (0.7, 0.7, 1.2)
VISIT_S = sum(VISIT_STEPS)


IMPACT_AT = {"surprised": 0.1, "cheer": 0.3, "idea": 0.22, "angry": 0.35}


def impact_times(beats: Sequence["Beat"], dur: float) -> list[float]:
    """Moments that hit hard enough to shake the camera: landing each jump, surprise, cheer, idea, a stomp."""
    out = []
    for b in beats:
        if b.action == "jump":
            k = 0
            while b.t0 + 1.1 * k + 0.88 < min(b.t1, dur):
                out.append(b.t0 + 1.1 * k + 0.88)
                k += 1
        elif b.action in IMPACT_AT and b.t0 + IMPACT_AT[b.action] < min(b.t1, dur):
            out.append(b.t0 + IMPACT_AT[b.action])
    return out
MOVING = frozenset({"walk", "run"})
AIMED = frozenset({"point", "present"})                        # v4: gestures that aim at an object (Beat.aim)                          # actions that carry the figure along the ground


# ------------------------------------------------------------------ choreography
@dataclass(frozen=True)
class Beat:
    action: str
    t0: float
    t1: float
    x_to: Optional[float] = None        # walk / run: where the figure arrives (absolute x); None = stays
    expr: Optional[str] = None          # v4 storyboard: the face of this beat (overrides the action's neutral face)
    aim: float = 0.0                    # v4: point / present higher (+) or lower (-), degrees: aims at the object

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError(f"unknown action {self.action!r}; known: {', '.join(ACTIONS)}")
        if self.expr is not None and self.expr not in EXPRESSIONS:
            raise ValueError(f"unknown expression {self.expr!r}; known: {', '.join(EXPRESSIONS)}")
        if self.t1 <= self.t0:
            raise ValueError(f"beat {self.action!r} must end after it starts ({self.t0} .. {self.t1})")


MAIN_ACTION = {"wave": "wave", "point": "point", "think": "think", "shrug": "shrug"}


def choreograph(pose: str, dur: float, fx: float, s: int, role: str = "body", energy: float = 1.0,
                enter: str = "walk") -> list[Beat]:
    """Default beats for a Motion Planner pose. Times in seconds; the whole scene [0, dur] is covered.

      walk in  from WALK_IN_PX off its spot at WALK_SPEED (1.24 s; at most 40 % of a very short scene)
      main     the pose itself (wave / point / think -> idea / shrug), 1.6-2.6 s
      talk     explaining gestures for the rest, the summary scene ends with a cheer (lively) or a nod
    """
    if pose not in MAIN_ACTION:
        raise ValueError(f"unknown pose {pose!r}")
    dur = max(float(dur), 0.5)
    walk = min(WALK_IN_PX / WALK_SPEED, 0.4 * dur)            # same walking speed in every scene
    beats = [Beat("walk", 0.0, walk, x_to=fx)] if enter == "walk" else []
    t = walk if enter == "walk" else (0.5 if dur > 3.0 else 0.0)      # "stand": already there, talks first
    if enter != "walk" and t > 0:
        beats.append(Beat("talk", 0.0, t))
    main = min(2.6 if pose == "think" else 2.0, max(0.6, 0.3 * dur))
    if pose == "think" and dur - t > main + 1.2:
        beats += [Beat("think", t, t + main), Beat("idea", t + main, t + main + 0.9)]
        t += main + 0.9
    else:
        beats.append(Beat(MAIN_ACTION[pose], t, min(dur, t + main)))
        t = min(dur, t + main)
    end_beat = None
    if role == "summary" and dur - t > 2.0:
        end_beat = "cheer" if energy >= 1.2 else "nod"
    rest_end = dur - 1.4 if end_beat else dur
    if pose == "point" and rest_end - t > 3.0:                # point again at the prop half way through the talk
        mid = t + (rest_end - t) / 2
        beats += [Beat("talk", t, mid - 0.6), Beat("point", mid - 0.6, mid + 0.8)]
        t = mid + 0.8
    if rest_end - t > 0.05:
        beats.append(Beat("talk", t, rest_end))
        t = rest_end
    if end_beat:
        beats.append(Beat(end_beat, t, dur))
    return beats


MIN_BEAT_S = 0.7                        # a directed gesture lasts at least this long
DIRECT_LEAD_S = 0.15                    # a gesture starts this long BEFORE its word (the eye needs a moment)


def beats_from_directions(directions: Sequence[tuple], narration: str, audio_s: float, dur: float, fx: float,
                          enter: str = "walk") -> list[Beat]:
    # directions = [(action, from_word)]: the gesture starts when the narrator says that word (same word times as the mouth).
    # The figure always walks in first; a gap before the first gesture is filled with "talk"; invalid or too close beats are
    # dropped (walk / run are never directed). Covers [0, dur] without gaps.
    from modules.visual_engine import sync
    dur = max(float(dur), 0.5)
    walk = min(WALK_IN_PX / WALK_SPEED, 0.4 * dur) if enter == "walk" else 0.0
    times = sync.word_times(narration or "", max(0.0, audio_s))
    # v4 (storyboard): a direction may also carry the face and the aim: (action, from_word, expr, aim).
    starts: list[tuple] = []
    for d in sorted(directions, key=lambda d: d[1]):
        action, w = d[0], d[1]
        expr = d[2] if len(d) > 2 and d[2] in EXPRESSIONS else None
        aim = float(d[3]) if len(d) > 3 and isinstance(d[3], (int, float)) else 0.0
        if action not in ACTIONS or action in MOVING or not 0 <= w < len(times):
            continue
        t = max(walk, times[w][1] - DIRECT_LEAD_S)
        if t > dur - MIN_BEAT_S or (starts and t - starts[-1][0] < MIN_BEAT_S):
            continue
        starts.append((t, action, expr, aim))
    if not starts or starts[0][0] > walk + 0.3:
        starts.insert(0, (walk, "talk", starts[0][2] if starts else None, 0.0))
    starts[0] = (walk,) + tuple(starts[0][1:])
    ends = [st[0] for st in starts[1:]] + [dur]
    beats = [Beat("walk", 0.0, walk, x_to=fx)] if enter == "walk" else []
    beats += [Beat(a, t, e, expr=ex, aim=aim) for (t, a, ex, aim), e in zip(starts, ends)]
    return beats


# ------------------------------------------------------------------ lip-sync
_VOWELS = re.compile(r"[aeiouyàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+",
                     re.IGNORECASE)


def syllables(word: str) -> int:
    """Rough syllable count: groups of vowels (Vietnamese words are one syllable each: one group)."""
    return max(1, len(_VOWELS.findall(word)))


def speech_spans(narration: str, audio_s: float) -> list[tuple[float, float, int]]:
    """[(start, end, syllables)] of the SPOKEN part of every word (the pause after punctuation is cut off)."""
    from modules.visual_engine import sync
    spans = []
    for w, a, b in sync.word_times(narration or "", max(0.0, audio_s)):
        core = w.strip(".,;:!?…\"'()[]")
        wt = 1.0 + 0.45 * len(core)
        pause = sync.PAUSE_SOFT if w[-1:] in ",;:" else sync.PAUSE_HARD if w[-1:] in ".?!…" else 0.0
        spoken = (b - a) * wt / (wt + pause)
        spans.append((a, a + spoken * 0.92, syllables(core)))
    return spans


def mouth_open(spans: Sequence[tuple[float, float, int]], t: float) -> float:
    """0 (closed) .. 1 (wide open) at time t: one open-close per syllable inside a word, closed in pauses."""
    for a, b, n in spans:
        if a <= t < b:
            return abs(math.sin(math.pi * n * (t - a) / (b - a)))
        if a > t:
            break
    return 0.0


def talking(spans: Sequence[tuple[float, float, int]], t: float, window: float = 0.35) -> float:
    """1 while words are being spoken around t, fading to 0 in long pauses (drives the talk gestures)."""
    best = 0.0
    for a, b, _ in spans:
        if a - window <= t <= b + window:
            d = 0.0 if a <= t <= b else min(abs(t - a), abs(t - b))
            best = max(best, 1.0 - d / window)
        elif a > t + window:
            break
    return best


ACCENT_GAP_S = 0.9                      # two talk gestures are at least this far apart
ACCENT_FILL_S = 1.3                     # inside a long phrase, a new gesture at most this often
ACCENT_LEAD_S = 0.15                    # the hand starts moving this long before the stressed word


def accent_times(spans: Sequence[tuple[float, float, int]]) -> list[float]:
    """Onsets of the words the hands should land on: the first word of every phrase (after a pause), long words
    (3+ syllables), and inside a long phrase a word every ACCENT_FILL_S. Never closer than ACCENT_GAP_S."""
    out: list[float] = []
    prev_end = None
    for a, b, n in spans:
        starts_phrase = prev_end is None or a - prev_end > 0.12
        gap = a - out[-1] if out else 99.0
        if gap >= ACCENT_GAP_S and (starts_phrase or n >= 3 or gap >= ACCENT_FILL_S):
            out.append(a)
        prev_end = b
    return out


def emphasis(accents: Sequence[float], t: float) -> float:
    """0..1 pulse on a stressed word: rises in the 0.12 s before the word, then fades (0.25 s)."""
    best = 0.0
    for a in accents:
        d = t - a
        if -0.12 <= d < 0:
            best = max(best, smooth((d + 0.12) / 0.12))
        elif 0 <= d < 1.2:
            best = max(best, math.exp(-d / 0.25))
        elif a > t:
            break
    return best


def eye_drift(t: float, seed: int) -> float:
    """Small, held eye movements (-0.35..0.35): the eyes jump to a new spot every 1.6-3.2 s and stay there."""
    k, start, prev, cur = 0, 0.0, 0.0, 0.0
    while True:
        nxt = start + 1.6 + ((seed * 13 + k * 29) % 17) / 10.0
        cur = (((seed * 7 + k * 11) % 9) - 4) / 4 * 0.35
        if t < nxt:
            return prev + (cur - prev) * smooth(min(1.0, (t - start) / 0.08))
        prev, start, k = cur, nxt, k + 1


def blinking(t: float, seed: int) -> bool:
    """Eyes shut for 0.12 s at deterministic moments 2.6-4.4 s apart."""
    k, start = 0, 0.8 + (seed % 7) * 0.2
    while start <= t:
        if t < start + 0.12:
            return True
        k += 1
        start += 2.6 + ((seed * 31 + k * 17) % 19) / 10.0
    return False


# ------------------------------------------------------------------ the figure as a layer
@dataclass
class StickmanLayer(Layer):
    """A jointed figure. `paint` draws it straight onto the frame; the sprite field is not used."""
    stage: Optional[Stage] = None
    pose_name: str = "point"
    role: str = "body"
    narration: str = ""
    audio_s: Optional[float] = None
    script: Optional[Sequence[Beat]] = None
    directions: Optional[Sequence[tuple]] = None     # [(action, from_word)] chosen by the AI director (modules/ai/director.py)
    clips: Optional[dict] = None                     # action -> mocap.MocapClip: a beat of that action plays the clip (modules/video/mocap.py)
    seed: int = 0
    color: tuple = INK
    mood: Optional[str] = None                       # face where the action has none of its own ("neutral"); None = neutral
    hat: str = "none"                                # one of HATS
    shadow: Optional[tuple] = None                   # RGBA of the ground shadow drawn under the feet; None = no shadow
    enter: str = "walk"                              # "walk" | "stand" (see motion_planner.ENTER_EVERY)
    silent: bool = False                             # v4 phase 4: a listener never moves its mouth
    size: float = 1.0                                # v4 phase 4: 0.72 = a child (scaled around the feet)
    push_s: float = 0.0                              # connected scenes: push the old objects out over the last seconds
    pull_s: float = 0.0                              # ... and pull the new ones in over the first seconds
    pull_empty: bool = False                         # no object comes with the pull: only step back
    step_px: float = 0.0                             # how far the figure steps towards the objects to do it
    visit: Optional[float] = None                    # ... and when it walks over to a named object (once), seconds
    visit_px: float = 0.0                            # how far it walks then
    _cache: dict = field(default_factory=dict, repr=False)

    def impacts(self, dur: float) -> list[float]:
        """Seconds at which the camera may shake (modules/video/camera.py)."""
        return impact_times(self.beats(dur), dur)

    # ---- timing
    def beats(self, dur: float) -> list[Beat]:
        key = ("beats", round(dur, 3), round(self.audio_s or 0.0, 3))
        if key not in self._cache:
            st = self.stage
            if self.script:
                beats = list(self.script)
            elif self.directions:
                audio = min(self.audio_s, dur) if self.audio_s else dur * 0.92
                beats = beats_from_directions(self.directions, self.narration, audio, dur, st.fx, enter=self.enter)
            else:
                beats = choreograph(self.pose_name, dur, st.fx, st.s, self.role, st.energy, enter=self.enter)
            self._cache[key] = beats
        return self._cache[key]

    def spans(self, dur: float) -> list[tuple[float, float, int]]:
        audio = min(self.audio_s, dur) if self.audio_s else dur * 0.92
        if self.silent:
            return []
        key = ("spans", round(audio, 3))
        if key not in self._cache:
            self._cache[key] = speech_spans(self.narration, audio)
        return self._cache[key]

    def _x_and_phase(self, beats: list[Beat], t: float) -> tuple[float, float]:
        """Where the figure stands at t, and the walk phase (from the distance walked, so feet do not slide much)."""
        st = self.stage
        first_move = next((b for b in beats if b.action in MOVING and b.x_to is not None), None)
        x = (first_move.x_to - WALK_IN_PX * st.s) if first_move and first_move.t0 <= 0.0 else float(st.fx)
        walked = 0.0
        for b in beats:
            if b.t0 > t:
                break
            if b.action in MOVING and b.x_to is not None:
                f = min(1.0, (t - b.t0) / (b.t1 - b.t0))
                k = smooth(f) * 0.6 + f * 0.4                  # ease in/out, but not to a dead stop
                nx = x + (b.x_to - x) * k
                walked += abs(nx - x)
                x = nx if f < 1.0 else b.x_to
        return x, 2 * math.pi * walked / STRIDE_PX

    def _act(self, b: Beat, t: float, st, ctx: Ctx) -> Pose:
        clip = (self.clips or {}).get(b.action)
        if clip is not None:
            p = clip.pose_at(max(0.0, t))
        else:
            p = ACTIONS[b.action](max(0.0, t), b.t1 - b.t0, st.energy, ctx)
        if b.aim and b.action in AIMED:                            # v4: the hand goes to the object's height
            up = _ease_in(max(0.0, t), 0.3)
            p = replace(p, sh_f=p.sh_f + b.aim * up, look=max(-1.0, min(1.0, p.look + b.aim / 40.0 * up)))
        if b.expr and (p.expr == "neutral" or b.action in AIMED or b.action == "talk"):
            p = replace(p, expr=b.expr)                            # v4: the storyboard's face for this beat
        return p

    def pose_at(self, t: float, dur: float) -> tuple[Pose, float]:
        """(pose, x) at time t."""
        beats = self.beats(dur)
        x, phase = self._x_and_phase(beats, t)
        st = self.stage
        spans = self.spans(dur)
        acc = self.accents(dur)
        g = sum(1 for a in acc if a - ACCENT_LEAD_S <= t) - 1
        since = t - (acc[g] - ACCENT_LEAD_S) if g >= 0 else 99.0
        ctx = Ctx(phase=phase, talking=talking(spans, t), gesture=g, since=since, emph=emphasis(acc, t), seed=self.seed)
        i = 0
        for j, b in enumerate(beats):
            if b.t0 <= t:
                i = j
        b = beats[i]
        cur = self._act(b, t - b.t0, st, ctx)
        if i > 0 and t - b.t0 < BLEND_S:
            p = beats[i - 1]
            prev = self._act(p, t - p.t0, st, ctx)
            cur = blend(prev, cur, smooth((t - b.t0) / BLEND_S))
        cur = add_offsets(cur, secondary(beats, t, st.energy, self.seed))
        if self.mood and cur.expr == "neutral":
            cur = replace(cur, expr=self.mood)
        if abs(cur.gaze) < 0.05 and b.action not in MOVING:          # eyes alive while the body is calm
            cur = replace(cur, gaze=eye_drift(t, self.seed))
        return self._push_pull(*self._visit(cur, x, t), t, dur)

    def _visit(self, cur: Pose, x: float, t: float) -> tuple[Pose, float]:
        """Connected scenes: walk towards the object being named, look at it, then back away slowly. The face stays
        on the objects the whole time (no turning round)."""
        if self.visit is None or not self.visit <= t < self.visit + VISIT_S:
            return cur, x
        k = t - self.visit
        there, stay, back = VISIT_STEPS

        def ramp(start: float, length: float) -> float:
            return smooth(min(1.0, max(0.0, (k - start) / length)))

        go, ret = ramp(0.0, there), ramp(there + stay, back)
        off = self.visit_px * (go - ret)
        attend = min(ramp(0.0, 0.25), 1.0 - ramp(VISIT_S - 0.25, 0.25))     # eyes on the objects
        cur = blend(cur, replace(cur, gaze=1.0, peek=1.0, head=max(0.0, cur.head), lean=max(0.0, cur.lean)), attend)
        moving = go if 0.0 < go < 1.0 else ret if 0.0 < ret < 1.0 else 0.0
        if moving:
            backing = 0.0 < ret < 1.0
            phase = 2 * math.pi * self.visit_px * moving / STRIDE_PX
            # backwards: the same stride played in reverse, shorter and without the lean into the walk
            legs = _walk_pose(-phase if backing else phase, 18.0 if backing else 24.0, 0.0, 0.0, 0.0, 2.0)
            w = math.sin(math.pi * moving) ** 0.5                  # into the stride and out of it again
            arms = REST if backing else {}                         # backing away: the arms hang
            cur = blend(cur, replace(cur, hip_f=legs.hip_f, kn_f=legs.kn_f, hip_b=legs.hip_b, kn_b=legs.kn_b,
                                     dy=legs.dy, **arms), w)
        return cur, x + off * self.stage.s

    def _push_pull(self, cur: Pose, x: float, t: float, dur: float) -> tuple[Pose, float]:
        """Connected scenes: arms out pushing at the end; the next scene starts in that very pose and pulls."""
        reach = self.step_px * self.stage.s
        if self.pull_s > 0 and t < self.pull_s:
            f = t / self.pull_s
            if self.pull_empty:                                   # nothing to drag in: ease back from the push
                back = smooth(f)
                return blend(replace(cur, **PUSH), cur, back), x + reach * (1.0 - back)
            tug = smooth(min(1.0, f / 0.6))                       # hands out -> hands drawn in
            pose = blend(replace(cur, **PUSH), replace(cur, **PULL), tug)
            back = smooth(max(0.0, (f - 0.6) / 0.4))              # then back to what the scene does
            return blend(pose, cur, back), x + reach * (1.0 - tug)
        if self.push_s > 0 and t > dur - self.push_s:
            f = min(1.0, (t - (dur - self.push_s)) / self.push_s)
            k = smooth(min(1.0, f / 0.45))
            pose = blend(cur, replace(cur, **PUSH), k)
            if k < 1.0:                                           # a step while getting there
                swing = 20.0 * math.sin(math.pi * k)
                pose = replace(pose, hip_f=pose.hip_f + swing, hip_b=pose.hip_b - swing, kn_b=pose.kn_b + swing)
            return pose, x + reach * k
        return cur, x

    def accents(self, dur: float) -> list[float]:
        key = ("accents", round(dur, 3), round(self.audio_s or 0.0, 3))
        if key not in self._cache:
            self._cache[key] = accent_times(self.spans(dur))
        return self._cache[key]

    # ---- drawing
    def paint(self, img: Image.Image, u: float, t: float, dur: float) -> None:
        a = self.alpha(u)
        if a <= 0.01:
            return
        st = self.stage
        pose, x = self.pose_at(t, dur)
        gy = self.y(u) if self.y is not None else st.gy
        j = joints(pose, x, gy, st.s)
        if self.shadow is not None:
            self._paint_shadow(img, j, gy, a)
        pts = list(j.values())
        m = HEAD_R + LINE_W + 4 + (HAT_ROOM if self.hat != "none" else 0.0)
        x0, y0 = int(min(p[0] for p in pts) - m), int(min(p[1] for p in pts) - m)
        x1, y1 = int(max(p[0] for p in pts) + m), int(max(p[1] for p in pts) + m)
        w, h = x1 - x0, y1 - y0
        canvas = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        k = SS
        P = {n: ((p[0] - x0) * k, (p[1] - y0) * k) for n, p in j.items()}
        lw = int(LINE_W * k)

        def seg(*names):
            for p0, p1 in zip(names, names[1:]):
                d.line([P[p0], P[p1]], fill=self.color, width=lw)
            for n in names:
                r = lw / 2
                d.ellipse((P[n][0] - r, P[n][1] - r, P[n][0] + r, P[n][1] + r), fill=self.color)

        def hand(n):
            r = HAND_R * k
            d.ellipse((P[n][0] - r, P[n][1] - r, P[n][0] + r, P[n][1] + r), fill=WHITE, outline=self.color,
                      width=int(4.5 * k))

        seg("shoulder", "elbow_b", "hand_b")                  # back arm behind the body
        hand("hand_b")
        seg("hip", "knee_b", "foot_b")
        seg("hip", "knee_f", "foot_f")
        seg("hip", "neck")
        self._head(d, P["head"], pose, k, t, dur)
        seg("shoulder", "elbow_f", "hand_f")                  # front arm in front of the body
        hand("hand_f")
        sz = self.size
        fig = canvas.resize((max(1, int(w * sz)), max(1, int(h * sz))), Image.LANCZOS)
        if a < 1.0:
            fig.putalpha(fig.getchannel("A").point(lambda v: int(v * a)))
        if sz != 1.0:                                         # scaled around the feet: they stay on the ground
            x0, y0 = int(x - (x - x0) * sz), int(gy - (gy - y0) * sz)
        over(img, fig, (x0, y0))

    def _paint_shadow(self, img: Image.Image, j: dict, gy: float, a: float) -> None:
        """A soft ellipse on the ground under the feet. It follows the figure every frame (walking in, running) and
        shrinks and fades while the figure is in the air."""
        air = max(0.0, gy - max(j["foot_f"][1], j["foot_b"][1]))
        k = max(0.4, 1.0 - air / 160.0)
        cx = (j["foot_f"][0] + j["foot_b"][0]) / 2
        rx, ry = SHADOW_RX * k * self.size, SHADOW_RY * k * self.size
        x0, y0 = int(cx - rx - 2), int(gy + 5 - ry - 2)
        ov = Image.new("RGBA", (int(2 * rx) + 5, int(2 * ry) + 5), (0, 0, 0, 0))
        r, g, b, al = self.shadow
        ImageDraw.Draw(ov).ellipse((2, 2, 2 + 2 * rx, 2 + 2 * ry), fill=(r, g, b, int(al * k * a)))
        over(img, ov, (x0, y0))

    def _head(self, d: ImageDraw.ImageDraw, c, pose: Pose, k: float, t: float, dur: float) -> None:
        s = self.stage.s
        r = HEAD_R * k
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=WHITE, outline=self.color, width=int(6.5 * k))
        tilt = math.radians(-s * (pose.lean + pose.head))

        def at(px, py):                                       # a face point (1x units, head centre = 0) on the canvas
            px += (5 + 7 * pose.peek) * s                                      # the face turns a little towards the facing side
            return (c[0] + (px * math.cos(tilt) - py * math.sin(tilt)) * k,
                    c[1] + (px * math.sin(tilt) + py * math.cos(tilt)) * k)

        ink, ex = self.color, pose.expr
        ey = -4 - 3 * pose.look
        gx = 2.6 * pose.gaze * s                              # pupils shift towards where the figure looks
        lift = -4.0 * max(-1.0, min(1.2, pose.brow))          # brows: up = negative y
        if ex == "laugh":                                     # eyes squeezed shut: two ^ shapes
            for sx in (-9, 9):
                d.line([at(sx - 4, ey + 1.5), at(sx, ey - 2.5), at(sx + 4, ey + 1.5)], fill=ink, width=int(3 * k),
                       joint="curve")
        elif blinking(t, self.seed) and ex != "surprised":
            for sx in (-9, 9):
                d.line([at(sx - 4, ey), at(sx + 4, ey)], fill=ink, width=int(3 * k))
        else:
            er = (4.6 if ex == "surprised" else 3.0 if ex in ("angry", "sad") else 3.4) * k
            for sx in (-9, 9):
                ec = at(sx + gx, ey)
                d.ellipse((ec[0] - er, ec[1] - er, ec[0] + er, ec[1] + er), fill=ink)
            if ex == "smirk":                                 # half-closed lids: a confident look
                for sx in (-9, 9):
                    d.line([at(sx - 4.5, ey - 1.5), at(sx + 4.5, ey - 1.5)], fill=ink, width=int(2.6 * k))
            elif ex == "sad":                                 # heavy lids, drooping to the outside
                d.line([at(-13.5, ey - 0.5), at(-4.5, ey - 3.2)], fill=ink, width=int(2.4 * k))
                d.line([at(4.5, ey - 3.2), at(13.5, ey - 0.5)], fill=ink, width=int(2.4 * k))
        brows = {"neutral": ((-13, -15, -5, -15.5), (5, -15.5, 13, -15)),
                 "happy": ((-13, -15, -9, -17, -5, -16), (5, -16, 9, -17, 13, -15)),
                 "laugh": ((-13, -16, -9, -19, -5, -18), (5, -18, 9, -19, 13, -16)),
                 "worried": ((-13, -13, -5, -16), (5, -16, 13, -13)),
                 "sweat": ((-13, -13, -5, -16), (5, -16, 13, -13)),
                 "sad": ((-13, -12, -5, -17), (5, -17, 13, -12)),
                 "think": ((-13, -14, -5, -14), (5, -18, 13, -16)),
                 "surprised": ((-13, -18, -9, -20, -5, -19), (5, -19, 9, -20, 13, -18)),
                 "angry": ((-14, -16, -4, -11), (4, -11, 14, -16)),
                 "smirk": ((-13, -13, -5, -13), (5, -17, 13, -15))}.get(ex)
        if brows:
            bw = int((3.6 if ex == "angry" else 2.6 if ex == "neutral" else 3) * k)
            for b in brows:
                pts = [at(b[i], b[i + 1] + lift) for i in range(0, len(b), 2)]
                d.line(pts, fill=ink, width=bw, joint="curve")
        if ex == "sweat":                                     # a drop that slides down the side of the head, again and again
            f = (t * 0.7 + (self.seed % 5) * 0.13) % 1.0
            cx_, cy_ = 15.0 * s, -20.0 + 12.0 * f                # on the forehead, on the side the face turns to
            drop = [at(cx_, cy_ - 10)] + [at(cx_ + 5.5 * math.sin(a), cy_ + 2 + 5.5 * math.cos(a))
                                          for a in [-math.pi / 2 + math.pi * i / 8 for i in range(9)]]
            d.polygon(drop, fill=SWEAT, outline=ink, width=max(1, int(1.8 * k)))
        o = mouth_open(self.spans(dur), t)
        if ex == "surprised":
            o = max(o, 0.8)
        if ex == "laugh":                                     # wide open "D" mouth, wobbling with the laugh
            g = 0.75 + 0.25 * abs(math.sin(2 * math.pi * 2.8 * t)) + 0.2 * o
            pts = [at(-9, 6)] + [at(9 * math.cos(a), 6 + 9 * g * math.sin(a)) for a in [math.pi * i / 10 for i in range(11)]]
            d.polygon(pts[::-1], fill=ink)
            self._hat(d, c, pose, k)
            return
        if o > 0.08:
            if ex in ("happy", "smirk"):                      # smiling while talking: a "D" that opens with the syllable
                mw, mh = 7.5 + 1.5 * o, 2.5 + 7.5 * o
                pts = [at(-mw, 8)] + [at(mw * math.cos(a), 8 + mh * math.sin(a)) for a in [math.pi * i / 10 for i in range(11)]]
                d.polygon(pts[::-1], fill=ink)
            else:                                             # open mouth: dark oval; narrower when worried / sad / angry
                narrow = ex in ("worried", "sweat", "sad", "angry")
                mh, mw = 2.0 + (6.5 if narrow else 8.0) * o, (5.0 if narrow else 6.5) + 2.0 * o
                cy0 = 11.5 if narrow else 10
                p0, p1 = at(-mw, cy0 - mh / 2), at(mw, cy0 + mh / 2)
                cx, cy = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
                d.ellipse((cx - mw * k, cy - mh / 2 * k, cx + mw * k, cy + mh / 2 * k), fill=ink)
        elif ex in ("happy", "neutral"):
            depth = 7 if ex == "happy" else 3.5
            half = 9 if ex == "happy" else 7
            pts = [at(-half + 2 * half * i / 8, 8 + depth * math.sin(math.pi * i / 8)) for i in range(9)]
            d.line(pts, fill=ink, width=int(3.2 * k), joint="curve")
        elif ex in ("worried", "sweat"):
            pts = [at(-7 + 14 * i / 8, 12 - 3 * math.sin(math.pi * i / 8)) for i in range(9)]
            d.line(pts, fill=ink, width=int(3.2 * k), joint="curve")
        elif ex == "sad":                                     # a soft, deep frown
            pts = [at(-8 + 16 * i / 8, 14 - 5.5 * math.sin(math.pi * i / 8)) for i in range(9)]
            d.line(pts, fill=ink, width=int(3.2 * k), joint="curve")
        elif ex == "angry":                                   # a tight frown
            pts = [at(-7 + 14 * i / 8, 13 - 4.5 * math.sin(math.pi * i / 8)) for i in range(9)]
            d.line(pts, fill=ink, width=int(3.6 * k), joint="curve")
        elif ex == "smirk":                                   # half smile: flat on one side, up on the facing side
            pts = [at(-6 + 14 * i / 8, 10 - 5 * (i / 8) ** 2) for i in range(9)]
            d.line(pts, fill=ink, width=int(3.2 * k), joint="curve")
        else:                                                 # think: a short flat line to one side
            d.line([at(-3, 11), at(7, 10)], fill=ink, width=int(3.2 * k))
        self._hat(d, c, pose, k)

    def _hat(self, d: ImageDraw.ImageDraw, c, pose: Pose, k: float) -> None:
        """The hat of the figure's role, turned with the head (1x units, head centre = 0, y up is negative)."""
        if self.hat == "none":
            return
        if self.hat not in HATS:
            raise ValueError(f"unknown hat {self.hat!r}; known: {', '.join(HATS)}")
        s = self.stage.s
        tilt = math.radians(-s * (pose.lean + pose.head))
        ink = self.color
        acc = self.stage.accent if self.stage is not None else (230, 90, 80)
        lw = max(1, int(4 * k))

        def at(px, py):
            px *= s                                           # +px = towards the facing side
            return (c[0] + (px * math.cos(tilt) - py * math.sin(tilt)) * k,
                    c[1] + (px * math.sin(tilt) + py * math.cos(tilt)) * k)

        def dome(y0, rx, ry, n=14):
            return [at(-rx * math.cos(math.pi * i / n), y0 - ry * math.sin(math.pi * i / n)) for i in range(n + 1)]

        hat = self.hat
        if hat == "cap":
            d.polygon(dome(-14, 31, 22), fill=acc, outline=ink, width=lw)
            d.line([at(18, -14), at(46, -11)], fill=ink, width=int(7 * k))
        elif hat == "hard_hat":
            d.polygon(dome(-14, 32, 24), fill=(250, 200, 60), outline=ink, width=lw)
            d.line([at(-40, -14), at(40, -14)], fill=ink, width=int(6 * k))
            d.line([at(0, -38), at(0, -16)], fill=ink, width=int(3 * k))
        elif hat == "top_hat":
            d.polygon([at(-17, -26), at(-19, -70), at(19, -70), at(17, -26)], fill=ink)
            d.polygon([at(-18, -34), at(-18, -42), at(18, -42), at(18, -34)], fill=acc)
            d.line([at(-34, -26), at(34, -26)], fill=ink, width=int(6 * k))
        elif hat == "explorer":
            khaki = (205, 175, 115)
            d.polygon(dome(-18, 26, 22), fill=khaki, outline=ink, width=lw)
            d.line([at(-44, -16), at(44, -16)], fill=ink, width=int(6 * k))
            d.line([at(-25, -22), at(25, -22)], fill=(120, 90, 50), width=int(4 * k))
        elif hat == "rain_hat":
            yel = (250, 205, 60)
            d.polygon(dome(-16, 29, 22) + [at(42, -6), at(-44, -2)], fill=yel, outline=ink, width=lw)
        elif hat == "nightcap":
            pts = [at(-29, -16), at(-10, -48), at(-46, -40), at(-28, -50), at(4, -50), at(28, -18)]
            d.polygon(pts, fill=acc, outline=ink, width=lw)
            d.line([at(-31, -16), at(30, -18)], fill=(255, 255, 255), width=int(8 * k))
            p = at(-46, -40)
            r = 7 * k
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(255, 255, 255), outline=ink, width=lw)
        elif hat == "helmet":                                 # astronaut: a glass bubble around the head
            p0, r = c, (HEAD_R + 11) * k
            d.ellipse((p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r), outline=(200, 210, 225), width=int(5 * k))
            d.ellipse((p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r), outline=ink, width=max(1, int(2.2 * k)))
            d.arc((p0[0] - r * 0.75, p0[1] - r * 0.75, p0[0] + r * 0.75, p0[1] + r * 0.75), 200, 250,
                  fill=(255, 255, 255), width=int(4 * k))
        elif hat == "headset":
            pts = [at(-31 * math.cos(math.pi * i / 12), -2 - 33 * math.sin(math.pi * i / 12)) for i in range(13)]
            d.line(pts, fill=ink, width=int(5 * k), joint="curve")
            for sx in (-31, 31):
                p = at(sx, 0)
                r = 7 * k
                d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=acc, outline=ink, width=lw)
            d.line([at(31, 4), at(26, 16), at(14, 18)], fill=ink, width=int(3 * k), joint="curve")


def stickman_layer(stage: Stage, pose: str, *, role: str = "body", narration: str = "",
                   audio_s: Optional[float] = None, script: Optional[Sequence[Beat]] = None, seed: int = 0,
                   z: int = 3, directions: Optional[Sequence[tuple]] = None, clips: Optional[dict] = None,
                   mood: Optional[str] = None, hat: str = "none", shadow: Optional[tuple] = None,
                   enter: str = "walk", silent: bool = False, size: float = 1.0,
                   color: Optional[tuple] = None, name: str = "stickman") -> StickmanLayer:
    """One jointed figure standing at stage.fx on stage.gy, facing stage.s."""
    if script is None and pose not in MAIN_ACTION:
        raise ValueError(f"unknown pose {pose!r}")
    if mood is not None and mood not in EXPRESSIONS:
        raise ValueError(f"unknown mood {mood!r}; known: {', '.join(EXPRESSIONS)}")
    if hat not in HATS:
        raise ValueError(f"unknown hat {hat!r}; known: {', '.join(HATS)}")
    blank = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    return StickmanLayer(name=name, sprite=blank, x=hold(stage.fx), y=hold(stage.gy), z=z, stage=stage,
                         pose_name=pose, role=role, narration=narration, audio_s=audio_s,
                         script=list(script) if script else None, directions=list(directions) if directions else None, clips=clips,
                         mood=mood, hat=hat, shadow=shadow, enter=enter, silent=silent, size=size,
                         color=color or INK, seed=seed if seed else zlib.crc32(f"{pose}|{narration}".encode()) % 1000)
