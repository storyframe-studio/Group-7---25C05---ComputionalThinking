"""Frames of one animated scene may be drawn by several threads: same pictures, same order."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from core.models import Scene
from modules.video import render
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, engine


def make(parallax: bool):
    text = "Money moves from the bank to the market, and prices rise quickly."
    scene = Scene(scene_id=0, narration=text, explain_pattern="example", importance=0.7, facet="science")
    st = Style(parallax=parallax, fast_cuts=True)
    ts = engine.compose_topic_scene(scene, text, analyse_topic("money", [text]), st)
    return ts.make_renderer(6.0, 5.5, 0, st)


@pytest.mark.parametrize("parallax", [False, True])
def test_threaded_frames_equal_the_serial_ones_in_order(parallax):
    serial = [make(parallax).frame(k / 24) for k in range(0, 60)]
    with ThreadPoolExecutor(4) as pool:                  # a fresh renderer: its caches are filled by the threads
        threaded = list(render.scene_frames(make(parallax), 60, 24, pool, 4))
    assert len(threaded) == 60
    assert all(np.array_equal(a, b) for a, b in zip(serial, threaded))


def test_without_a_pool_the_frames_are_drawn_one_by_one():
    class Fake:
        def frame(self, t):
            return t

    assert list(render.scene_frames(Fake(), 3, 2, None, 1)) == [0.0, 0.5, 1.0]


def test_only_a_few_frames_are_held_ahead():
    done = []

    class Fake:
        def frame(self, t):
            done.append(t)
            return t

    with ThreadPoolExecutor(2) as pool:
        frames = render.scene_frames(Fake(), 1000, 1, pool, 2)
        next(frames)
        assert len(done) <= 4
        frames.close()


def test_thread_count_stays_small():
    assert 1 <= render.RENDER_THREADS <= 4
