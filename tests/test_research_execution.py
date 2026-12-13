"""The local monitor only observes tool feedback. It never scores a belief."""

from hexashell.research.execution import ExecutionFeedback
from hexashell.research.pos import Pos


def trace():
    monitor = ExecutionFeedback()
    pos = Pos("pick the object", {}, lambda _: None, adaptive=True)

    def feed(call, picture=None, goal="task-root"):
        start = len(pos.records)
        pos.begin_cell({"goal": goal})
        images = [("view", picture, {"current_at_delivery": True})] if picture else []
        pos.after_cell("", [call], images)
        return monitor.observe(pos, pos.records[start:], len(images), "python", {})

    return pos, feed


def test_repeated_failures_track_alternating_attempts_and_reset_on_progress():
    pos, feed = trace()
    for arm in ["left", "right", "left", "right"]:
        signal = feed(dict(name="goto", kwargs={"arm": arm}, error="NotExecuted: unreachable"))
        if pos.sequence < 4:
            assert signal is None
    assert signal["pattern"] == "failure_cycle" and signal["period"] == 2
    assert not pos.revision and not pos.transitions and not pos.health["window_ready"]
    assert feed(dict(name="goto", stateful=True, summary={"reached": True, "steps_used": 1})) is None
    assert feed(dict(name="goto", kwargs={"arm": "left"}, error="NotExecuted: unreachable")) is None


def test_repeated_empty_grasps_versus_previews_and_new_goal():
    _, feed = trace()
    preview = dict(name="goto", kwargs={"dry_run": True}, summary={"reached": False})
    assert all(feed(preview) is None for _ in range(5))
    close = dict(
        name="gripper",
        stateful=True,
        kwargs={"arm": "right", "opening": "close"},
        summary={"holding": False, "steps_used": 1},
    )
    assert feed(close) is None
    assert feed(dict(name="look"), b"recheck") is None
    assert feed(close)["pattern"] == "repeated_outcome"
    assert feed(close, goal="a-root") is None


def test_observation_cycle_requires_matching_pixels_and_no_intervening_movement():
    _, feed = trace()
    view = dict(name="look", kwargs={"cams": "head"})
    for pixel in (b"a", b"b", b"c", b"d"):
        assert feed(view, pixel) is None
    assert feed(view, b"c") is None
    signal = feed(view, b"d")
    assert signal["period"] == 2 and signal["observations"] == ["obs-3", "obs-4", "obs-5", "obs-6"]
    feed(dict(name="wait", stateful=True, summary={"steps_used": 1}))
    assert feed(view, b"c") is None


def test_changed_estimates_do_not_count_as_identical_observations():
    _, feed = trace()
    for z in (0.1, 0.2, 0.3, 0.4):
        measure = dict(
            name="measure",
            kwargs={"target": "object"},
            summary={"found": True, "id": 1, "center_xyz": [0.2, 0, z]},
        )
        assert feed(measure) is None
    assert feed(measure) is None
    assert feed(measure)["pattern"] == "observation_cycle"
