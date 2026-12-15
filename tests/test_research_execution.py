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


def test_empty_closes_survive_repositioning_but_not_a_hold_or_long_gap():
    _, feed = trace()
    def grip(holding, arm="left", opening="close"):
        return dict(name="gripper", stateful=True, kwargs=dict(arm=arm, opening=opening),
                    summary=dict(holding=holding, steps_used=5))
    move = dict(name="goto", stateful=True, kwargs={"arm": "left"}, summary={"reached": True})
    assert feed(grip(False)) is None
    feed(move)
    feed(grip(False, opening="open"))
    assert feed(grip(False, "right")) is None
    signal = feed(grip(False))
    assert signal["observations"] == ["obs-1", "obs-5"]
    assert signal["arm"] == "left" and signal["outcome"] == "empty_grasp"
    feed(grip(True))
    assert feed(grip(False)) is None
    for _ in range(6):
        feed(move)
    assert feed(grip(False)) is None


def test_release_reminder_follows_actual_hold_once_and_excludes_drops():
    pos = Pos("pick and place", {}, lambda _: None, adaptive=True)
    monitor = ExecutionFeedback()
    def observe(tool, params, **summary):
        pos.begin_cell()
        pos.after_cell("", [dict(name=tool, stateful=True, kwargs=dict(arm="left", **params), summary=summary)])
        monitor.observe(pos, pos.records[-1:], 0, "python", {})
        return monitor.releases.get("left")
    assert not observe("gripper", {"opening": "open"}, holding=False)
    observe("gripper", {"opening": "close"}, holding=True)
    observe("goto", {}, reached=True)
    check = observe("gripper", {"opening": "open"}, holding=False)
    assert check["held_report"] == "obs-2" and check["release_report"] == "obs-4"
    assert observe("goto", {}, reached=True) == check
    assert monitor.release_checks(pos, set())[0]["phase"] == "need_view"
    monitor.answered()
    assert "left" in monitor.releases
    pos.begin_cell()
    pos.after_cell("", [dict(name="look")], [("head", b"fresh",
        dict(call=0, current_at_delivery=True, picture=5))])
    assert monitor.release_checks(pos, {4})[0]["phase"] == "need_view"
    assert monitor.release_checks(pos, {5})[0]["images"] == ["obs-6-image-0"]
    monitor.answered()
    assert not monitor.releases
    observe("gripper", {"opening": "close"}, holding=True)
    observe("goto", {}, dropped=True)
    assert not observe("gripper", {"opening": "open"}, holding=False)
    assert not pos.approved and not pos.revision


def test_rejected_pose_variations_are_same_outcome_not_identical_motion():
    _, feed = trace()
    def refusal(z):
        return dict(name="goto", kwargs={"arm": "left", "xyz": [0, 0, z]}, error="NotExecuted: unreachable")
    assert not feed(refusal(.95))
    assert feed(refusal(.93))["pattern"] == "repeated_outcome"


def test_both_and_unknown_drop_never_attribute_a_later_release_to_a_lost_hold():
    pos = Pos("two arms", {}, lambda _: None, adaptive=True)
    monitor = ExecutionFeedback()

    def send(**fields):
        pos.begin_cell()
        pos.after_cell("", [dict(name="both", stateful=True, **fields)])
        monitor.observe(pos, pos.records[-1:], 0, "python", {})

    close = dict(holding=True, goal=.04)
    opened = dict(holding=False, goal=.8)
    send(summary=dict(left=close, right=close))
    send(summary=dict(left=dict(dropped=True), right=opened))
    send(summary=dict(left=opened))
    assert list(monitor.releases) == ["right"]
    send(summary=dict(left=close, right=close))
    send(error="Dropped: slip with both arms moving")
    send(summary=dict(left=opened, right=opened))
    assert monitor.releases["right"]["release_report"] == "obs-2"
    assert "left" not in monitor.releases
    send(summary=dict(left=close, right=close))
    send(summary=dict(left=opened, right=opened))
    assert {item["arm"] for item in monitor.release_checks(pos, set())} == {"left", "right"}
    assert not pos.approved


def test_repeat_reaches_decision_after_extra_cell_and_resets_on_actual_hold():
    pos = Pos("pick", {}, lambda _: None, adaptive=True)
    monitor = ExecutionFeedback()
    close = dict(name="gripper", stateful=True, kwargs=dict(arm="right", opening="shut"),
                 summary=dict(holding=False, steps_used=3))

    def send(*records):
        pos.begin_cell()
        pos.after_cell("", records)
        return monitor.observe(pos, pos.records[-len(records):], 0, "python", {})

    signal = send(close, dict(name="goto", stateful=True), close)
    assert signal["calls"] == [0, 2]
    assert pos.latest_feedback["last_failure"]["type"] == "empty_grasp"
    assert not send(dict(name="state"))
    assert monitor.pending_repeat == signal
    send(dict(close, summary=dict(holding=True)))
    assert not monitor.pending_repeat
    send(dict(close, summary=dict(holding=None)))
    send(dict(close, kwargs=dict(arm="right", opening="open")))
    assert not monitor.releases


def test_paired_stop_keeps_independent_release_reminders():
    pos = Pos("two arms", {}, lambda _: None)
    monitor = ExecutionFeedback()

    def pair(left, right, error=None):
        pos.begin_cell()
        pos.after_cell(
            "",
            [
                {
                    "name": "both",
                    "stateful": True,
                    "error": error,
                    "summary": {"left": left, "right": right},
                }
            ],
        )
        monitor.observe(pos, pos.records[-1:], 0, "python", {})

    close = {"goal": 0, "holding": True}
    opened = {"goal": 1, "holding": False}
    pair(close, close)
    pair({"dropped": True}, {"reached": False}, "Dropped: both arms stopped")
    assert set(monitor.loaded) == {"right"}
    pair(opened, opened)
    assert list(monitor.releases) == ["right"]
    pair(
        {"holding": False, "goal": 1, "halt": "Blocked"},
        close,
        "Blocked: both arms stopped",
    )
    assert set(monitor.loaded) == {"right"}
    pair({"dropped": True}, opened, "Dropped: both arms stopped")
    assert monitor.releases["right"]["release_report"] == "obs-5"


def test_phase_uses_reported_goal_and_executed_commands_on_either_arm():
    from hexashell.research.integration import _arguments

    def started(name, args, result, *, ran=True, error=None):
        pos, feed = trace()
        feed(
            {
                "name": name,
                "kwargs": _arguments(name, args, {}),
                "summary": result,
                "stateful": ran,
                "error": error,
            }
        )
        return pos.schedule.manipulation_started

    assert started("gripper", ("left", "close"), {"goal": 0, "holding": True})
    assert started(
        "both", (None, {"grip": "shut"}), {"right": {"goal": 0.05, "holding": False}}
    )
    assert started(
        "both", ({"grip": 0, "by": [0, 0, -0.1]},), {"left": {"reached": True}}
    )
    assert started(
        "both",
        (),
        {"left": {"dropped": True}, "right": {"goal": 0, "holding": True}},
        error="Dropped: left",
    )
    assert not started(
        "both",
        (),
        {"left": {"refused": True, "goal": 0}, "right": {"reached": True}},
        error="Blocked: refused",
    )
    assert not started(
        "gripper", ("right", "close"), {"goal": 0, "holding": False}, ran=False
    )
    assert not started("gripper", ("right", "close"), {"goal": 1, "holding": False})
