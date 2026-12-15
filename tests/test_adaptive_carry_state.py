"""Exercise carry updates through Adaptive.recorded with only native grip evidence."""

from types import SimpleNamespace

import pytest

from hexashell.research.adaptive import Adaptive


@pytest.fixture
def episode():
    arms = {side: SimpleNamespace(at=(0, 0, 0.8), angles=(0, 0, 0)) for side in ("left", "right")}
    scene = SimpleNamespace(carried={"left": {1: None}, "right": {2: None}})
    host = SimpleNamespace(
        scene=scene,
        _state=lambda: SimpleNamespace(arms=arms),
        driver=SimpleNamespace(holding=lambda side: bool(scene.carried[side])),
    )
    events = []
    ada = Adaptive(
        SimpleNamespace(
            ep=SimpleNamespace(session=SimpleNamespace(host=host)),
            visual=None,
            pos=None,
            gaph=None,
            log=events.append,
        )
    )

    def record(name, step, summary, error=None, **kwargs):
        row = {
            "name": name,
            "kwargs": kwargs,
            "summary": dict(summary, steps_used=1),
            "error": error,
            "stateful": True,
        }
        ada.recorded(row, step)
        return row

    record("both", 1, {side: {"arm": side, "goal": 0, "holding": True} for side in arms})
    assert ada.loaded == {"left": 1, "right": 2}
    return ada, record, events


@pytest.mark.parametrize("dropped,kept", [("left", "right"), ("right", "left")])
def test_drop_keeps_other_anchor_and_allows_its_later_release(episode, dropped, kept):
    ada, record, events = episode
    ada.host.scene.carried[dropped].clear()
    prior = ada.loaded.copy()
    ada.host._state().arms[kept].at = (0, 0, 0.85)
    row = record(
        "both",
        2,
        {dropped: {"arm": dropped, "dropped": True}, kept: {"arm": kept, "goal": 0, "holding": True}},
        "Dropped: stopped",
    )
    assert row["arm_instances"] == prior
    assert ada.loaded == {kept: prior[kept]}
    assert ada.carry.close_points == {kept: (0, 0, 0.8)}
    assert ada.carry.pending[kept]["step"] == 1
    assert ada.carry.reminder(False) == "dropped"
    assert ada.carry.reminder(True) is None
    ada.host.scene.carried[kept].clear()
    record("gripper", 3, {"arm": kept, "goal": 1, "holding": False}, arm=kept)
    assert not ada.loaded
    effects = [e for e in events if e["kind"] == "object_effect"]
    assert effects[-1]["outcome"] == "release"
    assert effects[-1]["instance_id"] == prior[kept]


def test_legacy_unscoped_drop_checks_both_existing_holds(episode):
    ada, record, events = episode
    ada.host.scene.carried["left"].clear()
    record("both", 2, {}, "Dropped: stopped")
    assert ada.loaded == {"right": 2}
    assert [e["arm"] for e in events if e.get("outcome") == "dropped" and e["kind"] == "object_effect"] == [
        "left"
    ]


def test_simultaneous_drop_and_release_have_distinct_effects(episode):
    ada, record, events = episode
    ada.host.scene.carried.clear()
    record(
        "both",
        2,
        {"left": {"arm": "left", "dropped": True}, "right": {"arm": "right", "goal": 1, "holding": False}},
        "Dropped: stopped",
    )
    assert not ada.loaded and not ada.carry.close_points
    effects = [(e["arm"], e["outcome"], e["instance_id"]) for e in events if e["kind"] == "object_effect"]
    assert effects[-2:] == [("left", "dropped", 1), ("right", "release", 2)]


@pytest.mark.parametrize("blocked,other", [("left", "right"), ("right", "left")])
def test_blocked_stop_is_scoped_to_the_arm_that_reported_it(episode, blocked, other):
    ada, record, _events = episode
    record(
        "both",
        2,
        {blocked: {"arm": blocked, "blocked": True}, other: {"arm": other, "reached": True}},
        "Blocked: stopped",
    )
    assert ada.operations.view(blocked)["recovery"]["reason"] == "obstruction"
    assert not ada.operations.view(other).get("recovery")
    assert ada.loaded == {"left": 1, "right": 2}


@pytest.mark.parametrize(
    "error,reason", [("NotExecuted: bad path", "unreachable"), ("Blocked: close refused", "obstruction")]
)
def test_unexecuted_pair_without_receipts_keeps_route_refusal(episode, error, reason):
    ada, _, _ = episode
    row = {
        "name": "both",
        "kwargs": {"left": {"grip": "close"}, "right": {"grip": "close"}},
        "summary": {},
        "error": error,
        "stateful": False,
    }
    ada.recorded(row, 2)
    for arm in ("left", "right"):
        assert ada.operations.view(arm)["recovery"]["reason"] == reason
    assert ada.loaded == {"left": 1, "right": 2}


@pytest.mark.parametrize("action", ["goto", "home"])
def test_stationary_or_homing_loss_keeps_correct_arm_and_identity(episode, action):
    from test_both import DOWN, L, R, _Loses

    from hexashell.research.integration import _summary
    from hexashell.research.pos.attempts import AttemptTracker

    # Use the driver's paired simulation to exercise the actual receipt, including
    # a keeper stop where the moving arm is different from the arm that slipped.
    arms = _Loses()
    arms.grip_floor = 0.4
    driver = arms.driver()
    driver.keeper_stop = True
    driver.both(dict(xyz=L, **DOWN), dict(xyz=R, **DOWN))
    assert driver.gripper("right", "close").holding
    arms.at = 3
    if action == "goto":
        result = driver.goto("left", by=(0, 0.14, 0), contact=True)
        assert result.halt == "Dropped" and not result.dropped
        kwargs = {"arm": "left"}
        error = "Dropped: stopped"
    else:
        result = driver.home()
        assert result.dropped
        kwargs = {}
        error = None
    assert result.dropped_arms == ("right",)
    ada, record, _ = episode
    ada.host.scene.carried["right"].clear()
    row = record(action, 2, _summary(result), error, **kwargs)
    assert ada.loaded == {"left": 1}
    assert row["arm_instances"] == {"right": 2}
    tracker = AttemptTracker()
    attempt = tracker.update([row], goal="pair", step=2)
    assert not tracker.report().get("blocked")
    assert (attempt["outcome"], attempt["arm"], attempt["instance_id"]) == ("dropped", "right", 2)
