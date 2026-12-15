"""Local, unscored evidence can suggest a change without committing a belief."""

from copy import deepcopy

import pytest

from hexashell.research.pos.attempts import AttemptTracker
from hexashell.research.pos.local_health import LocalHealth


@pytest.fixture
def feed():
    attempts = AttemptTracker()
    health = LocalHealth()
    sequence = 0

    def run(
        *records, info=False, goal="place", target=3, gap=None, views=(), reference=None, credit=False, skip=0
    ):
        nonlocal sequence
        sequence += 1 + skip
        receipt = attempts.update(
            records,
            goal=goal,
            instance_id=target,
            step=sequence,
            evidence={"info": info, "views": views, "goal": credit},
        )
        original = deepcopy(receipt)
        health.observe(records, sequence=sequence, attempt=receipt, gap=gap, views=views, reference=reference)
        assert receipt == original
        return health.context()

    run.health = health
    return run


def measurement(identity=3, x=0.23, current=True):
    return {
        "name": "measure",
        "summary": {
            "current_at_measurement": current,
            "id": identity,
            "center_xyz": [x, 0.1, 0.7],
            "views": ["head", "right_wrist"],
        },
    }


def goto(x):
    return {
        "name": "goto",
        "kwargs": {"arm": "right"},
        "stateful": True,
        "summary": {"reached": True, "at": [x, 0.1, 0.8], "angles": [90.0, 0.0, 0.0]},
    }


def grip(x):
    return {
        "name": "gripper",
        "kwargs": {"arm": "right", "opening": "close", "xyz": [x, 0.2, 0.8], "yaw": 0},
        "stateful": True,
        "summary": {"holding": False},
    }


def test_unchanged_contact_changed_retry_and_detached_warning(feed):
    assert not feed(grip(0.3))
    warning = feed(grip(0.3))
    assert warning["pattern"] == "static" and warning["gap_type"] == "achievement"
    assert warning["sequences"] == [1, 2]
    warning["sequences"].clear()
    assert feed.health.context()["sequences"] == [1, 2]
    assert not feed(grip(0.33))
    assert not feed(grip(0.33))
    assert feed(grip(0.33))
    feed.health.reset()
    assert not feed.health.context()


def test_alternating_current_pixels_and_new_information(feed):
    def camera(name, pixels, **kwargs):
        return feed(
            {"name": "look"}, views=((name, pixels),), gap={"type": "achievement", "id": "a-root"}, **kwargs
        )

    assert not camera("head", "a", info=True)
    assert not camera("wrist", "b", info=True)
    assert not camera("head", "a")
    warning = camera("wrist", "b")
    assert warning["pattern"] == "cycle" and warning["period"] == 2
    assert warning["gap_type"] == "epistemic" and "distinguish" in warning["advice"]
    assert not camera("wrist", "changed")
    assert not camera("head", "a", info=True)


def test_repeated_off_target_observations_use_declared_relation_reference(feed):
    for identity in (8, 9, 8, 9):
        warning = feed(measurement(identity), reference=5)
    assert warning["pattern"] == "drift" and warning["instance_id"] == 3
    for identity in (8, 9, 8, 9):
        warning = feed(measurement(identity), reference=9)
    assert warning["pattern"] == "cycle"
    for identity in range(10, 20):
        assert not feed(measurement(identity), reference=9)


@pytest.mark.parametrize(
    "change",
    [
        {"goal": "new"},
        {"target": 5},
        {"reference": 6},
        {"info": True},
        {"gap": {"id": "view", "type": "epistemic"}},
        {"skip": 1},
        {"credit": True},
    ],
)
def test_discontinuity_clears_local_signal(feed, change):
    assert not feed(measurement())
    assert not feed(measurement())
    assert feed(measurement())["pattern"] == "static"
    assert not feed(measurement(), **change)


def test_idle_waiting_and_non_recurring_moves_abstain(feed):
    for i in range(8):
        assert not feed({"name": "wait", "stateful": True})
    for i in range(8):
        assert not feed(measurement(current=False))
    for i in range(8):
        assert not feed(goto(i * 0.01))
    for x in [0.3, 0.31, 0.32, 0.3, 0.31, 0.32]:
        warning = feed(goto(x), gap={"type": "epistemic", "id": "visibility"})
    assert warning["period"] == 3 and warning["gap_type"] == "epistemic"
    assert warning["basis"] == "pose"
    assert not feed(measurement(), {"name": "wait", "stateful": True})


def test_distinct_preview_targets_and_changed_measurements_do_not_trigger(feed):
    def preview(x):
        return {
            "name": "goto",
            "kwargs": {"arm": "right", "dry_run": True, "xyz": [x, 0.2, 0.8]},
            "summary": {"reached": True, "dry_run": True},
        }

    for i in range(10):
        assert not feed(preview(i * 0.02))
    for _ in range(3):
        warning = feed(preview(0.3))
    assert warning["basis"] == "preview"
    for i in range(10):
        assert not feed(measurement(x=i * 0.02))
