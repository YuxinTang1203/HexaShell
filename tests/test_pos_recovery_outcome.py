"""A local warning can change behaviour without resolving the intended goal."""

from copy import deepcopy

import pytest

from hexashell.research.pos import Pos
from hexashell.research.pos.recovery_outcome import RecoveryOutcome

WARNING = {"pattern": "static", "basis": "failure", "gap_type": "achievement"}


@pytest.fixture
def trace():
    p = Pos("Place block", {}, lambda _: None, adaptive=True)
    p.begin_cell()
    tracker = RecoveryOutcome()

    def feed(warning=None, *, outcome="empty_grasp", info=False, changed=None, target=2, reference=3, skip=0):
        p.sequence += 1 + skip
        receipt = {
            "goal": p.active,
            "instance_id": target,
            "outcome": outcome,
            "retry_changed": changed,
            "progress": {"info": info, "physical": outcome in ("held_unverified", "moved"), "goal": False},
        }
        old = deepcopy((p.belief, receipt, warning))
        tracker.observe(p, receipt, warning, reference=reference)
        assert (p.belief, receipt, warning) == old
        return tracker.context(p)

    feed.pos = p
    feed.context = lambda: tracker.context(p)
    return feed


def test_feedback_tracks_repeat_and_distinguishes_information(trace):
    assert not trace()
    assert not trace(WARNING)
    repeat = trace(WARNING)
    assert repeat["status"] == "repeated" and repeat["warning_sequence"] == 2
    repeat.clear()
    assert trace.context()["status"] == "repeated"
    moved = trace(changed=True)
    assert moved["status"] == "changed_unverified" and moved["outcome"] == "empty_grasp"
    assert trace(outcome="held_unverified")["status"] == "changed_unverified"
    assert trace(info=True, outcome="observed")["status"] == "information_progress"
    assert not trace() and not trace.pos.approved


@pytest.mark.parametrize(
    "change", ["goal", "focus", "question", "gap", "target", "reference", "skip", "revision"]
)
def test_scope_or_discontinuity_never_credits_other_attempt(trace, change):
    trace(WARNING)
    p = trace.pos
    kwargs = {}
    if change == "goal":
        p.active = "other"
    elif change == "focus":
        p.local_progress.focus = "other"
    elif change == "question":
        p.local_progress.question = {"question": "Why?"}
    elif change == "gap":
        p.belief["active_gap"]["id"] = "other"
    elif change == "revision":
        p.revision += 1
    else:
        kwargs[change] = 1
    assert not trace(info=True, **kwargs)


def test_old_or_wrong_audit_is_not_credit(trace):
    trace(WARNING)
    for _ in range(3):
        assert trace(outcome="idle")["status"] == "no_evidence"
    p = trace.pos
    matched = {"goal": p.active, "sequence": p.sequence, "epoch": p.motion_epoch}
    for key, value in [("goal", "another"), ("sequence", p.sequence - 1), ("epoch", 1)]:
        p.reasoning.audit = {**matched, key: value}
        assert trace.context()["status"] == "no_evidence"
    p.reasoning.audit = matched
    assert trace.context()["status"] == "audited_progress"
    assert not p.approved and not trace()


def test_no_boolean_coercion_or_alert_only_feedback(trace):
    assert not trace(WARNING)
    assert trace(info=1, changed="yes")["status"] == "no_evidence"
