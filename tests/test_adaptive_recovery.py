"""Offline policies are counts of observed retries, not task rewards."""

import json
from collections import Counter

import pytest

from bench.fit_recovery import examples, fit
from hexashell.research.recovery import SCHEMA, load_policy


def call(index, tool="gripper", arm="left", held=False, **kw):
    return dict(call=index, tool=tool, kwargs=dict(arm=arm, opening="close", **kw),
                summary=dict(steps_used=int(tool == "gripper"), holding=held), error=None)


def step(index, *calls, goal="a"):
    return dict(kind="progress_feedback", sequence=index,
                feedback=dict(active_subgoal=goal, public_calls=list(calls)))


def test_retries_and_interventions_exclude_dry_runs_other_arm_and_verdict():
    first = call(0)
    second = call(1, xyz=[0, 0, .8], yaw=0)
    third = call(7, held=True, xyz=[0, 0, .8], yaw=35)
    events = [dict(kind="adaptive_focus", focus={"instance_id": 2}), step(1, first),
              step(2, first, second, call(2, "look")),
              step(3, call(3, arm="right", held=True), call(4, dry_run=True),
                   dict(call(5, "measure"), summary=dict(found=True, id=2)),
                   dict(call(6, "gaph_query", instance_id=2), summary=dict(status="estimated"))),
              step(4, third), dict(kind="verdict", success=False)]
    counts = Counter()
    assert list(examples(events, counts)) == [("change_pose+compute+measure+observe", True)]
    assert counts["with_focus"] == 1 and counts["empty_closes"] == 2


@pytest.mark.parametrize("later", [
    [step(3, call(3, held=True))],  # missing call 2
    [step(3, call(2, held=True), goal="b")],
    [step(3, call(2, held=None)), step(4, call(3, held=True))],
    [step(3, call(2, arm="right", held=True))],
    [step(10, call(2, held=True))],
    [dict(kind="adaptive_focus", focus={"instance_id": 3}), step(3, call(2, held=True))],
    [step(3, dict(call(2), error="Blocked")), step(4, call(3, held=True))],
])
def test_never_bridge_uncertain_outcomes(later):
    events = [step(1, call(0)), step(2, call(1)), *later]
    assert not list(examples(events, Counter()))


def test_episode_split_and_copies(tmp_path):
    def create(name, n):
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "events.jsonl"
        rows = [step(1, call(0, yaw=n)), step(2, call(1)), step(3, call(2, held=True))]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    a = create("a", 0)
    b = create("b", 0)
    create("c", 1)
    create("d", 2)
    policy = fit(tmp_path)
    assert policy["diagnostics"]["duplicate"] == 1 and policy["holdout_episodes"] == 1
    assert policy["train"]["other"]["samples"] == 2
    assert policy["reason"] == "insufficient_training_support"
    with pytest.raises(ValueError, match="share"):
        fit(a, b)


def test_heldout_gate_and_no_freeform_instructions(tmp_path):
    policy = tmp_path / "policy.json"
    assert not load_policy(policy).enabled
    policy.write_text("invalid")
    assert not load_policy(policy).enabled

    def group(n, ok):
        return dict(samples=n, reported_holds=ok, episodes=3)

    data = dict(schema=SCHEMA, train=dict(measure=group(20, 19), other=group(20, 1)),
                holdout=dict(measure=group(6, 2), other=group(6, 5)), advice="unsafe")
    policy.write_text(json.dumps(data))
    assert load_policy(policy).reason == "holdout_not_consistent"
    data["holdout"] = dict(measure=group(6, 6), other=group(6, 2))
    policy.write_text(json.dumps(data))
    model = load_policy(policy)
    assert model.enabled
    attempt = dict(arm="left", outcome="empty_grasp", failures=2)
    row = model.suggest(attempt)
    assert row["intervention"] == "measure" and row["reported_holds"] == 19
    assert "unsafe" not in str(row)
    assert model.suggest(dict(attempt, outcome="holding")) is None
    assert model.suggest(dict(attempt, failures=1)) is None
    data["holdout"]["measure"]["reported_holds"] = 7
    policy.write_text(json.dumps(data))
    assert not load_policy(policy).enabled


def test_auto_geometry_counted_once_and_stale_measure_not_counted():
    auto = dict(kind="adaptive_geometry", geometry=dict(status="estimated", operation="grasp", instance_id=2))
    stale = dict(call(2, "measure"), summary=dict(found=True, id=2, current_at_measurement=False))
    events = [dict(kind="adaptive_focus", focus={"instance_id": 2}),
              step(1, call(0)), step(2, call(1)), auto, auto, step(3, stale),
              step(4, call(3, held=False))]
    assert list(examples(events, Counter())) == [("compute", False)]
