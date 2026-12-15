"""An issued plan, an executor context and a matching pair of commands are distinct."""

import json

import pytest

from bench.replay_handoff import trace


def proposal():
    point = dict(arm="left", xyz=[0, 0, .9], pitch=90, yaw=0, roll=0)
    g = dict(instance_id=1, best=dict(pregrasp=point, contact=dict(point, xyz=[0, 0, .8])))
    state = dict(revision=1, adaptive=dict(geometry=g, object=dict(version=4)))
    return [
        dict(kind="openvl_measurement_linked", measurement_id="m", instance_id=1, found=True, selection="explicit"),
        dict(kind="object_observation", observation=dict(instance_id=1, current=True, version=4,
                                                        source=dict(measurement_id="m"))),
        dict(kind="adaptive_geometry", measurement_id="m", version=4, geometry=g),
        dict(kind="research_context", context="POS_CONTEXT\n" + json.dumps(state) + "\nother", turn=2),
        dict(kind="reply", turn=2),
        dict(kind="goto", arm="left", steps=3, target=[0, .001, .9], angles=[90, 0, 0]),
        dict(kind="goto", arm="left", steps=2, target=[0, 0, .8], angles=[90, -1, 0]),
    ]


def test_context_and_pose_metrics_are_per_query():
    events = proposal()
    again = [dict(e, turn=3) for e in events[3:5]]
    review = [dict(kind="pos_schedule", admitted=True, event="static"), dict(kind="committed", revision=1)]
    data = trace(review + events[:5] + again + events[5:] + events[5:])
    counts = data["counts"]
    assert counts["sourced"] == counts["delivered_plans"] == counts["paired_moves"] == 1
    assert counts["contexts"] == 2 and counts["committed_in_context"] == 1
    assert data["queries"][0]["turns"] == [2, 3]
    assert data["queries"][0]["matches"] == ["pregrasp", "contact"]
    assert data["review_triggers"] == {"static": 1}


@pytest.mark.parametrize("edit", [
    {"arm": "right"}, {"dry_run": True}, {"steps": 0}, {"angles": [80, 0, 0]},
    {"angles": [90, 180, 0]}, {"target": [0, .006, .8]},
])
def test_inexact_or_unexecuted_second_leg_does_not_count(edit):
    events = proposal()
    events[-1].update(edit)
    assert trace(events)["counts"]["paired_moves"] == 0


def test_no_credit_for_unsent_or_replaced_context():
    events = proposal()
    events[4]["turn"] += 1
    data = trace(events)
    assert data["counts"]["plans"] == 1
    assert not data["counts"]["delivered_plans"] and not data["counts"]["paired_moves"]
    for kind in ("measure", "adaptive_focus", "gaph_query", "find"):
        events = proposal()
        events.insert(-1, dict(kind=kind))
        assert trace(events)["counts"]["paired_moves"] == 0
    events = proposal()
    events[1]["observation"]["version"] = 3
    assert trace(events)["counts"]["sourced"] == 0
