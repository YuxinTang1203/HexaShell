"""Public PoS memory distinguishes geometry evidence, hand reports and estimates."""

import json
from types import SimpleNamespace

import pytest

from hexashell.research.pos.evidence import public_calls, record_reports
from hexashell.research.pos.local_world import LocalWorld


@pytest.fixture
def episode():
    pos = SimpleNamespace(
        sequence=0,
        motion_epoch=0,
        evidence={},
        measured_at={},
        current_measurements={},
        adaptive=True,
        latest_feedback={"action_outcomes": []},
    )
    world = LocalWorld()

    def cell(*calls):
        records = public_calls(calls, pos.sequence * 100)
        pos.sequence += 1
        last = max((i for i, record in enumerate(records) if record.stateful), default=-1)
        pos.motion_epoch += int(last >= 0)
        pos.evidence[f"obs-{pos.sequence}"] = {}
        record_reports(pos, records, last, {})
        world.observe(pos, records)
        return json.loads(json.dumps(world.context(pos), allow_nan=False))

    return cell, pos


def measure(x=0, **updates):
    return {
        "name": "measure",
        "summary": {
            "id": 1,
            "label": "cup",
            "found": True,
            "center_xyz": [x, 0, 0],
            "err_mm": 2,
            "views": ["front", "top"],
            "on": "table",
            **updates,
        },
    }


MOVE = {"name": "goto", "stateful": True}
HOLD = {
    "name": "gripper",
    "stateful": True,
    "summary": {
        "arm": "left",
        "goal": 0,
        "holding": True,
        "associations": {"left": {"instance_id": 1, "basis": "native_only"}},
    },
}


def test_multiview_delta_is_ephemeral(episode):
    cell, _ = episode
    cell(measure())
    moved = cell(MOVE)
    assert moved["objects"][0]["status"] == moved["relations"][0]["status"] == "stale"
    assert "center_xyz" not in json.dumps(moved)
    (motion,) = cell(measure(0.2))["motion"]
    assert motion["delta_xyz"] == [0.2, 0, 0] and motion["distance_mm"] == 200
    assert (motion["from_source"], motion["source"]) == ("obs-1", "obs-3")
    assert not cell()["motion"]


@pytest.mark.parametrize(
    "weak",
    [
        measure(0.2, id=2),
        measure(0.2, warning="occluded"),
        measure(0.2, err_mm=None),
        measure(0.2, views=["top"]),
        measure(0.2, current_at_measurement=False),
        measure(0.2, label="apple"),
        measure(0.004),
        measure(float("nan")),
        {"name": "gaph_predict", "summary": measure(0.2)["summary"]},
    ],
)
def test_weak_or_unrelated_feedback_never_credits_motion(episode, weak):
    cell, _ = episode
    cell(measure())
    assert not cell(MOVE, weak)["motion"]


def test_failed_refresh_conflict_and_expiry(episode):
    cell, pos = episode
    cell(measure())
    missing = cell(measure(found=False, why_missing="hidden behind arm"))
    assert missing["objects"][0]["status"] == "missing"
    assert [r["kind"] for r in missing["relations"]] == ["occluded"]
    assert not cell(MOVE, measure(0.2))["motion"]
    conflict = cell(measure(label="apple"))
    assert [r["kind"] for r in conflict["relations"]] == ["conflict"]
    pos.evidence.clear()
    assert not any(cell().values())


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ({"name": "goto", "stateful": True, "summary": {"dropped_arms": ["left"]}}, "drop"),
        (
            {"name": "gripper", "stateful": True, "summary": {"arm": "left", "goal": 1, "holding": False}},
            "release",
        ),
        ({"name": "both", "stateful": True, "error": "Dropped: unknown"}, None),
    ],
)
def test_hand_links(episode, action, expected):
    cell, _ = episode
    (hold,) = cell(HOLD)["relations"]
    assert hold["kind"] == "hold" and hold["provisional"]
    cell(MOVE)
    relations = cell(action)["relations"]
    assert [(r["id"], r["kind"]) for r in relations] == ([(1, expected)] if expected else [])


@pytest.mark.parametrize(
    ("operation", "field", "kind"),
    [("stack", "support_consistent", "support"), ("contain", "contained_consistent", "contain")],
)
def test_current_geometry_only(episode, operation, field, kind):
    cell, _ = episode
    query = {
        "name": "gaph_query",
        "summary": {
            "instance_id": 1,
            "reference_id": 2,
            "operation": operation,
            "status": "estimated",
            field: False,
            "fit_consistent": True,
            "placement_center_xyz": [1, 2, 3],
        },
    }
    (relation,) = cell(query)["relations"]
    assert relation["kind"] == kind and relation["consistent"] is False and relation["provisional"]
    assert "placement_center_xyz" not in relation
    assert not cell(measure(id=2, on=None))["relations"]
    assert not cell(query, MOVE)["relations"]
    query["summary"]["status"] = "needs_observation"
    assert not cell(query)["relations"]


def test_bounded_public_calls_and_instances(episode):
    cell, _ = episode
    raw = cell(*(measure(id=i + 1) for i in range(60)))
    assert len(raw["objects"]) == 12 and len(raw["relations"]) == 24
    assert min(row["call"] for row in raw["relations"]) >= 20


def test_contradictory_geometry_keeps_both_sources(episode):
    cell, pos = episode
    cell(measure(on="Thing#2"))
    relations = cell(
        {
            "name": "gaph_query",
            "summary": {
                "instance_id": 1,
                "reference_id": 2,
                "operation": "stack",
                "support_consistent": False,
                "status": "estimated",
            },
        }
    )["relations"]
    (conflict,) = [r for r in relations if r["kind"] == "conflict"]
    assert (conflict["source"], conflict["from_source"]) == ("obs-2", "obs-1")
    del pos.evidence["obs-1"]
    assert not any(r["kind"] == "conflict" for r in cell()["relations"])


def test_expired_hold_cannot_identify_a_release(episode):
    cell, pos = episode
    (hold,) = cell(HOLD, MOVE)["relations"]
    assert hold["status"] == "stale"
    (release,) = cell({"name": "goto", "stateful": True, "summary": {"arm": "left", "release_report": True}})[
        "relations"
    ]
    assert release["from_source"] == "obs-1"
    del pos.evidence["obs-1"]
    assert not cell()["relations"]


def test_same_snapshot_cannot_establish_displacement(episode):
    cell, _ = episode
    cell(measure(step=2))
    assert not cell(MOVE, measure(0.3, step=2))["motion"]


def support(base=2, consistent=True, **extra):
    return {
        "name": "gaph_query",
        "summary": {
            "operation": "verify_placement",
            "instance_id": 1,
            "reference_id": base,
            "status": "estimated",
            "support_consistent": consistent,
            **extra,
        },
    }


def checks(world):
    return [r for r in world["relations"] if r["kind"] in ("uncertainty", "conflict")]


@pytest.mark.parametrize(
    "second,reason",
    [
        (measure(), "hold_and_support"),
        (support(), "hold_and_support"),
        (measure(on="held by right"), "two_hand_hold"),
        (measure(on="held by left", id=2), "hand_identity"),
    ],
)
def test_possible_coexistence_is_not_a_conflict(episode, second, reason):
    cell, pos = episode
    cell(HOLD)
    world = cell(second)
    (note,) = checks(world)
    assert note["provisional"] and note["kind"] == "uncertainty"
    assert note["reason"] == reason and note["arm"] in ("left", "right")
    assert (note["source"], note["from_source"]) == ("obs-2", "obs-1")
    assert (note["call"], note["from_call"]) == (100, 0)
    assert cell()["relations"] == world["relations"]
    del pos.evidence["obs-1"]
    assert not checks(cell())


def test_paired_hold_is_not_certainly_misidentified(episode):
    cell, _ = episode
    action = {
        "name": "both",
        "stateful": True,
        "summary": {
            "left": {"goal": 0, "holding": True},
            "right": {"goal": 0, "holding": True},
            "associations": {"left": {"instance_id": 1}, "right": {"instance_id": 1}},
        },
    }
    (note,) = checks(cell(action))
    assert note["kind"] == "uncertainty" and note["reason"] == "two_hand_hold"
    assert {note["arm"], note["other_arm"]} == {"left", "right"}
    assert not checks(cell(MOVE))


@pytest.mark.parametrize(
    "action",
    [
        {"name": "gripper", "stateful": True, "summary": {"arm": "left", "goal": 0, "holding": False}},
        {"name": "goto", "stateful": True, "summary": {"arm": "left", "release_report": True}},
        {"name": "goto", "stateful": True, "summary": {"dropped_arms": ["left"]}},
    ],
)
def test_hand_receipt_and_new_native_hold_disagree_only_on_same_arm(episode, action):
    cell, _ = episode
    cell(action)
    assert not checks(cell(measure(on="held by right")))
    (note,) = checks(cell(measure(on="held by left")))
    assert note["kind"] == "conflict" and note["reason"] == "empty_hand_vs_hold"
    assert note["basis"] == "gripper" and note["arm"] == "left"
    assert note["from_source"] == "obs-1" and note["source"] == "obs-3"
    assert not checks(cell(measure()))
    assert not checks(cell(action, MOVE, measure(on="held by left")))


def test_support_conflict_requires_same_pair_and_same_predicate(episode):
    cell, _ = episode
    cell(measure(on="Thing#2"))
    assert not checks(cell(support(3, False)))
    assert not checks(cell(support(placement_consistent=False)))
    (note,) = checks(cell(support(3)))
    assert note["reason"] == "multiple_supports" and note["kind"] == "uncertainty"
    assert {note["reference_id"], note["other_reference_id"]} == {2, 3}
    assert not checks(cell(support(3, False)))
    (note,) = checks(cell(support(2, False)))
    assert note["reason"] == "support_disagreement" and note["kind"] == "conflict"
    assert not checks(cell(support(2, False, status="needs_observation")))
    assert not checks(cell(MOVE, support(2, False)))


def test_negative_support_and_unrelated_or_weak_candidates_are_not_contacts(episode):
    cell, _ = episode
    assert not checks(cell(HOLD, measure(id=2), support(2, False)))
    assert not checks(cell(measure(warning="hidden")))
    assert not checks(cell(measure(on="held by left")))
    assert not checks(cell(measure(on="held by right", id=2)))


def test_target_then_reference_then_geometry_preserves_native_comparison(episode):
    cell, _ = episode
    world = cell(measure(on="Thing#2"), measure(id=2), support(2, False))
    (note,) = checks(world)
    assert note["reason"] == "support_disagreement"
    assert note["from_call"] == 0 and note["call"] == 2
    assert not checks(cell(measure(id=2)))
    assert not checks(cell(measure(id=2, found=False), support(2, False)))
