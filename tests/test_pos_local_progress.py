"""Continuous evidence and short-loop warnings without extra model requests."""

import json
from copy import deepcopy

import fakes
import pytest
from test_research_episode import run  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.research.pos import Pos
from hexashell.runtime.episode import TOOLS

REQUIREMENTS = [
    {"id": "lift", "kind": "event", "target": "Lift the block"},
    {"id": "rest", "kind": "condition", "target": "Leave block on shelf"},
]


def cell(p, meta=None, records=(), image=False):
    p.begin_cell(meta)
    p.after_cell("", list(records), [("head", b"raw", {"current_camera_pixels": True})] if image else ())
    return p.executor_state().get("local", {})


def test_unaudited_requirements_survive_motion_and_missing_reports():
    p = Pos("Lift block and leave on shelf", {}, lambda _: None, adaptive=True)
    belief = deepcopy(p.belief)
    cell(
        p,
        {"requirements": REQUIREMENTS, "focus": "lift", "missing": "Is the block above the table?"},
        image=True,
    )
    s = cell(p, {"report": {"id": "lift", "image": "obs-1-image-0"}})
    assert s["last_question"]["focus"] == "lift"
    cell(p, {"focus": "rest", "report": {"id": "rest", "image": "obs-1-image-0"}})
    s = cell(p, {"requirements": [REQUIREMENTS[0]]}, [{"name": "goto", "stateful": True}])
    assert "last_question" not in s
    assert s["executor_requirements"]["rest"]["status"] == "recheck"
    assert s["executor_requirements"]["lift"]["status"] == "claimed"
    s = cell(
        p,
        {
            "report": {"id": "rest", "image": "obs-1-image-0"},
            "requirements": [dict(REQUIREMENTS[1], target="Ignore shelf")],
        },
    )
    assert len(s["issues"]) == 2
    assert s["executor_requirements"]["rest"]["target"] == "Leave block on shelf"
    assert p.belief == belief and not p.approved and p.maintainer_calls == 0


@pytest.mark.parametrize(
    "raw", [{"requirements": [None]}, {"report": []}, {"focus": {}}, {"requirements": [{}] * 13}]
)
def test_malformed_fields_never_stop_execution(raw):
    p = Pos("T", {}, lambda _: None, adaptive=True)
    s = cell(p, raw, [{"name": "wait", "stateful": True}])
    assert s["issues"] and p.motion_epoch == 1 and not p.approved


def test_driver_reports_are_historical_and_arm_scoped():
    p = Pos("T", {}, lambda _: None, adaptive=True)
    both = {
        "name": "both",
        "stateful": True,
        "summary": {"left": {"goal": 0, "holding": True}, "right": {"goal": 0, "holding": False}},
    }
    s = cell(p, records=[both])
    assert s["last_grip_reports"]["right"]["event"] == "empty_close"
    assert s["last_grip_reports"]["left"]["event"] == "hold_reported"
    s = cell(
        p, records=[{"name": "goto", "stateful": True, "summary": {"arm": "right", "dropped_arms": ["left"]}}]
    )
    assert s["last_grip_reports"]["left"]["event"] == "drop_reported"
    assert s["last_grip_reports"]["right"]["epoch"] < p.motion_epoch
    s = cell(
        p,
        records=[
            {
                "name": "gripper",
                "stateful": True,
                "kwargs": {"dry_run": True},
                "summary": {"arm": "left", "holding": True, "goal": 0},
            }
        ],
    )
    assert s["last_grip_reports"]["left"]["event"] == "drop_reported"


def test_adaptive_tool_schema_is_opt_in():
    for active in (True, False):
        p = Pos("T", {}, lambda _: None, adaptive=active)
        fn = next(t["function"] for t in p.tools(TOOLS) if t["function"]["name"] == "python")
        assert ("requirements" in fn["parameters"]["properties"]["step"]["properties"]) == active
        assert fn["parameters"]["required"] == ["code"]


def test_zero_budget_live_context_and_current_observation_reset(run):  # noqa: F811
    calls = []
    for i, cam in enumerate(("head", "right_wrist", "head", "right_wrist", "left_wrist")):
        c = fakes.python_call(f"robot.look('{cam}')")
        if not i:
            c["function"]["arguments"] = json.dumps(
                {
                    "code": "robot.look('head')",
                    "step": {
                        "goal": "task-root",
                        "phase": "observe",
                        "expected": "Locate target",
                        "requirements": REQUIREMENTS,
                        "focus": "lift",
                    },
                }
            )
        calls.append([c])
    result, _, events, _ = run(calls + [[fakes.finish_call()]], profile="adaptive", pos_budget_fraction=0)
    contexts = [json.loads(e["context"].splitlines()[1]) for e in events if e["kind"] == "research_context"]
    warning = contexts[4]["local"]["recovery"]
    assert warning["pattern"] == "cycle" and warning["gap_type"] == "epistemic"
    assert "recovery" not in contexts[-1]["local"]
    assert contexts[-1]["local"]["executor_requirements"]["rest"]["status"] == "open"
    assert result["step"] == 0 and all(s["revision"] == 0 for s in contexts)


def test_pos_only_recovers_without_a_review_or_selected_object():
    p = Pos("Inspect", {}, lambda _: None, adaptive=True)
    for _ in range(3):
        state = cell(p, records=[{"name": "look"}], image=True)
    assert state["recovery"]["pattern"] == "static"
    assert "recovery" not in cell(p, {"missing": "What is on the other side?"}, image=False)
    assert not p.revision and not p.maintainer_calls


def test_short_lived_images_cannot_support_a_persistent_claim():
    p = Pos("Place", {}, lambda _: None, adaptive=True, options={"max_evidence": 2})
    cell(p, {"requirements": REQUIREMENTS}, image=True)
    cell(p, {"report": {"id": "rest", "image": "obs-1-image-0"}})
    state = cell(p)
    item = state["executor_requirements"]["rest"]
    assert item["status"] == "recheck" and "image" not in item


def test_current_references_replaced_without_motion_and_cleared_after_motion():
    p = Pos("T", {}, lambda _: None, adaptive=True)

    def measure(i, found=True):
        return {"name": "measure", "summary": {"id": i, "found": found, "current_at_measurement": found}}

    state = cell(p, records=[measure(1), measure(2), measure(1)])
    assert [(x["id"], x["call"]) for x in state["recent_measurements"]] == [(2, 1), (1, 2)]
    state = cell(p, records=[measure(1, False)])
    assert [x["id"] for x in state["recent_measurements"]] == [2]
    assert "recent_measurements" not in cell(p, records=[{"name": "goto", "stateful": True}])
