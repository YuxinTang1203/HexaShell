"""Long episodes and the first decomposition must retain the actual instruction."""

import pytest
from test_research_pos import Script, candidate, audit, final_review
from test_pos_local_world import measure, HOLD

from hexashell.research.pos import Pos
from hexashell.research.pos.instructions import spans

TASK = "Lift the block. Then place it at x=0.18 m. Finally withdraw the hand."
FRESH = "obs-1-image-0"


def test_long_unreviewed_episode_retains_original_and_conditions_after_eviction():
    task = "\n".join(f"{i}. Move item {i} to its assigned shelf." for i in range(20))
    p = Pos(task, {}, lambda _: None, adaptive=True, options={"max_evidence": 4})
    req = [dict(id=f"item-{i}", target=f"Item {i} stays on shelf", kind="condition") for i in range(12)]
    for i in range(64):
        meta = {"requirements": req} if not i else {}
        meta["focus"] = req[i % 12]["id"]
        if i == 1:
            meta["report"] = dict(id="item-0", image="obs-1-image-0")
        p.begin_cell(meta)
        p.after_cell(
            "done",
            [dict(name="goto", stateful=True), dict(name="look")],
            [("head", str(i).encode(), {"call": 1, "current_at_delivery": True})],
        )
        state = p.executor_state()
        assert state["original_task"] == task
        local = state["local"]
        parts = local["original_instruction_parts"]
        assert len(parts) <= 12 and "item 19" in " ".join(parts.values())
        parts.clear()
        assert len(local["executor_requirements"]) == 12
    assert "obs-1-image-0" not in p.evidence
    assert local["executor_requirements"]["item-0"]["status"] == "recheck"
    assert not p.approved and not p.maintainer_calls


@pytest.mark.parametrize("mode", ["missing", "partial", "invalid", "complete"])
def test_first_decomposition_drops_tail(mode):
    p = Pos(TASK, {"head": b"initial"}, lambda _: None, adaptive=True)
    p.before_request(Script(candidate(), audit()))
    assert p.revision == 1
    assert p.executor_state()["local"]["original_instruction_parts"] == {
        "part-1": "Lift the block.",
        "part-2": "Then place it at x=0.18 m.",
        "part-3": "Finally withdraw the hand.",
    }
    p.begin_cell()
    p.after_cell(
        "done",
        [dict(name="goto", stateful=True), dict(name="look")],
        [("head", b"result", {"call": 1, "current_at_delivery": True})],
    )
    assert not p.request_finish(dict(status="success", summary="done"))
    review = final_review(FRESH)
    if mode != "missing":
        review["instruction_review"] = {
            "part-1": {"reason": "Lift seen in the earlier view.", "evidence": FRESH},
            "part-2": {"reason": "Placement visible in obs-1-image-0.", "evidence": FRESH},
        }
        if mode != "partial":
            review["instruction_review"]["part-3"] = dict(
                evidence=FRESH, reason="Hand clear in obs-1-image-0." if mode == "complete" else " "
            )
    script = Script(candidate(FRESH), review, None, None)
    p.before_request(script)
    assert p.approved == (mode == "complete")
    assert all("original_instruction_parts" in c["payload"] for c in script.calls)
    assert not p.approved or not p.belief["achievement"]


def test_frozen_mode_and_decimal():
    assert not spans("Place it at (0.18, -0.08).")
    assert len(spans("把积木放入盒子，然后关盖，最后复位。")) == 3
    p = Pos(TASK, {}, lambda _: None, adaptive=False)
    assert not p.instruction_parts
    assert "instruction_review" not in p.response_schema("pos_sentinel")["properties"]


def test_hand_conflict_and_resolution():
    p = Pos(TASK, {}, lambda _: None, adaptive=True)
    p.begin_cell()
    p.after_cell(
        "",
        [
            dict(name="gripper", stateful=True, summary=dict(arm="left", goal=0, holding=False)),
            measure(on="held by left"),
        ],
    )
    assert p.executor_state()["local"]["active_question"]["reason"] == "grip_conflict"
    p.begin_cell()
    p.after_cell("", [measure()])
    assert "active_question" not in p.executor_state()["local"]
    p.begin_cell()
    p.after_cell("", [HOLD, measure()])
    assert p.executor_state()["local"]["active_question"]["reason"] == "relation_uncertain"


def test_warning_outcome_in_controller():
    p = Pos("inspect", {}, lambda _: None, adaptive=True)
    for _ in range(4):
        p.begin_cell()
        p.after_cell("", [dict(name="look")], [("head", b"same", {"current_camera_pixels": True})])
    assert p.executor_state()["local"]["recovery_outcome"]["status"] == "repeated"
    p.begin_cell()
    p.after_cell("", [HOLD])
    assert p.executor_state()["local"]["recovery_outcome"]["status"] == "changed_unverified"


@pytest.mark.parametrize(
    "explanation,changed,approved",
    [
        (None, False, False),
        ("Result requires no visual change and all states are already visible.", False, True),
        (None, True, True),
    ],
)
def test_repeated_start_image_needs_reconciliation(explanation, changed, approved):
    p = Pos("Check the block", {"head": b"same"}, lambda _: None, adaptive=True)
    p.before_request(Script(candidate(), audit()))
    p.begin_cell()
    p.after_cell(
        "",
        [dict(name="look")],
        [("head", b"new" if changed else b"same", {"call": 0, "current_at_delivery": True})],
    )
    assert not p.request_finish(dict(status="success", summary="done"))
    review = final_review(FRESH)
    if explanation:
        review["unchanged_explanation"] = explanation
    script = Script(candidate(FRESH), review, None, None)
    p.before_request(script)
    assert (FRESH in script.calls[1]["payload"].get("identical_to_initial_view", [])) != changed
    assert p.approved == approved


def test_same_unanswered_question_across_different_actions():
    p = Pos("Inspect", {}, lambda _: None, adaptive=True)
    route = {
        "focus": {"instance_id": 1, "arm": "left"},
        "next": {"mode": "verify", "reason": "verify_displacement"},
    }
    for action in ("look", "goto", "look"):
        p.begin_cell()
        p.after_cell("", [dict(name=action, stateful=action == "goto")])
        for _ in range(2):
            p.pending_check.observe(p, route)
        s = p.executor_state()["local"]
        assert ("persistent_check" in s) == (p.sequence == 3)
    assert s["persistent_check"]["consecutive"] == 3
    p.pending_check.observe(p, dict(route, attempt=dict(progress=dict(info=True))))
    assert not p.pending_check.context(p)
    for _ in range(2):
        p.begin_cell()
        p.after_cell("", [])
        p.pending_check.observe(p, route)
    assert p.pending_check.context(p)
    p.pending_check.observe(p, dict(route, focus=dict(instance_id=2)))
    assert not p.pending_check.context(p)
