"""Without an explicit transition a previously open goal remains in force."""

from copy import deepcopy

import pytest
from test_research_pos import Script, audit, candidate, final_review as raw_final_review

from hexashell.research.pos import Pos

FRESH = "obs-1-image-0"


def final_review(ref, resolved=("pick",)):
    report = raw_final_review(ref, resolved)
    report["instruction_review"] = {
        f"part-{i}": {"reason": reason, "evidence": ref}
        for i, reason in enumerate(("Lift observed", "On tray", "Hand clear"), 1)
    }
    return report


def two(ref):
    data = candidate(ref)
    data["achievement"].append({"id": "place", "target": "Place on tray and withdraw", "entities": ["block"]})
    return data


@pytest.fixture
def pos():
    p = Pos("Lift, place on tray and withdraw", {"head": b"start"}, lambda event: None, adaptive=True)
    p.effect_review = True
    p.before_request(Script(two("obs-0-image-0"), audit()))
    assert p.revision == 1  # audited expansion of the initial root
    p.begin_cell()
    p.after_cell(
        "moved",
        [{"name": "goto", "stateful": True}, {"name": "look"}],
        [("head", b"arrival", {"call": 1, "current_at_delivery": True})],
    )
    return p


def finish(p):
    assert not p.request_finish({"status": "success", "summary": "done"})


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("change", ["missing", "target", "entity"])
def test_previous_goal_cannot_silently_disappear(pos, final, change):
    proposed = two(FRESH)
    if change == "missing":
        proposed["achievement"].pop()
    elif change == "target":
        proposed["achievement"][1]["target"] = "Place on tray"  # same ID, narrower obligation
    else:
        proposed["achievement"][1]["entities"] = []
    if final:
        finish(pos)
    ids = [g["id"] for g in proposed["achievement"]]
    old = deepcopy(pos.belief)
    script = Script(proposed, final_review(FRESH, ids) if final else audit(), None)
    pos.before_request(script)
    assert not pos.approved and pos.belief == old and pos.revision == 1
    assert FRESH in pos.pending
    assert script.calls[1]["payload"]["changed_gaps"] == [("achievement", "place")]
    assert "place" in script.calls[2]["payload"]["repair_issues"][0]


def change_row():
    return {
        "kind": "achievement",
        "previous": "place",
        "successors": ["set", "retreat"],
        "evidence": FRESH,
        "reason": "The tray is visible. Preserve both the placement and withdrawal conditions.",
    }


def split():
    data = candidate(FRESH)
    data["achievement"].extend(
        [
            {"id": "set", "target": "Place on tray", "entities": ["block"]},
            {"id": "retreat", "target": "Withdraw after placement", "entities": ["block"]},
        ]
    )
    return data


def test_explicit_split_then_revoke_and_reapprove(pos):
    report = audit()
    report["gap_changes"] = [change_row()]
    pos.before_request(Script(split(), report))
    assert pos.revision == 2
    finish(pos)
    approval = final_review(FRESH, ("pick", "set", "retreat"))
    pos.before_request(Script(split(), approval))
    assert pos.approved and not pos.belief["achievement"]
    assert pos.request_finish({"status": "success", "summary": "done"})
    pos.after_cell("observe", [{"name": "look"}])
    assert not pos.approved and pos.last_completion["status"] == "unknown"
    assert pos.belief["achievement"] == split()["achievement"]
    assert pos.belief["active_gap"] == split()["active_gap"]
    finish(pos)
    pos.before_request(Script(split(), approval))
    assert pos.approved
    pos.after_cell("motion", [{"name": "goto", "stateful": True}])
    assert not pos.approved and not pos.directive
    assert pos.belief["achievement"] == split()["achievement"]
    assert pos.belief["world"]["states"][0]["status"] == "uncertain"


@pytest.mark.parametrize(
    "field,value",
    [
        ("previous", "absent"),
        ("successors", ["missing"]),
        ("successors", ["set", "set"]),
        ("reason", " "),
        ("evidence", "obs-0-image-0"),
        ("evidence", "forged"),
    ],
)
def test_bad_replacement_keeps_old_commit(pos, field, value):
    report = audit()
    report["gap_changes"] = [{**change_row(), field: value}]
    pos.before_request(Script(split(), report, None))
    assert pos.revision == 1 and pos.belief["achievement"] == two(FRESH)["achievement"]


def test_question_needs_accounting_and_retains_id(pos):
    data = two(FRESH)
    data["epistemic"] = [{"id": "q", "target": "Is the tray visible?", "entities": []}]
    pos.before_request(Script(data, audit()))
    pos.after_cell("measure", [{"name": "measure", "summary": {"found": True}}])
    pos.before_request(Script(two(FRESH), audit(), None))
    assert pos.revision == 2 and pos.belief["epistemic"]
    report = audit()
    report["gap_changes"] = [
        {
            "kind": "epistemic",
            "previous": "q",
            "evidence": "obs-2",
            "successors": [],
            "reason": "The observation resolves visibility.",
        }
    ]
    pos.before_request(Script(two(FRESH), report))
    assert pos.revision == 3 and not pos.belief["epistemic"]


def test_tool_only_cannot_close_achievement(pos):
    report = audit()
    report["gap_changes"] = [{**change_row(), "evidence": "obs-1", "successors": []}]
    pos.before_request(Script(candidate(FRESH), report, None))
    assert pos.revision == 1
    report["gap_changes"][0]["evidence"] = FRESH
    pos.before_request(Script(candidate(FRESH), report))
    assert pos.revision == 2


def test_repair_after_omission_rechecks_both_goals(pos):
    finish(pos)
    script = Script(candidate(FRESH), final_review(FRESH), two(FRESH), final_review(FRESH, ("pick", "place")))
    pos.before_request(script)
    assert pos.approved and pos.revision == 2
    assert [c["role"] for c in script.calls] == ["pos_belief", "pos_sentinel", "pos_repair", "pos_sentinel"]
    pos.after_cell("motion", [{"name": "goto", "stateful": True}])
    assert pos.belief["achievement"] == two(FRESH)["achievement"]


def test_previously_delivered_image_is_not_a_current_review_source(pos):
    report = audit()
    report["gap_changes"] = [change_row()]
    pos.before_request(Script(two(FRESH), audit()))
    pos.after_cell("same scene", [{"name": "measure"}])
    script = Script(split(), report, None)
    pos.before_request(script)
    assert not script.calls[1]["images"]
    assert pos.revision == 2 and pos.belief["achievement"] == two(FRESH)["achievement"]
