"""Fail closed on missing task clauses and unsupported unchanged outcomes."""

import pytest
from test_research_pos import Script, audit, candidate, final_review
from hexashell.research.pos import Pos
from hexashell.research.pos.instructions import spans

REF = "obs-1-image-0"
TASK = "将红色积木放入蓝色盒子，关闭盒盖，再让机械臂复位。"


def finish(task, *, pixels=b"after", label="head", prior=True, fields=None):
    p = Pos(task, {"head": b"start"}, lambda _: None, adaptive=True)
    if prior:
        p.before_request(Script(candidate(), audit()))
        assert p.revision == 1
    p.begin_cell()
    p.after_cell("", [dict(name="look")], [(label, pixels, dict(call=0, current_at_delivery=True))])
    assert not p.request_finish(dict(status="success", summary="done"))
    review = final_review(REF)
    review.update(fields or {})
    script = Script(candidate(REF), review, None, None)
    p.before_request(script)
    return p, script


@pytest.mark.parametrize(
    "task,count",
    [
        (TASK, 3),
        ("Lift the block, place it on the tray and withdraw.", 3),
        ("Lift the red block and place it in the box", 2),
        ("Place the block at (0.18, -0.08), then withdraw.", 2),
        ("把方块放入盒内并关盖", 2),
    ],
)
def test_missing_parts_from_first_decomposition(task, count):
    p, script = finish(task)
    assert not p.approved and p.revision == 1
    assert len(p.instruction_parts) == count
    assert script.calls[1]["payload"]["original_instruction_parts"] == p.instruction_parts


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("label", ["head", "renamed"])
def test_prose_cannot_establish_a_change(prior, label):
    p, _ = finish(
        "Lift the red block",
        pixels=b"start",
        label=label,
        prior=prior,
        fields=dict(unchanged_explanation="The reviewer believes the lift is complete."),
    )
    assert not p.approved


@pytest.mark.parametrize("task", ["Check the block", "确认盒盖是否关闭。"])
def test_actual_inspection_can_leave_the_scene_unchanged(task):
    p, _ = finish(task, pixels=b"start", fields=dict(unchanged_explanation="The lid is already visible."))
    assert p.approved


def test_coordinate_list_does_not_make_multiple_goals():
    assert not spans("Move to [0.1, -0.08, 0.7].")
    assert not spans("移动至（0.1，0.2，0.3）。")


def review_parts():
    return {
        f"part-{i}": dict(reason=reason, evidence=REF)
        for i, reason in enumerate(["Block in box", "Lid closed", "Hand returned"], 1)
    }


@pytest.mark.parametrize("ref", ["obs-0-image-0", "obs-999-image-0", "obs-1", "task"])
def test_each_condition_requires_a_delivered_current_outcome(ref):
    rows = review_parts()
    rows["part-2"]["evidence"] = ref
    p, _ = finish(TASK, fields={"instruction_review": rows})
    assert not p.approved


def test_all_parts_may_share_a_current_view():
    p, _ = finish(TASK, fields={"instruction_review": review_parts()})
    assert p.approved


def test_all_text_and_no_observed_result_cannot_pass():
    rows = review_parts()
    for row in rows.values():
        row.update(kind="background", evidence="task")
    p, _ = finish(TASK, fields={"instruction_review": rows})
    assert not p.approved


def test_complete_checklist_does_not_override_repeated_pixels():
    p, _ = finish(
        TASK, pixels=b"start", fields={"instruction_review": review_parts(), "unchanged_explanation": "Done."}
    )
    assert not p.approved


def test_inspection_followed_by_manipulation_is_not_inspection_only():
    rows = review_parts()
    del rows["part-3"]
    p, _ = finish(
        "Inspect the block and lift it",
        pixels=b"start",
        fields={"instruction_review": rows, "unchanged_explanation": "Visible."},
    )
    assert not p.approved


def test_repeated_view_plus_unrelated_fresh_view_cannot_launder_a_stale_part():
    p = Pos(TASK, {"head": b"start"}, lambda _: None, adaptive=True)
    p.before_request(Script(candidate(), audit()))
    p.begin_cell()
    p.after_cell(
        "",
        [dict(name="look")],
        [
            (label, img, dict(call=0, current_at_delivery=True))
            for label, img in (("head", b"start"), ("wrist", b"another"))
        ],
    )
    assert not p.request_finish(dict(status="success", summary="done"))
    report = final_review(REF)
    report["completion"]["evidence"].append("obs-1-image-1")
    report["instruction_review"] = review_parts()
    report["instruction_review"]["part-2"]["evidence"] = "obs-1-image-1"
    script = Script(candidate(REF), report, None, None)
    p.before_request(script)
    assert set(report["completion"]["evidence"]) <= set(
        script.calls[1]["payload"]["evidence_delivery"]["attached_image_ids"]
    )
    assert not p.approved
