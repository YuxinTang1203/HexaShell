"""Native Driver v2 and real worker, synthetic RGB. No simulator ground truth in the policy."""

import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_native_approach import episode
from test_research_episode import run  # noqa: F401

SETUP = """
o = robot.measure("red block")
p = o.guidance["geometry"]["best"]
pre, contact = p["pregrasp"], p["contact"]
"""


@pytest.mark.parametrize("profile", ["adaptive", "adaptive_no_openvl"])
def test_multi_object_edited_hover_and_descent(run, profile):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            SETUP
            + """
other = robot.measure("blue block")
assert not robot.operation().get("waypoint")
pre["xyz"][2] -= .030
assert robot.goto(**pre).ok
""",
            """
contact["xyz"][2] += .003
contact["yaw"] += 2.
assert robot.goto(**contact, dry_run=True).ok
m = robot.goto(**contact)
assert m.ok
r = robot.action_status("right")["arrival"]["geometry_review"]
assert r["instance_id"] == o.id and r["stage"] == "contact"
assert r["basis"] == "prior_hover" and r["arrival"]["status"] == "estimated", r
assert not robot.operation().get("waypoint")
""",
        ],
        profile,
    )
    checks = [e for e in events if e["kind"] == "gaph_preflight"]
    assert [e["dry_run"] for e in checks] == [False, True, False]
    assert checks[0]["delta_mm"] == pytest.approx(30)
    assert checks[2]["delta_mm"] == pytest.approx(3)
    assert checks[2]["delta_deg"] == pytest.approx(2)
    assert checks[2]["bilateral_samples"] >= 4
    assert not any(e["kind"] in ("adaptive_focus", "gripper") for e in events)
    assert events.index(checks[-1]) < max(i for i, e in enumerate(events) if e["kind"] == "goto")


def test_workspace_and_native_preview_share_checks(run):  # noqa: F811
    result, _, events, _ = episode(
        run,
        [
            SETUP
            + """
w = robot.agp(o)
angles = (contact["pitch"], contact["yaw"], 0)
ok = w.validate_grasp(contact["xyz"], angles, start_xyz=pre["xyz"])
assert ok["status"] == "estimated", ok
thin = w.validate_grasp(contact["xyz"], angles, gap_m=.01)
assert thin["reason"] == "insufficient_margin", thin
contact["grip"] = .3
m = robot.goto(**contact, dry_run=True)
assert any("insufficient_margin" in s for s in m.notes), m
"""
        ],
    )
    assert not result["step"]
    assert not any(e["kind"] == "gaph_arrival" for e in events)
    (check,) = [e for e in events if e["kind"] == "gaph_preflight"]
    assert check["status"] == "needs_revision" and check["reason"] == "insufficient_margin"


def test_no_reuse_after_motion_or_explicit_clear(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            SETUP
            + """
robot.focus()
robot.goto(**contact, dry_run=True)
o = robot.measure(o)
assert robot.goto(**pre).ok
robot.wait(1)
robot.goto(**contact, dry_run=True)
"""
        ],
    )
    assert [e["stage"] for e in events if e["kind"] == "gaph_preflight"] == ["pregrasp"]


def test_renewal_replaces_prior_plan_and_workspace(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            SETUP
            + """
w = robot.agp(o)
o = robot.measure(o, cams=["head"])
try:
    w.validate_grasp(contact["xyz"], (90,0,0))
except ValueError:
    pass
else:
    raise AssertionError("old mask")
robot.goto(**contact, dry_run=True)
"""
        ],
    )
    assert not [e for e in events if e["kind"] == "gaph_preflight" and e.get("candidate")]


def test_new_neighbour_is_checked_without_replacing_workpiece(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            SETUP
            + """
w = robot.agp(o)
assert p["grasp_check"]["status"] == "estimated"
assert not p["grasp_check"]["checked_ids"]
other = robot.measure("blue block")
s = w.validate_grasp(contact["xyz"], (90,contact["yaw"],0))
assert s["checked_ids"] == [other.id], s
m = robot.goto(**contact, dry_run=True)
assert m.geometry_review["checked_ids"] == [other.id]
assert m.geometry_review["instance_id"] == o.id
assert robot.state().step == 0
"""
        ],
    )
    assert len([e for e in events if e["kind"] == "gaph_preflight"]) == 1


def test_native_roll_relative_pose_and_explicit_focus_conflict(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            SETUP
            + """
arm = robot.state().right
delta = [x-y for x,y in zip(contact["xyz"], arm.at)]
m = robot.goto("right", by=delta, pitch=82, yaw=20, roll=55, dry_run=True)
assert m.geometry_review["sweep"] == "endpoint"
m = robot.goto(**dict(contact, grip=.1), dry_run=True)
assert m.geometry_review["reason"] == "closed_gap"
other = robot.measure("blue block")
robot.focus(other)
m = robot.goto(**contact, dry_run=True)
assert m.geometry_review["reason"] == "target_mismatch"
assert robot.operation()["instance_id"] == other.id
"""
        ],
    )
    check = next(e for e in events if e["kind"] == "gaph_preflight")
    assert check["angles"] == pytest.approx([82, 20, 55])
    assert not any(e["kind"] == "gaph_arrival" for e in events)


def test_fast_and_custom_candidates_are_checked_without_auto_selection(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            """
b = robot.measure("blue block")
o = robot.measure("red block")
assert not robot.operation().get("waypoint")
p = robot.fast_grasp(o)
m = robot.goto(**p["contact"], dry_run=True)
assert m.geometry_review["candidate"].startswith("fast")
w = robot.agp(o)
custom = w.search_sections(yaws=[0,45,90], limit=1)["hypotheses"][0]
m = robot.goto("right", custom["xyz"], pitch=90, yaw=custom["yaw"], dry_run=True)
assert m.geometry_review["instance_id"] == o.id
assert not robot.operation().get("waypoint")
"""
        ],
    )
    assert len([e for e in events if e["kind"] == "gaph_preflight"]) == 2


def test_no_gaph_ablation_preserves_native_action(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            """
o = robot.measure("red block")
m = robot.goto("right", o.center, pitch=90, yaw=0, dry_run=True)
assert m.geometry_review is None and not hasattr(robot, "agp")
"""
        ],
        "adaptive_no_gaph",
    )
    assert not any(e["kind"].startswith("gaph_") for e in events)


def test_no_agp_control_preserves_fast_and_validation(run):  # noqa: F811
    result, asked, events, _ = episode(run, [SETUP + """
assert not hasattr(robot, "agp")
assert robot.fast_grasp(o)
assert p["grasp_check"]["status"] == "estimated"
assert robot.task_geometry(o)["candidates"]
assert robot.goto(**contact, dry_run=True).geometry_review["status"] == "estimated"
"""], "adaptive_no_agp")
    assert "robot.agp(" not in str(asked[0])
    assert result["research"]["gaph"]["agp_opened"] == 0
    assert not [e for e in events if e["kind"] == "minimal_agp"]
