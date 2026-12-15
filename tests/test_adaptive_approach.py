"""GAPH contact-leg checks are specific to one plan, measurement and arm."""

from types import SimpleNamespace

import fakes
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401

from hexashell.kernel.host import CallFailed
from hexashell.motion.rig import ROBODOJO
from hexashell.research.guard import ActionGuard


@pytest.mark.parametrize("source", ["ranked", "fast"])
def test_pregrasp_is_not_contact_in_same_cell(run, source):  # noqa: F811
    plan = "o.guidance['geometry']['best']" if source == "ranked" else "robot.fast_grasp(o)"
    out, _, events, _ = run(
        [
            [
                fakes.python_call(f"""
o = robot.measure('red block')
plan = {plan}
robot.focus(o, arm='right')
pre = robot.goto(**plan['pregrasp'])
assert pre.ok
step = robot.state().step
robot.goto(**plan['contact'], dry_run=True)
try:
    robot.gripper('right', 'close')
except Blocked as exc:
    assert 'no descent' in str(exc)
else:
    raise AssertionError('premature close was executed')
assert robot.state().step == step
""")
            ],
            [
                fakes.python_call("""
assert robot.goto(**plan['contact']).ok
assert robot.gripper('right', 'close').holding is False
""")
            ],
            [fakes.finish_call()],
        ],
        profile="adaptive",
        pos_budget_fraction=0,
    )
    report = out["research"]["adaptive"]["guard"]
    assert report["missing_descent_refusals"] == 1
    assert report["pregrasp_matches"] == 1 and report["severe_descents"] == 0
    first = next(e for e in events if e["kind"] == "adaptive_arrival")
    assert first["approach"]["source"] == source and first["close_blocked"]
    pre, contact = [e for e in events if e["kind"] == "adaptive_plan_check"]
    assert pre["stage"] == "pregrasp" and pre["remaining_descent_mm"] > 20
    assert contact["stage"] == "contact" and contact["follows_pregrasp"]
    for leg in (pre, contact):
        assert leg["command_match"] and leg["arrival_match"] and leg["status"] == "matched"
    assert sum(e["kind"] == "gripper" for e in events) == 1


@pytest.fixture
def scenario():
    state = SimpleNamespace(at=(0.1, 0.2, 0.93), angles=(90, 82, 0), gripper=1.0)
    host = SimpleNamespace(
        rig=ROBODOJO,
        snap=SimpleNamespace(step=25),
        driver=SimpleNamespace(
            short={"right": None}, squeezing=lambda arm: False, now=SimpleNamespace(arms={"right": state})
        ),
        _state=lambda: SimpleNamespace(arms={"right": state}),
    )
    guard = ActionGuard(host, lambda _: None)
    focus = {"instance_id": 1, "provisional": True}
    measured = {
        "id": 1,
        "step": 15,
        "views": ["head", "right_wrist"],
        "top": 0.89,
        "center_xyz": (0.1, 0.2, 0.83),
        "current_at_measurement": True,
        "err_mm": 2.3,
    }
    plan = {
        "status": "estimated",
        "instance_id": 1,
        "best": {
            "pregrasp": {"arm": "right", "xyz": state.at, "yaw": -98},
            "contact": {"arm": "right", "xyz": (0.1, 0.2, 0.87), "yaw": -98},
            "min_side_margin_m": 0.003,
        },
    }
    arrival = {
        "arm": "right",
        "at": state.at,
        "angles": state.angles,
        "target": state.at,
        "target_angles": state.angles,
        "blocked": False,
        "reached": True,
        "dropped": False,
        "steps_used": 10,
        "lag_mm": 0.5,
        "err_deg": 0.1,
    }

    def arrive(geometry=plan, contact=False):
        guard.after({"name": "measure", "summary": measured, "stateful": False}, 15, focus=focus)
        guard.before("goto", {"arm": "right", "contact": contact})
        guard.after(
            {"name": "goto", "summary": arrival, "stateful": True}, 25, focus=focus, geometry=geometry
        )

    def update(**kwargs):
        fresh = dict(measured, **kwargs, step=25)
        guard.after({"name": "measure", "summary": fresh, "stateful": False}, 25, focus=focus)

    return SimpleNamespace(
        guard=guard,
        state=state,
        arrive=arrive,
        update=update,
        focus=focus,
        measured=measured,
        arrival=arrival,
        host=host,
    )


def test_remeasurement_is_not_descent_and_does_not_imply_the_new_pose_is_correct(scenario):
    s = scenario
    s.arrive()
    s.update(top=0.909, warning="cross-view disagreement")
    assert s.guard.context()["right"]["approach"]["tip_gap_mm"] == 8.0
    s.guard.before("gripper", {"arm": "left", "opening": "close"})
    s.guard.before("goto", {"arm": "right", "grip": 0, "dry_run": True})
    with pytest.raises(CallFailed, match="no descent"):
        s.guard.before("both", {"right": {"grip": "close"}, "left": {"grip": "open"}})
    s.update(top=0.929)
    s.guard.before("gripper", {"arm": "right", "opening": "close"})


@pytest.mark.parametrize(
    "case",
    [
        "warning",
        "other_arm",
        "no_plan",
        "single_view",
        "held",
        "stale",
        "intentional",
        "ambiguous",
        "clear",
        "changed",
        "unreliable",
    ],
)
def test_guard_abstains_without_positive_approach_evidence(scenario, case):
    s = scenario
    if case == "warning":
        s.measured["warning"] = "uncertain"
    elif case == "other_arm":
        s.focus["arm"] = "left"
    elif case == "single_view":
        s.measured["views"] = ["head"]
    elif case == "held":
        s.host.driver.squeezing = lambda arm: True
    elif case == "stale":
        s.arrival["steps_used"] = 9
    if case == "no_plan":
        s.arrive(geometry=None)
    else:
        s.arrive(contact=case == "intentional")
    if case == "ambiguous":
        s.guard.after({"name": "measure", "summary": {}, "stateful": False}, 25, ambiguous=True)
    elif case == "clear":
        s.guard.after({"name": "adaptive_focus", "summary": {}, "stateful": False}, 25)
    elif case == "changed":
        s.update(id=2)
    elif case == "unreliable":
        s.update(err_mm=55)
    assert not s.guard.context()["right"]["close_blocked"]
    s.guard.before("gripper", {"arm": "right", "opening": "close"})
    if case in ("no_plan", "warning", "single_view", "unreliable"):
        assert s.guard.context()["right"]["approach"]["tip_gap_mm"] == 27.0


def _contact(s, step=30, **changes):
    contact = (0.1, 0.2, 0.87)
    part = dict(s.arrival, target=contact, at=contact, steps_used=5)
    part.update(changes)
    s.guard.before("goto", {"arm": "right"})
    s.guard.after({"name": "goto", "summary": part, "stateful": True}, step, focus=s.focus)
    return s.guard.context()["right"].get("plan_check")


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"target": (0.11, 0.2, 0.87)}, "deviated"),
        ({"target_angles": (90, 50, 0)}, "deviated"),
        ({"at": (0.1, 0.2, 0.886)}, "missed"),
        ({"angles": (90, 89, 0)}, "missed"),
        ({"blocked": True}, "missed"),
        ({"reached": False}, "missed"),
        ({"angles": (90, -98, 0)}, "matched"),
    ],
)
def test_compare_command_and_actual_arrival_independently(scenario, changes, expected):
    s = scenario
    s.arrive()
    leg = _contact(s, **changes)
    assert leg["stage"] == "contact" and leg["status"] == expected
    assert leg["follows_pregrasp"]
    assert leg["command_match"] == (expected != "deviated")
    assert leg["arrival_match"] == (expected != "missed")
    s.guard.before("gripper", {"arm": "right", "opening": "close"})


@pytest.mark.parametrize("cause", ["wait", "change_target", "remeasure", "search", "repeat", "gap"])
def test_contact_evidence_is_single_use(scenario, cause):
    s = scenario
    s.arrive()
    assert s.guard.context()["right"]["plan_check"]["stage"] == "pregrasp"
    if cause == "wait":
        s.guard.after({"name": "wait", "summary": {}, "stateful": True}, 26)
    if cause == "change_target":
        s.focus["instance_id"] = 3
        s.guard.after({"name": "adaptive_focus", "summary": {}, "stateful": False}, 25, focus=s.focus)
    if cause == "remeasure":
        s.update()
    if cause == "search":
        s.guard.cancel_approach()
    if cause == "repeat":
        assert _contact(s)["status"] == "matched"
    assert _contact(s, step={"wait": 31, "repeat": 35, "gap": 40}.get(cause, 30)) is None


def test_editing_an_approach_never_creates_a_hard_veto(scenario):
    s = scenario
    s.arrival.update(target=(0.108, 0.2, 0.93), at=(0.108, 0.2, 0.93))
    s.arrive()
    row = s.guard.context()["right"]
    assert row["plan_check"]["status"] == "deviated" and not row["close_blocked"]
    s.guard.before("gripper", {"arm": "right", "opening": "close"})


def test_contact_can_arrive_within_native_tolerance_but_outside_estimated_margin(scenario):
    s = scenario
    s.arrive()
    leg = _contact(s, at=(0.10, 0.205, 0.87))
    assert leg["status"] == "matched" and leg["outside_projected_margin"]
    assert leg["closing_offset_mm"] > 3
