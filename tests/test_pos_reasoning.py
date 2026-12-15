"""PoS questions and evidence levels in the actual executor handoff."""

import pytest
from test_research_pos import Script, candidate, audit
from test_pos_local_world import measure, MOVE, HOLD
from hexashell.research.pos import Pos


@pytest.fixture
def pos():
    return Pos("Pick and place", {}, lambda _: None, adaptive=True)


def cell(p, *records, route=None):
    p.begin_cell()
    p.after_cell("done", list(records))
    return p.executor_state(intervention=route).get("local", {})


def query(op="verify_placement", **fields):
    return dict(
        name="gaph_query",
        summary=dict(instance_id=1, reference_id=2, operation=op, status="estimated", **fields),
    )


def test_movement_is_not_goal_evidence(pos):
    cell(pos, measure())
    hold = cell(pos, HOLD)
    assert hold["active_question"]["reason"] == "hold"
    assert hold["progress"]["driver_outcome"] == "held_unverified"
    assert "observed_displacement_ids" not in hold["progress"]
    s = cell(pos, measure(0.1))
    assert s["progress"]["observed_displacement_ids"] == [1]
    assert not s["progress"]["task_approved"]
    assert s == pos.executor_state()["local"]
    assert "observed_displacement_ids" not in cell(pos)["progress"]


def test_release_requires_landing_evidence(pos):
    cell(pos, HOLD)
    release = dict(name="gripper", stateful=True, summary=dict(arm="left", holding=False, goal=0.08))
    assert cell(pos, release)["active_question"]["reason"] == "landing"
    assert "active_question" not in cell(pos, measure())


@pytest.mark.parametrize(
    "q,reason",
    [
        (query("contain", opening_source="outer_box"), "inner_opening"),
        (query("contain", opening_source="caller", contained_consistent=False), "geometry_mismatch"),
        (query(placement_consistent=None), "geometry_unknown"),
        (query(placement_consistent=False), "geometry_mismatch"),
    ],
)
def test_query_gap_is_scoped_and_expires(pos, q, reason):
    s = cell(pos, q)
    assert s["active_question"]["reason"] == reason
    assert s["active_question"]["reference_id"] == 2
    assert "active_question" not in pos.executor_state(intervention={"focus": {"instance_id": 3}})["local"]
    assert "active_question" not in cell(pos, measure(id=2))
    cell(pos, q)
    assert "active_question" not in cell(pos, MOVE)
    cell(pos, q)
    s = cell(pos, query(placement_consistent=True, support_consistent=True))
    assert "active_question" not in s
    assert not s["progress"]["task_approved"]


def test_conflict_outweighs_geometry(pos):
    cell(pos, measure())
    route = {"focus": {"instance_id": 1}, "geometry": query(placement_consistent=False)["summary"]}
    s = cell(pos, measure(label="box"), route=route)
    assert s["active_question"]["reason"] == "identity"
    assert cell(pos, measure(label="box", warning="occluded"))["active_question"]["reason"] == "visibility"
    assert "active_question" not in cell(pos, measure(label="box"))
    route["object"] = {"lift_check": {"status": "inconsistent"}}
    assert cell(pos, route=route)["active_question"]["reason"] == "lift_mismatch"


@pytest.mark.parametrize("resolved", [True, False])
def test_review_timestamp_is_not_renewed(resolved):
    p = Pos("Pick and place", {"head": b"rgb"}, lambda _: None, adaptive=True)
    p.effect_review = True
    p.before_request(Script(candidate(), audit()))
    p.begin_cell(dict(goal="pick", phase="grasp", expected="lift"))
    p.after_cell("", [MOVE, {"name": "look"}], [("head", b"lift", {"call": 1, "current_at_delivery": True})])
    ref = "obs-1-image-0"
    update, review = candidate(ref), audit()
    review["effect"] = dict(goal="pick", status="satisfied", reason="lift visible", evidence=[ref])
    if resolved:
        update["achievement"][0].update(id="place", target="Place block")
        update["active_gap"]["id"] = "place"
        review["directive"]["goal_id"] = "place"
    p.before_request(Script(update, review))
    s = p.executor_state()["local"]["progress"]
    assert ("last_satisfied_review" in s) == resolved
    if resolved:
        assert s["last_satisfied_review"]["this_cell"]
        after = cell(p, MOVE)["progress"]
        assert after["last_satisfied_review"] == dict(goal="pick", sequence=1, epoch=1, this_cell=False)
        assert not after["task_approved"]


def test_frozen_mode():
    assert not cell(Pos("T", {}, lambda _: None, adaptive=False), measure())


def check_meta(**overrides):
    check = dict(id="place", instance_id=1, target_m=[0, 0], tolerance_m=0.01)
    check.update(overrides)
    return dict(
        requirements=[dict(id="place", kind="condition", target="center within 1cm")], center_check=check
    )


@pytest.mark.parametrize("x,status", [(0.007, "inside"), (0.009, "uncertain"), (0.013, "outside")])
def test_metric_is_provisional_and_expires(pos, x, status):
    pos.begin_cell(check_meta())
    pos.after_cell("", [measure(x)])
    local = pos.executor_state()["local"]
    assert local["center_checks"][0]["status"] == status
    assert local["executor_requirements"]["place"]["status"] == "open"
    if status != "inside":
        assert local["active_question"]["reason"] == "center_" + status
    assert not pos.approved
    assert "center_checks" not in cell(pos, MOVE)
    assert "center_checks" not in cell(pos, measure(x, warning="occluded"))
    assert "center_checks" not in cell(pos, measure(x, id=2))


def test_xyz_constraint(pos):
    pos.begin_cell(check_meta(target_m=[0, 0, 0.03]))
    pos.after_cell("", [measure()])
    assert pos.executor_state()["local"]["center_checks"][0]["error_mm"] == 30


@pytest.mark.parametrize(
    "invalid",
    [
        dict(target_m=[0]),
        dict(instance_id=True),
        dict(id="unknown"),
        dict(tolerance_m=-1),
        dict(target_m=[float("nan"), 0]),
        dict(target_m=[0, True]),
    ],
)
def test_bad_check(pos, invalid):
    pos.begin_cell(check_meta(**invalid))
    pos.after_cell("", [measure()])
    assert "invalid_center_check" in pos.executor_state()["local"]["issues"]


def test_conflicting_support_is_not_an_identity_question(pos):
    s = cell(pos, measure(on="Thing#2"), query(support_consistent=False, placement_consistent=False))
    assert s["active_question"]["reason"] == "support_conflict"
