"""Native host, isolated worker and synthetic RGB. No model endpoint or simulator."""

import json

import fakes
from test_research_episode import run, synthetic_hold, submit  # noqa: F401
from test_research_pos import candidate, audit
from test_vision import scene_and_table  # noqa: F401

from hexashell.research import modules
from hexashell.research.pos import Pos
from hexashell.research.routing import route


def test_loop(run):
    out, asked, events, cells = run([
        [fakes.python_call("""
o = robot.measure('red block')
assert o.found
robot.focus(o, arm='left')
m = robot.object_memory(o)
assert m['current'] and m['source']['measurement_id']
q = robot.task_geometry(o, arm='left')
print(q['status'])
""")],
        [fakes.python_call("""
assert robot.object_memory(o.id)['current']
robot.wait(1)
assert not robot.object_memory(o.id)['current']
o = robot.remeasure(o.id)
assert robot.object_memory(o.id)['version'] > m['version']
robot.focus()
""")],
        [fakes.finish_call()],
    ], profile="adaptive", paired_request_limit=12)
    assert out["step"] == 1
    assert out["research"]["maintenance_calls"] == 0
    assert out["research"]["gaph"]["task_queries"] == 1
    assert out["research"]["adaptive"]["events"]["measurements"] == 2
    assert len([e for e in events if e["kind"] == "adaptive_route"]) == 3
    assert "object_memory" in str(asked[0][1])
    assert "adaptive" in json.dumps(asked[1][1])
    assert "geometry" in next(e for e in events if e["kind"] == "adaptive_route" and e["sequence"] == 1)


def test_native_paired_budget(run):
    out, asked, events, cells = run([[fakes.python_call("print('native')")], [fakes.finish_call()]],
                                    profile="off", paired_request_limit=1)
    assert out["http_attempts"] == 1 and out["end"] == "request_limit"
    assert "research" not in out and len(asked) == 1


def test_effect_must_be_delivered_current_image():
    p = Pos("Stack", {"head": b"rgb"}, lambda _: None, adaptive=True)
    p.effect_review = True
    p.begin_cell()
    ref = "obs-0-image-0"
    report = dict(accepted=True, effect=dict(goal=p.active, evidence=[ref], status="satisfied", reason="visible"))
    assert p._effect(report, [])["status"] == "unknown"
    assert p._effect(report, [ref])["status"] == "satisfied"
    p.motion_epoch += 1
    assert p._effect(report, [ref])["status"] == "unknown"
    assert p._effect(dict(report, accepted=False), [ref]) is None


def test_routes():
    assert modules("adaptive") == modules("full") | {"adaptive"}
    miss = dict(outcome="empty_grasp", failures=2)
    assert route(miss, choice=True)["reason"] == "ambiguity"
    assert route(miss)["request_review"]
    assert not route(miss, budget_low=True)["request_review"]
    assert route(miss, observation={"action": "inspect_contact"})["compute"]
    assert route(miss, release=dict(phase="need_view"))["mode"] == "verify"
    assert route({}, question="which target?")["mode"] == "observe"
    assert route({})["reason"] == "native"


def test_read_only_recovery_after_miss(run):
    result, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block'); robot.focus(o,arm='left')")],
        [fakes.python_call("assert robot.gripper('left','close').holding is False")],
        [fakes.python_call("robot.gripper('left','open'); o=robot.remeasure(o.id)")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert routes[2]["next"]["mode"] == "observe"
    assert routes[3]["geometry"]["operation"] == "grasp"
    assert routes[3]["attempt"]["failures"] == 1
    assert result["research"]["adaptive"]["events"]["automatic_queries"] == 1
    assert not any(e["kind"] == "goto" for e in events)


def test_adaptive_release_audit_and_evidence(run, synthetic_hold):
    proposal = audit()
    proposal["effect"] = dict(goal="task-root", status="violated", evidence=["obs-1-image-0"],
                              reason="The target is on the table")
    result, asked, events, _ = run([
        [fakes.python_call("o=robot.measure('red block'); robot.focus(o,arm='left'); "
                           "assert robot.gripper('left','close').holding; "
                           "robot.gripper('left','open'); robot.look('head')")],
        submit(candidate("obs-1-image-0")), submit(proposal), [fakes.finish_call()]
    ], profile="adaptive", paired_request_limit=32)
    assert result["research"]["maintenance_calls"] == 2
    assert result["research"]["adaptive"]["audited_goal_events"] == 0
    assert any(e["kind"] == "adaptive_effect_review" and e["effect"]["status"] == "violated" for e in events)
    assert [e["outcome"] for e in events if e["kind"] == "object_effect"] == ["holding", "release"]
    assert "attempt_feedback" in str(asked[1][1])


def test_trial_lift_displacement_is_only_advisory():
    from hexashell.research.adaptive import lift_check
    obj = dict(warning="", views=["head", "left_wrist"],
               comparison=dict(combined_err_mm=6, delta_xyz_m=[0, 0, .03]))
    assert lift_check(obj, (0, 0, .8), (0, 0, .83))["status"] == "consistent"
    assert lift_check(obj, (0, 0, .8), (0, 0, .81))["status"] == "unknown"
    obj["comparison"]["delta_xyz_m"] = [0, 0, 0]
    assert lift_check(obj, (0, 0, .8), (0, 0, .83))["status"] == "inconsistent"
    obj["warning"] = "occluded"
    assert lift_check(obj, (0, 0, .8), (0, 0, .83))["status"] == "unknown"


def test_goal_credit_requires_audited_resolution():
    from test_research_pos import Script
    for resolved in (False, True):
        p = Pos("Pick and place", {"head": b"rgb"}, lambda _: None, adaptive=True)
        p.effect_review = True
        p.before_request(Script(candidate(), audit()))
        p.begin_cell(dict(goal="pick", phase="grasp", expected="lift"))
        p.after_cell("look", [{"name": "goto", "stateful": True}, {"name": "look"}],
                     [("head", b"after", {"call": 1, "current_at_delivery": True})])
        ref = "obs-1-image-0"
        update = candidate(ref)
        review = audit()
        review["effect"] = dict(goal="pick", status="satisfied", reason="lift visible", evidence=[ref])
        if resolved:
            update["achievement"][0].update(id="place", target="Place block")
            update["active_gap"]["id"] = "place"
            review["directive"]["goal_id"] = "place"
        p.before_request(Script(update, review))
        assert p.revision == 2
        assert bool(p.audited_effect) is resolved


def test_relation_router_and_traps():
    estimate = dict(status="estimated", operation="stack", support_consistent=False)
    assert route({}, geometry=estimate)["reason"] == "support_gap"
    assert route({}, geometry=estimate, pending="holding")["reason"] == "test_lift"
    assert route({}, geometry=estimate, release={"phase": "need_view"})["reason"] == "release"
    assert route({"pattern": "cycle", "route": "repair", "advice": "break cycle"},
                 geometry={"operation": "grasp", "status": "estimated"})["mode"] == "repair"
