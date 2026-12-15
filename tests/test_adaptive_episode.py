"""Native host, isolated worker and synthetic RGB. No model endpoint or simulator."""

import json

import fakes
from test_research_episode import call, run, synthetic_hold, submit  # noqa: F401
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
    assert routes[1]["geometry"]["operation"] == "grasp"
    assert routes[2]["next"]["mode"] == "observe"
    assert "geometry" not in routes[2]
    assert routes[3]["geometry"]["operation"] == "grasp"
    assert routes[3]["attempt"]["failures"] == 1
    queries = [event for event in events if event["kind"] == "adaptive_geometry"]
    assert len(queries) == result["research"]["adaptive"]["events"]["automatic_queries"] == 3
    # The initial measure is evaluated immediately, then focus changes the arm constraint.
    assert [q["provisional"] for q in queries] == [True, False, False]
    assert queries[0]["measurement_id"] == queries[1]["measurement_id"] != queries[2]["measurement_id"]
    assert not any(e["kind"] == "goto" for e in events)


def test_measurement_alone_drives_geometry_and_motion_invalidates_it(run):
    result, asked, events, _ = run([
        [fakes.python_call("o=robot.measure('red block')")],
        [fakes.python_call("robot.state()")],
        [fakes.python_call("robot.wait(1)")],
        [fakes.python_call("o=robot.remeasure(o.id)")],
        [fakes.finish_call()],
    ], profile="adaptive", paired_request_limit=12)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    queries = [event for event in events if event["kind"] == "adaptive_geometry"]
    assert len(queries) == 2 and len(asked) == 5 and result["step"] == 1
    assert result["research"]["gaph"].get("task_queries", 0) == 0
    assert not result["research"]["maintenance_calls"]
    for query, context in zip(queries, (routes[1], routes[4])):
        assert query["provisional"] and not context["focus"]
        assert query["measurement_id"] == context["candidate"]["measurement_id"]
        assert query["version"] == context["object"]["version"]
        assert context["candidate"]["instance_id"] == context["geometry"]["instance_id"]
    assert routes[1]["geometry"] == routes[2]["geometry"]
    assert not routes[3]["candidate"]["current"] and "geometry" not in routes[3]
    assert routes[3]["geometry_skip"] == "measurement_stale"
    assert routes[3]["next"]["reason"] == "remeasure"
    assert queries[1]["version"] > queries[0]["version"]


def test_multiple_measurements_need_explicit_target_and_clear_is_respected(run):
    result, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block'); other=robot.measure('blue block')")],
        [fakes.python_call("robot.focus(o, arm='left')")],
        [fakes.python_call("robot.focus()")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    for context in (routes[1], routes[3]):
        assert "geometry" not in context and "candidate" not in context
        assert context["geometry_skip"] == "no_unique_target"
    assert routes[1]["next"]["reason"] == "multiple_instances"
    assert len({item["measurement_id"] for item in routes[1]["choices"]}) == 2
    assert {item["label"] for item in routes[1]["choices"]} == {"red block", "blue block"}
    assert all("choices" not in r for r in routes[2:])  # Includes explicit clear.
    assert routes[2]["focus"]["instance_id"] == routes[2]["geometry"]["instance_id"]
    queries = [e for e in events if e["kind"] == "adaptive_geometry"]
    assert [q["provisional"] for q in queries] == [True, False]
    assert result["research"]["adaptive"]["events"]["automatic_queries"] == 2


def test_new_search_retires_provisional_geometry(run):
    _, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block')")],
        [call("Visual_Grounding_Tool", query="blue block", camera="head")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    assert routes[1]["candidate"] and routes[1]["geometry"]
    assert "candidate" not in routes[2] and "geometry" not in routes[2]


def test_provisional_target_does_not_get_credit_for_gripper_actions(run):
    _, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block')")],
        [fakes.python_call("robot.gripper('left', .28)")],
        [fakes.python_call("robot.gripper('left','close')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    assert routes[2]["partial_opening"]["goal"] == .28
    assert "partial_opening" not in routes[3]
    effects = [event for event in events if event["kind"] == "object_effect"]
    assert [(event["outcome"], event["instance_id"]) for event in effects] == [("empty_grasp", None)]


def test_automatic_geometry_reaches_both_reviewers_once(run):
    replies = [[fakes.python_call("o=robot.measure('red block')")]]
    replies.extend([fakes.python_call("robot.state()")] for _ in range(3))
    result, asked, events, _ = run(replies + [submit(candidate()), submit(audit()), [fakes.finish_call()]],
                                    profile="adaptive", paired_request_limit=32)
    reviews = [messages[-1]["content"][0]["text"] for tools, messages in asked if "submit_harness_state" in tools]
    assert len(reviews) == 2
    for text in reviews:
        context = json.loads(text.split("\nAttached image")[0])["operation_context"]
        assert context["candidate"]["provisional"]
        assert context["geometry"]["operation"] == "grasp"
        assert "best" not in context["geometry"]
    assert result["research"]["adaptive"]["events"]["automatic_queries"] == 1
    assert any(event["kind"] == "adaptive_route" and event["reviewed"] for event in events)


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


def test_release_during_move_requires_post_motion_view(run, synthetic_hold):
    result, _, events, _ = run([
        [fakes.python_call("o=robot.measure('red block'); robot.focus(o, arm='left'); "
                           "assert robot.gripper('left','close').holding")],
        [fakes.python_call("robot.goto('left', by=(0,0,.01), grip='open', dry_run=True)")],
        [fakes.python_call("robot.goto('left', by=(0,0,.01), grip='open')")],
        [fakes.python_call("robot.look('head')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    assert [event["next"]["reason"] for event in routes[2:]] == ["test_lift", "release", "placement_check"]
    assert routes[3]["attempt"]["outcome"] == "released_unverified"
    assert routes[3]["unverified_reports"][0]["instance_id"] == routes[1]["focus"]["instance_id"]
    assert result["research"]["adaptive"]["events"]["release"] == 1
    assert not result["research"]["adaptive"]["audited_goal_events"]


def test_distinct_camera_views_do_not_count_as_static(run):
    views = ["head", "left_wrist", "right_wrist", "right_wrist", "right_wrist"]
    script = [[fakes.python_call(f"robot.look('{camera}')")] for camera in views]
    _, _, events, _ = run(script + [[fakes.finish_call()]], profile="adaptive", pos_budget_fraction=0)
    attempts = [event["attempt"] for event in events if event["kind"] == "adaptive_attempt"]
    assert [attempt["progress"]["info"] for attempt in attempts] == [True, True, True, False, False]
    assert [attempt["pattern"] for attempt in attempts] == [None, None, None, None, "static"]


def test_derived_and_pre_motion_views_are_not_new_information(run):
    _, _, events, _ = run([
        [fakes.python_call("robot.look('head', grid=True)")],
        [fakes.python_call("robot.look('head'); robot.wait(1)")],
        [fakes.python_call("robot.look('head')")],
        [fakes.python_call("robot.wait(1); robot.look('head')")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    attempts = [event["attempt"] for event in events if event["kind"] == "adaptive_attempt"]
    assert [attempt["progress"]["info"] for attempt in attempts] == [False, False, True, True]


def test_stalled_probes_trigger_a_single_read_only_comparison(run):
    replies = [[fakes.python_call("o=robot.measure('red block'); robot.focus(o, arm='left')")]]
    replies.extend([fakes.python_call("print(robot.state().left.at)")] for _ in range(7))
    result, _, events, _ = run(replies + [[fakes.finish_call()]], profile="adaptive", pos_budget_fraction=0)
    routes = [event for event in events if event["kind"] == "adaptive_route"]
    assert routes[-1]["attempt"]["pattern"] == "exploration_stall"
    assert routes[-1]["geometry"]["operation"] == "grasp"
    assert result["research"]["adaptive"]["events"]["automatic_queries"] == 2
    queries = [i for i, event in enumerate(events) if event["kind"] == "adaptive_geometry"]
    second = events.index(routes[1])
    assert queries[-1] < second  # No additional query during the seven subsequent probes.
    assert result["step"] == 0 and not result["research"]["maintenance_calls"]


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


def test_same_cell_wrist_refresh_replaces_advice(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    table.task = "general_pickup"
    result, asked, events, _ = run([
        [fakes.python_call("""
o = robot.measure("red block", cams=["head"])
assert o.guidance["current"] and o.guidance["provisional"]
assert o.guidance["geometry"]["status"] == "needs_observation"
assert o.guidance["wrist_view"]["arm"] in ("left", "right")
refreshed = robot.reobserve(o.id)["measurement"]
assert refreshed.id == o.id and refreshed.guidance["views"] >= 2
assert refreshed.guidance["geometry"]["step"] > o.guidance["geometry"]["step"]
refreshed.guidance["geometry"]["status"] = "tampered"
""")],
        [fakes.finish_call()],
    ], profile="adaptive", pos_budget_fraction=0)
    assert "# 3. The `robot` API" in asked[0][1][0]["content"]
    assert sum(e["kind"] == "goto" for e in events) == 1
    route = [e for e in events if e["kind"] == "adaptive_route"][-1]
    assert route["geometry"]["status"] != "tampered" and result["step"] > 0


def test_agp_stall_has_specific_recovery_and_resets_on_new_source(run):
    calls = ["o = robot.measure('red block', cams=['head'])"] + ["w = robot.agp(o)"]
    calls += ["print(w.pixels('head').shape)"] * 2
    calls += ["o = robot.remeasure(o.id, cams=['head'])"]
    _, _, events, _ = run([[fakes.python_call(c)] for c in calls] + [[fakes.finish_call()]],
                          profile="adaptive", pos_budget_fraction=0)
    routes = [e["next"] for e in events if e["kind"] == "adaptive_route"]
    assert routes[-2]["reason"] == "agp_stall" and "row,col" in routes[-2]["advice"]
    assert routes[-1]["reason"] != "agp_stall"


def test_partial_lift_requires_replanning():
    partial = dict(status="estimated", operation="grasp", best=dict(lift_status="trial_only"))
    assert route({}, geometry=partial)["reason"] == "partial_lift"


def test_relative_measurements_trigger_one_budgeted_review(run):
    result, asked, events, _ = run([
        [fakes.python_call("""
obj = robot.measure('red block')
base = robot.measure('blue block')
assert obj.id != base.id
robot.focus(obj, operation='stack', reference=base)
""")],
        submit(candidate()), submit(audit()), [fakes.finish_call()],
    ], profile="adaptive", paired_request_limit=32)
    reviews = [messages[-1]["content"][0]["text"] for tools, messages in asked if "submit_harness_state" in tools]
    assert len(reviews) == 2 and result["research"]["maintenance_rounds"] == 1
    for text in reviews:
        context = json.loads(text.split("\nAttached image")[0])["operation_context"]
        assert context["geometry"]["reference_id"] == context["focus"]["reference"]
        assert context["geometry"]["operation"] == "stack"
        assert "placement_center_xyz" not in context["geometry"]
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == ["relative_operation"]
    assert result["step"] == 0


def test_failure_and_stall_override_repeated_geometry_without_approving_lift():
    for status in ("estimated", "needs_observation", "no_candidate"):
        geometry = dict(operation="grasp", status=status)
        if status == "estimated":
            geometry["best"] = dict(lift_status="trial_only", tilt_preview={"pitch": 80})
            assert route({}, geometry=geometry)["reason"] == "tilt_option"
        blocked = dict(outcome="blocked", pattern="static", failures=2, advice="inspect")
        assert route(blocked, geometry=geometry)["reason"] == "blocked"
        assert route(blocked, geometry=geometry)["request_review"]
        for pattern in ("preview_loop", "exploration_stall", "static", "cycle"):
            attempt = dict(outcome="observed", pattern=pattern, advice="change approach")
            decision = route(attempt, geometry=geometry)
            assert decision["reason"] == pattern and decision["mode"] == "repair"
            assert "change approach" in decision["advice"]
            assert decision["request_review"] == (status != "estimated")
            assert route(attempt, geometry=geometry, pending="holding")["reason"] == "test_lift"
            assert route(attempt, geometry=geometry, pending="lifted_unverified")["reason"] == "verify_displacement"


def test_no_review_on_turn_clock_alone(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    table.instruction = "Pick up the red block by 10 cm."
    replies = [[fakes.python_call("robot.wait(1); robot.look('head')")] for _ in range(12)]
    out, _, events, _ = run(replies + [[fakes.finish_call()]], "adaptive", paired_request_limit=32)
    assert out["turns"] == 13 and not out["research"]["maintenance_calls"]
    assert not [e for e in events if e["kind"] == "pos_schedule" and e["admitted"]]
