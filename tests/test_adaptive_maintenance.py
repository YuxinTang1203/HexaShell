"""Budget and provenance checks for PoS in adaptive runs only."""

import json
from types import SimpleNamespace

import fakes
import pytest
from test_research_episode import run, submit, synthetic_hold  # noqa: F401
from test_research_pos import Script, audit, candidate
from test_vision import scene_and_table  # noqa: F401

from hexashell.research.maintenance import Maintenance, _stale_claims
from hexashell.research.pos import Pos


def _review():
    reports = []
    settings = SimpleNamespace(script="", request_timeout_s=90, pos_budget_fraction=.2, pos_stage_s=0,
                               research_max_requests=32, pos_adaptive=True, budget_s=480)
    ep = SimpleNamespace(rec=SimpleNamespace(event=reports.append), turns=4, tokens={}, s=settings,
                         deadline=float("inf"), _agent_seconds=lambda: 0, gateway=SimpleNamespace())
    pos = SimpleNamespace(pending=["p"], motion_epoch=1, latest_measurement=None,
                          evidence={"p": dict(type="tool")}, latest_feedback=None, failure_streak=0,
                          no_execution_cells=0, maintenance_plan=lambda **kw: dict(due=True, trigger="test", allowance_s=48))
    manager = Maintenance(ep, pos)

    def pair(ask):
        manager.admit()
        manager.admit()
        if manager.round_cap:
            assert not manager._room(1)

    pos.before_request = pair
    return manager, reports


def _request(reason):
    return dict(attempt=dict(step=4, arm="left", progress={"info": False}),
                next=dict(reason=reason, request_review=True))


@pytest.mark.parametrize("effect", ["dropped", "lift_mismatch", "effect_mismatch"])
def test_deduplicates_evidence_and_protects_effect_and_finish_budgets(effect):
    manager, reports = _review()
    event = _request("static")
    for reason in ("static", "tool_error", "unreachable_or_path", "placement_check"):
        assert not manager.run(intervention=_request(reason))
        assert reports[-1]["evidence_gate"] == "no_new_evidence"
    manager.pos.latest_measurement = dict(id=1, center_xyz=(0, 0, .8), motion_epoch=1,
                                          evidence_id="p", current_eligible=True)
    event["geometry"] = dict(status="no_candidate")
    assert manager.run(intervention=event)
    manager.ep.turns += 1
    assert not manager.run(intervention=event)
    assert reports[-1]["evidence_gate"] == "already_reviewed"
    manager.pos.latest_measurement["center_xyz"] = (0, 0, .81)
    assert not manager.run(intervention=event)
    assert not reports[-1]["request_room"]
    assert manager.run(intervention=_request(effect))
    assert manager.proactive_attempts == 4
    manager.attempts = 30
    assert manager.run(final=True)
    assert manager.attempts == 32 and manager.proactive_attempts == 4


def test_later_crops_do_not_displace_raw_camera_in_effect_review():
    pos = Pos("Inspect", {"head": b"initial"}, lambda event: None, adaptive=True)
    pos.effect_review = True
    for i in range(5):
        pos.begin_cell()
        pos.after_cell("view", [], images=[("head", b"view", {"current_camera_pixels": i == 0})])
    script = Script(candidate("obs-1-image-0"), audit())
    pos.before_request(script)
    assert len(script.calls) == 2
    for call in script.calls:
        shown = call["payload"]["evidence_delivery"]["attached_image_ids"]
        assert "obs-1-image-0" in shown and len(shown) == 4


def test_new_image_ids_are_not_new_camera_evidence():
    manager, reports = _review()
    pos = manager.pos
    pos.image_bytes = {}
    for seq in (1, 2):
        ref = f"image-{seq}"
        pos.pending.append(ref)
        pos.evidence[ref] = dict(type="image", sequence=seq, motion_epoch=1, current_eligible=True,
                                 sha256="same", label="head")
        pos.image_bytes[ref] = b"same"
        assert manager.run(intervention=_request("placement_check")) == (seq == 1)
        manager.ep.turns += 1
    assert reports[-1]["evidence_gate"] == "already_reviewed"
    pos.evidence[ref]["sha256"] = "other"
    assert manager.run(intervention=_request("placement_check"))


@pytest.mark.parametrize("ref", ["unknown", "now", "derived", "unseen"])
def test_stale_downgrade_does_not_legalize_bad_or_current_citations(ref):
    pos = SimpleNamespace(motion_epoch=1, evidence={
        "now": dict(type="tool", motion_epoch=1, current_eligible=True),
        "derived": dict(type="image", motion_epoch=0, current_eligible=False),
        "unseen": dict(type="image", motion_epoch=0, current_eligible=True),
    })
    data = candidate(ref)
    assert _stale_claims(data, pos, []) == (data, [])


def test_unsupported_current_claim_stays_uncertain_through_independent_review(run, synthetic_hold):
    result, asked, events, _ = run([
        [fakes.python_call("robot.gripper('left','close'); robot.gripper('left','open'); robot.look('head')")],
        submit(candidate("obs-0-image-0")), submit(audit()), [fakes.finish_call()],
    ], profile="adaptive", paired_request_limit=32)
    assert [e["role"] for e in events if e["kind"] == "pos_response"] == ["pos_belief", "pos_sentinel"]
    assert [e["uncertain"] for e in events if e["kind"] == "pos_stale_claims"] == [["position"]]
    review = json.loads(asked[2][1][-1]["content"][0]["text"].split("\nAttached image")[0])
    state, = review["candidate"]["world"]["states"]
    assert state["status"] == "uncertain" and state["evidence"] == ["obs-0-image-0"]
    assert result["research"]["adaptive"]["audited_goal_events"] == 0


def _estimate(pos):
    pos.latest_measurement = dict(id=7, found=True, center_xyz=(.1, .2, .8), motion_epoch=pos.motion_epoch,
                                  evidence_id="p", current_eligible=True)


@pytest.mark.parametrize("reason", ["preview_loop", "exploration_stall", "unreachable"])
def test_unreviewed_estimate_can_explain_a_loop_without_a_geometry_plan(reason):
    manager, reports = _review()
    _estimate(manager.pos)
    stalled = _request(reason)
    stalled["attempt"].update(outcome="observed", pattern=reason)
    if reason == "unreachable":
        stalled["attempt"].update(outcome="unreachable_or_path", pattern="static", failures=1)
        assert not manager.run(intervention=stalled)
        stalled["attempt"]["failures"] = 2
    assert manager.run(intervention=stalled)
    manager.ep.turns += 1
    assert not manager.run(intervention=stalled)
    assert reports[-1]["evidence_gate"] == "already_reviewed"
    assert manager.proactive_attempts == 2


@pytest.mark.parametrize("override", [
    dict(id=8), dict(motion_epoch=0), dict(current_eligible=False),
    dict(evidence_id="gone"), dict(warning="uncertain"), dict(center_xyz=None),
])
def test_loop_rejects_unrelated_or_unavailable_estimates(override):
    manager, reports = _review()
    _estimate(manager.pos)
    manager.pos.latest_measurement.update(override)
    stalled = _request("preview_loop")
    stalled["attempt"].update(instance_id=7, outcome="observed", pattern="preview_loop")
    assert not manager.run(intervention=stalled)
    assert reports[-1]["evidence_gate"] == "no_new_evidence"


def test_repeated_refusal_requires_current_raw_pixels_not_a_measurement_or_error_text():
    manager, reports = _review()
    pos = manager.pos
    _estimate(pos)
    loop = _request("preview_loop")
    loop["attempt"].update(outcome="observed", pattern="preview_loop")
    assert manager.run(intervention=loop)
    manager.ep.turns += 1
    refusal = _request("identity")
    refusal["attempt"].update(instance_id=7, outcome="execution_check", failures=2)
    refusal["execution_checks"] = {"left": {"reason": "high_carry_risk", "step": 4}}
    pos.latest_measurement["center_xyz"] = (.2, .3, .8)
    assert not manager.run(intervention=refusal)
    pos.image_bytes = {"frame": b"pixels"}
    pos.pending.append("frame")
    image = dict(type="image", current_eligible=False, sequence=3, motion_epoch=1,
                 label="head [frame_0001]", sha256="same")
    pos.evidence["frame"] = image
    assert not manager.run(intervention=refusal)
    image.update(current_eligible=True)
    refusal["attempt"]["failures"] = 1
    assert not manager.run(intervention=refusal)
    refusal["attempt"].update(failures=2, arm="right")
    assert not manager.run(intervention=refusal)
    refusal["attempt"]["arm"] = "left"
    assert manager.run(intervention=refusal)
    manager.ep.turns += 1
    image["label"] = "head [frame_0002]"
    assert not manager.run(intervention=refusal)
    assert reports[-1]["evidence_gate"] == "already_reviewed"
    assert manager.proactive_attempts == 4


def test_committed_review_attaches_only_to_the_current_advisory_route():
    pos = Pos("Check", {"head": b"initial"}, lambda event: None, adaptive=True)
    pos.before_request(Script(candidate(), audit()))
    route = dict(next=dict(mode="repair", reason="preview_loop"))
    pos.bind_review(route)
    assert route["next"]["review"] == dict(revision=1, mode="act", goal_id="pick", next_step="Pick the block")
    assert route["next"]["mode"] == "repair"
    route["next"]["review"]["next_step"] = "stale"
    assert pos.directive["next_step"] == "Pick the block"
    for protected in ("execution_checks", "unverified_reports", "held_pose", "placement_check"):
        route[protected] = {"left": True}
        pos.bind_review(route)
        assert "review" not in route["next"]
        del route[protected]
    pos.bind_review(route)
    assert "review" in route["next"]
    route["next"]["reason"] = "placement_check"
    pos.bind_review(route)
    assert "review" not in route["next"]
    route["next"]["reason"] = "preview_loop"
    pos.bind_review(route)
    pos.begin_cell()
    pos.after_cell("inspect", [dict(name="state")])
    pos.bind_review(route)
    assert "review" not in route["next"]


def test_native_previews_trigger_one_review_without_a_selected_grasp(run):
    # The public response is advice, not executable code.
    proposal = audit()
    proposal["directive"]["next_step"] = "Review the suggested robot.home() first"
    replies = [[fakes.python_call("o = robot.measure('red block'); robot.focus()")]]
    replies.extend([fakes.python_call("assert robot.goto('left',by=(0,0,.01),dry_run=True).ok")]
                   for _ in range(3))
    replies.extend([submit(candidate("obs-1")), submit(proposal), [fakes.python_call("robot.state()")],
                    [fakes.finish_call()]])
    result, asked, events, _ = run(replies, profile="adaptive", paired_request_limit=32)
    assert result["step"] == 0 and result["research"]["maintenance_calls"] == 2
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == ["preview_loop"]
    routes = [e["next"] for e in events if e["kind"] == "adaptive_route"]
    assert routes[-2]["review"]["next_step"] == proposal["directive"]["next_step"]
    assert "review" not in routes[-1]
    for (_, messages), expected in zip(asked[-2:], routes[-2:], strict=True):
        content = next(m["content"] for m in reversed(messages)
                       if str(m.get("content")).startswith("POS_CONTEXT\n"))
        assert json.loads(content.splitlines()[1])["adaptive"]["next"] == expected
    assert not any(e["kind"] == "home" for e in events)


def test_missing_held_identity_reviews_current_pixels_once_per_grip():
    from hexashell.research.native_action import action_line
    manager, reports = _review()
    pos = manager.pos
    pos.revision = 0
    _estimate(pos)
    state = _request("identity")
    state["next"]["request_review"] = False
    state.update(operation=dict(phase="holding", arm="left", instance_id=7,
                                result=dict(outcome="holding", instance_id=7, step=2)),
                 object={"status": "missing"}, held_pose={"left": {"instance_id": 7, "center_xyz": [0,0,.8]}})
    assert "carry_preview" not in action_line(state, gaph=True)
    assert not manager.run(intervention=state)
    assert reports[-1]["evidence_gate"] == "no_new_evidence"
    pos.image_bytes = {"im": b"pixels"}
    pos.pending.append("im")
    pos.evidence["im"] = dict(type="image", sequence=4, current_eligible=True, sha256="raw", motion_epoch=0)
    assert not manager.run(intervention=state)  # stale
    pos.evidence["im"]["motion_epoch"] = 1
    assert not manager.run(intervention=dict(state, execution_checks={"left": {"step": 4}}))
    assert not manager.run(intervention=dict(state, object={"status": "measured"}))
    assert manager.run(intervention=state)
    assert reports[-2]["event"] == "held_identity"
    manager.ep.turns += 1
    pos.motion_epoch = pos.evidence["im"]["motion_epoch"] = 2
    state["operation"]["result"].update(continued=True, step=6, close_step=2)
    assert not manager.run(intervention=state)
    assert reports[-1]["event"] is None
    assert manager.proactive_attempts == 2


def test_unresolved_hold_review_may_only_recommend_observation():
    pos = Pos("Check", {"head": b"initial"}, lambda event: None, adaptive=True)
    pos.before_request(Script(candidate(), audit()))
    state = dict(next=dict(reason="identity"), object=dict(status="missing"),
                 operation=dict(phase="holding"), held_pose={"right": {"status":"predicted"}})
    pos.bind_review(state)
    assert "review" not in state["next"]
    pos.directive.update(mode="observe",next_step="Compare the hand and object.")
    pos.bind_review(state)
    assert state["next"]["review"]["mode"] == "observe"
    state["execution_checks"] = {"right": {"reason": "identity_lost"}}
    pos.bind_review(state)
    assert "review" not in state["next"]


@pytest.mark.parametrize("profile", ["adaptive", "adaptive_no_openvl"])
def test_selection_review_links_the_native_calls_without_choosing_a_target(run, scene_and_table, profile):  # noqa: F811
    from test_vision import _hover_q, on_table

    _, table = scene_and_table
    table.boxes[1] = on_table((.15, -.15), (.04, .03, .04), label="blue block", color=(40, 40, 200))
    table.q["right"] = _hover_q("right", table.boxes[1].center[:2])
    result, asked, events, _ = run([
        [fakes.python_call("a=robot.measure('red block'); b=robot.measure('blue block')")],
        submit(candidate("obs-1")), submit(audit()), [fakes.python_call("robot.state()")], [fakes.finish_call()],
    ], profile=profile, paired_request_limit=32)
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == ["object_selection"]
    assert result["step"] == 0 and result["research"]["maintenance_calls"] == 2
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    row = routes[1]
    assert not row["focus"] and "candidate" not in row and "geometry" not in row
    assert row["next"]["review"]["goal_id"] == "pick"
    assert "review" not in routes[2]["next"]
    choices = row["choices"]
    assert len(choices) == 2 and len({c["call"] for c in choices}) == 2
    for c in choices:
        assert c["evidence_id"] == "obs-1" and c["views"] >= 2
        assert c["center_xyz"] and c["size"]
    for _, messages in asked[1:3]:
        packet = json.loads(messages[-1]["content"][0]["text"].split("\nAttached image")[0])
        assert packet["operation_context"]["choices"] == choices


def test_selection_uses_two_distinct_live_measurements_even_when_last_warns():
    from hexashell.research.maintenance import _review_evidence

    pos = Pos("Inspect", {}, lambda event: None, adaptive=True, visual=False)
    pos.begin_cell()
    pos.after_cell("measure", [
        dict(name="measure", summary=dict(id=i, found=True, center_xyz=(i/10, 0, .8), warning=warning))
        for i, warning in [(1, ""), (2, ""), (3, "occlusion")]
    ])
    state = dict(choices=[dict(instance_id=i, views=2, center_xyz=m["center_xyz"],
                               evidence_id=m["evidence_id"], call=m["call"])
                          for i, m in pos.current_measurements.items()])
    def selected_ids():
        return {k[1] for k in _review_evidence(pos, state, "object_selection")}

    assert pos.latest_measurement["warning"] and selected_ids() == {1, 2}
    pos.evidence["obs-1"]["current_eligible"] = False
    assert not selected_ids()
    pos.evidence["obs-1"]["current_eligible"] = True
    a, b, _ = state["choices"]
    for key, value in (("identity_evidence", {"possible_part_of": [1]}), ("views", 1),
                       ("evidence_id", "obs-2"), ("call", a["call"]), ("warning", "poor")):
        old = b.get(key)
        b[key] = value
        assert not selected_ids()
        b[key] = old
    assert selected_ids() == {1, 2}
    pos.begin_cell()
    pos.after_cell("missing", [dict(name="measure", summary=dict(id=2, found=False))])
    assert not selected_ids() and 1 in pos.current_measurements and 2 not in pos.current_measurements
    pos.begin_cell()
    pos.after_cell("move", [dict(name="goto", stateful=True)])
    assert not pos.current_measurements


def test_unpublished_measurement_is_not_linked_to_a_truncated_tool_record():
    pos = Pos("Inspect", {}, lambda event: None, adaptive=True, visual=False)
    pos.begin_cell()
    pos.after_cell("many", [dict(name="measure", summary=dict(id=i, found=True)) for i in range(1, 42)])
    assert 1 not in pos.current_measurements and 2 in pos.current_measurements
    assert len(pos.current_measurements) == len(pos.last_actions)
