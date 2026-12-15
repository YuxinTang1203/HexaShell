"""Native XPL, real sandbox, synthetic RGB and a deterministic test-only gateway."""

import json

import fakes
import pytest
from test_research_pos import audit, candidate, final_review
from test_vision import scene_and_table  # noqa: F401

from hexashell.research import modules
from hexashell.research.maintenance import Maintenance, state_report
from hexashell.runtime import episode
from hexashell.runtime.llm import Reply
from hexashell.xpl.adapter import PolicyHost
from hexashell.xpl.session import RoboDojoSession


def call(name, **args):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def submit(value):
    return [call("submit_harness_state", payload=value)]


def test_profiles():
    assert modules("full") == modules("pos, OpenVL, gaph")
    assert modules(" MINIMAL ") == modules("full") | {"minimal"}
    with pytest.raises(ValueError):
        modules("minimal,adaptive")
    assert not modules("off")
    with pytest.raises(ValueError):
        modules("pos,typo")


def test_non_executable_reports():
    def read(calls, text='{"abc":1}'):
        return state_report(Reply(text, calls, None, {}))

    assert read([]) == {"abc": 1}
    assert read(submit({"abc": 2})) == {"abc": 2}
    assert read([fakes.python_call("robot.wait(1)")]) is None
    assert read(submit({"abc": 2}) * 2) is None
    assert read([], "[]") is None
    assert read(submit('{"abc": 2}')) == {"abc": 2}
    assert read(submit("not JSON")) is None
    assert read([call("submit_harness_state", payload={}, code="robot.wait(1)")]) is None


def test_review_deadlines_share_the_admitted_round():
    from types import SimpleNamespace

    settings = SimpleNamespace(research_max_requests=32, pos_budget_fraction=.2, budget_s=480,
                               pos_stage_s=0, request_timeout_s=90, script="")
    ep = SimpleNamespace(rec=SimpleNamespace(event=lambda _: None), tokens={}, s=settings,
                         gateway=SimpleNamespace())
    m = Maintenance(ep, True)
    assert m.stage == 16
    assert m._timeout("pos_belief", 32) == pytest.approx(64 / 3)
    assert m._timeout("pos_repair", 9) == 6
    assert m._timeout("pos_sentinel", 3) == 3
    settings.pos_stage_s = 12
    m = Maintenance(ep, True)
    assert m._timeout("pos_belief", 36) == m._timeout("pos_sentinel", 25) == 12


@pytest.fixture
def run(tmp_path, monkeypatch, scene_and_table):  # noqa: F811
    scene, table = scene_and_table
    monkeypatch.setattr(RoboDojoSession, "_scene", lambda self, settings: scene)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("HEXASHELL_RESULT_DIR", str(tmp_path))

    def start(replies, profile="full", **overrides):
        asked = []

        class Stub(fakes.ScriptedGateway):
            script = replies

            def ask(self, messages, tools, **kwargs):
                if hasattr(self, "before_attempt"):
                    self.before_attempt()
                asked.append(([t["function"]["name"] for t in tools], messages))
                return super().ask(messages, tools, **kwargs)

        monkeypatch.setattr(episode, "Gateway", Stub)
        host = PolicyHost(dict(research=profile, motion="v2", poll_s=0.1, wrap_up_s=8, **overrides))
        fakes.drive(table, host, timeout_s=15)
        host.thread.join(10)
        assert not host.thread.is_alive()
        folder = next(tmp_path.iterdir())
        result = json.loads((folder / "result.json").read_text())
        events = [json.loads(row) for row in (folder / "events.jsonl").read_text().splitlines()]
        cells = (
            [json.loads(row) for row in (folder / "cells.jsonl").read_text().splitlines()]
            if result["cells"]
            else []
        )
        assert not result["errors"], [r for r in events if r["kind"] == "error"]
        assert not [c["error"] for c in cells if c["error"]]
        return result, asked, events, cells

    return start


def test_minimal_fast_and_agp_are_optional_without_adaptive_routing(run):
    result, asked, events, _ = run([
        [fakes.python_call("""
assert not hasattr(robot, 'focus') and not hasattr(robot, 'task_geometry')
target = robot.measure('red block', cams=['head'])
assert target.found and len(target.views) == 1
""")],
        [fakes.python_call("""
workspace = robot.agp(target.id)
assert workspace.cameras == ('cam_head',)
assert not hasattr(workspace, 'grip_section')
assert workspace.on_plane('head', workspace.pixels('head'), target.top)['valid'].any()
plan = robot.fast_grasp(target)
assert plan['contact']['xyz'][:2] == list(target.center_xyz[:2])
assert abs(plan['pregrasp']['xyz'][2] - target.top - .090) < 1e-7
assert plan['pregrasp']['grip'] == plan['contact']['grip'] == 'open'
assert plan['contact']['path'] == 'line'
assert robot.goto(**plan['pregrasp'], dry_run=True).dry_run
""")],
        [fakes.python_call("""
target = robot.measure(target)
try:
    workspace.mask('head')
except ValueError:
    print('expired')
else:
    raise AssertionError('workspace survived replacement')
""")],
        [fakes.finish_call()],
    ], profile="minimal", budget_s=480, request_timeout_s=90, paired_request_limit=32)
    stats = result["research"]
    assert not stats["maintenance_calls"] and len(asked) == 4 and result["step"] == 0
    assert stats["gaph"] == dict(fast_calls=1, fast_plans=1, agp_opened=1, hints=0)
    assert "execution_patterns" not in stats and "adaptive" not in stats
    assert not any(event["kind"] in ("adaptive_route", "gaph_hint", "gaph_query") for event in events)
    assert "Optional GAPH tools" in str(asked[0][1])
    assert "# 3. The `robot` API" in asked[0][1][0]["content"]
    assert "grip_section" not in str(asked[0][1])
    initial = next(event for event in events if event["kind"] == "pos_schedule")
    assert not initial["admitted"] and initial["reserve_s"] == 32 and initial["allowance_s"] == 64


def test_minimal_pickup_preserves_recovery_and_reobserves_selected_instance(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    table.task = "general_pickup"
    result, asked, events, _ = run([
        [fakes.python_call("target = robot.measure('red block', cams=['head'])")],
        [fakes.python_call("""
result = robot.reobserve(target.id)
assert result['move'].ok
assert result['measurement'].id == target.id
assert len(result['measurement'].views) >= 2
try:
    robot.reobserve(target.id)
except ValueError:
    print('no longer suggested')
else:
    raise AssertionError('replayed a replaced view suggestion')
""")],
        [fakes.finish_call()],
    ], profile="minimal", pos_budget_fraction=0)
    system = asked[0][1][0]["content"]
    assert "# 3. Pickup controls" in system and "# 6. Checking and recovering" in system
    assert "# 3. The `robot` API" not in system
    assert "# Task card" in str(asked[0][1])
    assert len([event for event in events if event["kind"] == "goto"]) == 1
    assert result["step"] > 0 and result["research"]["pos"]["motion_epoch"] == 1
    assert result["research"]["openvl"]["events"]["measurement_linked"] == 2


def test_minimal_selected_mask_and_independent_completion_review(run):
    result, _, events, _ = run([
        [call("Visual_Grounding_Tool", query="red block", camera="head")],
        [fakes.python_call("""
target = robot.locate_candidate('segment_red_block', 1)
assert target.found and robot.fast_grasp(target.id, arm='left')['contact']['arm'] == 'left'
robot.look('head')
""")],
        [fakes.finish_call("success")],
        submit(candidate("obs-2-image-0")),
        submit(final_review("obs-2-image-0")),
        [fakes.finish_call("stuck")],
    ], profile="minimal", budget_s=480, request_timeout_s=90, paired_request_limit=32)
    assert result["finish"]["status"] == "success" and not result["success"]
    assert result["research"]["maintenance_calls"] == 2
    assert result["research"]["pos"]["revision"] == 1
    assert result["research"]["openvl"]["autonomous_tool_calls"] == 1
    assert [event["event"] for event in events if event["kind"] == "pos_schedule" and event["admitted"]] == [
        "completion_request"
    ]


def test_all_modules_one_episode(run):
    pytest.importorskip("openvlharness")
    replies = [
        submit(candidate()),
        submit(audit()),
        [call("Visual_Grounding_Tool", query="red block", camera="head")],
        [
            fakes.python_call("""
o = robot.measure("red block")
assert o.found
p = robot.fast_grasp(o, arm="left")
w = robot.agp(o)
assert w.on_plane("head", w.pixels("head"), o.top)["valid"].any()
p["pregrasp"]["pitch"] = 45
assert robot.goto(**p["pregrasp"], dry_run=True).dry_run
robot.look("head")
""")
        ],
        [
            fakes.python_call("""
robot.wait(1)
try:
    w.mask("head")
except ValueError:
    print("expired")
else:
    raise AssertionError("accepted stale geometry")
robot.look("head")
""")
        ],
        [fakes.finish_call("success")],
        submit(candidate("obs-3-image-0")),
        submit(final_review("obs-3-image-0")),
        [fakes.finish_call("stuck")],
    ]
    result, asked, events, cells = run(replies, two_hands=True, pos_adaptive=False)
    assert result["end"] == "finish" and result["finish"]["status"] == "success", result
    assert not result["success"]  # the synthetic evaluator is independent of the PoS audit
    stats = result["research"]
    assert stats["pos"]["motion_epoch"] == 1 and stats["pos"]["revision"] == 2
    assert stats["openvl"]["autonomous_tool_calls"] == 1
    assert stats["openvl"]["automatic_grounding_calls"] >= 1
    assert stats["maintenance_calls"] == 4 and result["turns"] == 4
    assert stats["http_attempts"] == 8 and result["step"] == 1
    assert "expired" in cells[-1]["output"]
    assert asked[0][0] == ["submit_harness_state"]
    assert set(asked[2][0]) == {"python", "finish", "Visual_Grounding_Tool", "Zoom_In_Tool", "Recall_Images"}
    for tools, msgs in asked:
        if "python" in tools:
            assert sum(str(m.get("content")).startswith("POS_CONTEXT") for m in msgs) == 1
    assert any("openvl_pos_handoff" in str(m) for m in asked[-1][1])
    assert any(e["kind"] == "minimal_agp" for e in events)
    assert stats["gaph"] == {"fast_calls": 1, "fast_plans": 1, "agp_opened": 1, "hints": 0}


def test_current_measurement_handoff_and_invalidation(run):
    pytest.importorskip("openvlharness")
    result, asked, events, _ = run(
        [
            [call("Visual_Grounding_Tool", query="red block", camera="head")],
            [fakes.python_call("o = robot.locate_candidate('segment_red_block', 1); assert o.found")],
            [fakes.python_call("assert robot.fast_grasp(o); robot.wait(1)")],
            [fakes.finish_call()],
        ],
        pos_budget_fraction=0, research_max_requests=4,
    )
    contexts = [e["context"] for e in events if e["kind"] == "research_context"]
    state, handoff = contexts[2].split("\nCOMPOSITE_HANDOFF\n")
    state = json.loads(state.removeprefix("POS_CONTEXT\n"))
    handoff = json.loads(handoff)
    assert state["requests_left_including_this_reply_and_reviews"] == 2
    assert len(state["grasp_guidance"]) == 1
    estimate = handoff["latest_measurement"]
    assert estimate["current_eligible"] and estimate["size"] and estimate["center_xyz"]
    packet = handoff["openvl_pos_handoff"]["recent_packets"][-1]
    link, = packet["measurement_evidence"]
    assert link["instance_id"] == estimate["id"] and link["current_eligible"]
    assert link["binding_id"] == "segment_red_block" and link["candidate_number"] == 1
    assert "grasp_guidance" not in str(asked[-1][1])
    last = json.loads(contexts[-1].split("\nCOMPOSITE_HANDOFF\n")[1])
    assert not last["latest_measurement"]["current_eligible"]
    assert "center_xyz" not in last["latest_measurement"]
    assert result["research"]["gaph"]["fast_plans"] == 1
    assert result["step"] == 1


def test_gaph_skips_measurement_superseded_before_next_reply(run):
    result, _asked, events, _ = run(
        [[fakes.python_call("o = robot.measure('red block'); assert o.found"),
          fakes.python_call("robot.wait(1)")], [fakes.finish_call()]], "gaph"
    )
    assert result["research"]["gaph"]["hints"] == 0
    assert not any(e["kind"] == "gaph_hint" for e in events)


@pytest.mark.parametrize("profile", ["gaph", "pos", "openvl", "pos,gaph", "pos,openvl", "openvl,gaph", "off"])
def test_only_enabled_tools(run, profile):
    selected = modules(profile)
    if "openvl" in selected:
        pytest.importorskip("openvlharness")
    code = f"""
assert hasattr(robot, "agp") == {"gaph" in selected}
assert hasattr(robot, "locate_candidate") == {"openvl" in selected}
assert not hasattr(robot, "both")
robot.look("head")
"""
    result, asked, _events, _cells = run(
        [[fakes.python_call(code)], [fakes.finish_call()]], profile, pos_budget_fraction=0
    )
    assert ("research" in result) == bool(selected)
    assert ("Recall_Images" in asked[0][0]) == ("openvl" in selected)
    assert ("POS_CONTEXT" in str(asked[0][1])) == ("pos" in selected)
    assert result["step"] == 0


def test_request_limit_reserves_executor_and_rejects_unaudited_success(run):
    result, asked, _, _ = run(
        [[fakes.finish_call("success")], [fakes.python_call("robot.wait(1)")]], "pos", research_max_requests=1
    )
    assert result["end"] == "request_limit"
    assert result["finish"] is None and len(asked) == 1 and result["step"] == 0
    assert result["research"]["pos"]["completion"]["status"] == "unknown"


def test_maintenance_repair_cannot_execute_a_robot_call(run):
    result, _asked, events, _ = run(
        [
            [fakes.python_call("robot.wait(1)")],
            submit(candidate()),
            submit(audit()),
            [fakes.finish_call()],
        ],
        "pos",
        research_max_requests=4, pos_adaptive=False,
    )
    assert result["research"]["pos"]["revision"] == 1 and result["step"] == 0
    assert [e["role"] for e in events if e["kind"] == "pos_response"] == [
        "pos_belief",
        "pos_repair",
        "pos_sentinel",
    ]
    assert result["research"]["http_attempts"] == 4 and result["turns"] == 1


def test_visual_selection_reaches_gaph_in_one_session(run):
    pytest.importorskip("openvlharness")
    result, _, events, _cells = run(
        [
            [call("Visual_Grounding_Tool", query="red block", camera="head")],
            [call("Zoom_In_Tool", binding_id="segment_red_block", candidate_number=1)],
            [call("Recall_Images", image_ids=["frame_0001"])],
            [
                fakes.python_call("""
target = locate_candidate('segment_red_block', 1)
assert target.found and robot.fast_grasp(target)
assert robot.agp(target).pixels('head').shape[0] > 0
robot.look('head', grid=True)
robot.look('head')
""")
            ],
            [fakes.finish_call()],
        ],
        pos_budget_fraction=0,
    )
    assert result["research"]["openvl"]["autonomous_tool_calls"] == 3
    assert result["step"] == 0
    links = [r["image_links"] for r in events if r["kind"] == "fusion_evidence_linked"]
    assert [[x["eligible_at_delivery"] for x in group] for group in links] == [
        [False],
        [False],
        [True],
        [False, True],
    ]


def test_ninth_picture_is_not_presented_as_delivered(run):
    pytest.importorskip("openvlharness")
    result, _, events, _ = run(
        [
            [
                fakes.python_call("""
for i in range(8):
    robot.look('head')
try:
    robot.look('left_wrist')
except RobotError as exc:
    assert 'Picture limit' in str(exc)
else:
    raise AssertionError("picture was not refused")
""")
            ],
            [fakes.finish_call()],
        ],
        pos_budget_fraction=0,
    )
    tool = next(r for r in events if r["kind"] == "research_tool")
    assert len(tool["packet"]["images"]) == tool["images"] == 8
    assert result["pictures"]["shown"] == 11


def test_sampling_is_opt_in():
    from hexashell.runtime.llm import Gateway

    client = Gateway("https://example.invalid/v1", "offline", "local")
    try:
        assert "enable_thinking" not in client.body([], [])
        client.qwen_seed = 1700
        body = client.body([], [])
        assert body["seed"] == 1700 and body["temperature"] == 0
        assert not body["enable_thinking"] and not body["chat_template_kwargs"]["enable_thinking"]
    finally:
        client.close()


def test_adaptive_tracks_easy_episode_without_extra_requests(run):
    result, asked, _, _ = run(
        [[fakes.python_call("robot.wait(1); robot.look('head')")], [fakes.finish_call()]],
        "pos", research_max_requests=32,
    )
    report = result["research"]
    assert report["maintenance_calls"] == 0 and report["http_attempts"] == 2
    assert report["pos"]["sequence"] == report["pos"]["motion_epoch"] == 1
    assert "local_tracking" in str(asked[0][1])
    assert "latest_motion" in str(asked[1][1]) and "POS_CONTEXT" in str(asked[1][1])


def test_adaptive_stall_runs_audited_checkpoint_then_resumes(run):
    result, asked, events, _ = run(
        [[fakes.python_call("print(robot.state())")] for _ in range(6)]
        + [submit(candidate()), submit(audit()), [fakes.finish_call()]],
        "pos", research_max_requests=32,
    )
    stats = result["research"]
    assert stats["maintenance_calls"] == 2 and stats["pos"]["revision"] == 1
    assert stats["proactive_attempts"] == 2 and stats["proactive_limit"] == 4
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == ["observation_stall"]
    assert asked[6][0] == asked[7][0] == ["submit_harness_state"]
    assert "Pick the block" in str(asked[-1][1])


@pytest.fixture
def inspection_task(scene_and_table):  # noqa: F811
    # The synthetic table never moves the block in these scheduling tests.
    scene_and_table[1].instruction = "Inspect the red block."


def inspection_review(ref):
    report = final_review(ref)
    report["unchanged_explanation"] = "The requested inspection needs only the visible block."
    return report


def test_adaptive_success_requires_current_image_and_independent_audit(run, inspection_task):
    result, asked, events, _ = run(
        [[fakes.python_call("robot.wait(1)")], [fakes.finish_call("success")],
         [fakes.python_call("robot.look('head')")], [fakes.finish_call("success")],
         submit(candidate("obs-3-image-0")), submit(inspection_review("obs-3-image-0"))],
        "pos", research_max_requests=6,
    )
    assert "current raw camera" in str(asked[2][1])
    assert result["finish"]["status"] == "success"
    assert result["research"]["proactive_attempts"] == 0
    assert result["research"]["maintenance_calls"] == 2
    assert [e["approved"] for e in events if e["kind"] == "progress_completion_audit"] == [False, True]


def test_proactive_retry_reserves_audit_and_execution():
    from types import SimpleNamespace
    from hexashell.runtime.llm import GatewayError

    s = episode.Settings(research_max_requests=32, pos_adaptive=True)
    ep = SimpleNamespace(rec=SimpleNamespace(event=lambda _: None), tokens={}, s=s,
                         gateway=SimpleNamespace())
    m = Maintenance(ep, True)
    m.proactive, m.follow, m.reserve = True, 1, 4
    for _ in range(3):
        m.admit()
    with pytest.raises(GatewayError):
        m.admit()
    m.follow, m.reserve = 0, 3
    m.admit()
    with pytest.raises(GatewayError):
        m.admit()
    m.proactive, m.reserve = False, 0
    m.admit()
    assert m.proactive_attempts == 4 and m.attempts == 5


def test_compact_review_preserves_provenance_and_partial_excerpts():
    from hexashell.research.maintenance import compact_evidence

    body = {"actions": [{"tool": "measure", "summary": {"warning": "occluded"}}]}
    payload = {
        "available_evidence": [{"id": name} for name in ["new", "old", "other"]],
        "new_evidence": [{"type": "tool", "id": "new", "text": json.dumps(body), "motion_epoch": 3}],
        "referenced_evidence": [{"type": "tool", "id": "old", "text": '{"actions":', "text_complete": False}],
        "eligible_current_evidence": ["new"],
    }
    copy = compact_evidence(payload)
    assert copy["available_evidence"] == [{"id": "other"}]
    assert copy["new_evidence"][0]["text"] == body
    assert copy["new_evidence"][0]["motion_epoch"] == 3
    assert copy["referenced_evidence"] == payload["referenced_evidence"]
    assert copy["eligible_current_evidence"] == ["new"]
    assert isinstance(payload["new_evidence"][0]["text"], str)


def test_adaptive_trigger_uses_real_feedback_not_negative_previews():
    from types import SimpleNamespace
    from hexashell.research.pos import Pos

    pos = Pos("Pick and place", {}, lambda _: None, adaptive=True)
    s = episode.Settings(research_max_requests=32)
    ep = SimpleNamespace(rec=SimpleNamespace(event=lambda _: None), tokens={}, s=s,
                         gateway=SimpleNamespace(), turns=0)
    m = Maintenance(ep, pos)
    assert not m._trigger()
    for _ in range(2):
        pos.begin_cell()
        pos.after_cell("preview", [{"name": "goto", "kwargs": {"dry_run": True},
                                    "summary": {"reached": False}}])
        ep.turns += 1
    assert not m._trigger()
    pos.begin_cell()
    pos.after_cell("rejected", [{"name": "goto", "error": "NotExecuted: unreachable"}])
    ep.turns += 1
    assert m._trigger() == "repeated_failure"
    pos.begin_cell()
    pos.after_cell("empty", [{"name": "gripper", "kwargs": {"opening": "close"}, "stateful": True,
                              "summary": {"holding": False, "steps_used": 2}}])
    ep.turns += 1
    assert m._trigger() == "empty_grasp"
    pos.begin_cell()
    pos.after_cell("lost", [{"name": "goto", "error": "Dropped: lost grip", "stateful": True,
                             "summary": {"steps_used": 2}}])
    ep.turns += 1
    assert m._trigger() == "dropped"


def test_adaptive_interval_uses_executor_turns(run):
    # Several robot calls per reply must still count as a single executor turn.
    replies = [[fakes.python_call("robot.wait(1); robot.state()")] for _ in range(12)]
    replies += [submit(candidate()), submit(audit()), [fakes.finish_call()]]
    result, _, events, _ = run(replies, "pos", research_max_requests=32)
    admitted = [e for e in events if e["kind"] == "pos_schedule" and e["admitted"]]
    assert [e["event"] for e in admitted] == ["long_interval"]
    assert sum(e["kind"] == "reply" for e in events[:events.index(admitted[0])]) == 12
    assert result["research"]["proactive_attempts"] == 2


def test_small_budget_skips_routine_review_but_can_finish(run, inspection_task):
    replies = [[fakes.python_call("print(robot.state())")] for _ in range(6)]
    replies += [[fakes.finish_call("success")], submit(candidate()), submit(inspection_review("obs-0-image-0"))]
    result, _, events, _ = run(replies, "pos", research_max_requests=9)
    assert result["finish"]["status"] == "success"
    stats = result["research"]
    assert stats["proactive_attempts"] == stats["proactive_limit"] == 0
    assert stats["http_attempts"] == 9 and stats["maintenance_calls"] == 2
    schedules = [e for e in events if e["kind"] == "pos_schedule"]
    assert any(e["event"] == "observation_stall" and not e["admitted"] for e in schedules)
    assert [e["event"] for e in schedules if e["admitted"]] == ["completion_request"]


def test_first_measurement_informs_review_and_same_instance_geometry(run):
    pytest.importorskip("openvlharness")
    result, asked, events, _ = run([
        [fakes.python_call("o = robot.measure('red block'); assert o.found")],
        submit(candidate()), submit(audit()),
        [fakes.python_call("""
p = robot.fast_grasp(o)
w = robot.agp(o)
print(w.grip_section())
refreshed = robot.measure(o)
assert refreshed.id == o.id and refreshed.found
try:
    w.grip_section()
except (ValueError, RobotError):
    pass
else:
    raise AssertionError('old workspace was reused')
""")],
        [fakes.finish_call()],
    ], research_max_requests=32)
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == ["first_measurement"]
    for tools, messages in asked[1:3]:
        assert tools == ["submit_harness_state"]
        payload = json.loads(messages[1]["content"][0]["text"].split("\nAttached image")[0])
        assert payload["grasp_guidance"] and payload["openvl_pos_handoff"]["recent_packets"]
    assert "Pick the block" in str(asked[3][1])
    links = [m for e in events if e["kind"] == "research_tool" for m in e["packet"].get("measurement_evidence", [])]
    assert links[-1]["selection"] == "remeasure"
    assert links[-1]["prior_measurement_id"] == links[0]["measurement_id"]
    assert links[-1]["current_eligible"]
    assert result["step"] == 0 and result["research"]["maintenance_calls"] == 2


def test_stale_same_reply_measurement_does_not_schedule_review(run):
    pytest.importorskip("openvlharness")
    result, _, events, _ = run([
        [fakes.python_call("o = robot.measure('red block'); assert o.found"), fakes.python_call("robot.wait(1)")],
        [fakes.finish_call()],
    ], research_max_requests=32)
    assert result["research"]["maintenance_calls"] == 0
    assert not any(e["kind"] == "gaph_hint" for e in events)


def test_repeated_pixels_inform_next_decision_even_without_maintenance_budget(run):
    result, asked, events, _ = run(
        [[fakes.python_call("robot.look('head')")] for _ in range(3)]
        + [[fakes.python_call("robot.wait(1)")], [fakes.finish_call()]],
        "pos", research_max_requests=9,
    )
    assert result["research"]["execution_patterns"] == {"observation_cycle": 1}
    assert result["research"]["maintenance_calls"] == 0
    assert "observation_cycle" in str(asked[3][1]) and "observation_cycle" not in str(asked[4][1])
    pattern, = [e for e in events if e["kind"] == "execution_pattern"]
    assert pattern["observations"] == ["obs-1", "obs-2", "obs-3"]
    assert result["research"]["pos"]["revision"] == 0 and result["step"] == 1


def test_mixed_age_measurement_is_not_actionable_for_any_module(run):
    pytest.importorskip("openvlharness")
    result, _, events, _ = run([
        [fakes.python_call("""
old = robot.find("left_wrist", "red block")[0]
robot.wait(1)
fresh = robot.find("head", "red block")[0]
o = robot.measure([fresh, old])
assert o.found and len(o.views) == 2
for plan in (robot.fast_grasp, robot.agp):
    try:
        plan(o)
    except ValueError as exc:
        assert "Measure" in str(exc)
    else:
        raise AssertionError("accepted mixed-age masks")
""")], [fakes.finish_call()],
    ], research_max_requests=32)
    last = [e["context"] for e in events if e["kind"] == "research_context"][-1]
    state, public = last.split("\nCOMPOSITE_HANDOFF\n")
    assert "grasp_guidance" not in state
    assert not json.loads(public)["latest_measurement"]["current_eligible"]
    assert result["research"]["maintenance_calls"] == 0


def test_observation_pattern_is_review_input_not_completion_evidence(run, inspection_task):
    result, asked, events, _ = run(
        [[fakes.python_call("robot.look('head')")] for _ in range(3)]
        + [submit(candidate()), submit(audit()), [fakes.finish_call("success")],
           submit(candidate("obs-3-image-0")), submit(inspection_review("obs-3-image-0"))],
        "pos", research_max_requests=32,
    )
    assert result["finish"]["status"] == "success"
    assert [e["event"] for e in events if e["kind"] == "pos_schedule" and e["admitted"]] == [
        "observation_cycle", "completion_request",
    ]
    for i in (3, 4, 6, 7):
        tools, messages = asked[i]
        assert tools == ["submit_harness_state"]
        payload = json.loads(messages[1]["content"][0]["text"].split("\nAttached image")[0])
        if i < 6:
            assert payload["execution_feedback"]["observations"] == ["obs-1", "obs-2", "obs-3"]
        else:
            assert "execution_feedback" not in payload and "grasp_guidance" not in payload
            assert "unreviewed_measurement" not in payload["decision"]
    assert result["research"]["proactive_attempts"] == 2


def test_instance_id_refresh_replaces_geometry_and_reaches_pos(run):
    pytest.importorskip("openvlharness")
    result, _, events, _ = run([
        [fakes.python_call("o = robot.measure('red block'); assert o.found")],
        [fakes.python_call("robot.wait(1); t = robot.measure(o.id); assert t.found and t.id == o.id")],
        [fakes.python_call("assert robot.fast_grasp(t) and robot.agp(t).cameras")],
        [fakes.finish_call()],
    ], pos_budget_fraction=0)
    resolved, = [e for e in events if e["kind"] == "openvl_instance_id_resolved"]
    old, new = [e for e in events if e["kind"] == "openvl_measurement_linked"]
    assert new["prior_measurement_id"] == old["measurement_id"] == resolved["prior_measurement_id"]
    assert new["source_step"] > old["source_step"]
    assert new["selection"] == "remeasure" and new["binding_id"] is None
    state, handoff = [e["context"] for e in events if e["kind"] == "research_context"][2].split(
        "\nCOMPOSITE_HANDOFF\n")
    assert json.loads(handoff)["latest_measurement"]["current_eligible"]
    assert json.loads(state.removeprefix("POS_CONTEXT\n"))["decision"]["unreviewed_measurement"] == "obs-2"
    assert result["research"]["gaph"]["agp_opened"] == 1 and result["step"] == 1


def test_long_episode_review_reserve_and_pacing():
    from types import SimpleNamespace
    from hexashell.research.pos import Pos

    pos = Pos("Move objects", {}, lambda _: None, adaptive=True)
    ep = SimpleNamespace(rec=SimpleNamespace(event=lambda _: None), tokens={}, turns=12,
                         s=episode.Settings(research_max_requests=100), gateway=SimpleNamespace())
    m = Maintenance(ep, pos)
    assert m.proactive_limit == 10 and m._trigger() == "long_interval"
    m.rounds = 1
    assert m._trigger() is None
    ep.turns = 20
    assert m._trigger() == "long_interval"
    m.proactive_attempts = 8
    assert not m._review_room("long_interval") and m._review_room("empty_grasp")
    m.proactive_attempts = 10
    assert not m._review_room("empty_grasp")


@pytest.fixture
def synthetic_hold(scene_and_table, monkeypatch):  # noqa: F811
    _, table = scene_and_table
    move = table.apply

    def synthetic_contact(action):
        move(action)
        table.grip["left"] = max(.4, table.grip["left"])

    monkeypatch.setattr(table, "apply", synthetic_contact)


def test_release_feedback_survives_retreat_and_requires_visible_outcome(run, synthetic_hold, scene_and_table, monkeypatch):  # noqa: F811
    """Exercise the real host, proxy, driver and image handoff with synthetic finger readings."""
    pytest.importorskip("openvlharness")
    # Supply a visibly different outcome after release instead of reusing
    # the unmodified initial rendering as proof of manipulation.
    table = scene_and_table[1]
    apply = table.apply

    def release_on_table(action):
        before = table.grip["left"]
        apply(action)
        if before <= .5 < table.grip["left"]:
            x, y, z = table.boxes[0].center
            table.boxes[0].center = (x + .01, y, z)

    monkeypatch.setattr(table, "apply", release_on_table)
    result, asked, events, _ = run([
        [fakes.python_call("o = robot.measure('red block'); assert o.found")],
        [fakes.python_call("assert robot.fast_grasp(o); assert robot.gripper('left','close').holding")],
        [fakes.python_call("robot.look('head'); robot.gripper('left','open')"),
         fakes.python_call("robot.wait(1)")],
        [fakes.python_call("robot.look('head'); robot.wait(1)")],
        [fakes.finish_call("success")],
        [fakes.python_call("robot.look('head')")],
        [fakes.python_call("t = robot.remeasure(o.id); assert t.found and t.id == o.id")],
        [fakes.finish_call("success")],
        submit(candidate("obs-7-image-0")), submit(final_review("obs-7-image-0")),
    ], research_max_requests=12)
    contexts = [json.loads(e["context"].splitlines()[1]) for e in events if e["kind"] == "research_context"]
    assert contexts[1]["grasp_guidance"] and "release_check" not in contexts[2]
    for state in contexts[3:6]:
        check, = state["release_check"]
        assert check["phase"] == "need_view" and not check["images"]
        assert check["held_report"] == "obs-2" and check["release_report"] == "obs-3"
    check, = contexts[6]["release_check"]
    assert check["phase"] == "inspect_view" and check["images"] == ["obs-7-image-0"]
    assert "release_check" not in contexts[7]
    assert contexts[7]["decision"]["unreviewed_measurement"] == "obs-8"
    assert [e["approved"] for e in events if e["kind"] == "progress_completion_audit"] == [False, True]
    for tools, messages in asked[-2:]:
        assert tools == ["submit_harness_state"]
        payload = json.loads(messages[1]["content"][0]["text"].split("\nAttached image")[0])
        assert "release_check" not in payload and "grasp_guidance" not in payload
    assert result["finish"]["status"] == "success" and not result["success"]
    assert result["research"]["maintenance_calls"] == 2


def test_empty_grip_recovery_visible_after_more_tools_in_same_reply(run):
    result, _, events, _ = run([
        [fakes.python_call("robot.gripper('left','close'); robot.gripper('left','open')")],
        [fakes.python_call("robot.gripper('left','shut')"), fakes.python_call("robot.look('head')")],
        [fakes.python_call("robot.wait(1)")],
        [fakes.finish_call()],
    ], "pos", research_max_requests=9)
    contexts = [json.loads(e["context"].splitlines()[1]) for e in events if e["kind"] == "research_context"]
    assert contexts[2]["execution_feedback"]["calls"] == [0, 2]
    assert "execution_feedback" not in contexts[3]
    assert result["research"]["maintenance_calls"] == 0


@pytest.mark.parametrize("obscure", [False, True])
def test_release_review_only_references_attached_views(run, synthetic_hold, obscure):
    pytest.importorskip("openvlharness")
    tools = [fakes.python_call("assert robot.gripper('left','close').holding; "
                               "robot.gripper('left','open'); robot.look('head')")]
    if obscure:
        # The review only receives the latest four images, all annotated here.
        tools.append(fakes.python_call("for _ in range(4): robot.look('head',grid=True)"))
    tools.append(fakes.python_call("assert robot.measure('red block').found"))
    result, asked, events, _ = run([
        tools, submit(candidate("obs-3" if obscure else "obs-2")), submit(audit()), [fakes.finish_call()]
    ], research_max_requests=32)
    assert result["research"]["maintenance_calls"] == 2
    executor, = [e for e in events if e["kind"] == "release_check"]
    assert executor["checks"][0]["images"] == ["obs-1-image-0"]
    for tool_names, messages in asked[1:3]:
        assert tool_names == ["submit_harness_state"]
        payload = json.loads(messages[1]["content"][0]["text"].split("\nAttached image")[0])
        check, = payload["release_check"]
        assert check["images"] == ([] if obscure else ["obs-1-image-0"])
        assert check["phase"] == ("need_view" if obscure else "inspect_view")
        assert set(check["images"]).issubset(payload["evidence_delivery"]["attached_image_ids"])


def test_minimal_native_keeps_manual_and_frozen_tools(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    table.task = "general_pickup"
    result, asked, _, _ = run([
        [fakes.python_call("""
o = robot.measure("red block")
assert hasattr(robot, "reobserve") and not hasattr(robot, "task_geometry")
assert not hasattr(robot.agp(o), "grip_section")
assert o.guidance is None
""")],
        [fakes.finish_call()],
    ], profile="minimal_native", budget_s=480, request_timeout_s=90, paired_request_limit=32)
    assert "# 3. The `robot` API" in asked[0][1][0]["content"]
    assert "adaptive" not in result["research"] and result["step"] == 0
