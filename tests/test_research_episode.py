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
    result, asked, events, cells = run(replies, two_hands=True)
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
        research_max_requests=4,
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
