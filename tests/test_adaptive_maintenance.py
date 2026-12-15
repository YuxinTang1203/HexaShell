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
