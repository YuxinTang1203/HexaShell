"""Local recovery heuristics see a public cell trace, never the evaluator."""

import json

import pytest

from hexashell.research.pos.attempts import AttemptTracker


def goto(x, y=0, z=.8, yaw=0, arm="left"):
    return dict(name="goto", stateful=True, kwargs=dict(arm=arm),
                summary=dict(reached=True, at=(x, y, z), angles=[90, yaw, 0]))


def grip(held, opening="close", arm="left", **pose):
    return dict(name="gripper", stateful=True, kwargs=dict(arm=arm, opening=opening, **pose),
                summary=dict(holding=held))


@pytest.fixture
def tracker():
    return AttemptTracker()


def test_audited_progress_and_local_motion_are_independent(tracker):
    assert not tracker.context()
    seen = tracker.update([dict(name="look")], goal="stack", step=0, evidence=dict(info=True))
    assert seen["progress"] == dict(info=True, physical=False, goal=False)
    held = tracker.update([grip(True)], goal="stack", step=2, evidence=dict(goal="done"))
    assert held["outcome"] == "held_unverified" and held["route"] == "verify"
    assert held["progress"] == dict(info=False, physical=True, goal=False)
    released = tracker.update([grip(False, "open"), goto(.05)], goal="stack", step=8)
    assert released["outcome"] == "released_unverified"
    assert not released["progress"]["goal"]
    result = tracker.update([], goal="stack", step=8, evidence=dict(goal=True))
    assert result["progress"] == dict(info=False, physical=False, goal=True)
    result["progress"]["goal"] = False
    assert tracker.context()["progress"]["goal"]
    assert tracker.report()["goal_progress"] == 1


def test_moving_open_needs_an_executed_report_on_the_loaded_side(tracker):
    tracker.update([grip(True)], goal="place", step=1, instance_id=2)
    move = goto(.2)
    move["kwargs"]["grip"] = "open"
    assert tracker.update([move], goal="place", step=2)["outcome"] == "moved"
    report = dict(move["summary"], arm="left", release_report=True)
    pair = dict(name="both", stateful=True, summary=dict(left=report, right=goto(.3)["summary"]),
                arm_instances={"left": 2})
    attempt = tracker.update([pair], goal="place", step=3)
    assert attempt["outcome"] == "released_unverified" and attempt["instance_id"] == 2
    assert not attempt["progress"]["goal"]
    assert tracker.update([pair], goal="place", step=4)["outcome"] != "released_unverified"


def test_doll_sorting_empty_reports_across_retreat_and_new_view(tracker):
    # Public events from seed 0/layout 10. The 40th turn closes *before* retreat.
    def cell(step, *records):
        return tracker.update(records, goal="a-root", step=step)
    view = dict(name="look")
    cell(406, goto(-.099, -.243, .832, 90), view)
    first = cell(419, grip(False), goto(-.100, -.245, .969, 90), view)
    assert first["failures"] == 1 and not first["progress"]["physical"]
    cell(427, goto(-.105, -.235, .801, 45), view)
    second = cell(437, goto(-.075, -.215, .80, 45), grip(False), view)
    assert second["failures"] == 2 and second["pattern"] == "cycle"
    cell(444, goto(-.100, -.240, .949), view, view)
    third = cell(458, goto(-.125, -.270, .80, 45), grip(False), view)
    assert third["retry_changed"] is True and third["failures"] == 3
    assert tracker.report()["empty_grasp"] == 3
    assert not tracker.failures(None, "left") and not tracker.failures(1, "left")


@pytest.mark.parametrize(("dx", "yaw", "changed"), [(.001, 179, False), (.006, 0, True), (0, 20, True)])
def test_contact_comparison_uses_realized_pose_and_jaw_symmetry(tracker, dx, yaw, changed):
    tracker.update([goto(.01), grip(False), goto(.9)], goal="pick", step=1, instance_id=2)
    observed = tracker.update([dict(name="measure")], goal="pick", step=1, instance_id=2, evidence={"info": True})
    assert observed["route"] == "compute" and observed["failures"] == 1
    retry = grip(False, xyz=[.01 + dx, 0, .8], yaw=yaw)
    result = tracker.update([retry], goal="pick", step=2, instance_id=2)
    assert result["retry_changed"] is changed
    poses = tracker.failures("2", "left")
    assert poses[0]["xyz"] == [.01, 0, .8] and poses[1]["yaw"] == yaw
    poses[0]["xyz"].clear()
    assert tracker.failures(2, None)[0]["xyz"] == [.01, 0, .8]
    assert not tracker.failures(2, "right")
    json.dumps(tracker.context(), allow_nan=False)


def test_hold_and_goal_progress_clear_retry_history(tracker):
    def feed(*records, goal="pick", obj=4, **evidence):
        return tracker.update(records, goal=goal, instance_id=obj, step=1, evidence=evidence)
    assert feed(goto(.2), grip(False))["failures"] == 1
    assert feed(grip(False), goal="move")["failures"] == 1
    assert feed(grip(False), obj=5)["failures"] == 1
    assert feed(grip(False, arm="right"))["failures"] == 1
    assert feed(grip(False))["failures"] == 2
    feed(grip(True))
    assert not tracker.failures(4, "left")
    assert feed(grip(False))["failures"] == 1
    tracker.update([], goal="pick", step=1, evidence={"goal": True})
    assert not tracker.failures(4, None)


def test_static_cycle_and_drift_are_advisory_and_scoped(tracker):
    for i in range(3):
        state = tracker.update([dict(name="look")], step=0, goal="locate")
    assert state["pattern"] == "static" and state["route"] == "observe"
    assert not tracker.update([], goal="locate", evidence=dict(info=True), step=0)["pattern"]
    for i in range(4):
        state = tracker.update([goto(i % 2)], goal="place", step=i)
    assert state["pattern"] == "cycle"
    for i in range(6):
        state = tracker.update([goto(i * .01)], goal="new", step=i + 4)
    assert state["pattern"] == "drift" and state["route"] == "verify"
    assert state["progress"]["physical"] and not state["progress"]["goal"]


@pytest.mark.parametrize(("error", "outcome"), [
    ("NotExecuted: unreachable", "unreachable_or_path"),
    ("Blocked: contact", "blocked"),
    ("Dropped: something", "dropped"),
    ("TypeError: args", "tool_error"),
])
def test_failure_classification_survives_trailing_observation(tracker, error, outcome):
    rec = dict(name="goto", kwargs={"arm": "left"}, error=error, stateful=not error.startswith("NotExecuted"))
    result = tracker.update([rec, dict(name="look")], goal="place", step=4, error="cell stopped")
    assert result["outcome"] == outcome
    assert result["advice"] and not any(result["progress"].values())


def test_simultaneous_result_cannot_mask_empty_or_invent_release_after_drop(tracker):
    both = dict(name="both", stateful=True, summary={
        "left": dict(goal=0, holding=False), "right": dict(goal=0, holding=True)})
    result = tracker.update([both], goal="pair", step=2)
    assert result["arm"] == "left" and result["outcome"] == "empty_grasp"
    tracker.update([dict(name="both", error="Dropped: one side", stateful=True)], goal="pair", step=3)
    after = tracker.update([grip(False, "open", "right")], goal="pair", step=4)
    assert after["outcome"] != "released_unverified"


def test_preview_nonexecuted_and_unknown_holds_never_enter_contact_history(tracker):
    preview = dict(goto(.8), kwargs=dict(arm="left", dry_run=True))
    refused = dict(grip(False), stateful=False)
    unknown = grip(None)
    out = tracker.update([preview, refused, unknown], goal="pick", instance_id=2, step=0)
    assert not out["failures"] and not out["progress"]["physical"]
    out = tracker.update([grip(False)], goal="pick", instance_id=2, step=1)
    assert out["failures"] == 1 and not tracker.failures(2, "left")


def test_bounded_failure_history_and_multiple_attempts_in_one_cell(tracker):
    contacts = [grip(False, xyz=[x / 100, 0., .8], yaw=0.) for x in range(40)]
    result = tracker.update(contacts, goal="pick", instance_id=2, step=90)
    assert result["pattern"] == "cycle"
    poses = tracker.failures(2, "left")
    assert len(poses) == 8 and poses[0]["xyz"][0] == .32
    for step in range(91, 108):
        tracker.update([goto(.4)], goal="pick", step=step, instance_id=2)
    assert not tracker.failures(2, "left")


def test_unproductive_probes_require_known_evidence_and_reset_on_progress(tracker):
    from hexashell.research.routing import route

    def probe(info=False, target=1):
        return tracker.update([dict(name="goto", kwargs={"dry_run": True})], goal="pick",
                              instance_id=target, step=0, evidence={"info": info})

    for _ in range(6):
        assert probe(None)["pattern"] != "exploration_stall"
    for _ in range(5):
        assert probe()["pattern"] != "exploration_stall"
    stalled = probe()
    assert stalled["pattern"] == "exploration_stall" and not stalled["failures"]
    assert route(stalled)["mode"] == "repair"
    assert route(stalled, observation={"action": "reuse"})["compute"]
    assert route(stalled, choice=True)["reason"] == "ambiguity"
    assert route(stalled, pending="holding")["reason"] == "test_lift"
    assert not probe(True)["pattern"]
    for _ in range(5):
        assert probe()["pattern"] != "exploration_stall"
    assert not probe(target=2)["pattern"]


def test_reachable_previews_are_counted_per_cell_not_per_pose(tracker):
    preview = dict(name="goto", kwargs={"arm": "right", "dry_run": True}, summary={"reached": True})
    refused = dict(preview, summary={"reached": False})

    def probe(*calls, info=False):
        return tracker.update(calls, goal="pick", step=0, evidence={"info": info})

    assert not probe(*([preview] * 8))["pattern"]
    assert not probe(refused, preview)["pattern"]
    assert probe(preview)["pattern"] == "preview_loop"
    assert not probe(preview, info=True)["pattern"]
    probe(preview)
    probe(refused)
    assert probe(preview)["pattern"] != "preview_loop"
    assert not tracker.report().get("unreachable_or_path")


def test_late_audit_clears_only_its_goal_and_never_increments_cells(tracker):
    tracker.update([goto(.1), grip(False)], step=1, goal="first", instance_id=1)
    state = tracker.update([goto(.2), grip(False)], step=2, goal="second", instance_id=1)
    assert tracker.credit_goal("first") == state
    assert tracker.failures(1, "left") and tracker.report()["goal_progress"] == 1
    state = tracker.credit_goal("second")
    assert state["progress"]["goal"] and not state["failures"]
    assert not tracker.failures(1, "left")
    assert tracker.credit_goal("second") == state
    assert tracker.report()["cells"] == tracker.report()["goal_progress"] == 2
    tracker.update([], step=2, goal="second", evidence={"goal": True})
    tracker.credit_goal("second")
    assert tracker.report()["goal_progress"] == 3


def test_bimanual_explicit_per_arm_targeting_and_no_implicit_shared_target(tracker):
    pair = dict(name="both", stateful=True, summary={
        "left": dict(goal=0, holding=False), "right": dict(goal=0, holding=False)})
    tracker.update([goto(.1), goto(.25, arm="right"), pair], goal="pick", instance_id=6, step=1)
    assert not tracker.failures(6, None)
    pair["arm_instances"] = {"left": 1, "right": 2}
    tracker.update([pair], goal="pick", instance_id=6, step=2)
    assert tracker.failures(1, "left")[0]["xyz"][0] == .1
    assert tracker.failures(2, "right")[0]["xyz"][0] == .25
    assert not tracker.failures(2, "left") and not tracker.failures(1, "right")


def test_held_transfer_refusal_is_not_a_tool_error_or_a_dispatched_move(tracker):
    from hexashell.research.pos import Pos

    pos = Pos("Inspect", {"head": b"rgb"}, lambda event: None, adaptive=True)
    gate = dict(arm="right", action="transport", reason="identity_lost")
    record = dict(name="both", kwargs={}, stateful=False, arm_instances={"right": 2},
                  summary=dict(execution_check=gate, steps_used=0), error="RobotError: gate")
    for i in range(2):
        pos.begin_cell()
        pos.after_cell("", [record], error="refused")
        attempt = tracker.update([record], step=9, instance_id=3, goal="inspect", error="refused")
        assert attempt["outcome"] == "execution_check" and attempt["arm"] == "right"
        assert attempt["instance_id"] == 2 and not attempt["progress"]["physical"]
        assert attempt["route"] == "verify" and attempt["failures"] == i + 1
        assert pos.latest_feedback["last_failure"]["execution_check"] == gate
        assert pos.latest_feedback["last_failure"]["type"] == "execution_check"
        assert not pos.latest_feedback["action_outcomes"]
    assert attempt["pattern"] == "static"
    assert not pos.motion_epoch and not tracker.report().get("tool_error")


@pytest.mark.parametrize(("dropped", "held"), [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("partner", [{"goal": 0, "holding": True}, {"reached": False}])
def test_one_sided_drop_preserves_partner_and_later_release(
    tracker, dropped, held, partner
):
    tracker.update([grip(True, arm=held), grip(True, arm=dropped)], goal="pair", step=1)
    pair = {
        "name": "both",
        "stateful": True,
        "error": "Dropped: both arms stopped",
        "summary": {dropped: {"dropped": True}, held: partner},
        "arm_instances": {dropped: 4, held: 5},
    }
    failed = tracker.update([pair], goal="pair", step=2)
    assert not tracker.report().get("blocked")
    assert (failed["arm"], failed["instance_id"], failed["outcome"]) == (
        dropped,
        4,
        "dropped",
    )
    lost = tracker.update([grip(False, "open", dropped)], goal="pair", step=3)
    assert lost["outcome"] != "released_unverified"
    released = tracker.update([grip(False, "open", held)], goal="pair", step=4)
    assert (released["arm"], released["outcome"]) == (held, "released_unverified")
