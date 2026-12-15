"""Offline replay never supplies synthetic outcomes to the scored run table."""

import json

import pytest

from bench.replay_adaptive import ABLATIONS, analyze, episode_digest, replay
from hexashell.research import modules


def _write(root, mode, *, name=None, cap=5, passed=False, **changes):
    folder = root / (name or mode)
    folder.mkdir()
    settings = dict(max_turns=5, budget_s=60, model="fake", research=mode,
                    research_max_requests=5, paired_request_limit=cap, **changes)
    result = dict(task="t", seed=1, layout=4, settings=settings, turns=1, step=5, step_limit=40,
                  tokens={"prompt": 9, "completion": 3, "cached": 7}, seconds=2.5, success=passed,
                  end="finish", verdict=dict(task_name="t", eval_seed=1, layout=4, step=5, step_limit=40,
                                             success=passed))
    events = [dict(kind="start"), dict(kind="request"), dict(kind="reply")]
    if mode != "off":
        result["research"] = dict(modules=sorted(modules(mode)), http_attempts=1)
        events.append(dict(kind="research_initialized", modules=sorted(modules(mode))))
    if mode in ABLATIONS:
        cells = int("pos" in modules(mode))
        result["research"]["adaptive"] = dict(routes={"observe": 1}, attempts={"cells": cells},
                                              audited_goal_events=cells, events={"measurements": 3})
        events.append(dict(kind="adaptive_route", next={"mode": "observe"}))
        if cells:
            events.extend([dict(kind="adaptive_attempt", sequence=1, attempt=dict(pattern="cycle", outcome="empty_grasp")),
                           dict(kind="adaptive_effect_review", sequence=1, effect={"status": "satisfied"})])
    (folder / "result.json").write_text(json.dumps(result))
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def test_minimal_is_not_pooled_with_full_or_adaptive(tmp_path):
    for mode in ("minimal", "full", "adaptive"):
        _write(tmp_path, mode)
    report = analyze([tmp_path])
    assert not report["excluded"]
    assert set(report["by_mode"]) == {"minimal", "full", "adaptive"}
    assert len(report["matched"]) == 3


def test_unique_modes_match_only_under_same_effective_budget_and_settings(tmp_path):
    _write(tmp_path, "off")
    _write(tmp_path, "adaptive", passed=True, result_dir="trial_b")
    _write(tmp_path, "full", cap=0)  # same effective HTTP budget
    _write(tmp_path, "pos", cap=4)
    _write(tmp_path, "gaph", skills=True)
    data = analyze([tmp_path, tmp_path])
    assert len(data["runs"]) == 5 and not data["excluded"]
    assert len(data["matched"]) == 3
    assert all(set(pair["modes"]) <= {"adaptive", "off", "full"} for pair in data["matched"])
    group = data["by_mode"]["adaptive"]
    assert group["routes"] == {"observe": 1}
    assert group["attempts"]["cells"] == 1 and group["events"]["measurements"] == 3
    assert group["success_rate"] == 1 and group["means"]["tokens"] == 12
    assert group["means"]["score"] is None and group["scored"] == 0
    assert data["runs"][0]["online"]["triggers"][0]["sequence"] == 1
    json.dumps(data, allow_nan=False)


def test_legacy_native_turn_limit_does_not_match_shared_http_limit(tmp_path):
    _write(tmp_path, "off", cap=0)
    _write(tmp_path, "full", cap=0)
    report = analyze([tmp_path])
    assert not report["matched"] and len(report["runs"]) == 2


def test_reruns_are_not_cherry_picked(tmp_path):
    _write(tmp_path, "off")
    _write(tmp_path, "full")
    _write(tmp_path, "full", name="rerun", passed=True)
    data = analyze([tmp_path])
    assert not data["matched"]
    assert data["by_mode"]["full"]["success_rate"] == .5


@pytest.mark.parametrize("key,value", [
    ("task", "other"), ("seed", 9), ("layout", 5), ("instruction", "alternate"),
    ("step_limit", 50), ("layout_sha256", "alternate"), ("protocol", "test"),
])
def test_pairing_controls_do_not_mix_tasks_seeds_or_protocols(tmp_path, key, value):
    _write(tmp_path, "off")
    path = _write(tmp_path, "full") / "result.json"
    d = json.loads(path.read_text())
    d[key] = value
    d["verdict"][{"task": "task_name", "seed": "eval_seed"}.get(key, key)] = value
    path.write_text(json.dumps(d))
    data = analyze([tmp_path])
    assert not data["matched"] and len(data["runs"]) == 2


def test_partial_missing_and_inconsistent_runs_are_excluded(tmp_path):
    (_write(tmp_path, "off") / "result.json").unlink()
    (_write(tmp_path, "full") / "events.jsonl").write_text('{"kind":"start"}\n')
    (_write(tmp_path, "pos") / "events.jsonl").write_text('{"kind":"start"')
    path = _write(tmp_path, "adaptive") / "result.json"
    result = json.loads(path.read_text())
    result["research"]["adaptive"]["attempts"]["cells"] = 2
    path.write_text(json.dumps(result))
    path = _write(tmp_path, "gaph") / "result.json"
    result = json.loads(path.read_text())
    del result["verdict"]["success"]
    path.write_text(json.dumps(result))
    data = analyze([tmp_path])
    assert len(data["excluded"]) == 5
    assert not data["runs"] and not data["by_mode"]


def test_replay_deduplicates_windows_resets_at_gaps_and_exposes_sequences():
    def feedback(seq, *indices):
        calls = [dict(call=i, tool="gripper", kwargs={"opening": "close", "arm": "left"},
                      summary={"holding": False, "steps_used": 5}, error=None) for i in indices]
        return dict(kind="progress_feedback", sequence=seq,
                    feedback=dict(active_subgoal="g1", public_calls=calls))
    events = [feedback(1, 0), feedback(2, 0, 1), feedback(2, 0, 1), feedback(3, 5), feedback(4, 5, 6)]
    data = replay(events)
    assert data["counts"]["empty_grasp"] == 4 and data["resets"] == [3]
    assert data["empty_sequences"] == [1, 2, 3, 4]
    assert [e["sequence"] for e in data["triggers"]] == [2, 4]
    assert "goal_progress" not in data["counts"]
    assert replay([]) is None


def test_historical_recovery_is_never_mixed_with_online_success(tmp_path):
    folder = _write(tmp_path, "full")
    with (folder / "events.jsonl").open("a") as f:
        for i in range(2):
            call = dict(call=i, tool="gripper", kwargs=dict(arm="right", opening="close"),
                        summary=dict(holding=False, steps_used=1), error=None)
            e = dict(kind="progress_feedback", sequence=i + 1,
                     feedback={"active_subgoal": "root", "public_calls": [call]})
            print(json.dumps(e), file=f)
    data = analyze([tmp_path])
    group = data["by_mode"]["full"]
    assert group["success_rate"] == 0 and group["offline_replay"]["repeated_empty"] == 1
    assert "attempts" not in group
    assert data["runs"][0]["offline_replay"]["empty_sequences"] == [1, 2]


def test_native_attempt_count_must_match_events(tmp_path):
    path = _write(tmp_path, "off") / "result.json"
    record = json.loads(path.read_text())
    record["http_attempts"] = 2
    path.write_text(json.dumps(record))
    out = analyze([tmp_path])
    assert not out["runs"] and "native request trace" in out["excluded"][0]["reason"]


@pytest.mark.parametrize(("module", "event"), [
    ("pos", "pos_image"), ("pos", "progress_feedback"), ("openvl", "openvl_measurement_linked"),
    ("openvl", "adaptive_follow"), ("gaph", "adaptive_held_lift"), ("gaph", "minimal_fast"),
])
def test_an_ablated_module_must_not_appear_in_events(tmp_path, module, event):
    folder = _write(tmp_path, "adaptive_no_" + module)
    with (folder / "events.jsonl").open("a") as f:
        print(json.dumps(dict(kind=event)), file=f)
    report = analyze([tmp_path])
    assert not report["runs"] and "Disabled " + module in report["excluded"][0]["reason"]


def test_quartet_must_be_unique_and_from_one_suite(tmp_path):
    for i, subset in enumerate((ABLATIONS[:2], ABLATIONS[2:], ABLATIONS)):
        dest = tmp_path / str(i)
        dest.mkdir()
        for mode in subset:
            _write(dest, mode)
        if i == 2:
            _write(dest, "adaptive_no_pos", name="duplicate")
        members = {p.name: episode_digest(p) for p in dest.iterdir()}
        (dest / "suite.json").write_text(json.dumps(dict(id=str(i), source_sha256="test", members=members)))
    report = analyze([tmp_path])
    assert not report["excluded"]
    assert not report["ablation"]["complete"]
    assert len(report["ablation"]["incomplete"]) == 3


def test_native_prompt_profile_and_motion_denominators(tmp_path):
    _write(tmp_path, "minimal", passed=True)
    folder = _write(tmp_path, "minimal_native", passed=True)
    with (folder / "events.jsonl").open("a") as f:
        def event(kind, **data):
            print(json.dumps(dict(kind=kind, arm="left", **data)), file=f)
        event("goto_refused", dry_run=True)
        event("goto_refused", dry_run=False)
        event("gripper", goal=.34, holding=False, steps=3)
        for holding in (False, False, True):
            event("gripper", goal=0, holding=holding, steps=3)
        event("goto", dropped=True, steps=2)
        event("goto", dropped=True, steps=2)
    data = analyze([tmp_path])
    assert not data["excluded"] and data["matched"][0]["both_success"] == 1
    empty = data["by_mode"]["minimal"]["observed"]
    assert empty["first_close_holding"]["rate"] is None
    group = data["by_mode"]["minimal_native"]
    assert group["means"]["refused_moves"] == group["means"]["refused_previews"] == 1
    observed = group["observed"]
    assert observed["first_close_holding"] == dict(count=0, total=1, rate=0.)
    assert observed["drop_after_hold"] == dict(count=1, total=1, rate=1.)
    assert observed["holding_after_repeated_empty"] == dict(count=1, total=1, rate=1.)
    assert observed["refused_motion"]["total"] == 3


@pytest.mark.parametrize("mode,kind", [
    ("adaptive_no_openvl", "held_pose"),
    ("adaptive_no_openvl", "held_pose_observation"),
    ("adaptive_no_openvl", "held_pose_rebound"),
    ("adaptive_no_openvl", "adaptive_release_displacement"),
    ("adaptive_no_openvl", "adaptive_carry_preview"),
    ("adaptive_no_gaph", "adaptive_carry_preview"),
    ("adaptive_no_gaph", "adaptive_approach"),
])
def test_disabled_module_cannot_publish_held_object_events(tmp_path, mode, kind):
    folder = _write(tmp_path, mode)
    assert not analyze([folder])["excluded"]
    with (folder / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"kind": kind}) + "\n")
    replayed = analyze([folder])
    assert not replayed["runs"]
    assert kind in str(replayed["excluded"])


@pytest.mark.parametrize("event", [
    dict(kind="gaph_initialized", options={"profile": "extended"}),
    dict(kind="gaph_hint"), dict(kind="gaph_query"), dict(kind="adaptive_route"),
])
def test_rejects_extended_behavior_in_minimal_native(tmp_path, event):
    folder = _write(tmp_path, "minimal_native")
    with (folder / "events.jsonl").open("a") as log:
        log.write(json.dumps(event) + "\n")
    report = analyze([tmp_path])
    assert len(report["excluded"]) == 1 and not report["runs"]
