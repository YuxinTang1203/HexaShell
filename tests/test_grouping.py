"""Offline single-group evidence, including independent physical labels."""
import json
from collections import Counter
from pathlib import Path

from hexashell.runtime.grouping import batch, grouping
from hexashell.runtime.shadow import Shadow, replay


def measure(key, x, z=0.8):
    return dict(kind="measure", found=True, id=key, center=[x, 0, z], size=[0.1, 0.1, 0.05])


def test_motion_and_cell_boundaries():
    obs = Shadow()
    for kind in ("goto", "gripper", "home", "both", "wait", "carry"):
        obs.event(measure(1, 0))
        obs.event(dict(kind=kind))
        obs.event(measure(2, 1))
        assert grouping(batch(obs.snapshot(1, 1, 0)), 2)["observed"] == 1
    obs.event(measure(1, 0))
    assert grouping(batch(obs.snapshot(1, 1, 0)), 2)["observed"] == 1
    obs.event(measure(1, 0))
    obs.event(dict(kind="goto", dry_run=True))
    obs.event(measure(2, 1))
    assert grouping(batch(obs.snapshot(1, 1, 0)), 2)["status"] == "separated"


def test_ambiguous_evidence():
    for x, reason in [(0, "duplicate_geometry"), (0.074, "borderline"), (float("nan"), "invalid_geometry")]:
        assert grouping({"1": measure(1, 0), "2": measure(2, x)}, 2)["reason"] == reason
    obs = Shadow()
    obs.event(measure(1, 0))
    obs.event(measure(2, 1))
    obs.event(dict(kind="measure", id=2, found=False))
    assert grouping(batch(obs.snapshot(1, 1, 0)), 2)["status"] == "unknown"


def test_extra_targets_and_separate_pairs():
    batch = {str(i): measure(i, x) for i, x in enumerate([0, .01, .2, .21], 1)}
    assert grouping(batch, 3)["status"] == "unknown"
    assert grouping(batch, 4)["isolated"] == []


def test_replay_keeps_grouping_opt_in(tmp_path):
    events = [dict(measure(i, x), t=0) for i, x in enumerate([.2, 0, .01], 1)]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    (tmp_path / "cells.jsonl").write_text(json.dumps(dict(t=1, cell=1, turn=1, step_after=0)))
    assert "grouping" not in next(replay(tmp_path))
    assert next(replay(tmp_path, group_size=3))["grouping"]["isolated"] == ["1"]


def test_cpu_controls():
    counts = Counter()
    fixture = Path(__file__).parent / "fixtures" / "group_observations.jsonl"
    for row in map(json.loads, fixture.read_text().splitlines()):
        prediction = grouping(row["sightings"], 3)
        counts[row["stacked"], prediction["status"]] += 1
        if prediction["status"] == "separated":
            assert prediction["isolated"] == ["3"]
    assert counts == {(False, "separated"): 10, (False, "unknown"): 2, (True, "nearby"): 8, (True, "unknown"): 4}
