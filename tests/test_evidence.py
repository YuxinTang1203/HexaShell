"""The call stream must explain a native run without executing anything twice."""

import json

import fakes
import pytest
from test_runtime import _run_scripted
from test_vision import OutlinesByColour, Scene

from hexashell.runtime.evidence import hands, measure
from hexashell.runtime.shadow import Shadow, replay
from hexashell.xpl.session import RoboDojoSession


def read(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


def test_measurement_clock_and_call_order(monkeypatch):
    table = fakes.FakeTable([fakes.Box("red block", (0.05, -0.05, 0.79), (0.05, 0.04, 0.05))])
    monkeypatch.setattr(
        RoboDojoSession,
        "_scene",
        lambda self, settings: Scene("http://fake", client=OutlinesByColour(table), log=self._event),
    )
    script = [
        [
            fakes.python_call("a=robot.measure('red block')\nprint(a)"),
            fakes.python_call("robot.goto('left',(3,3,3),dry_run=True)"),
        ],
        [fakes.python_call("robot.measure(a)\nrobot.wait(2)\nrobot.goto('left',(3,3,3))")],
        [fakes.finish_call()],
    ]
    folder, _, _ = _run_scripted(script, table=table, env={"HEXASHELL_SHADOW": "1"})
    packets = read(folder, "evidence.jsonl")
    rows = read(folder, "shadow.jsonl")
    assert [p["turn"] for p in packets] == [1, 1, 2]
    calls = [c for p in packets for c in p["calls"]]
    assert [c["index"] for c in calls] == [1, 2, 3, 4, 5]
    assert calls[1]["dry_run"] and calls[3]["step_after"] == calls[3]["step_before"] + 2
    assert calls[1]["hands"] is None and not calls[1]["receipt"]["reached"]
    assert calls[4]["error"] == "NotExecuted"
    assert rows[0]["current"] == rows[1]["current"] == ["1"]
    assert rows[1]["measured"] == [] and rows[2]["current"] == []
    obs = rows[2]["last_seen"]["1"]
    assert obs["step"] == 0 and obs["seq"] == calls[2]["seq_before"]
    assert obs["frame_ids"] == {}  # The synthetic cameras supply no frame names.
    assert obs["views"] and obs["seen_cell"] == 3 and obs["on"] == "table"
    assert list(replay(folder)) == rows
    with pytest.raises(ValueError, match="reordered"):
        Shadow().reduce(packets[1])


def test_terminal_receipt():
    script = [[fakes.python_call("robot.wait(5)")]]
    folder, _, _ = _run_scripted(script, step_limit=2, env={"HEXASHELL_SHADOW": "1"})
    packet = read(folder, "evidence.jsonl")[0]
    assert packet["calls"][0]["error"] == "episode_over"
    assert packet["context"]["ended"] and list(replay(folder)) == read(folder, "shadow.jsonl")


def test_capture_failure_does_not_retry_or_swallow(monkeypatch):
    def broken(host):
        raise RuntimeError("observation unavailable")

    monkeypatch.setattr("hexashell.runtime.evidence.hands", broken)
    script = [[fakes.python_call("robot.wait(3)\nrobot.goto('right',(3,3,3))")], [fakes.finish_call()]]
    folder, _, _ = _run_scripted(script, env={"HEXASHELL_SHADOW": "1"})
    cell = read(folder, "cells.jsonl")[0]
    assert cell["step_after"] == 3 and "NotExecuted" in cell["error"]
    assert not (folder / "shadow.jsonl").exists()


def test_dual_arm_association_is_not_identity():
    from types import SimpleNamespace as NS

    arms = {"left": NS(gripper=0.3), "right": NS(gripper=0.4)}
    driver = NS(
        grip_goal=dict.fromkeys(arms, 0),
        held_thing=dict.fromkeys(arms, (3, "block")),
        caught=dict.fromkeys(arms, (None, 1)),
        carrying=lambda arm: True,
        holding=lambda arm: True,
    )
    scene = NS(carried={"left": {3: None}, "right": {}}, records={3: None})
    host = NS(driver=driver, scene=scene, snap=NS(arms=arms))
    assert hands(host)["left"]["candidate"] == 3
    scene.carried["right"][3] = None
    assert all(hand["candidate"] is None for hand in hands(host).values())
    scene.carried["left"].clear()
    assert hands(host)["right"]["candidate"] == 3
    scene.records.clear()
    assert hands(host)["right"]["candidate"] is None


def test_missing_and_delayed_observations():
    from hexashell.robot.results import Thing

    shadow = Shadow()
    obj = Thing(7, "object", True, center_xyz=(1, 2, 3), step=5, seq=8, frame_ids={"head": "f8"})

    def observe(n, lag=0):
        call = {
            "index": n,
            "seq_before": 8,
            "seq_after": 8,
            "step_after": 5,
            "hands": {},
            "dry_run": False,
            "pictures_behind": lag,
            "events": [measure(obj)],
        }
        return shadow.reduce(
            {"version": 1, "calls": [call], "cell": n, "turn": n, "step": 5, "remaining_s": 40}
        )[0]

    first = observe(1)
    assert first["current"] == ["7"] and first["last_seen"]["7"]["frame_ids"] == {"head": "f8"}
    assert not observe(2, lag=1)["current"]
    assert observe(3)["current"] == ["7"]
    obj.found = False
    missing = observe(4)
    assert not missing["current"] and missing["last_seen"]["7"]["seen_cell"] == 3
