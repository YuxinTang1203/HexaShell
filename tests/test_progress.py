"""A watched condition is an estimate about the current observation, never a task score."""

import json

import fakes
from test_runtime import _run_scripted
from test_vision import OutlinesByColour, Scene

from hexashell.runtime import episode
from hexashell.runtime.progress import Progress
from hexashell.runtime.shadow import replay
from hexashell.xpl.session import RoboDojoSession


def test_progress_keeps_history_across_order_changes_but_not_goal_changes():
    memory = Progress()
    a, b = ["on", 3, 5], ["at", 2, [0, 1, 2], 0.05]
    row = {"step": 10}
    assert memory.update(row, [a, b], ["+", "-"], [])
    old = row["tracked"]
    row = {"step": 12}
    notes = " ".join(memory.update(row, [b, a], ["?", "?"], []))
    assert "0/2" not in notes and "was + at step 10" in notes
    assert [v["estimate"] for v in row["tracked"]["last_observed"]] == ["-", "+"]
    assert not memory.update({"step": 13}, [b, a], ["?", "?"], [])
    row = {"step": 14}
    assert memory.update(row, [a, ["at", 2, [0, 1, 2], 0.07]], ["-", "?"], [])
    assert row["tracked"]["last_observed"] == [{"estimate": "-", "step": 14}, None]
    assert old["last_observed"][0]["estimate"] == "+"
    assert not memory.update({"step": 15}, [], [], [])
    memory.update(row, [a], ["?"], [])
    assert row["tracked"]["last_observed"] == [None]


def test_same_step_withdrawal_cannot_be_reused_as_history():
    m = Progress()
    row = {"step": 1}
    goal = [("near", 1, 2, 0.05)]
    m.update(row, goal, ["+"], [])
    m.update(row, goal, ["?"], [])
    assert row["tracked"]["last_observed"] == [None]


def test_archived_and_memory_only_feedback_match(monkeypatch):
    monkeypatch.setattr(episode.Episode, "_remaining_seconds", lambda self: 1122.0)
    outputs = []
    for mode in ("0", "1"):
        table = fakes.FakeTable([fakes.Box("red block", (0.05, -0.05, 0.79), (0.05, 0.04, 0.05))])
        monkeypatch.setattr(
            RoboDojoSession,
            "_scene",
            lambda self, settings, table=table: Scene(
                "http://fake", client=OutlinesByColour(table), log=self._event
            ),
        )
        script = [
            [fakes.python_call(code)]
            for code in [
                "a=robot.measure('red block')\nrobot.track(('at','part',a.center_xyz,0.05),part=a)",
                "robot.wait(2)",
                "print('still deciding')",
                "robot.measure(a)",
                "robot.track()",
            ]
        ] + [[fakes.finish_call()]]
        folder, _, seen = _run_scripted(
            script,
            table=table,
            env={
                "HEXASHELL_SHOW_TIME": "1",
                "HEXASHELL_FEEDBACK": "physical",
                "HEXASHELL_FEEDBACK_PREVIEW": "0",
                "HEXASHELL_SHADOW": mode,
            },
        )
        cells = list(map(json.loads, (folder / "cells.jsonl").read_text().splitlines()))
        assert cells[-1]["step_after"] == 2
        tools = [m["content"] for m in seen[-1] if m["role"] == "tool"]
        assert all("18.7 min left" in text for text in tools)
        assert "1/1 match" in tools[0] and "was + at step 0" in tools[1]
        assert "Physical:" not in tools[2] and "1/1 match" in tools[3]
        assert "Physical:" not in tools[4]
        outputs.append((tools, [[(a["name"], a["args"]) for a in c["calls"]] for c in cells]))
        for name in ("shadow.jsonl", "evidence.jsonl"):
            assert (folder / name).exists() == (mode == "1")
        if mode == "1":
            rows = list(replay(folder))
            assert rows == list(map(json.loads, (folder / "shadow.jsonl").read_text().splitlines()))
            assert rows[1]["tracked"]["last_observed"] == [{"step": 0, "estimate": "+"}]
    assert outputs[0] == outputs[1]


def test_named_roles_in_agent_and_replay():
    script = [
        [fakes.python_call("robot.track(('near','part','base',0.05), part=1, base=2)")],
        [fakes.finish_call()],
    ]
    folder, _, _ = _run_scripted(script, env={"HEXASHELL_FEEDBACK": "physical", "HEXASHELL_SHADOW": "1"})
    row = next(replay(folder))
    assert row["tracked"]["roles"] == {"part": 1, "base": 2}
    assert row["tracked"]["conditions"] == [["near", 1, 2, 0.05]]
    assert "feedback" not in row


def test_handle_and_name_resolution():
    from hexashell.robot.physical_proxy import Robot
    from hexashell.robot.results import Thing
    from hexashell.runtime.physical import resolve

    robot = Robot(lambda name, args, kwargs: resolve(args, kwargs))
    a, b = Thing(1, "red", True), Thing(2, "blue", True)
    assert robot.track(("on", a, b), ("on", 1, 2)) == [["on", 1, 2]]
    assert robot.track(("on", "part", "base"), part=a, base=b)["conditions"] == [["on", 1, 2]]
    assert resolve([("on", "part", "other")], {"part": 1}) is None
    assert resolve([("near", "part", "base", 0.05)], {"part": 1, "base": 1}) is None


def test_geometry_matches_only_for_unique_current_base():
    from test_effects import measurement, run

    from hexashell.runtime.physical import Physical
    from hexashell.runtime.shadow import Shadow

    def sample(handle, z, on="table", x=0):
        return measurement(
            0, id=handle, views=["head", "left"], center=[x, 0, z], size=[0.05, 0.05, 0.04], on=on
        )

    top = sample(1, 0.84, "something at z 0.820")
    base = sample(2, 0.80)
    for calls, expected in [
        ([top, base], "+"),
        ([base, top], "+"),
        ([top, base, sample(3, 0.80)], "?"),
        ([top, sample(2, 0.8, x=0.1)], "?"),
        ([top, sample(2, 0.75)], "?"),
        ([top, sample(2, 0.80, "held by right")], "?"),
    ]:
        shadow = Shadow()
        run(shadow, *calls)
        row = shadow.snapshot(1, 1, 0)
        text = Physical().describe(row, "", {"roles": {"part": 1, "base": 2}, "conditions": [["on", 1, 2]]})
        assert row["tracked"]["estimates"] == [expected]
        if expected == "+":
            assert "geometry only" in text
            assert row["tracked"]["last_observed"][0]["geometry_only"]
        else:
            assert not text


def test_named_remaining_goal_and_silent_expiry_of_mismatch():
    p = Progress()
    g = [["on", 1, 2]]
    roles = {"part": 1, "base": 2}
    assert not p.update({"step": 0}, g, ["?"], [], roles=roles)
    assert "part on base" in " ".join(p.update({"step": 1}, g, ["-"], [], roles=roles))
    assert not p.update({"step": 2}, g, ["?"], [], roles=roles)
    assert p.update({"step": 3}, g, ["+"], [], roles=roles)
    assert "was + at step 3" in " ".join(p.update({"step": 4}, g, ["?"], [], roles=roles))
