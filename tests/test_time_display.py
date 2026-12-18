"""The clock is a status field, independent of the optional observer."""

import json
from types import SimpleNamespace

import fakes
from test_runtime import _run_scripted

from hexashell.runtime import episode


def test_remaining_time_uses_credited_failures_and_hard_deadline(monkeypatch):
    ep = object.__new__(episode.Episode)
    ep.s = SimpleNamespace(budget_s=5400)
    ep.gateway = SimpleNamespace(lost_s=300)
    ep.t_agent = 100
    ep.deadline = 10900
    monkeypatch.setattr(episode.time, "monotonic", lambda: 4678)
    assert ep._remaining_seconds() == 1122
    ep.deadline = 4700
    assert ep._remaining_seconds() == 22
    ep.deadline = 4670
    assert ep._remaining_seconds() == 0


def test_status_only_changes_time_field(monkeypatch):
    monkeypatch.setattr(episode.Episode, "_remaining_seconds", lambda self: 1122)
    replies = [[fakes.python_call("robot.wait(2)")], [fakes.finish_call()]]
    outputs = []
    for flag in ("0", "1"):
        folder, _, seen = _run_scripted(
            replies, env={"HEXASHELL_SHOW_TIME": flag, "HEXASHELL_SHADOW": "0", "HEXASHELL_FEEDBACK": ""}
        )
        settings = json.loads((folder / "result.json").read_text())["settings"]
        assert settings.get("show_time", False) == (flag == "1")
        assert not (folder / "evidence.jsonl").exists() and not (folder / "shadow.jsonl").exists()
        outputs.append(next(m["content"] for m in seen[1] if m["role"] == "tool"))
    assert outputs[1] == outputs[0] + " · 18.7 min left"
