import json

import fakes
import pytest
from test_motion import _Arms, TABLE_Z
from test_runtime import _run_scripted

from hexashell.runtime.feedback import Feedback
from hexashell.runtime.shadow import Shadow


class Trial:
    def __init__(self, *flags, preview=False):
        self.feedback = Feedback(flags, group_size=3, preview=preview)
        self.shadow = Shadow()

    def cell(self, n, *events, step=1, visible="", seconds=10, ended=False, call="look", turn=None):
        for e in events:
            self.shadow.event(e)
        self.row = self.shadow.snapshot(n, turn or n, step, remaining_s=seconds)
        return self.feedback.evaluate(self.row, calls=[call], visible=visible, budget_s=100,
                                      turns_left=100-n, steps_left=50, ended=ended)


DROP = dict(kind="goto", arm="right", dropped=True)
RELEASE = dict(kind="carry", arm="right", set=[1])
SHIFT = dict(kind="grip_shift", arm="right", width_mm=[25, 11])
OBS = [dict(kind="measure", id=i, found=True, center=[x, 0, .8], size=[.1, .1, .04])
       for i, x in enumerate([.25, 0, .01], 1)]


def test_native_width_signal():
    arms = _Arms()
    d = arms.driver()
    events = []
    d.log = events.append
    d.log_shift = True
    assert d.goto("left", (-.25, -.15, TABLE_Z+.10), pitch=90, yaw=0, roll=0).ok
    arms.grip_floor = .1
    assert d.gripper("left", "close").holding
    arms.grip_floor = .07
    d.goto("left", by=(0., 0., .02))
    shifts = [e for e in events if e["kind"] == "grip_shift"]
    assert len(shifts) == 1
    assert "left grip width" in Trial("grip").cell(1, *events)


def test_grip_notes_are_deduplicated():
    t = Trial("grip")
    assert "25 to 11" in t.cell(1, SHIFT)
    assert not t.cell(2, SHIFT)
    assert "regrasp" in t.cell(3, DROP, RELEASE)
    assert not t.cell(4, DROP, visible="Dropped: slipped out")
    assert not t.cell(5, SHIFT, visible="shifted in the fingers")
    assert not t.cell(6, SHIFT, RELEASE)
    assert not t.cell(7, DROP, ended=True)


def test_group_requires_fresh_post_release_evidence():
    t = Trial("group")
    assert not t.cell(1, *OBS)
    assert not t.cell(2, RELEASE)
    assert not t.cell(3, *OBS[:2])
    assert "Thing#1" in t.cell(4, *OBS)
    assert not t.cell(5, *OBS)
    assert not t.cell(6, dict(kind="gripper", arm="left", holding=True), *OBS)
    assert not t.cell(7, RELEASE, *OBS, dict(kind="goto", arm="left"))


def test_budget_requires_repetition_and_low_time():
    t = Trial("budget")
    assert not t.cell(1, RELEASE, OBS[0])
    for n in (2, 3, 4):
        assert not t.cell(n, OBS[0], seconds=90, call="measure")
    assert not t.cell(5, OBS[1], call="measure")
    assert not t.cell(6)
    assert not t.cell(7, turn=6)
    assert not t.cell(8)
    assert "3 replies" in t.cell(9)
    assert not t.cell(10)


def test_disabled_and_preview():
    with pytest.raises(ValueError):
        Feedback(["group"])
    with pytest.raises(ValueError):
        Feedback(["invalid"])
    assert not Trial("group").cell(1, DROP)
    t = Trial("grip", preview=True)
    assert not t.cell(1, DROP)
    assert t.row["feedback"]["preview"]


def test_end_to_end(monkeypatch):
    monkeypatch.setenv("HEXASHELL_QUERIES", "")
    from hexashell.xpl.session import RoboDojoSession

    original = RoboDojoSession._event

    def inject(rec, event):
        original(rec, event)
        if event["kind"] == "goto":
            original(rec, SHIFT)

    monkeypatch.setattr(RoboDojoSession, "_event", inject)
    script = [[fakes.python_call("robot.goto('right', (.15, -.15, .95), pitch=90)")], [fakes.finish_call()]]
    off, _, first = _run_scripted(script, env={"HEXASHELL_FEEDBACK": ""})
    preview, _, second = _run_scripted(script, env={"HEXASHELL_FEEDBACK": "grip", "HEXASHELL_FEEDBACK_PREVIEW": "1"})
    on, _, third = _run_scripted(script, env={"HEXASHELL_FEEDBACK": "grip", "HEXASHELL_FEEDBACK_PREVIEW": "0"})
    assert first == second and len(third) == len(first) == 2
    assert "25 to 11" in json.dumps(third[-1]) and "25 to 11" not in json.dumps(first)
    assert len({(p / "states.jsonl").read_bytes() for p in (off, preview, on)}) == 1
    from hexashell.runtime.shadow import replay
    for folder in (preview, on):
        assert list(replay(folder)) == [json.loads((folder / "shadow.jsonl").read_text())]
    assert json.loads((preview / "shadow.jsonl").read_text())["feedback"]["preview"]
    assert json.loads((on / "result.json").read_text())["settings"]["feedback"]["flags"] == ["grip"]
