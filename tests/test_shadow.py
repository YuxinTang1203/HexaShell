"""Regression checks for passive evidence on the native episode path."""

import json

import fakes
from test_runtime import _run_scripted

from hexashell.runtime.records import Records
from hexashell.runtime.evidence import Observer
from hexashell.runtime.shadow import Shadow, replay


def test_native_parity(monkeypatch):
    monkeypatch.setenv("HEXASHELL_QUERIES", "")
    script = [
        [fakes.python_call("print(robot.goto('right', (0.15, -0.15, 0.95), pitch=90))")],
        [fakes.python_call("print(robot.gripper('right', 'close'))")],
        [fakes.finish_call()],
    ]
    off, _, first = _run_scripted(script, env={"HEXASHELL_SHADOW": "0"})
    on, _, second = _run_scripted(script, env={"HEXASHELL_SHADOW": "1"})
    assert not (off / "shadow.jsonl").exists()
    assert (off / "states.jsonl").read_bytes() == (on / "states.jsonl").read_bytes()
    assert len(first) == len(second) == 3
    assert first == second
    actual = [json.loads(line) for line in (on / "shadow.jsonl").read_text().splitlines()]
    assert len(actual) == 2 and actual[-1]["step"] > 0
    for row in actual:
        assert row["remaining_s"] > 0
    assert actual == list(replay(on))


def test_drop_and_release_are_distinct():
    s = Shadow()
    s.event(dict(kind="gripper", arm="right", holding=True))
    s.event(dict(kind="carry", arm="right", held=[1], pick=1))
    s.event(dict(kind="goto", arm="right", dropped=True, dry_run=True))
    a = s.snapshot(1, 2, 5)
    s.event(dict(kind="goto", arm="right", dropped=True))
    s.event(dict(kind="carry", arm="right", set=[1, 3]))
    b = s.snapshot(2, 5, 9)
    assert a["candidates"] == {"right": 1} and not b["candidates"]
    assert [c["event"] for c in b["changes"]] == ["drop", "release"]
    assert b["turns_since_grip"] == 3


def test_transfer_and_disagreement():
    s = Shadow()
    s.event(dict(kind="carry", arm="left", held=[1], pick=1))
    s.event(dict(kind="carry", arm="right", held=[1], pick=2))
    assert s.snapshot(1, 1, 8)["candidates"] == {}


def test_side_file_failure_isolated(tmp_path):
    rec = Records(tmp_path, {})
    try:
        observer = Observer(rec)
        (rec.dir / "shadow.jsonl").mkdir()
        observer.finish(1, 1, 0, 40)
        assert not observer.active
        rec.event(dict(kind="end"))
        assert json.loads((rec.dir / "events.jsonl").read_text())["kind"] == "end"
    finally:
        rec.close()


def test_sightings_are_historical_and_uncertainty_survives():
    s = Shadow()
    s.event(dict(kind="measure", found=True, id=7, center=[1, 2, 3]))
    first = s.snapshot(1, 1, 0)
    s.event(dict(kind="gripper", holding=None, arm="left"))
    s.event(dict(kind="measure", found=False, id=0))
    second = s.snapshot(2, 2, 10)
    assert second["changes"][0]["holding"] is None
    assert second["turns_since_grip"] is None
    assert second["last_seen"]["7"]["seen_cell"] == 1
    s.event(dict(kind="measure", found=True, id=7, center=[4, 5, 6]))
    last = s.snapshot(3, 3, 10)
    assert first["last_seen"]["7"]["center"] == [1, 2, 3]
    assert last["last_seen"]["7"]["seen_cell"] == 3
