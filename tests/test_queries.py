import json
from types import SimpleNamespace

import fakes
import pytest
from test_runtime import _run_scripted
from test_vision import OutlinesByColour, Scene

from hexashell.runtime.queries import Queries
from hexashell.xpl.session import RoboDojoSession


@pytest.mark.parametrize(
    "modules", [None, "", "openvl", "gaph", "pos", "openvl,gaph,pos"]
)
def test_native_calls(monkeypatch, modules):
    monkeypatch.delenv("HEXASHELL_QUERIES", raising=False)
    override = {} if modules is None else {"HEXASHELL_QUERIES": modules}
    if modules is None:
        modules = "openvl,gaph"
    table = fakes.FakeTable(
        [
            fakes.Box(
                "red block",
                (0.05, -0.05, 0.79),
                (0.05, 0.04, 0.05),
                color=(200, 40, 40),
            ),
            fakes.Box(
                "blue block",
                (-0.12, 0.08, 0.79),
                (0.08, 0.06, 0.05),
                color=(40, 60, 200),
            ),
        ]
    )
    monkeypatch.setattr(
        RoboDojoSession,
        "_scene",
        lambda self, settings: Scene(
            "http://fake", client=OutlinesByColour(table), log=self._event
        ),
    )
    code = [
        "a=robot.measure('red block')",
        "b=robot.measure('blue block')",
        "a=robot.measure(a)",
    ]
    options = {"openvl": "a", "gaph": "a,b,offset=(0.01,0),yaw=45", "pos": "a,b"}
    selected = modules.split(",") if modules else []
    if "openvl" in selected:
        code[1] = "b=openvl.find('blue block')"
        code += [
            "assert openvl.track(a)['current']",
            "assert openvl.compare(a)['reference_seq'] == a.seq",
        ]

    code += [f"print(robot.query('{k}',{options[k]}))" for k in selected]
    code += ["robot.wait(2)"]

    code += [f"print(robot.query('{k}',{options[k]}))" for k in selected]
    if "gaph" in selected:
        code[3:3] = [
            "plan=gaph.grasp(a, arm='right')",
            "assert plan['status']=='candidate' and plan['contact']['arm']=='right', plan",
            "assert 'inset_mm' in gaph.place(a,b,offset=(.01,0),yaw=45)",
            "assert 'gap_mm' in gaph.clearance(a,(0,0,.94),[b])",
        ]
    code += ["robot.wait(1)"]
    folder, _, _ = _run_scripted(
        [[fakes.python_call("\n".join(code))], [fakes.finish_call()]],
        table=table,
        env={
            "HEXASHELL_FEEDBACK": "",
            "HEXASHELL_SHADOW": "0",
            **override,
            "HEXASHELL_TWO_HANDS": "1" if "," in modules else "0",
        },
    )
    events = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
    queries = [e for e in events if e["kind"] == "module_query"]
    assert not any(e["kind"] == "query_capture_error" for e in events)
    assert table.step == 3, (folder, (folder / "cells.jsonl").read_text()[:850])
    assert [e["module"] for e in queries] == (
        ["gaph"] * 3 if "gaph" in selected else []
    ) + (["openvl"] * 2 if "openvl" in selected else []) + selected * 2
    assert sum(e["kind"] == "measure" for e in events) == 3
    prompt = (folder / "prompt.md").read_text()
    assert ("gaph.grasp(" in prompt) == ("gaph" in selected)
    assert ("robot.query(" in prompt) == ("pos" in selected)
    after = {e["module"]: e["response"] for e in queries[len(selected) :]}
    if "openvl" in after:
        assert not after["openvl"]["current"]
    if "gaph" in after:
        assert not any(x["current"] for x in after["gaph"]["sources"])
    if "pos" in after:
        assert after["pos"]["estimate"] == "?"


def test_history_and_overhang():
    q = Queries("pos,gaph")
    snap = SimpleNamespace(step=1, seq=2, pictures_behind=0)
    for i, z, size, on in [(1, 0.84, 0.04, "Thing#2"), (2, 0.80, 0.08, "table")]:
        q.shadow.event(
            {
                "kind": "measure",
                "id": i,
                "seq": 2,
                "step": 1,
                "center": [0, 0, z],
                "size": [size, size, 0.04],
                "views": ["head", "left_wrist"],
                "found": True,
                "yaw": 0,
                "err_mm": 1,
                "on": on,
            }
        )
    assert q.ask(snap, "pos", 1, 2)["estimate"] == "+"
    assert q.ask(snap, "gaph", 1, 2)["inset_mm"] == 20
    assert q.ask(snap, "gaph", 1, 2, offset=(0.03, 0))["inset_mm"] == -10
    snap.step += 1
    result = q.ask(snap, "pos", 1, 2)
    assert result["estimate"] == "?" and result["last_observed"] == {
        "step": 1,
        "estimate": "+",
    }
    with pytest.raises(ValueError):
        q.ask(snap, "openvl", 1)


def test_gaph_freshness_and_separation():
    q = Queries("gaph")
    snap = SimpleNamespace(seq=1, step=0, pictures_behind=0)
    for i, x in [(1, -0.1), (2, 0)]:
        q.shadow.event(
            {
                "kind": "measure",
                "found": True,
                "id": i,
                "seq": 1,
                "step": 0,
                "center": [x, 0, 0.85],
                "size": [0.05, 0.04, 0.04],
                "yaw": 0,
                "err_mm": 0,
                "views": ["head", "left"],
            }
        )

    def path(**kwargs):
        return q.ask(snap, "gaph", 1, 2, operation="clearance", **kwargs)

    assert path(goal=[0.1, 0, 0.85])["gap_mm"] < 0
    raised = path(start=[-0.1, 0, 0.95], goal=[0.1, 0, 0.95])
    assert raised["by_id_mm"]["2"] == 60
    assert q.ask(snap, "gaph", 1, operation="grasp")["contact"]["arm"] == "left"
    snap.step += 1
    assert q.ask(snap, "gaph", 1, operation="grasp")["status"] == "stale target"
    assert path(goal=[0.1, 0, 0.85])["status"] == "stale position"
    assert q.ask(snap, "gaph", 1, 2)["sources"][0]["current"] is False
    with pytest.raises(ValueError):
        path(goal=[0, 0, float("nan")])
    with pytest.raises(ValueError):
        q.ask(snap, "gaph", 1, 1, operation="clearance", goal=[0, 0, 0.9])


def test_no_grasp_without_evidence():
    q = Queries("gaph")
    snap = SimpleNamespace(seq=1, step=0, pictures_behind=0)

    def grasp():
        return q.ask(snap, "gaph", 1, operation="grasp")

    assert grasp()["status"] == "missing measurement"
    q.shadow.event(
        {
            "kind": "measure",
            "found": True,
            "id": 1,
            "seq": 1,
            "step": 0,
            "center": [0.1, 0, 0.85],
            "size": [0.15, 0.12, 0.04],
            "yaw": 0,
            "err_mm": 0,
            "views": ["head", "left"],
        }
    )
    assert "contact" not in grasp()


def test_visual_memory_gap_and_view_change():
    import numpy as np
    from test_vision import _Host, _hover_q, on_table

    from hexashell.state import parse_obs

    box = on_table((0.05, 0.02), (0.05, 0.035, 0.05), 20, "red block", (200, 40, 40))
    table = fakes.FakeTable(
        [box], start_q={"left": _hover_q("left", box.center[:2]), "right": np.zeros(6)}
    )
    scene = Scene("http://fake", client=OutlinesByColour(table))
    scene.bind(_Host(table))
    q = Queries("openvl")
    try:
        a = scene.measure("red block")
        q.observe(a, scene.host.snap, scene)

        def read(seq, cams="auto"):
            table.step += 1
            scene.host.snap = parse_obs(table.obs(), seq)
            b = scene.measure(a, cams=cams)
            q.observe(b, scene.host.snap, scene)
            return q.ask(scene.host.snap, "openvl", a.id)

        partial = read(2, ["head"])
        assert partial["status"] == "unknown"
        assert partial["reference_seq"] == 1
        table.boxes = []
        lost = read(3)
        assert not lost["current"] and lost["comparison"] is None
        table.boxes = [box]
        restored = read(4)
        assert restored["reference_seq"] == 1
        assert restored["status"] == "consistent"
        assert not restored["identity_verified"]
    finally:
        scene.close()
