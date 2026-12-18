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
        modules = "openvl,gaph,pos"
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
    code += ["assert a.current and b.current and a.last_seen_step==0"]
    if "openvl" in selected:
        code[1] = "b=openvl.find('blue block')"
        code += [
            "assert openvl.track(a)['current']",
            "assert openvl.compare(a)['reference_seq'] == a.seq",
        ]

    code += [f"print(robot.query('{k}',{options[k]}))" for k in selected]
    if "pos" in selected:
        code += ["assert pos.remember('stack',objects=[a,b])['goal']=='stack'"]
    code += ["robot.wait(2)"]
    code += [
        "assert not a.current and a.last_seen_step == 0 and robot.state().step == 2",
        "assert not robot.things[0].current",
    ]
    if "pos" in selected:
        code += [
            "assert pos.check()[0]['current']=='unknown'",
            "assert pos.history()[0]['action']=='wait'",
        ]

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
    ) + (["openvl"] * 2 if "openvl" in selected else []) + selected + (
        ["pos"] * 3 if "pos" in selected else []
    ) + selected
    assert sum(e["kind"] == "measure" for e in events) == 3
    prompt = (folder / "prompt.md").read_text()
    assert ("gaph.grasp(" in prompt) == ("gaph" in selected)
    assert ("pos.remember(" in prompt) == ("pos" in selected)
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


def test_pos_stale_then_broken_and_recovered():
    from hexashell.robot.query_proxy import PoS, Robot

    q = Queries("pos")
    snap = SimpleNamespace(step=0, seq=1, pictures_behind=0)
    pos = PoS(Robot(lambda name, args, kw: q.ask(snap, *args, **kw)))

    def see(i, on):
        q.shadow.event(
            {
                "kind": "measure",
                "id": i,
                "seq": snap.seq,
                "step": snap.step,
                "center": [0, 0, 0.84 if i == 1 else 0.8],
                "size": [0.04] * 3,
                "views": ["head", "left_wrist"],
                "found": True,
                "yaw": 0,
                "err_mm": 1,
                "on": on,
            }
        )

    see(1, "Thing#2")
    see(2, "table")
    assert pos.remember("stack", objects=[1, 2])["current"] == "satisfied"
    assert (
        pos.remember("pair", relation="near", objects=[1, 2], radius=0.1)["current"]
        == "satisfied"
    )
    snap.step += 1
    snap.seq += 1
    see(2, "table")
    assert all(
        r["current"] == "unknown" and r["previous"] == "satisfied" for r in pos.check()
    )
    see(1, "table")
    assert pos.check("stack")["current"] == "unsatisfied"
    assert pos.check("stack")["previous"] == "satisfied"
    snap.step += 1
    snap.seq += 1
    see(1, "Thing#2")
    see(2, "table")
    assert pos.check("stack")["current"] == "satisfied"
    assert pos.check("stack")["previous"] == "unsatisfied"
    with pytest.raises(ValueError):
        pos.remember("stack", objects=[1, 1])
    with pytest.raises(ValueError):
        pos.history(-1)


def test_pos_execution_error_preserved():
    import numpy as np

    from hexashell.kernel.host import CallFailed
    from hexashell.robot.results import Grip

    s = RoboDojoSession(None, {})
    s.queries = Queries("pos")
    s.rec = SimpleNamespace(event=lambda e: None)
    pose = np.eye(4)
    pose[2, 3] = 0.931

    def dispatch(name, args, kwargs):
        if name == "goto":
            raise CallFailed("Blocked", "halt")
        return Grip("right", 0, 0.002, False, goal=0)

    s.host = SimpleNamespace(
        dispatch=dispatch,
        snap=SimpleNamespace(step=1),
        driver=SimpleNamespace(grasp_pose=lambda arm: pose),
    )
    for dry in (True, False):
        with pytest.raises(CallFailed):
            s.dispatch("goto", ("right",), {"dry_run": dry})
    s.dispatch("gripper", ("right", 0), {})
    history = s.queries.pos.history()
    assert [x["outcome"] for x in history] == ["blocked", "empty_grasp"]
    assert history[-1]["height_mm"] == 931


def test_registered_goal_uses_current_identity_evidence():
    from hexashell.robot.query_proxy import PoS, OpenVL, Robot

    q = Queries("openvl,pos")
    snap = SimpleNamespace(seq=0, step=0, pictures_behind=0)
    robot = Robot(lambda name, args, kw: q.ask(snap, *args, **kw))
    pos = PoS(robot)

    def observe(i, report=None):
        q.shadow.event(
            {
                "kind": "measure",
                "id": i,
                "seq": snap.seq,
                "step": snap.step,
                "center": [0, 0, 0.84 if i == 1 else 0.80],
                "size": [0.04] * 3,
                "views": ["head", "right_wrist"],
                "err_mm": 1,
                "on": "Thing#2" if i == 1 else "table",
                "found": True,
                "visual_reference": 0,
                "identity_review": report,
            }
        )

    observe(1)
    observe(2)
    assert pos.remember("stack", objects=[1, 2])["current"] == "satisfied"
    snap.step = snap.seq = 1
    assert not pos.check("stack")["observations"]["1"]["current"]
    observe(
        1, {"status": "unverified", "reason": "peer_observation_gap", "baseline_seq": 0}
    )
    observe(2, {"status": "consistent", "reason": "witnessed_site", "baseline_seq": 0})
    assert OpenVL(robot).track(1)["instance_id"] is None
    assert OpenVL(robot).track(1, original=False)["instance_id"] == 1
    result = pos.check("stack")
    assert result["previous"] == "satisfied" and result["current"] == "unknown"
    assert result["observations"]["1"]["reason"] == "peer_observation_gap"
    assert result["evidence"]["xy_mm"] == 0
