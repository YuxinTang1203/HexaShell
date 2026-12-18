import json
from types import SimpleNamespace as NS

import fakes
import numpy as np
from test_runtime import _run_scripted
from test_vision import OutlinesByColour, Scene, _hover_q, on_table

from hexashell.robot.results import Thing
from hexashell.runtime.evidence import measure
from hexashell.runtime.physical import Physical
from hexashell.runtime.shadow import Shadow, replay
from hexashell.xpl.session import RoboDojoSession


def capture():
    mask = NS(cam="head", seq=1, frame_id="a", pixels=np.zeros((6, 6), bool))
    mask.pixels[0:3, 2:6] = True
    thing = Thing(
        1,
        "part",
        True,
        center_xyz=(0, 0, 0),
        seq=1,
        step=0,
        views=["head"],
        frame_ids={"head": "a"},
        masks={"head": mask},
    )
    snap = NS(seq=1, step=0, pictures_behind=0, images={"head": np.zeros((6, 6, 3), np.uint8)})
    scene = NS(records={}, _views=(1, {"head": NS(camera=NS(position=np.array([1, 0, 1])))}))
    return thing, snap, scene


def test_only_current_used_masks_and_calibration():
    t, s, c = capture()
    assert "framing" not in measure(t, s, c)
    assert measure(t, s, c, framing=True)["framing"]["head"] == {
        "edges": ["top", "right"],
        "from_vertical_deg": 45,
    }
    c._views = (2, c._views[1])
    assert "from_vertical_deg" not in measure(t, s, c, framing=True)["framing"]["head"]
    t.masks["head"].frame_id = "b"
    assert "framing" not in measure(t, s, c, framing=True)
    t.masks["head"].frame_id = "a"
    s.pictures_behind = 1
    assert "framing" not in measure(t, s, c, framing=True)


def test_change_only_and_expiry():
    t, s, c = capture()
    shadow = Shadow()
    p = Physical()

    def observe():
        shadow.event(measure(t, s, c, framing=True))
        return p.describe(shadow.snapshot(1, 1, 0), "", [])

    assert "head top/right edge" in observe()
    assert not observe()
    assert p.recent()["framing"]["1"]["head"]["edges"] == ["top", "right"]
    t.masks["head"].pixels[:] = False
    t.masks["head"].pixels[2:4, 2:4] = True
    assert not observe()
    assert not p.recent()["framing"]["1"]["head"]["edges"]
    t.masks["head"].pixels[-1, 3] = True
    assert "bottom edge" in observe()
    shadow.event({"kind": "wait"})
    p.describe(shadow.snapshot(2, 2, 1), "", [])
    assert "framing" not in p.recent()


def test_agent_sees_native_edge_once_and_replay_matches(monkeypatch):
    table = fakes.FakeTable(
        [on_table((0.18, -0.08), (0.095, 0.075, 0.035), 20, "blue block", (40, 60, 200))],
        start_q={"right": _hover_q("right", (0.28, -0.14)), "left": np.zeros(6)},
    )
    monkeypatch.setattr(
        RoboDojoSession,
        "_scene",
        lambda self, settings: Scene("http://fake", client=OutlinesByColour(table), log=self._event),
    )
    script = [
        [fakes.python_call(code)]
        for code in ["a=robot.measure('blue block')", "print(robot.recent())", "b=robot.measure(a)"]
    ] + [[fakes.finish_call()]]
    folder, _, seen = _run_scripted(
        script, table=table, env={"HEXASHELL_FEEDBACK": "physical", "HEXASHELL_SHADOW": "1"}
    )
    rows = [json.loads(s) for s in (folder / "shadow.jsonl").read_text().splitlines()]
    assert rows == list(replay(folder))
    tools = [m["content"] for m in seen[-1] if m["role"] == "tool"]
    assert "right_wrist top edge" in tools[0] and "from_vertical_deg" in tools[1]
    assert "outline touches" not in tools[2]
    assert rows[-1]["step"] == 0
