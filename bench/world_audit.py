"""Replay CPU7 identity controls with only native observations available to the reducer."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import swaps
from test_vision import OutlinesByColour, Scene

from hexashell.motion import ik
from hexashell.robot.host import RobotHost
from hexashell.runtime.evidence import Observer
from hexashell.runtime.shadow import Shadow
from hexashell.state import parse_obs


def probe(table):
    def act(action):
        table.apply(action)
        return table.step + 1, table.obs()

    scene = Scene("http://fake", client=OutlinesByColour(table))
    packets, rows, reads = [], [], []
    obs = Observer(NS(evidence=packets.append, shadow_cell=rows.append))
    host = RobotHost(
        NS(over=False, act=act),
        parse_obs(table.obs(), 1),
        scene=scene,
        speed=ik.speed_named("v2"),
        log=obs.event,
    )

    def call(name, arg):
        v = obs.dispatch(host, name, (arg,), {})
        if name == "measure":
            digest = hashlib.sha256(b"".join(a.tobytes() for a in host.snap.images.values())).hexdigest()
            reads.append(
                {
                    "i": v.id,
                    "found": v.found,
                    "views": list(v.views),
                    "on": v.on,
                    "xyz": v.center_xyz,
                    "rgb": digest,
                }
            )
        return v

    try:
        base = call("measure", "stand")
        obj = call("measure", "piece")
        obs.finish(1, 1, table.step, 100)
        call("wait", 3)
        obs.finish(2, 2, table.step, 95)
        call("measure", base)
        last = call("measure", obj)
        obs.finish(3, 3, table.step, 90)
    finally:
        scene.close()
    replay = Shadow()
    assert len(rows) == 3 and [replay.reduce(p)[0] for p in json.loads(json.dumps(packets))] == rows
    assert rows[1]["world"][str(obj.id)]["position"] == "expired"
    return json.loads(json.dumps(reads)), rows[-1]["world"][str(last.id)]


if __name__ == "__main__":
    results = {}
    for name, config in swaps.cases().items():
        reads, state = probe(swaps.Fixture(config))
        assert reads == json.loads(Path(f"raw/A-{name}.json").read_text())["reads"]
        compatible = config["kind"] in ("same", "clone")
        assert state["appearance"] == ("compatible" if compatible else "changed")
        assert state["association"] == ("appearance_only" if compatible else "unknown")
        assert state["position"] == "observed"
        print(name, state)
        results[name] = reads, state
    for i in range(5):
        assert results[f"id-{i}-same"] == results[f"id-{i}-clone"]
