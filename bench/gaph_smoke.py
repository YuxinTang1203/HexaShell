"""CPU-only tests of optional GAPH queries. Run in the paired-v1 fixture environment."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from recovery_pair import fixture

from hexashell.kernel.host import Kernel
from hexashell.robot.gaph_proxy import Gaph, Robot
from hexashell.runtime.queries import Queries
from hexashell.runtime.records import _plain

ROOT = Path(__file__).resolve().parents[1]


def replay(name):
    q = Queries("gaph")
    for packet in json.loads(
        (ROOT / "results/continuity" / f"A-{name}.json").read_text()
    ):
        if packet["step"] != 0:
            break
        for call in packet["calls"]:
            for event in call["events"]:
                if event["kind"] == "measure":
                    q.shadow.event(event)
                    snap = SimpleNamespace(
                        step=event["step"], seq=event["seq"], pictures_behind=0
                    )
    return Gaph(
        Robot(lambda name, args, kw: q.ask(snap, *args, **kw))
    ), q.shadow.sightings


def route(i):
    api, scene = replay(f"through_{i}")
    x, y, _ = scene["2"]["center"]
    bx, by, _ = scene["1"]["center"]
    direct = api.clearance(2, (bx, by, 0.851), [1])
    lifted = api.clearance(2, (bx, by, 0.917), [1], start=(x, y, 0.917))
    return {"layout": i, "direct": direct, "raised_horizontal": lifted}


def pickup(idx, *, release=False):
    with tempfile.TemporaryDirectory() as tmp:
        c = fixture(idx, tmp)
        table = c["t"]
        scene = c["Scene"]("http://fake", client=c["OutlinesByColour"](table))
        h = c["RobotHost"](
            c["NS"](over=False, act=c["act"]),
            c["parse_obs"](table.obs(), 1),
            scene=scene,
            speed=c["ik"].speed_named("v2"),
        )
        q = Queries("gaph,openvl" if release else "gaph")
        calls = []

        def dispatch(name, args, kwargs):
            if name == "query":
                result = q.ask(h.snap, *args, **kwargs)
                calls.append(result)
                return result
            result = h.dispatch(name, args, kwargs)
            if name == "measure":
                q.observe(result, h.snap, scene)
            return result

        runner = Kernel(
            tmp, dispatch, cpu_s=5, openvl=release, proxy="hexashell.robot.gaph_proxy"
        )
        try:
            before = table.refresh()["xyz"][2]
            preview = runner.run("""red=robot.measure('red block')
p=gaph.grasp(red,arm='right')
assert p['status']=='candidate',p
assert robot.goto(**p['pregrasp'],dry_run=True).ok""")
            assert table.step == 0
            actual = None
            if not preview.error:
                actual = runner.run("""assert robot.goto(**p['pregrasp']).ok
assert robot.goto(**p['contact']).ok
assert robot.gripper('right',0).holding
assert robot.goto('right',p['pregrasp']['xyz'],path='line').ok""")
            if release and actual and not actual.error:
                actual = runner.run("""assert not openvl.track(red)['current']
assert robot.goto('right',p['contact']['xyz'],path='line').ok
robot.gripper('right','open')
assert robot.goto(**p['pregrasp']).ok
assert not openvl.track(red)['current']
again=robot.measure(red)
print(openvl.compare(red))""")
            end = table.refresh()
            return {
                "layout": idx,
                "plan": calls,
                "error": preview.error or actual.error,
                "steps": table.step,
                "lift_mm": round(1000 * (end["xyz"][2] - before), 2),
                "pads": end["pads"],
            }
        finally:
            runner.close()
            scene.close()


if __name__ == "__main__":
    import sys

    if "--release" in sys.argv:
        print(json.dumps(_plain([pickup(i, release=True) for i in range(3)]), indent=2))
        raise SystemExit
    api, _ = replay("place-0-0")
    offsets = [(-0.009, 0.024), (0.018, 0.00655)]
    margins = [api.place(1, 2, offset=xy, yaw=110)["inset_mm"] for xy in offsets]
    print(
        json.dumps(
            _plain(
                {
                    "inset_mm": margins,
                    "routes": [route(i) for i in range(3)],
                    "pickup": [pickup(i) for i in range(6)],
                }
            ),
            indent=2,
        )
    )
