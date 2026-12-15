"""Paired CPU frictional transfer study. No model requests, raw policy sees only native calls."""

from pathlib import Path
import json, math, sys, time, tempfile, hashlib, os
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
from table import PhysicsTable
from policy import stages
from test_vision import Scene, OutlinesByColour
from test_research_gaph import native
from hexashell.kernel.host import Kernel


def one(mode, bias=0, task="transfer", direction_deg=0, **opts):
    table = PhysicsTable(**opts)
    scene = Scene("http://fake", client=OutlinesByColour(table))
    robot, host, gaph, _ = native.__wrapped__((scene, table))
    calls = Counter()
    data = dict(
        mode=mode,
        bias=bias,
        direction_deg=direction_deg,
        task=task,
        opts=opts,
        errors=[],
        ms={},
        phases={},
        calls=calls,
        rgb=hashlib.sha256(b"".join(v.tobytes() for v in host.snap.images.values())).hexdigest(),
    )

    def act(action):
        table.apply(action)
        return table.step + 1, table.obs()

    host.bridge.act = act

    def dispatch(name, args, kwargs):
        calls[name] += 1
        if name.startswith("gaph_") and mode not in ("fast_agp", "refined", "dual"):
            assert mode == "fast" and name == "gaph_fast"
        result = robot._call(name, args, kwargs)
        if name == "measure" and result.found and result.grip_yaw is not None:
            angle = math.radians(result.grip_yaw + direction_deg)
            x, y, z = result.center
            result.center_xyz = (x + bias * 0.001 * math.cos(angle), y + bias * 0.001 * math.sin(angle), z)
            data["observed"] = list(result.center)
        return result

    with tempfile.TemporaryDirectory() as tmp:
        kernel = Kernel(Path(tmp) / "cells", dispatch, research="off" if mode == "native" else "gaph")
        try:
            kernel.start()
            for key, code in stages(mode, task).items():
                start = time.perf_counter()
                cell = kernel.run(code)
                data["ms"][key] = round((time.perf_counter() - start) * 1000, 3)
                data["phases"][key] = table.step
                if cell.error:
                    data["errors"].append([key, cell.error])
                    break
                if key == "report":
                    data["policy"] = json.loads(cell.output)
        finally:
            kernel.close()
            scene.close()
    p = data["phases"].get("pickup", 0)
    hist = table.history
    data["history"] = hist
    data["steps"] = table.step
    base = table.initial[2]
    data["lifted"] = bool(
        p >= 3 and all(h["xyz"][2] - base >= 0.075 and len(h["pads"]) == 2 for h in hist[p - 3 : p])
    )
    data["peak_mm"] = round(1000 * max([0.0] + [h["xyz"][2] - base for h in hist]), 2)
    data["final_mm"] = round(math.dist(table.red.center[:2], (0.18, -0.08)) * 1000, 2)
    data["success"] = bool(
        data["lifted"]
        and (
            task == "pickup"
            or (
                not data["errors"]
                and all(
                    not h["pads"]
                    and h["up"] > 0.98
                    and abs(h["xyz"][2] - base) < 0.002
                    and h["speed"] < 0.01
                    and math.dist(h["xyz"][:2], (0.18, -0.08)) < 0.01
                    and h["tcp"][2] > base + 0.07
                    for h in hist[-3:]
                )
            )
        )
    )
    return data


if __name__ == "__main__":
    r = one(*sys.argv[1:2], bias=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print({k: v for k, v in r.items() if k != "history"})
    for h in r["history"][::4]:
        print(h["step"], [round(x, 4) for x in h["xyz"]], h["pads"], round(h["gap"], 4))
