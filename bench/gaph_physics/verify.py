"""Score from measured simulation states. Check pairs across all policies before comparing."""

import json
import math
from pathlib import Path
from hashlib import sha256
from statistics import median
from collections import defaultdict

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / (name + ".json")).read_text())


def score(row):
    hist = row["history"]
    assert not row["errors"] and len(hist) == row["steps"]
    assert all(h["step"] == i + 1 for i, h in enumerate(hist))
    z = 0.765 + row["opts"]["size"][2] / 2
    p = row["phases"]["pickup"]
    assert 3 <= p < len(hist) - 3
    lifted = all(set(h["pads"]) == {"a", "b"} and h["xyz"][2] - z >= 0.075 for h in hist[p - 3 : p])
    done = lifted and all(
        not h["pads"]
        and h["up"] > 0.98
        and abs(h["xyz"][2] - z) < 0.002
        and h["speed"] < 0.01
        and math.dist(h["xyz"][:2], (0.18, -0.08)) < 0.01
        and h["tcp"][2] - z > 0.07
        for h in hist[-3:]
    )
    assert lifted == row["lifted"] and done == row["success"]
    assert round(1000 * math.dist(hist[-1]["xyz"][:2], (0.18, -0.08)), 2) == row["final_mm"]


def main():
    axial = read("study")
    for f, checksum in axial["sha256"].items():
        assert any(
            p.is_file() and sha256(p.read_bytes()).hexdigest() == checksum
            for p in (HERE / f, HERE / "axial" / f)
        ), f
    dual = read("dual")
    rows = (
        axial["rows"]
        + read("transverse")
        + dual
        + [r["single"] | {"layout": r["layout"]} for r in dual if "single" in r]
    )
    cases = defaultdict(list)
    groups = defaultdict(list)
    for r in rows:
        score(r)
        direction = r.get("direction_deg", 0)
        cases[r["layout"], direction, r["bias"]].append(r)
        groups[
            "axial" if direction == 0 else "transverse" if direction == 90 else "diagonal", r["mode"]
        ].append(r)
    assert len(rows) == 312 and len(cases) == 72
    for (_, angle, _), rr in cases.items():
        modes = {"refined", "dual"}
        if angle in (0, 90):
            modes.update(["native", "fast", "fast_agp"])
        assert sorted(modes) == sorted(r["mode"] for r in rr)
        assert len({r["rgb"] for r in rr}) == len({tuple(r["observed"]) for r in rr}) == 1
        assert len({json.dumps(r["opts"], sort_keys=True) for r in rr}) == 1
    summary = []
    for (direction, mode), rr in groups.items():
        item = dict(
            direction=direction,
            mode=mode,
            n=len(rr),
            lift=sum(r["lifted"] for r in rr),
            success=sum(r["success"] for r in rr),
            xy_mm=round(median(r["final_mm"] for r in rr), 3),
            worst_mm=max(r["final_mm"] for r in rr),
            steps=median(r["steps"] for r in rr),
            plan_ms=round(median(r["ms"]["plan"] for r in rr), 3),
        )
        print(item)
        summary.append(item)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
