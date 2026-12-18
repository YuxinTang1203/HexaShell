"""Score native call results and post-route observations separately on CPU7."""

import json
import sys
from collections import Counter
from math import dist, hypot
from pathlib import Path

from hexashell.runtime.shadow import Shadow


def replay(path):
    shadow = Shadow()
    return [shadow.reduce(packet)[0]["effects"] for packet in json.loads(path.read_text())]


def audit(root):
    counts = Counter()
    base_pairs = []
    placements = sorted((root / "continuity").glob("A-place-*.json"))
    assert len(placements) == 40, "Run bash bench/lite_cpu.sh continuity first"
    for path in placements:
        for row in replay(path):
            for action in row["actions"]:
                if action["name"] == "goto":
                    counts["reached", action["parts"][0]["reached"]] += 1
            for check in row["comparisons"]:
                assert check["candidate_seen"] == (check["handle"] == "1")
                counts["candidate_seen", check["candidate_seen"], check["status"]] += 1
                if not check["candidate_seen"] and check["status"] == "observed":
                    truth = json.loads((Path("raw") / path.name).read_text())["truth"]
                    actual = 1000 * dist(truth[0]["blue_xyz"], truth[-1]["blue_xyz"])
                    delta = check["center_delta_mm"]
                    apparent = hypot(*delta)
                    residual = abs(delta[2] - check["size_delta_mm"][2] / 2)
                    base_pairs.append((actual, apparent, residual))
                    counts["above_sum_of_errors", apparent > sum(check["errors_mm"])] += 1
    print(counts)
    for label, values in zip(("actual", "apparent", "z minus half height change"), zip(*base_pairs)):
        print(label, min(values), max(values))
    for route in ("through", "lift"):
        for i in range(3):
            name = f"A-{route}_{i}.json"
            rows = replay(root / "probe" / name)
            assert "1" in rows[-2]["unobserved"]
            (check,) = rows[-1]["comparisons"]
            assert check["handle"] == "1" and not check["candidate_seen"]
            assert rows[-2]["actions"][0]["parts"][0]["reached"]
            assert not rows[-1]["actions"]
            truth = json.loads((Path("raw") / name).read_text())["truth"]
            displacement = 1000 * dist(truth[0]["blue_xyz"], truth[-1]["blue_xyz"])
            print(name, check, "physical displacement (mm)", round(displacement, 3))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
