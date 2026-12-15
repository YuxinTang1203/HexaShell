"""Two matched transfer challenges. Offline by default, no fallback from script to live."""

import argparse
import json
from pathlib import Path

from agent import trial

SCENES = ((33.0, 0.013), (55.0, -0.013))


def run(dest, *, live=False):
    dest.mkdir(parents=True, exist_ok=False)
    results = []
    for index, (yaw, bias) in enumerate(SCENES, 1):
        opts = dict(xy=(0.272, -0.152), yaw=yaw, size=(0.062, 0.039, 0.048), mass=0.23, friction=0.75)
        row = trial(dest / f"round{index}", "adaptive", live=live, cap=12, opts=opts, bias_m=bias)
        results.append(dict(row, yaw=yaw))
        (dest / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            index, {key: row[key] for key in ("requests", "steps", "end", "placed", "final_mm")}, flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--live", action="store_true", help="Send up to 12 Qwen requests per scene, 24 total")
    args = parser.parse_args()
    run(args.dest, live=args.live)
