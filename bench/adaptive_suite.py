"""Plan or run deterministic, budget-matched RoboDojo ablations, one GPU at a time."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from time import strftime

from .replay_adaptive import analyze

PROFILES = ("off", "pos", "openvl", "gaph", "pos,openvl", "pos,gaph", "openvl,gaph", "full", "adaptive")
ROOT = Path(__file__).resolve().parents[1]


def plan(tasks, layouts, seed, gpu, profiles, limit, seconds):
    if (min(seed, gpu, *layouts) < 0 or min(limit, seconds) <= 0 or
            any(not re.fullmatch("[a-zA-Z0-9_]+", t) for t in tasks)):
        raise ValueError("Expected a task ID, nonnegative seed/layout/GPU and positive budgets")
    if any(len(set(items)) != len(items) for items in (tasks, layouts, profiles)):
        raise ValueError("Duplicate task, layout or profile")
    rows = []
    for task in tasks:
        for i, layout in enumerate(layouts):
            for mode in (profiles if i % 2 == 0 else reversed(profiles)):
                rows.append(dict(task=task, seed=seed, layout=layout, gpu=gpu, profile=mode,
                                 limit=limit, seconds=seconds))
    return rows


def run(rows, dest):
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "plan.json").write_text(json.dumps(rows, indent=2))
    for i, row in enumerate(rows):
        name = f"{i:03}_{row['task']}_s{row['seed']}_l{row['layout']}_{row['profile'].replace(',', '-')}"
        env = dict(os.environ, HEXASHELL_RESEARCH=row["profile"], HEXASHELL_POS_ADAPTIVE="1",
                   HEXASHELL_PAIRED_REQUEST_LIMIT=str(row["limit"]), HEXASHELL_MAX_TURNS=str(row["limit"]),
                   HEXASHELL_RESEARCH_MAX_REQUESTS=str(row["limit"]), HEXASHELL_BUDGET_S=str(row["seconds"]),
                   HEXASHELL_RESULT_DIR=str(dest / name))
        cmd = ["bash", "scripts/run_research.sh", row["task"], str(row["seed"]), str(row["layout"]),
               str(row["gpu"]), "1", f"{dest.name}_{name}"]
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)
        report = analyze([dest / name])
        if len(report["runs"]) != 1 or report["excluded"]:
            raise RuntimeError(f"Missing or invalid episode in {name}: {report['excluded']}")
        trial = report["runs"][0]
        expected = (row["task"], row["seed"], row["layout"], sorted(row["profile"].split(",")), row["limit"])
        actual = (trial["task"], trial["seed"], trial["layout"], sorted(trial["mode"].split(",")), trial["http_limit"])
        if expected != actual:
            raise RuntimeError(f"Configuration mismatch: expected {expected}, got {actual}")
        (dest / "summary.json").write_text(json.dumps(analyze([dest]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--layouts", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=PROFILES)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seconds", type=int, default=5400)
    parser.add_argument("--run", action="store_true", help="Launch the configured simulator and online model")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / strftime("suite_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    rows = plan(args.tasks, args.layouts, args.seed, args.gpu, args.profiles, args.limit, args.seconds)
    if args.run:
        run(rows, args.output)
    else:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
