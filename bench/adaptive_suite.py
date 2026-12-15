"""Plan or run deterministic, budget-matched RoboDojo ablations, one GPU at a time."""

import argparse
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path
from time import strftime
from uuid import uuid4

from hexashell.research import request_limit

from .replay_adaptive import ABLATIONS, analyze, episode_digest

PROFILES = ("off", "pos", "openvl", "gaph", "pos,openvl", "pos,gaph", "openvl,gaph", "full", "adaptive")
DEFAULT_PROFILES = ("off", "minimal_native")
ROOT = Path(__file__).resolve().parents[1]


def _source_digest():
    """Include uncommitted runtime edits, prompts and launch scripts, never credentials."""
    digest = sha256()
    sources = [ROOT / "scripts" / name for name in ("run_research.sh", "run_one.sh")]
    sources.extend([ROOT / "config/qwen.sh", ROOT / "config/research_budgets.conf", ROOT / "xpolicylab/HexaShell/deploy.yml"])
    sources.extend((ROOT / "hexashell").rglob("*.py"))
    sources.extend(p for p in (ROOT / "prompts").rglob("*") if p.is_file())
    for path in sorted(sources):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _validate_budget(limit, turns, seconds):
    request_limit(limit, 0, enabled=False)
    if any(type(value) is not int or value <= 0 for value in (turns, seconds)):
        raise ValueError("Expected positive integer turns and seconds")


def _budget(profiles, limit, turns, seconds):
    """Explicit suite parameters take precedence over the environment and preset."""
    preset = os.environ.get("HEXASHELL_QWEN_PROFILE") or "history"
    for line in (ROOT / "config/research_budgets.conf").read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if fields and fields[0] == preset:
            default_turns, default_seconds, paired, ablation = map(int, fields[1:])
            break
    else:
        raise ValueError(f"Unknown Qwen budget preset: {preset}")

    if limit == 0:
        raise ValueError("Omit the HTTP limit for the default budget")
    if turns is None:
        turns = limit if limit is not None else int(os.getenv("HEXASHELL_MAX_TURNS") or default_turns)
    if seconds is None:
        seconds = int(os.getenv("HEXASHELL_BUDGET_S") or default_seconds)
    if limit is None:
        limit = int(os.getenv("HEXASHELL_PAIRED_REQUEST_LIMIT") or paired)
        if limit == 0 and any(mode.startswith("adaptive_no_") for mode in profiles):
            limit = ablation
    _validate_budget(limit, turns, seconds)
    return limit, turns, seconds


def plan(tasks, layouts, seed, gpu, profiles=DEFAULT_PROFILES, limit=None, seconds=None, *, turns=None):
    limit, turns, seconds = _budget(profiles, limit, turns, seconds)
    if (not tasks or not layouts or not profiles or min(seed, gpu, *layouts) < 0 or
            any(not re.fullmatch("[a-zA-Z0-9_]+", t) for t in tasks)):
        raise ValueError("Expected tasks, layouts, profiles and nonnegative seed/layout/GPU")
    if any(len(set(items)) != len(items) for items in (tasks, layouts, profiles)):
        raise ValueError("Duplicate task, layout or profile")
    rows = []
    for task in tasks:
        for i, layout in enumerate(layouts):
            for mode in (profiles if i % 2 == 0 else reversed(profiles)):
                rows.append(dict(task=task, seed=seed, layout=layout, gpu=gpu, profile=mode,
                                 limit=limit, turns=turns, seconds=seconds))
    return rows


def run(rows, dest):
    # Validate saved and legacy plans before creating output or launching the first run.
    rows = [dict(row, turns=row.get("turns", row["limit"])) for row in rows]
    if not rows:
        raise ValueError("Empty suite")
    budgets = {}
    for row in rows:
        budget = row["limit"], row["turns"], row["seconds"]
        _validate_budget(*budget)
        if row["profile"].startswith("adaptive_no_") and not row["limit"]:
            raise ValueError("Ablation requires a shared HTTP limit")
        key = (row["task"], row["seed"], row["layout"])
        if budgets.setdefault(key, budget) != budget:
            raise ValueError(f"Compared profiles must use the same budget for {key}")
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "plan.json").write_text(json.dumps(rows, indent=2))
    session = dict(id=uuid4().hex, source_sha256=_source_digest(), members={})
    (dest / "suite.json").write_text(json.dumps(session, indent=2))
    protocols = {}
    for i, row in enumerate(rows):
        name = f"{i:03}_{row['task']}_s{row['seed']}_l{row['layout']}_{row['profile'].replace(',', '-')}"
        if (dest / name).exists():
            raise RuntimeError(f"Unexpected existing run in {name}")
        turns = row["turns"]
        env = dict(os.environ, HEXASHELL_RESEARCH=row["profile"], HEXASHELL_POS_ADAPTIVE="1",
                   HEXASHELL_PAIRED_REQUEST_LIMIT=str(row["limit"]), HEXASHELL_MAX_TURNS=str(turns),
                   HEXASHELL_RESEARCH_MAX_REQUESTS=str(row["limit"]), HEXASHELL_BUDGET_S=str(row["seconds"]),
                   HEXASHELL_RESULT_DIR=str(dest / name))
        cmd = ["bash", "scripts/run_research.sh", row["task"], str(row["seed"]), str(row["layout"]),
               str(row["gpu"]), "1", f"{dest.name}_{name}"]
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)
        if session["source_sha256"] != _source_digest():
            raise RuntimeError("Runtime source changed during suite")
        # Only the run just launched may enter this batch. Replays verify both
        # files, so copying an earlier result into a new suite cannot fill a gap.
        results = list((dest / name).rglob("result.json"))
        if len(results) == 1 and results[0].with_name("events.jsonl").is_file():
            folder = results[0].parent
            session["members"][str(folder.relative_to(dest))] = episode_digest(folder)
            (dest / "suite.json").write_text(json.dumps(session, indent=2))
        report = analyze([dest / name])
        if len(report["runs"]) != 1 or report["excluded"]:
            raise RuntimeError(f"Missing or invalid episode in {name}: {report['excluded']}")
        trial = report["runs"][0]
        expected = dict(task=row["task"], seed=row["seed"], layout=row["layout"], mode=sorted(row["profile"].split(",")),
                        http_limit=row["limit"], max_turns=turns, budget_s=row["seconds"])
        actual = {key: trial[key] for key in expected}
        actual["mode"] = sorted(actual["mode"].split(","))
        if expected != actual:
            raise RuntimeError(f"Configuration mismatch: expected {expected}, got {actual}")
        key = (row["task"], row["seed"], row["layout"])
        if protocols.setdefault(key, trial["protocol"]) != trial["protocol"]:
            raise RuntimeError(f"Recorded configuration changed for {key}")
        (dest / "summary.json").write_text(json.dumps(analyze([dest]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--layouts", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--profiles", choices=(*PROFILES, *ABLATIONS[1:], "adaptive_no_agp", "minimal", "minimal_native"),
                          nargs="+", default=DEFAULT_PROFILES,
                          help="Default: native off and PoS + OpenVL + minimal GAPH (minimal_native)")
    profiles.add_argument("--ablation", dest="profiles", action="store_const", const=ABLATIONS,
                          help="Run adaptive with each of PoS, OpenVL and GAPH removed in turn")
    profiles.add_argument("--gaph-study", dest="profiles", action="store_const",
                          const=("off", "adaptive_no_agp", "adaptive"),
                          help="Native baseline, built-in geometry without AGP, and adaptive with AGP")
    parser.add_argument("--limit", type=int, help="Optional shared HTTP cap. Also sets turns unless --turns is given")
    parser.add_argument("--turns", type=int, help="Decision turns, defaults to --limit or the configured preset")
    parser.add_argument("--seconds", type=int, help="Episode time budget, defaults to the configured preset")
    parser.add_argument("--run", action="store_true", help="Launch the configured simulator and online model")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / strftime("suite_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    rows = plan(args.tasks, args.layouts, args.seed, args.gpu, args.profiles, args.limit, args.seconds, turns=args.turns)
    if args.run:
        run(rows, args.output)
    else:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
