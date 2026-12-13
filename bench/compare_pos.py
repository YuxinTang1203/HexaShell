"""Compare two matched sets of HexaShell PoS runs. No simulator or network needed.

Example: python bench/compare_pos.py results/paired_v2 results/pos_v3/adaptive --csv report.csv
Only runs with PoS enabled are included. Extra/duplicate cases fail closed.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path


def load_runs(root):
    runs = {}
    for path in sorted(root.glob("*/result.json")):
        result = json.loads(path.read_text())
        if "pos" not in result.get("research", {}).get("modules", []):
            continue
        key = (result["task"], result["seed"], result["layout"])
        if key in runs:
            raise ValueError(f"Duplicate case {key} in {root}")
        verdict = result.get("verdict") or {}
        if (
            result["settings"]["script"]
            or result["errors"]
            or verdict.get("success") != result["success"]
            or (verdict.get("task_name"), verdict.get("eval_seed"), verdict.get("layout")) != key
        ):
            raise ValueError(f"Invalid evaluation: {path}")
        runs[key] = path.parent, result
    return runs


def metrics(folder, result):
    research = result["research"]
    usage = research["maintenance_tokens"]
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    contexts = [e for e in events if e["kind"] == "research_context"]
    requests = [e for e in events if e["kind"] == "request"]
    schedules = [e for e in events if e["kind"] == "pos_schedule" and e["admitted"]]
    commits = sum(e["kind"] == "committed" for e in events)
    if (
        not contexts
        or len(requests) != research["http_attempts"]
        or commits != research["pos"]["revision"]
        or len(schedules) != research["maintenance_rounds"]
    ):
        raise ValueError(f"Inconsistent records in {folder}")
    links = [e for e in events if e["kind"] == "openvl_measurement_linked"]
    # Count recorded usage, not whether the executor adopted a recommendation.
    return {
        "measurements": sum(e["kind"] == "measure" for e in events),
        "measurement_links": len(links),
        "refresh_links": sum(e["selection"] == "remeasure" for e in links),
        "fast_calls": sum(e["kind"] == "minimal_fast" for e in events),
        "agp_opened": sum(e["kind"] == "minimal_agp" for e in events),
        "execution_patterns": sum(e["kind"] == "execution_pattern" for e in events),
        "pos_directives": sum(e["kind"] == "progress_directive" for e in events),
        "score": int(result["success"]) * 100,
        "steps": result["step"],
        "requests": len(requests),
        "turns": result["turns"],
        "seconds": result["seconds"],
        "tokens": result["tokens"]["prompt"] + result["tokens"]["completion"],
        "cached": result["tokens"]["cached"],
        "pos_calls": research["maintenance_calls"],
        "pos_seconds": research["maintenance_seconds"],
        "pos_tokens": usage["prompt"] + usage["completion"],
        "pos_cached": usage["cached"],
        "pos_commits": commits,
        "pos_rounds": len(schedules),
        "pos_errors": sum(e["kind"] == "pos_gateway_error" for e in events),
        "pos_malformed": sum(e["kind"] == "pos_response" and not e["valid_envelope"] for e in events),
        "pos_first_context_s": contexts[0]["t"],
        "pos_context_chars": round(statistics.mean(len(e["context"]) for e in contexts)),
    }


def configuration(folder, result):
    settings = {k: v for k, v in result["settings"].items() if k != "pos_adaptive"}
    with (folder / "states.jsonl").open() as stream:
        start = json.loads(next(stream))
    return settings, result["card"], result["instruction"], result["step_limit"], start


def compare(before, after):
    old, new = load_runs(before), load_runs(after)
    if not old or old.keys() != new.keys():
        raise ValueError(f"Expected matched, nonempty sets. Unpaired: {old.keys() ^ new.keys()}")
    rows = []
    for key in sorted(old):
        if configuration(*old[key]) != configuration(*new[key]):
            raise ValueError(f"Settings or initial robot state differ for {key}")
        for label, (folder, result) in (("before", old[key]), ("after", new[key])):
            rows.append(
                {
                    "task": key[0],
                    "seed": key[1],
                    "layout": key[2],
                    "version": label,
                    "adaptive": result["settings"].get("pos_adaptive", False),
                    "end": result["end"],
                    "folder": folder.name,
                    **metrics(folder, result),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = compare(args.before, args.after)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for version in ("before", "after"):
        group = [row for row in rows if row["version"] == version]
        means = {
            k: round(statistics.mean(r[k] for r in group), 3)
            for k, value in group[0].items()
            if type(value) in (int, float) and k not in ("seed", "layout")
        }
        print(version, len(group), "episodes", json.dumps(means))


if __name__ == "__main__":
    main()
