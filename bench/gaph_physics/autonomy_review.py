"""Read-only decision and physical evidence for the two autonomy trials."""

import json
import math
from pathlib import Path
import argparse


def review(folder):
    data = json.loads((folder / "physics.json").read_text())
    summary, history = data["summary"], data["history"]
    (episode,) = folder.glob("cpu*/events.jsonl")
    events = list(map(json.loads, episode.read_text().splitlines()))
    cells = list(map(json.loads, episode.with_name("cells.jsonl").read_text().splitlines()))
    requests = [e for e in events if e["kind"] == "request"]
    assert len(requests) == summary["requests"] <= summary["cap"]
    assert len(history) == summary["steps"]
    evidence = dict(
        summary=summary,
        responses=[e.get("status") for e in requests],
        corrections=[e for e in events if e["kind"] in ("adaptive_center_plan", "held_center_refined")],
        timeline=[],
    )
    for cell in cells:
        attempts = sum(e["t"] <= cell["t"] for e in requests)
        step = cell["step_after"]
        if cell["error"] and cell["error"].startswith("EpisodeOver:"):
            step = len(history)
        h = history[step - 1] if step else None
        evidence["timeline"].append(
            dict(
                turn=cell["turn"],
                requests=attempts,
                step=step,
                calls=[c["name"] for c in cell["calls"]],
                error_type=cell["error"].split(":")[0] if cell["error"] else None,
                pad_count=len(h["pads"]) if h else None,
                height_change_mm=round(1000 * (h["xyz"][2] - history[0]["xyz"][2]), 2) if h else None,
                xy_error_mm=round(1000 * math.dist(h["xyz"][:2], (0.18, -0.08)), 3) if h else None,
            )
        )
    if summary["live"]:
        evidence["through_request_8"] = next(
            (row for row in reversed(evidence["timeline"]) if row["requests"] <= 8), None
        )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    root = parser.parse_args().dest
    rows = {name: review(root / name) for name in ("blind1", "blind2", "qwen/round1", "qwen/round2")}
    for i in (1, 2):
        local, online = (rows[name]["summary"] for name in (f"blind{i}", f"qwen/round{i}"))
        assert all(local[key] == online[key] for key in ("rgb", "instruction", "bias_m", "profile"))
        assert not local["requests"] and online["live"] and online["requests"] <= 12
    (root / "evidence.json").write_text(json.dumps(rows, indent=2) + "\n")
