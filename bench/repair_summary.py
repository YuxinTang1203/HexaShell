"""Build a decision-level CSV from completed trials without querying the model."""

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "repair-study-v1"


def summarize(path):
    data = json.loads(path.read_text())
    case, rep, group = path.stem.split("-")
    row = data["turns"][1]
    calls = data["calls"][1]
    closes = [c for c in calls if c.get("goal", 1) <= 0.05]
    prior = next(c for c in data["calls"][0] if c.get("goal", 1) <= 0.05)
    err = row["error"] or ""
    return {
        "case": case,
        "rep": rep,
        "group": group,
        "initial_holding": prior["holding"],
        "first_close_z": closes[0]["at"][2] if closes else "",
        "closes": len(closes),
        "new_hold": any(c["holding"] is True for c in closes),
        "wait_steps": sum(c["cost"] for c in calls if c["name"] == "wait"),
        "steps": row["step"] - row["step_before"],
        "available": 140 - row["step_before"],
        "error": err.splitlines()[-1][:90] if err else "",
        "success": data["success"],
        "damage": data["damage"],
        "prompt": row["usage"]["prompt_tokens"],
        "completion": row["usage"]["completion_tokens"],
        "code_sha256": hashlib.sha256(row["code"].encode()).hexdigest(),
        "base": data["base"],
        "request": data["request"],
    }


if __name__ == "__main__":
    rows = [summarize(path) for path in sorted(ROOT.glob("*.json"))]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    for case in ("0", "5"):
        subset = [r for r in rows if r["case"] == case]
        assert len({r["base"] for r in subset}) <= 1
        for g in "ABCD":
            assert len({r["request"] for r in subset if r["group"] == g}) <= 1
