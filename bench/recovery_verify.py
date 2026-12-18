"""Replay saved replies with no network access and validate simulation histories."""

import argparse
import json
import tempfile
from pathlib import Path

import recovery_pair


def verify(path):
    saved = json.loads(path.read_text())
    if not saved["live"]:
        raise ValueError("expected a live run")
    with tempfile.TemporaryDirectory() as tmp:
        result = recovery_pair.trial(saved["layout"], saved["enabled"], tmp, True, saved=saved)
    for key in ("history", "steps", "common", "success", "damage", "start"):
        if result[key] != saved[key]:
            raise RuntimeError((path, key))
    if [t["note"] for t in result["turns"]] != [t["note"] for t in saved["turns"]]:
        raise RuntimeError((path, "notes"))
    for n, t in enumerate(result["turns"], 1):
        for e in t["grips"]:
            if e.get("goal", 1) <= 0.05 and e.get("holding") is False:
                print(path.name, "full close", n, e, flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for i in range(6):
        pair = [verify(args.folder / f"{i}-{flag}.json") for flag in (0, 1)]
        if pair[0]["common"] != pair[1]["common"]:
            raise RuntimeError(f"input mismatch {i}")
        print(i, "verified", flush=True)
