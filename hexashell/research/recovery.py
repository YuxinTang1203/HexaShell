"""Opt-in, descriptive retry advice. Never invoke tools or change routing.

A label is only the next same-arm gripper report following repeated empty
closes. It says nothing about target identity, retention, completion or causal
benefit. Policy files contain counts, never free-form instructions or code.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "hexashell/repeated-empty/v1"
ACTIONS = {
    "observe": "Inspect a fresh view for displacement or occlusion.",
    "measure": "Refresh the target and check its geometry before planning.",
    "compute": "Compare grasp sections on a fresh measurement.",
    "change_pose": "Consider changing the contact point or axis after rechecking clearance.",
}
# Require support across episodes, with lower hold-rate confidence bound above
# the comparison group's upper bound on training data and a separate sign check.
MIN_TRAIN = 12
MIN_HOLDOUT = 4


def _bounds(row):
    n = row["samples"]
    p = row["reported_holds"] / n
    z = 1.96
    center = p + z*z/(2*n)
    radius = z * ((p*(1-p) + z*z/(4*n))/n)**.5
    scale = 1 + z*z/n
    return (center - radius) / scale, (center + radius) / scale


def _supported(row, minimum, runs):
    return row["samples"] >= minimum and row["episodes"] >= runs


def _choose(train, test):
    """Use Wilson bounds as a conservative heuristic, not an independence claim."""
    candidates = []
    for key, row in train.items():
        if not _supported(row, MIN_TRAIN, 3):
            continue
        lo, hi = _bounds(row)
        candidates.append((lo, hi, key))
    if len(candidates) < 2:
        return None, "insufficient_training_support"
    candidates.sort(reverse=True)
    lo, _, key = candidates[0]
    if lo <= max(hi for _, hi, _ in candidates[1:]):
        return None, "unclear_training_difference"
    if key == "other":
        return None, "no_actionable_intervention"
    # Select using training only. Holdout can reject the choice, never tune it.
    if not all(k in test and _supported(test[k], MIN_HOLDOUT, 2) for _, _, k in candidates):
        return None, "insufficient_holdout_support"
    rates = [test[k]["reported_holds"] / test[k]["samples"] for _, _, k in candidates]
    if rates[0] <= max(rates[1:]):
        return None, "holdout_not_consistent"
    return key, "supported"


def _validate(table):
    if not isinstance(table, dict):
        raise ValueError("Expected intervention counts")
    for key, row in table.items():
        if (not isinstance(key, str) or not isinstance(row, dict)
                or any(type(row.get(k)) is not int for k in ("samples", "reported_holds", "episodes"))
                or not (1 <= row["episodes"] <= row["samples"] <= 10**8)
                or not (0 <= row["reported_holds"] <= row["samples"])):
            raise ValueError("Invalid counts")
        parts = key.split("+")
        if key != "other" and (set(parts) - ACTIONS.keys() or parts != sorted(set(parts))):
            raise ValueError("Unknown intervention")


class RecoveryPolicy:
    def __init__(self, train=None, holdout=None, *, reason="disabled"):
        self.key = None
        self.reason = reason
        if train is not None:
            _validate(train)
            _validate(holdout)
            self.key, self.reason = _choose(train, holdout)
        self.enabled = self.key is not None
        if self.enabled:
            self.row = train[self.key]

    def suggest(self, attempt):
        if (not self.enabled or attempt.get("outcome") != "empty_grasp"
                or attempt.get("arm") not in ("left", "right")
                or attempt.get("failures", 0) < 2):
            return None
        advice = " ".join(ACTIONS[k] for k in ACTIONS if k in self.key.split("+"))
        return dict(intervention=self.key, samples=self.row["samples"], reported_holds=self.row["reported_holds"],
                    advice="Historical association only (next grip report). " + advice)


def load_policy(path):
    if not path:
        return RecoveryPolicy()
    try:
        with Path(path).open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError("Oversized policy")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("train"), dict):
            raise ValueError("Invalid schema")
        return RecoveryPolicy(data["train"], data["holdout"])
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return RecoveryPolicy(reason="invalid_or_missing_policy")
