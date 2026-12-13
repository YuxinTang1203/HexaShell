"""Bounded advisory feedback from the driver's public tool trace.

These are repeated requests or outcomes, not a judgment of physical progress.
Only the audited task belief can supply verified state transitions.
"""

from collections import Counter, deque
import hashlib
import json


def _key(value):
    data = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.blake2b(data.encode(), digest_size=16).digest()


def _period(history, *, minimum_repeats):
    """Shortest repeated suffix. Return the period and the supporting observations."""
    rows = list(history)
    for width in (1, 2, 3):
        n = minimum_repeats if width == 1 else 2
        tail = rows[-n * width :]
        keys = [key for key, _ in tail]
        if len(tail) == n * width and keys == keys[:width] * n and len(set(keys[:width])) == width:
            return width, [ref for _, ref in tail]
    return None


class ExecutionFeedback:
    """Observe only completed tool calls. No robot or model calls, no action veto."""

    def __init__(self):
        self.failures = deque(maxlen=6)
        self.observations = deque(maxlen=6)
        self.goal = None
        self.signal = None
        self.counts = Counter()

    def _note(self, kind, period, refs, suggestion):
        self.counts[kind] += 1
        self.signal = dict(pattern=kind, period=period, observations=refs, advice=suggestion)
        return self.signal

    def observe(self, pos, records, image_count, tool, args):
        self.signal = None
        goal = (pos.active, _key(pos.belief["active_gap"]))
        if goal != self.goal:
            self.observations.clear()
            self.failures.clear()
            self.goal = goal

        ref = f"obs-{pos.sequence}"
        failure = (pos.latest_feedback or {}).get("last_failure") or {}
        moved = any(r.stateful for r in records)
        if moved or failure:
            self.observations.clear()
        if failure:
            index = failure.get("call")
            call = next((r for r in records if r.index == index), None)
            if call is None or call.kwargs.get("dry_run"):
                return None
            kind = failure["type"]
            # Repeated unsuccessful closures can have different approach poses.
            # Count the outcome per arm, without calling them the same pose.
            signature = (kind, call.tool, call.kwargs)
            if kind == "empty_grasp":
                signature = (kind, call.tool, call.kwargs.get("arm"))
            self.failures.append((_key(signature), ref))
            cycle = _period(self.failures, minimum_repeats=2)
            if cycle:
                advice = {
                    "empty_grasp": "Repeated empty closes. Check the contact region and jaw direction "
                    "against a fresh measurement before retrying. Change the approach.",
                    "dropped": "Re-establish target location and contact before transport. Review the "
                    "actual grip and path at the loss, not just the planned endpoint.",
                    "unreachable_or_path": "Compare the driver's reachable alternatives. Check a changed "
                    "pose, orientation or path before executing again.",
                }.get(kind, "Compare the actual errors. Change a failed precondition before retrying.")
                return self._note("failure_cycle" if cycle[0] > 1 else "repeated_outcome", *cycle, advice)
            return None

        if moved:
            self.failures.clear()
            return None

        # Reuse the registered image digests. Never label a new view as a repeat
        # just because the method name matches. A missing digest is inconclusive.
        pixels = [pos.evidence.get(f"{ref}-image-{i}", {}).get("sha256") for i in range(image_count)]
        if not all(pixels):
            self.observations.clear()
            return None
        probes = []
        for r in records:
            if r.kwargs.get("dry_run"):
                self.observations.clear()
                return None
            if r.tool in ("measure", "openvl_locate_candidate"):
                # Require matching input, instance and observable output.
                summary = {k: v for k, v in r.summary.items() if k not in ("seq", "step")}
                probes.append((r.tool, r.kwargs, summary))
            elif r.tool in ("look", "find") and pixels:
                probes.append((r.tool, r.kwargs))
            elif r.tool != "state":
                self.observations.clear()
                return None
        if not pixels and not probes:
            self.observations.clear()
            return None
        if tool != "python":
            probes.append((tool, args))
        self.observations.append((_key((pos.motion_epoch, probes, pixels)), ref))
        cycle = _period(self.observations, minimum_repeats=3)
        if cycle:
            return self._note(
                "observation_cycle",
                *cycle,
                "Repeated matching public observations. Reuse them if sufficient. Otherwise name the "
                "missing fact and change the view, measurement or geometric test that can resolve it.",
            )
        return None
