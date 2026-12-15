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


def grip_reports(record):
    """Yield executed grip results and driver-reported openings during motion."""
    if not record.stateful or record.error or record.kwargs.get("dry_run"):
        return
    if record.tool == "both":
        parts = [(arm, record.summary.get(arm) or {}) for arm in ("left", "right")]
    elif record.tool in ("gripper", "goto"):
        parts = [(record.kwargs.get("arm"), record.summary)]
    else:
        return
    for arm, part in parts:
        if part.get("release_report") is True and record.tool in ("goto", "both"):
            if not (part.get("dry_run") or part.get("blocked") or part.get("dropped") or part.get("refused")):
                yield part.get("arm", arm), False, False
            continue
        if record.tool == "goto":
            continue
        if part.get("refused") or "holding" not in part:
            continue
        # Grip.goal is normalized by the driver. Older traces only contain the input.
        goal = part.get("goal", record.kwargs.get("opening"))
        if isinstance(goal, str):
            goal = {"close": 0, "closed": 0, "shut": 0, "open": 1, "opened": 1}.get(goal.strip().lower())
        if isinstance(goal, (int, float)) and 0 <= goal <= 1:
            yield part.get("arm", arm), goal <= .05, part["holding"]


class ExecutionFeedback:
    """Observe only completed tool calls. No robot or model calls, no action veto."""

    def __init__(self):
        self.failures = deque(maxlen=6)
        self.observations = deque(maxlen=6)
        self.goal = None
        self.signal = None
        self.counts = Counter()
        self.empty = {}
        self.loaded = {}
        self.releases = {}
        self.shown = set()
        self.pending_repeat = None

    def release_checks(self, pos, visible):
        """Keep each release pending until the executor receives a later raw view."""
        self.shown.clear()
        checks = []
        for arm, release in self.releases.items():
            images = []
            for eid, item in reversed(pos.evidence.items()):
                if item["motion_epoch"] != pos.motion_epoch:
                    break
                source = item.get("capture_source", {})
                if (item["type"] == "image" and item["current_eligible"]
                        and source.get("public_call", -1) > release["release_call"]
                        and source.get("picture") in visible and eid in pos.image_bytes):
                    images.append(eid)
                    if len(images) == 4:
                        break
            if images:
                self.shown.add(arm)
            checks.append(dict(release, images=images, phase="inspect_view" if images else "need_view"))
        return checks

    def answered(self):
        # Called on receipt of an executor tool call. Building or retrying a
        # model request does not consume an undelivered reminder.
        for arm in self.shown:
            self.releases.pop(arm, None)
        self.shown.clear()
        self.pending_repeat = None
        self.signal = None

    def _grips(self, pos, records, ref):
        repeat = None
        for r in records:
            if not r.stateful or r.kwargs.get("dry_run"):
                continue
            arm = r.kwargs.get("arm")
            if r.summary.get("dropped") or (r.error or "").startswith("Dropped:"):
                if arm in ("left", "right"):
                    self.loaded.pop(arm, None)
                else:
                    # A failed both/home call may not identify which side slipped.
                    self.loaded.clear()
            if r.tool == "both":
                for side in ("left", "right"):
                    if (r.summary.get(side) or {}).get("dropped"):
                        self.loaded.pop(side, None)
            for arm, closing, holding in grip_reports(r):
                if arm not in ("left", "right"):
                    continue
                prior = self.loaded.pop(arm, None)
                if closing and holding is True:
                    self.loaded[arm] = (ref, r.index)
                    self.empty.pop(arm, None)
                    if repeat and repeat[0] == arm:
                        repeat = None
                    if self.pending_repeat and self.pending_repeat["arm"] == arm:
                        self.pending_repeat = None
                elif closing and holding is False:
                    last = self.empty.get(arm)
                    self.empty[arm] = (pos.sequence, ref, r.index)
                    if last and pos.sequence - last[0] <= 6 and last[2] != r.index:
                        repeat = arm, last[1], last[2], r.index
                elif not closing and holding is False and prior:
                    self.releases[arm] = dict(arm=arm, held_report=prior[0], held_call=prior[1],
                                              release_report=ref, release_call=r.index)
        if repeat:
            arm, previous, first, second = repeat
            signal = self._note("repeated_outcome", 1, [previous, ref],
                f"Two {arm} closes reported no hold. Check the intended instance in a fresh "
                "view, especially for thin material. Compare contact height, centering and "
                "closing direction before retrying. Do not assume successful transport.")
            signal.update(outcome="empty_grasp", arm=arm, calls=[first, second])
            self.pending_repeat = signal
            return signal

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
            if self.goal is None or self.goal[0] != pos.active:
                self.empty.clear()
                self.pending_repeat = None
            self.goal = goal

        ref = f"obs-{pos.sequence}"
        failure = (pos.latest_feedback or {}).get("last_failure") or {}
        moved = any(r.stateful for r in records)
        if moved or failure:
            self.observations.clear()
        if self._grips(pos, records, ref):
            self.failures.clear()
            return self.signal
        if failure:
            index = failure.get("call")
            call = next((r for r in records if r.index == index), None)
            if call is None or call.kwargs.get("dry_run"):
                return None
            kind = failure["type"]
            if kind == "empty_grasp":
                self.failures.clear()
                return None
            signature = (kind, call.tool, call.kwargs)
            if kind == "unreachable_or_path" and call.tool == "goto":
                # A changed target is not a successful move. Compare outcomes,
                # without claiming the rejected poses or causes were identical.
                signature = (kind, call.tool, call.kwargs.get("arm"))
            self.failures.append((_key(signature), ref))
            cycle = _period(self.failures, minimum_repeats=2)
            if cycle:
                advice = {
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
            if r.tool in ("measure", "openvl_remeasure", "openvl_locate_candidate"):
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
