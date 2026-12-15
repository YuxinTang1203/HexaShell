"""Advisory recurrence of public receipts between independent PoS reviews.

This monitor never assigns a progress label or modifies a belief. The attempt
tracker owns contact attribution. Here a short sequence must also support the
diagnosis for the same question, instance and optional relation reference.
"""

from collections import deque
from copy import deepcopy

_FAILURES = {"empty_grasp", "blocked", "unreachable_or_path", "execution_check", "tool_error"}
_ESCAPE = {
    "static": "A receipt repeated. Check which precondition or observation would change the result.",
    "cycle": "The same sequence recurred. Identify a different exit before repeating it.",
    "drift": "Measurements keep revisiting other instances. Check how they bear on the focus or revise it.",
}
_NEED = {
    "epistemic": "Reuse valid evidence or seek a view that distinguishes the remaining possibilities.",
    "achievement": "Check the intended effect and change the approach if it is still absent.",
}


def _signature(records, attempt, views, focus):
    """Use fresh feedback only. Do not fingerprint code, request IDs or timestamps."""
    outcome = attempt.get("outcome")
    if outcome in _FAILURES:
        if attempt.get("retry_changed") is True:
            return None
        failure = next((str(r["error"])[:200] for r in reversed(records) if r.get("error")), None)
        return ("failure", outcome, attempt.get("arm"), failure)
    if outcome not in ("observed", "moved"):
        return None

    # A measurement before motion in the same cell cannot describe its final state.
    if len(records) > 40:
        # Do not infer repetition from a truncated cell.
        return None
    last = max((i for i, r in enumerate(records) if r.get("stateful")), default=-1)
    measurements = []
    for r in records[last + 1 :]:
        s = r.get("summary") or {}
        if "current_at_measurement" not in s:
            continue
        if r.get("error") or not s["current_at_measurement"] or not s.get("id"):
            return None
        measurements.append(
            (
                s["id"],
                s.get("center_xyz"),
                s.get("on"),
                s.get("warning"),
                s.get("grip_yaw"),
                s.get("size"),
                s.get("views"),
            )
        )
    if measurements:
        unrelated = bool(focus) and all(m[0] not in focus for m in measurements)
        return ("other" if unrelated else "measurement", measurements, views)
    if views:
        return ("view", views)
    if last >= 0:
        # Waiting, settling, grip changes and uncertain arrivals cannot establish a pose cycle.
        r = records[last]
        s = r.get("summary") or {}
        if (
            r["name"] == "goto"
            and s.get("reached") is True
            and s.get("at")
            and s.get("angles")
            and not r.get("error")
        ):
            return ("pose", attempt.get("arm"), s["at"], s["angles"])
        return None
    previews = [
        (r.get("kwargs"), (r.get("summary") or {}).get("reached"))
        for r in records
        if r["name"] == "goto" and (r.get("kwargs") or {}).get("dry_run")
    ]
    if previews:
        return ("preview", previews)
    return None


class LocalHealth:
    """Compare up to two periods of length three. Only expose a current warning."""

    def __init__(self):
        self._window = deque(maxlen=6)
        self.reset()

    def reset(self):
        self._window.clear()
        self._scope = None
        self._warning = {}

    def context(self):
        return deepcopy(self._warning)

    def observe(self, records, *, attempt, sequence, gap=None, views=(), reference=None):
        gap = gap or {}
        target = attempt.get("instance_id")
        scope = (attempt.get("goal"), gap.get("type"), gap.get("id"), target, reference)
        if self._scope != scope or (self._window and self._window[-1][0] != sequence - 1):
            self.reset()
        self._scope = scope
        self._warning = {}
        progress = attempt.get("progress") or {}
        focus = {target, reference} if target is not None else set()
        signature = _signature(records, attempt, views, focus)
        if not signature or progress.get("goal") is True:
            self.reset()
            return
        # A novel measurement can invalidate the whole earlier comparison.
        # Camera-only reads use actual frame hashes so an A-B-A-B cycle is
        # observable even when the first two camera names were both new.
        if progress.get("info") is True and signature[0] != "view":
            self._window.clear()
        self._window.append((sequence, deepcopy(signature)))
        if progress.get("info") is True:
            return
        rows = [sig for _, sig in self._window]
        repeats = 2 if signature[0] == "failure" else 3
        if len(rows) >= repeats and rows[-repeats:] == [signature] * repeats:
            pattern, period, span = "static", 1, repeats
        else:
            period = next((n for n in (2, 3) if len(rows) >= 2 * n and rows[-n:] == rows[-2 * n : -n]), None)
            if period is None:
                return
            pattern, span = "cycle", 2 * period
        if all(row[0] == "other" for row in rows[-span:]):
            pattern = "drift"
        kind = gap.get("type")
        if kind not in _NEED or gap.get("id") in ("a-root", "task-root"):
            # The initial catch-all achievement does not distinguish the two barriers.
            kind = "epistemic" if signature[0] in ("view", "measurement", "other") else "achievement"
        self._warning = {
            "pattern": pattern,
            "period": period,
            "gap_type": kind,
            "active_gap_id": gap.get("id"),
            "goal": attempt.get("goal"),
            "instance_id": target,
            "sequences": [s for s, _ in self._window][-span:],
            "basis": signature[0],
            "advice": _ESCAPE[pattern] + " " + _NEED[kind],
        }
