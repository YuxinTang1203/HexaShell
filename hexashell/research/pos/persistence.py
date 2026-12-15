"""Consecutive unresolved checks, even when the executor alternates tools."""


class PendingCheck:
    def __init__(self):
        self.scope = None
        self.first = self.last = None

    def observe(self, pos, intervention):
        route = intervention or {}
        step = route.get("next") or {}
        focus = route.get("focus") or {}
        if (
            step.get("mode") not in ("verify", "observe")
            or not step.get("reason")
            or not focus.get("instance_id")
            or pos.approved
        ):
            self.scope = None
            return
        gap = pos.belief.get("active_gap") or {}
        scope = (
            step["mode"],
            step["reason"],
            focus["instance_id"],
            focus.get("reference"),
            focus.get("arm"),
            focus.get("operation"),
            pos.local_progress.focus,
            gap.get("type"),
            gap.get("id"),
        )
        attempt = route.get("attempt") or {}
        progress = attempt.get("progress") or {}
        if (
            self.scope != scope
            or self.last not in (pos.sequence - 1, pos.sequence)
            or progress.get("goal")
            or progress.get("info")
            or (pos.reasoning.audit or {}).get("sequence") == pos.sequence
        ):
            self.first = pos.sequence
        self.scope = scope
        self.last = pos.sequence

    def context(self, pos):
        if not self.scope or self.last != pos.sequence or self.last - self.first < 2 or pos.approved:
            return {}
        _, reason, instance, ref, arm, *_ = self.scope
        return dict(
            reason=reason,
            instance_id=instance,
            reference_id=ref,
            arm=arm,
            since=self.first,
            consecutive=self.last - self.first + 1,
            advice="The same check persists across turns. Decide what current evidence already answers. "
            "If unresolved, identify one discriminating observation. If resolved, state why and address "
            "the remaining requirements within the reply budget. Keep all execution checks in force.",
        )
