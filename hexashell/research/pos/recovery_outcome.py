"""Track public feedback after a local warning, never award task credit."""

from __future__ import annotations


def _scope(pos):
    """An executor question is not interchangeable with a newly reviewed gap."""
    local = pos.local_progress
    gap = pos.belief.get("active_gap") or {}
    return (
        local.focus,
        (local.question or {}).get("question"),
        gap.get("type"),
        gap.get("id"),
    )


class RecoveryOutcome:
    """Follow one warning within the same concern. A changed attempt is not recovery."""

    def __init__(self):
        self._pending = None
        self._result = {}
        self._scope = None
        self._sequence = None
        self._revision = None

    def observe(self, pos, attempt, warning, reference=None):
        # Always attribute the result to a prior warning, not to this cell's alert.
        self._result = {}
        scope = (attempt["goal"], attempt.get("instance_id"), reference, _scope(pos))
        if scope != self._scope or self._sequence != pos.sequence - 1 or self._revision != pos.revision:
            self._pending = None
        self._scope, self._sequence, self._revision = scope, pos.sequence, pos.revision
        if self._pending:
            prior = self._pending
            receipt = attempt["outcome"]
            progress = attempt["progress"]
            if warning and (warning["pattern"], warning["basis"]) == (prior["pattern"], prior["basis"]):
                status = "repeated"
            elif progress.get("info") is True:
                # A new reading may be irrelevant or inconclusive.
                status = "information_progress"
            elif attempt.get("retry_changed") is True or progress.get("physical") is True:
                status = "changed_unverified"
            else:
                status = "no_evidence"
            self._result = {
                **prior,
                "sequence": pos.sequence,
                "outcome": receipt,
                "status": status,
            }
            if status == "information_progress" or pos.sequence - prior["warning_sequence"] >= 3:
                self._pending = None
        if warning:
            self._pending = {
                "warning_sequence": pos.sequence,
                "pattern": warning["pattern"],
                "basis": warning["basis"],
                "gap_type": warning["gap_type"],
                "goal": attempt["goal"],
                "instance_id": attempt.get("instance_id"),
            }

    def context(self, pos):
        """Reviews may arrive after observe. Report only the matching sequence."""
        if not self._result or self._sequence != pos.sequence or pos.approved:
            return {}
        result = self._result.copy()
        audit = pos.reasoning.audit
        if (
            audit
            and audit["goal"] == result["goal"]
            and audit["sequence"] == pos.sequence
            and audit["epoch"] == pos.motion_epoch
        ):
            result["status"] = "audited_progress"
        elif _scope(pos) != self._scope[-1] or pos.active != result["goal"]:
            return {}
        return result
