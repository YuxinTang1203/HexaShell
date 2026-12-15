"""Account for changes to previously audited obligations before committing a revision."""

from __future__ import annotations

from .memory import _normal

KINDS = ("achievement", "epistemic")


def change_schema(max_gaps):
    text = {"type": "string", "minLength": 1, "maxLength": 64}
    return {
        "type": "array",
        "maxItems": 2 * max_gaps,
        "description": "Account for removed or changed gaps. Empty successors means resolved.",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "previous", "successors", "evidence", "reason"],
            "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "previous": text,
                "successors": {"type": "array", "items": text, "uniqueItems": True, "maxItems": max_gaps},
                "evidence": {"type": "string", "minLength": 1},
                "reason": {"type": "string", "minLength": 1, "maxLength": 240},
            },
        },
    }


def changed(pos, candidate):
    """Detect omissions and replacement of an obligation under its old ID."""
    changed_gaps = []
    for kind in KINDS:
        new = {gap["id"]: gap for gap in candidate[kind]}
        for old in pos.belief[kind]:
            now = new.get(old["id"])
            if (
                now
                and _normal(now["target"]) == _normal(old["target"])
                and set(old["entities"]).issubset(now["entities"])
            ):
                continue
            # The initial placeholder is the full instruction. Its decomposition
            # is audited against the immutable task, not a claim of achievement.
            if kind == "achievement" and old["id"] == "a-root" and old["target"] == pos.task[:240] and new:
                continue
            changed_gaps.append((kind, old["id"]))
    return changed_gaps


def check(pos, candidate, audit):
    """Require a delivered source and a traceable destination for each displaced gap."""
    pending = set(changed(pos, candidate))
    delivery = pos.last_evidence_review
    shown = delivery["attached_image_ids"]
    delivered = set(shown) | set(delivery["provided_text_ids"])
    for row in audit.get("gap_changes", []):
        kind, previous = row["kind"], row["previous"]
        key = (kind, previous)
        if key not in pending:
            raise ValueError(f"Unexpected or duplicate gap change for {key}")
        successors = row["successors"]
        ids = {g["id"] for g in candidate[kind]}
        if not ids.issuperset(successors):
            raise ValueError(f"Unknown successor for {key}. Use candidate IDs of the same kind.")
        ref = row["evidence"]
        source = pos.evidence.get(ref, {})
        if (
            ref not in delivered
            or not source.get("current_eligible")
            or source.get("motion_epoch") != pos.motion_epoch
        ):
            raise ValueError(f"Gap change for {key} requires delivered current evidence")
        if not successors:
            if previous in ids or pos.finish_requested:
                raise ValueError(f"Keep {key} for explicit final resolution or map it to its successor")
            if kind == "achievement" and ref not in shown:
                raise ValueError(f"Resolving {key} requires a current outcome image")
        pending.remove(key)
    # Preserve the existing single-goal effect contract for active achievements.
    if audit.get("effect") and not pos.finish_requested and pos.effect_review:
        assessed = pos._effect(audit, shown)
        if assessed and assessed["status"] == "satisfied":
            goal = assessed["goal"]
            if not any(g["id"] == goal for g in candidate["achievement"]):
                pending.discard(("achievement", goal))
    if pending:
        raise ValueError(
            f"Previous gaps changed without evidence: {sorted(pending)}. "
            "Restore their IDs, targets and entities or explicitly account for them in gap_changes."
        )
