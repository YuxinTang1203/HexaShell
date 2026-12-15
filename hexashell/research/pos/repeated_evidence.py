"""Do not treat a replay of the starting pixels as proof of a physical change."""

import re

# A narrow exception for an explicit request to inspect an existing state.
_INSPECTION = re.compile(
    r"^(?:(?:please\s+)?(?:check|inspect|observe|identify|describe|verify|report|count)\b|请?(?:确认|查看|观察|检查|描述|识别|判断|核实))",
    re.I,
)


def initial_views(pos):
    return frozenset(
        r["sha256"] for r in pos.evidence.values() if r["type"] == "image" and r.get("current_eligible")
    )


def unchanged(pos, refs):
    return [
        ref
        for ref in refs
        if isinstance(ref, str)
        and (row := pos.evidence.get(ref))
        and row.get("type") == "image"
        and row.get("current_eligible")
        and row["motion_epoch"] == pos.motion_epoch
        and row["sha256"] in pos.initial_views
    ]


def inspection(pos):
    parts = pos.instruction_parts.values() if pos.instruction_parts else [pos.task]
    return all(
        _INSPECTION.match(re.sub(r"^(?:and\s+|then\s+|然后|再|并且|并)", "", part.strip(), flags=re.I))
        for part in parts
    )


def check(pos, audit):
    completion = audit.get("completion") or {}
    if not pos.finish_requested or completion.get("status") != "satisfied" or not pos.initial_views:
        return
    shown = set(pos.last_evidence_review["attached_image_ids"])
    current = [
        ref
        for ref in completion.get("evidence", [])
        if ref in shown
        and (row := pos.evidence.get(ref))
        and row.get("type") == "image"
        and row.get("current_eligible")
        and row["motion_epoch"] == pos.motion_epoch
    ]
    if not current or len(unchanged(pos, current)) != len(current):
        return
    if inspection(pos) and audit.get("unchanged_explanation", "").strip():
        return
    raise ValueError(
        "Initial pixels alone cannot establish physical change. Cite a different current outcome image or return unknown."
    )


def annotate(pos, request, shown):
    if pos.finish_requested and request["role"] == "pos_sentinel" and (same := unchanged(pos, shown)):
        request["payload"]["identical_to_initial_view"] = same
        request["prompt"] += (
            " The listed images exactly match starting pixels. For this inspection-only request, explain "
            "why unchanged pixels suffice in unchanged_explanation if relying solely on them."
            if inspection(pos)
            else " The listed images exactly match starting pixels. They alone cannot establish completion. "
            "Cite a different current outcome image or return unknown. An explanation cannot substitute for evidence."
        )
