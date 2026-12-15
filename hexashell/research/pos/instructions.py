"""Stable spans of the original instruction, independent of model-generated goals."""

import re

from . import repeated_evidence

# These are review spans, not inferred actions. Keep the coordinator with the
# following span and retain the full instruction for interpreting object lists.
_BOUNDARY = re.compile(
    r"(?<=[。！？；;，,])|(?<=[.!?])\s+|\n+|(?=\b(?:and|then|finally|afterwards)\b|然后|最后|接着|随后|并)",
    re.IGNORECASE,
)
_BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]|（[^（）]*）")
_CONNECTOR = re.compile(r"and|并|并且", re.IGNORECASE)


def spans(task):
    # Mask bracketed coordinates and commas between numbers only for scanning.
    # Slice the original string so coordinates and punctuation stay intact.
    scan = _BRACKETS.sub(lambda m: " " * len(m[0]), task)
    scan = re.sub(r"(?<=\d)[,，](?=\s*[-+]?\d)", " ", scan)
    parts = []
    start = 0
    for end in [m.start() for m in _BOUNDARY.finditer(scan)] + [len(task)]:
        part = task[start:end].strip()
        if not part or _CONNECTOR.fullmatch(part):
            continue
        parts.append(part)
        start = end
    if start < len(task) and parts and task[start:].strip():
        parts[-1] += " " + task[start:].strip()
    if len(parts) < 2:
        return {}
    size = (len(parts) + 11) // 12
    return {f"part-{i // size + 1}": " ".join(parts[i : i + size]) for i in range(0, len(parts), size)}


def schema(parts):
    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["reason", "evidence"],
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["condition", "event", "background"],
                "description": "Defaults to condition. Event is a past action, background is context only.",
            },
            "reason": {"type": "string", "minLength": 1, "maxLength": 240},
            "evidence": {
                "type": "string",
                "minLength": 1,
                "description": "One attached image ID supporting this part, or a delivered receipt for a prior event. Use task for background only.",
            },
        },
    }
    return {
        "type": "object",
        "description": "For satisfied completion account for every original part, including omitted goals.",
        "additionalProperties": False,
        "properties": {key: item for key in parts},
        "required": list(parts),
    }


def check(pos, audit):
    completion = audit.get("completion") or {}
    if not pos.finish_requested or completion.get("status") != "satisfied" or not pos.instruction_parts:
        return
    rows = audit.get("instruction_review", {})
    if set(rows) != set(pos.instruction_parts):
        raise ValueError(
            "Satisfied completion needs instruction_review for every original part, even when omitted from candidate goals."
        )
    delivery = pos.last_evidence_review
    shown = set(delivery["attached_image_ids"])
    receipts = set(delivery["provided_text_ids"])
    current = False
    for key, row in rows.items():
        ref = row["evidence"]
        kind = row.get("kind", "condition")
        if kind == "background":
            if ref != "task":
                raise ValueError(f"{key} is background. Use task as its source.")
            continue
        source = pos.evidence.get(ref, {})
        if ref in shown and source.get("type") == "image" and source.get("current_eligible"):
            if source["motion_epoch"] == pos.motion_epoch and ref in completion["evidence"]:
                if not repeated_evidence.unchanged(pos, [ref]) or repeated_evidence.inspection(pos):
                    current = True
                    continue
            if kind == "event" and source["sequence"] > 0 and source["sha256"] not in pos.initial_views:
                continue
        if (
            kind == "event"
            and ref in receipts
            and source.get("type") == "tool"
            and source.get("current_eligible")
            and source.get("sequence", 0) > 0
        ):
            continue
        raise ValueError(f"{key} requires a delivered source, got {ref!r}")
    if not current:
        raise ValueError("At least one original part must cite a current image used in completion.")


def annotate(pos, request):
    parts = pos.instruction_parts
    if not parts:
        return
    request["payload"]["original_instruction_parts"] = parts.copy()
    request["prompt"] += (
        " Check every original_instruction_parts entry, including requirements missing from the first decomposition. "
        "Preserve unresolved obligations. Context and constraints need not be separate action goals."
    )
    if pos.finish_requested and request["role"] == "pos_sentinel":
        request["prompt"] += (
            " For satisfied completion include top-level instruction_review keyed by every part ID. "
            "Each value is {kind,reason,evidence}. Cite a current attached completion image ID for kind=condition, "
            "a delivered receipt or image ID for kind=event, and 'task' only for kind=background. "
            "At least one part must cite a current completion image. If any required result is unsupported return unknown or violated."
        )
