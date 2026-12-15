# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""Structural contracts for model responses and optional executor step annotations."""

import copy
import math

PHASES = ["observe", "grasp", "transport", "place", "verify", "recover", "other_action"]
OUTCOMES = ["unknown", "attempted", "observed_complete", "failed", "uncertain"]
STEP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "goal": {
            "type": "string",
            "minLength": 1,
            "maxLength": 160,
            "description": "ID of an audited PoS achievement gap, or task-root for the original task, from eligible_task_goals. Never invent an inspect/measure meta-goal.",
        },
        "phase": {"type": "string", "enum": PHASES},
        "expected": {
            "type": "string",
            "minLength": 1,
            "maxLength": 240,
            "description": "Observable result expected from this code.",
        },
        "missing": {
            "type": ["string", "null"],
            "maxLength": 240,
            "description": "For observation: the specific decision-critical uncertainty and how its answer changes the next action.",
        },
        "change": {
            "type": ["string", "null"],
            "maxLength": 240,
            "description": "After failure/stagnation: the changed hypothesis, arm, pose, path, observation, or justified stochastic retry.",
        },
        "previous_outcome": {
            "type": "string",
            "enum": OUTCOMES,
            "description": "Outcome of the PREVIOUS active subgoal; observed_complete requires fresh outcome image evidence.",
        },
        "evidence_calls": {"type": "array", "maxItems": 8, "items": {"type": "integer"}},
    },
    "required": ["goal", "phase", "expected"],
}


class ProtocolIssues(ValueError):
    """Several actionable schema errors from one unchanged model response."""

    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("; ".join(self.issues))


def _schema_issues(value, schema, path):
    """Validate the small JSON-schema vocabulary emitted below, without coercion.

    This does not verify references, temporal eligibility, or physical claims.
    Keeping the validation local also covers providers that ignore tool schemas.
    """
    expected = schema.get("type")
    types = [expected] if isinstance(expected, str) else expected
    matches = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": type(value) is int or (type(value) is float and math.isfinite(value)),
        "boolean": type(value) is bool,
        "null": value is None,
    }
    if types and not any(matches[kind] for kind in types):
        return [f"{path}: expected {' or '.join(types)}"]
    issues = []
    if "enum" in schema and value not in schema["enum"]:
        issues.append(f"{path}: value is not among the allowed values")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        missing = sorted(set(schema.get("required", [])) - set(value))
        unexpected = sorted(set(value) - set(properties))
        if missing:
            issues.append(f"{path}: missing required fields {missing}")
        if unexpected and schema.get("additionalProperties") is False:
            issues.append(f"{path}: unexpected fields {unexpected}")
        for key in properties:
            if key in value:
                issues.extend(_schema_issues(value[key], properties[key], f"{path}.{key}"))
    elif isinstance(value, list):
        if len(value) > schema.get("maxItems", float("inf")):
            issues.append(f"{path}: {len(value)} items exceeds limit {schema['maxItems']}")
        if schema.get("uniqueItems") and any(item in value[:i] for i, item in enumerate(value)):
            issues.append(f"{path}: duplicate list entry")
        for index, item in enumerate(value):
            issues.extend(_schema_issues(item, schema.get("items", {}), f"{path}[{index}]"))
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or (schema.get("minLength", 0) > 0 and not value.strip()):
            issues.append(f"{path}: expected nonempty text")
        if len(value) > schema.get("maxLength", float("inf")):
            issues.append(f"{path}: text exceeds {schema['maxLength']} characters")
    elif type(value) in (int, float) and not schema.get("minimum", -float("inf")) <= value <= schema.get(
        "maximum", float("inf")
    ):
        issues.append(f"{path}: number outside allowed range")
    return issues


def belief_schema(role, evidence_ids, options):
    """Exact structural contract for submit_harness_state.payload.

    Cross-array totals, referenced entities and freshness remain host checks.
    JSON schema alone cannot certify the truth of an observation or judgment.
    """

    def text(maximum=240):
        return {"type": "string", "minLength": 1, "maxLength": maximum}

    def obj(properties, **extra):
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
            **extra,
        }

    def array(items, maximum=None):
        result = {"type": "array", "items": items}
        if maximum is not None:
            result["maxItems"] = maximum
        return result

    if role == "pos_sentinel":
        # Explanations are audit annotations, not control fields. A valid
        # acceptance must not become a rejection solely because prose is long.
        # The enclosing model request still bounds the total output tokens;
        # preserve the complete returned text in the audit rather than trim it.
        annotation = {
            "type": "string",
            "minLength": 1,
            "description": "Audit explanation; prefer concise text under 240 characters.",
        }
        return obj(
            {
                "accepted": {"type": "boolean"},
                "issues": array(dict(annotation), 64),
                "progress": {"type": ["boolean", "null"]},
                "progress_reason": dict(annotation),
            }
        )
    if role not in {"pos_belief", "pos_repair"}:
        raise ValueError(f"unknown PoS response role: {role}")
    evidence_id = {"type": "string", "enum": list(evidence_ids)}
    evidence = array(evidence_id, 8)
    common = {
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "status": {"type": "string", "enum": ["current", "historical", "uncertain"]},
        "evidence": evidence,
    }
    maximum = options["max_records"]
    entity = obj({"id": text(), "name": text(), "evidence": evidence})
    state = obj({"id": text(), "entity": text(), "property": text(), "value": text(), **common})
    relation = obj({"id": text(), "source": text(), "relation": text(), "target": text(), **common})
    gap = obj(
        {
            "id": text(64),
            "target": {
                "type": "string",
                "minLength": 1,
                "description": "Concise unresolved requirement; preserve its complete meaning.",
            },
            "entities": array(text()),
        }
    )
    active = obj({"type": {"type": "string", "enum": ["epistemic", "achievement"]}, "id": text(64)})
    active["type"] = ["object", "null"]
    return obj(
        {
            "world": obj(
                {
                    "entities": array(entity, maximum),
                    "states": array(state, maximum),
                    "relations": array(relation, maximum),
                },
                description=(
                    "Only physical records. The COMBINED number of entities, "
                    f"states and relations must not exceed {maximum}."
                ),
            ),
            "epistemic": array(gap, options["max_gaps"]),
            "achievement": array(gap, options["max_gaps"]),
            "active_gap": active,
        }
    )


def progress_schema(schema, role, *, final, max_gaps):
    """Extend the independent review with a directive and, when requested, a verdict."""
    if role == "pos_sentinel":
        schema = copy.deepcopy(schema)
        schema["properties"]["directive"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "goal_id": {"type": ["string", "null"], "maxLength": 160},
                "mode": {"type": "string", "enum": ["act", "observe", "recover", "complete", "stuck"]},
                "next_step": {"type": "string", "minLength": 1, "maxLength": 400},
                "decision_critical_missing": {"type": ["string", "null"], "maxLength": 240},
                "why_change": {"type": "string", "minLength": 1, "maxLength": 240},
            },
            "required": ["goal_id", "mode", "next_step", "decision_critical_missing", "why_change"],
        }
        schema["required"].append("directive")
        if final:
            schema["properties"]["completion"] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string", "enum": ["satisfied", "violated", "unknown"]},
                    "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 600},
                },
                "required": ["status", "evidence", "reason"],
            }
            schema["properties"]["completion"]["properties"]["resolved_gaps"] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    kind: {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 64},
                        "maxItems": max_gaps,
                        "uniqueItems": True,
                    }
                    for kind in ("epistemic", "achievement")
                },
                "required": ["epistemic", "achievement"],
                "description": "IDs from candidate gaps explicitly resolved by this final review. Required for satisfied when candidate still has gaps; do not close an unresolved original-task obligation.",
            }
            schema["required"].append("completion")
    return schema
