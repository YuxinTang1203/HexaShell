# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""PoS belief maintenance, consistency audit, and trapping recovery for Python cells.

Independent algorithmic adaptation of https://arxiv.org/abs/2610.01415 and
https://github.com/luoyu100/PoS. Model calls are provided by the enclosing runtime;
this module neither owns a robot loop nor reads an evaluator or simulator state.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import OrderedDict, deque

from . import protocol, review
from .protocol import ProtocolIssues, _schema_issues
from .review import (
    BELIEF_PROMPT,
    PUBLIC_API_SEMANTICS,
    REFERENCE_TEXT_BUDGET,
    REFERENCE_TEXT_PER_ITEM,
    SENTINEL_PROMPT,
)

__all__ = [
    "BELIEF_PROMPT",
    "DEFAULTS",
    "PUBLIC_API_SEMANTICS",
    "REFERENCE_TEXT_BUDGET",
    "REFERENCE_TEXT_PER_ITEM",
    "SENTINEL_PROMPT",
    "BeliefMemory",
    "ProtocolIssues",
    "trapping_health",
    "validate_options",
]

DEFAULTS = {
    "health_window": 4,
    "max_cycle_length": 3,
    "health_threshold": 0.25,
    "cycle_threshold": 0.75,
    "recurrence_epsilon": 0.05,
    "max_records": 24,
    "max_gaps": 12,
    "max_evidence": 64,
    "max_images": 4,
    "repair_attempts": 1,
}


def validate_options(config):
    if set(config) - {"kind", *DEFAULTS}:
        raise ValueError("unknown pos option")
    for key in (
        "health_window",
        "max_cycle_length",
        "max_records",
        "max_gaps",
        "max_evidence",
        "max_images",
        "repair_attempts",
    ):
        value = config.get(key, DEFAULTS[key])
        minimum = 0 if key == "repair_attempts" else 1
        maximum = 1 if key == "repair_attempts" else 256
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"pos {key} must be an integer in {minimum}..{maximum}")
    window = config.get("health_window", DEFAULTS["health_window"])
    cycle = config.get("max_cycle_length", DEFAULTS["max_cycle_length"])
    if not 1 <= cycle < window:
        raise ValueError("pos requires 1 <= max_cycle_length < health_window")
    for key in ("health_threshold", "cycle_threshold", "recurrence_epsilon"):
        value = config.get(key, DEFAULTS[key])
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"pos {key} must be a finite number in [0,1]")


def _text(value, maximum=240):
    if not isinstance(value, str) or not value.strip() or (maximum is not None and len(value) > maximum):
        raise ValueError(f"expected nonempty text of at most {maximum} characters")
    return value.strip()


def _normal(value):
    return " ".join(str(value).casefold().split())


def _same_gap(left, right):
    if _normal(left) == _normal(right):
        return True
    stop = {"a", "an", "the", "to", "of", "is", "and"}
    a = set(re.findall(r"\w+", _normal(left))) - stop
    b = set(re.findall(r"\w+", _normal(right))) - stop
    return min(len(a), len(b)) >= 2 and len(a & b) / len(a | b) >= 0.8


def _signature(row):
    # Robot trapping concerns physical content. Confidence/freshness updates alone
    # are not physical motion; the Sentinel separately scores epistemic progress.
    bookkeeping = {"evidence", "confidence", "status"}
    return json.dumps({k: v for k, v in row.items() if k not in bookkeeping}, sort_keys=True)


def _bounded_public(value, limit=600):
    """Bound individual fields, preserving typed failures beside verbose stdout."""
    verdicts = {
        "reward",
        "score",
        "success",
        "eval_success",
        "environment_success",
        "task_success",
        "episode_done",
        "terminated",
        "truncated",
        "done",
    }
    if isinstance(value, dict):
        return {str(key): _bounded_public(item, limit) for key, item in value.items() if key not in verdicts}
    if isinstance(value, (list, tuple)):
        return [_bounded_public(item, limit) for item in value[:40]]
    if isinstance(value, str) and len(value) > limit:
        half = limit // 2
        return value[:half] + " [field truncated] " + value[-half:]
    return value


def _world_distance(left, right):
    distances = []
    for kind in ("entities", "states", "relations"):
        a, b = ({_signature(r) for r in world[kind]} for world in (left, right))
        distances.append(1 - len(a & b) / len(a | b) if a or b else 0.0)
    return sum(distances) / len(distances)


def _project(world, entities):
    if not entities:
        return world
    return {
        "entities": [r for r in world["entities"] if r["id"] in entities],
        "states": [r for r in world["states"] if r["entity"] in entities],
        "relations": [r for r in world["relations"] if r["source"] in entities or r["target"] in entities],
    }


def trapping_health(transitions, belief, options):
    """Windowed persistence/stagnation/recurrence; unscored transitions excluded."""
    window = [t for t in transitions if type(t.get("progress")) is bool]
    count = options["health_window"]
    if len(window) < count:
        return {"window_ready": False, "verified_transitions": len(window)}
    window = window[-count:]
    persistence, persistent = {}, {}
    for kind in ("epistemic", "achievement"):
        sets = [{g["id"] for g in t["belief"][kind]} for t in window]
        common = set.intersection(*sets)
        persistent[kind] = sorted(common)
        persistence[kind] = len(common) / len(sets[0]) if sets[0] else 0.0
    active = belief.get("active_gap")
    gap = next((g for g in belief[active["type"]] if g["id"] == active["id"]), {}) if active else {}
    worlds = [t["belief"]["world"] for t in window]
    projected = [_project(w, set(gap.get("entities", []))) for w in worlds]
    epsilon = options["recurrence_epsilon"]
    recurrence, period = -1.0, None
    for lag in range(1, options["max_cycle_length"] + 1):
        score = sum(
            _world_distance(projected[i], projected[i - lag]) <= epsilon for i in range(lag, count)
        ) / (count - lag)
        if score > recurrence:
            recurrence, period = score, lag
    stagnation = 1 - sum(t["progress"] for t in window) / count
    health = 1 - max(persistence.values()) * max(stagnation, recurrence)
    result = {
        "window_ready": True,
        "persistence": persistence,
        "persistent_gaps": persistent,
        "stagnation": stagnation,
        "recurrence": recurrence,
        "period": period,
        "health": health,
        "trapped": health <= options["health_threshold"],
        "pattern": None,
        "gap_type": None,
    }
    if not result["trapped"]:
        return result
    if _world_distance(worlds[-1], worlds[-2]) <= epsilon:
        result["pattern"] = "static"
    elif recurrence >= options["cycle_threshold"] and period > 1:
        result["pattern"] = "cycle"
    elif _world_distance(projected[-1], projected[-2]) <= epsilon:
        result["pattern"] = "drift"
    candidates = [k for k in ("epistemic", "achievement") if belief[k]]
    if candidates:
        result["gap_type"] = max(candidates, key=lambda k: persistence[k])
    return result


class BeliefMemory:
    """Per-episode evidence registry, belief transaction and trapping monitor."""

    adaptive = False

    def __init__(self, task, initial_images, log, options):
        config = options or {}
        validate_options(config)
        self.task, self.log = str(task), log
        self.options = {k: config.get(k, v) for k, v in DEFAULTS.items()}
        self.evidence, self.image_bytes = OrderedDict(), {}
        self.pending, self.sequence, self.motion_epoch = [], 0, 0
        self.last_actions = []
        self.revision, self.maintainer_calls = 0, 0
        self.belief = {
            "world": {"entities": [], "states": [], "relations": []},
            "epistemic": [],
            "achievement": [{"id": "a-root", "target": self.task[:240], "entities": []}],
            "active_gap": {"type": "achievement", "id": "a-root"},
        }
        self.transitions = deque(maxlen=max(32, self.options["health_window"] * 2))
        self.health, self.recovery = {"window_ready": False}, None
        self.last_evidence_review = None
        self.last_status = "uninitialized"

        images = [(label, data, {"current_at_delivery": True}) for label, data in initial_images.items()]
        self._observe("initial", {}, [], images)

    def prompt(self):
        return """
# PoS: explicit current belief and trapping-aware recovery
Before decisions the harness maintains a task-conditioned belief and independently
audits it using public evidence. Read the latest POS_CONTEXT, its active gap and
recovery constraint. Distinguish missing observations from unfinished actions.
Beliefs, confidence values and auditor approvals are fallible model judgments,
never official task verdicts. Check uncertain states against current observations.
Use the normal Python tool and persistent variables; multiple related actions can
share a cell when their dependencies are checked. Recovery is advisory and does
not execute retries. Belief maintenance shares your time and request budget.
"""

    def maintenance_requirements(self):
        """A belief is useful only after its required independent audit completes."""
        return {
            "min_calls": 2,
            "role_followup_calls": {"pos_belief": 1, "pos_repair": 1, "pos_sentinel": 0},
        }

    def response_schema(self, role):
        return protocol.belief_schema(role, self.evidence, self.options)

    def _protocol_issues(self, value, role):
        if isinstance(value, dict) and "invalid_state_report" in value:
            return ["Malformed submit_harness_state envelope: " + str(value["invalid_state_report"])[:240]]
        issues = _schema_issues(value, self.response_schema(role), "payload")
        if role != "pos_sentinel" and isinstance(value, dict):
            world = value.get("world")
            if isinstance(world, dict):
                count = sum(
                    len(world[key])
                    for key in ("entities", "states", "relations")
                    if isinstance(world.get(key), list)
                )
                maximum = self.options["max_records"]
                if count > maximum:
                    issues.append(
                        f"payload.world: entities + states + relations total {count} "
                        f"exceeds max_records={maximum}"
                    )
        # Keep a malformed response from flooding a repair request with diagnostics.
        if len(issues) > 64:
            issues = issues[:64] + [f"{len(issues) - 64} additional protocol issues omitted"]
        return issues

    def _log(self, event, **data):
        self.log({"kind": event, "sequence": self.sequence, "revision": self.revision, **data})

    def _observe(self, name, public, records, images):
        eid = f"obs-{self.sequence}"
        body = json.dumps(
            {
                "tool": name,
                "actions": _bounded_public(records),
                "result": _bounded_public(public, 2000),
            },
            ensure_ascii=False,
            default=str,
        )
        entry = {
            "id": eid,
            "sequence": self.sequence,
            "motion_epoch": self.motion_epoch,
            "type": "tool",
            "text": body,
            "current_eligible": bool(records),
        }
        self.evidence[eid] = entry
        self.pending.append(eid)

        for index, (label, data, source) in enumerate(images[: self.options["max_images"]]):
            ref = f"{eid}-image-{index}"
            # Source is supplied by the host, never by executor-written code.
            # A crop or historical image cannot be upgraded by re-delivery.
            flags = [source[k] for k in ("current_at_delivery", "current_camera_pixels") if k in source]
            fresh = bool(flags) and all(flag is True for flag in flags) and not source.get("pictures_behind")
            self.evidence[ref] = {
                "id": ref,
                "sequence": self.sequence,
                "motion_epoch": self.motion_epoch,
                "type": "image",
                "label": str(label),
                "sha256": hashlib.sha256(data).hexdigest(),
                "current_eligible": fresh,
                "capture_source": copy.deepcopy(source),
                "timing": "original camera pixels at delivery"
                if fresh
                else "derived, old or unbound pixels, retain capture time",
            }
            self.image_bytes[ref] = data
            self.pending.append(ref)
            # HexaShell already persists these pixels. The digest joins a PoS
            # reference to the recorded picture without a second image archive.
            self._log("pos_image", **self.evidence[ref])
        while len(self.evidence) > self.options["max_evidence"]:
            removed, _ = self.evidence.popitem(last=False)
            self.image_bytes.pop(removed, None)
            for kind in self.belief["world"]:
                for row in self.belief["world"][kind]:
                    if removed in row.get("evidence", []):
                        row["evidence"].remove(removed)
                        if kind != "entities":
                            row["status"] = "uncertain"
        self.pending = [ref for ref in self.pending if ref in self.evidence]

    def _refs(self, raw, *, current=False):
        if not isinstance(raw, list) or len(raw) > 8 or any(not isinstance(r, str) for r in raw):
            raise ValueError("evidence must be a list of at most 8 registered IDs")
        if any(ref not in self.evidence for ref in raw):
            raise ValueError("unknown or retired evidence reference")
        if current and not any(
            self.evidence[r]["motion_epoch"] == self.motion_epoch
            and self.evidence[r].get("current_eligible", False)
            and (self.evidence[r]["type"] != "image" or self.evidence[r].get("inspected", False))
            for r in raw
        ):
            raise ValueError(
                "status=current lacks temporally eligible physical evidence; "
                "remove a nonphysical goal/meta-state into gaps, or set status=uncertain"
            )
        return list(dict.fromkeys(raw))

    def _validate(self, value):
        issues = self._protocol_issues(value, "pos_belief")
        if issues:
            raise ProtocolIssues(issues)
        if not isinstance(value, dict) or set(value) != set(self.belief):
            raise ValueError("belief requires world, epistemic, achievement, active_gap")
        value = copy.deepcopy(value)
        world = value["world"]
        if not isinstance(world, dict) or set(world) != {"entities", "states", "relations"}:
            raise ValueError("world requires entities, states, relations")
        if any(not isinstance(rows, list) for rows in world.values()):
            raise ValueError("world record groups must be lists")
        if sum(map(len, world.values())) > self.options["max_records"]:
            raise ValueError("too many belief records")
        ids, entity_ids, properties = set(), set(), set()
        evidence_errors = []
        for kind in ("entities", "states", "relations"):
            for row in world[kind]:
                record_path = f"world.{kind}[id={row.get('id')!r}]" if isinstance(row, dict) else kind
                fields = (
                    {"id", "name", "evidence"}
                    if kind == "entities"
                    else (
                        {"id", "entity", "property", "value", "confidence", "status", "evidence"}
                        if kind == "states"
                        else {
                            "id",
                            "source",
                            "relation",
                            "target",
                            "confidence",
                            "status",
                            "evidence",
                        }
                    )
                )
                if not isinstance(row, dict) or set(row) != fields:
                    raise ValueError(f"{record_path}: invalid record fields")
                for key in fields - {"evidence", "confidence"}:
                    row[key] = _text(row[key])
                if row["id"] in ids:
                    raise ValueError(f"{record_path}: duplicate world record ID")
                ids.add(row["id"])
                if kind == "entities":
                    entity_ids.add(row["id"])
                    try:
                        row["evidence"] = self._refs(row["evidence"])
                    except ValueError as exc:
                        evidence_errors.append(f"{record_path}.evidence: {exc}")
                    continue
                confidence = row["confidence"]
                if (
                    type(confidence) not in (int, float)
                    or not math.isfinite(confidence)
                    or not 0 <= confidence <= 1
                ):
                    raise ValueError(f"{record_path}: confidence must be finite and within [0,1]")
                if row["status"] not in {"current", "historical", "uncertain"}:
                    raise ValueError(f"{record_path}: state status must be current, historical or uncertain")
                if kind == "states":
                    if row["entity"] not in entity_ids:
                        raise ValueError(f"{record_path}: unknown state entity")
                    key = (row["entity"], _normal(row["property"]))
                    if key in properties:
                        raise ValueError(f"{record_path}: duplicate/contradictory state property")
                    properties.add(key)
                elif row["source"] not in entity_ids or row["target"] not in entity_ids:
                    raise ValueError(f"{record_path}: unknown relation endpoint")
                try:
                    row["evidence"] = self._refs(row["evidence"], current=row["status"] == "current")
                    if row["status"] == "historical" and not any(
                        (
                            self.evidence[r].get("current_eligible")
                            or self.evidence[r].get("historical_eligible")
                        )
                        and (self.evidence[r]["type"] != "image" or self.evidence[r].get("inspected"))
                        for r in row["evidence"]
                    ):
                        raise ValueError("historical claim needs an observed physical source")
                except ValueError as exc:
                    evidence_errors.append(f"{record_path}.evidence: {exc}")
        if evidence_errors:
            raise ValueError("; ".join(evidence_errors))
        all_gaps = []
        remap = {}
        for kind in ("epistemic", "achievement"):
            rows = value[kind]
            if not isinstance(rows, list) or len(rows) > self.options["max_gaps"]:
                raise ValueError("gap list exceeds limit")
            for row in rows:
                if not isinstance(row, dict) or set(row) != {"id", "target", "entities"}:
                    raise ValueError("gap requires id, target, entities")
                row["id"], row["target"] = _text(row["id"], 64), _text(row["target"], None)
                if not isinstance(row["entities"], list) or any(e not in entity_ids for e in row["entities"]):
                    raise ValueError("unknown gap entity")
                matches = [g for g in self.belief[kind] if _same_gap(g["target"], row["target"])]
                # A long subgoal may resemble the whole task. Never give one
                # child the bootstrap ID when decomposing the root in Adaptive.
                if self.adaptive and kind == "achievement" and len(rows) > 1:
                    matches = [g for g in matches if not (g["id"] == "a-root" and g["target"] == self.task[:240])]
                if len(matches) == 1:
                    remap[(kind, row["id"])] = matches[0]["id"]
                    row["id"] = matches[0]["id"]
                all_gaps.append((kind, row["id"]))
        if len(all_gaps) != len(set(all_gaps)):
            raise ValueError("duplicate gap ID or semantic target")
        active = value["active_gap"]
        if active is not None:
            if not isinstance(active, dict) or set(active) != {"type", "id"}:
                raise ValueError("active_gap requires type and id")
            active["id"] = remap.get((active["type"], active["id"]), active["id"])
            if (active["type"], active["id"]) not in all_gaps:
                raise ValueError("active_gap must identify an unresolved gap")
        previous = self.belief["active_gap"]
        if self.revision and previous and (previous["type"], previous["id"]) in all_gaps:
            value["active_gap"] = copy.deepcopy(previous)
        elif value["active_gap"] is None and all_gaps:
            kind, gid = all_gaps[0]
            value["active_gap"] = {"type": kind, "id": gid}
        return value

    def _recover(self):
        self.recovery = None
        kind = self.health.get("gap_type")
        if not self.health.get("trapped") or not kind:
            return
        gaps = self.belief[kind]
        persistent = self.health["persistent_gaps"][kind]
        choices = [g for g in gaps if g["id"] in persistent] or gaps
        active = self.belief["active_gap"]
        target = next((g for g in choices if active and active == {"type": kind, "id": g["id"]}), choices[0])
        pattern = self.health["pattern"]
        instruction = {
            "static": (
                "Change a relevant precondition or approach before repeating this ineffective transition."
            ),
            "cycle": "Choose an exit from the recurrent states; avoid the same action cycle.",
            "drift": "Focus the next action on the active gap rather than unrelated state.",
        }.get(pattern, "Reconsider the approach using the evidence and unresolved requirement.")
        instruction += (
            " Seek an observation that discriminates the missing information."
            if kind == "epistemic"
            else " Seek an achievable world change toward the requirement."
        )
        self.recovery = {
            "pattern": pattern,
            "gap_type": kind,
            "target": target,
            "instruction": instruction,
            "period": self.health.get("period"),
            "recent_transitions": [
                {"sequence": t["sequence"], "actions": t.get("actions", [])}
                for t in list(self.transitions)[-self.options["max_cycle_length"] :]
            ],
        }

    def context(self):
        return {
            "revision": self.revision,
            "status": self.last_status,
            "belief": copy.deepcopy(self.belief),
            "health": self.health,
            "recovery": self.recovery,
            "evidence_review": self.last_evidence_review,
            "verification": "fallible model beliefs, not official verdicts",
        }

    def _commit(self, candidate, audit):
        """Advance the belief revision and update trapping history only on scored transitions."""
        self.belief = candidate
        self.revision += 1
        self.last_status = "committed"
        progress = audit.get("progress")
        if self.sequence and type(progress) is bool:
            self.transitions.append(
                {
                    "sequence": self.sequence,
                    "progress": progress,
                    "belief": copy.deepcopy(candidate),
                    "actions": copy.deepcopy(self.last_actions),
                }
            )
            self.health = trapping_health(self.transitions, candidate, self.options)
            self._recover()
        self._log("committed", audit=audit, context=self.context())

    def _reference_payload(self, data, pending, shown_ids):
        return review.reference_payload(self, data, pending, shown_ids)

    def _pending_evidence(self, pending):
        return review.pending_evidence(self, pending)

    def before_request(self, model_call):
        return review.run(self, model_call)
