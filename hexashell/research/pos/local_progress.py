"""Bounded, episode-local task notes and driver observations. No task predicates.

Only the executor can name an intended requirement. A linked image supports
inspection of a claim, never an automatic change to the reviewed belief.
"""

from copy import deepcopy

from ..execution import dropped_arms, grip_reports

LIMIT = 12
ID = {"type": "string", "minLength": 1, "maxLength": 48}
FIELDS = {
    "center_check": {
        "type": "object",
        "description": "Optional world-frame object center check for a named condition. Use XY or XYZ in metres and the original task tolerance. Advisory only.",
        "properties": {
            "id": ID,
            "instance_id": {"type": "integer", "minimum": 1},
            "target_m": {"type": "array", "minItems": 2, "maxItems": 3, "items": {"type": "number"}},
            "tolerance_m": {"type": "number", "exclusiveMinimum": 0},
        },
        "required": ["id", "instance_id", "target_m", "tolerance_m"],
        "additionalProperties": False,
    },
    "requirements": {
        "type": "array",
        "maxItems": LIMIT,
        "description": "Optional additive checklist from the task. Events happened once. Conditions must still hold.",
        "items": {
            "type": "object",
            "properties": {
                "id": ID,
                "target": {"type": "string", "minLength": 1, "maxLength": 180},
                "kind": {"type": "string", "enum": ["event", "condition"]},
            },
            "required": ["id", "target", "kind"],
            "additionalProperties": False,
        },
    },
    "focus": {**ID, "description": "Local checklist item to address. Does not replace the audited goal."},
    "report": {
        "type": "object",
        "description": "Provisional executor claim about a checklist item, citing a previously delivered current raw image.",
        "properties": {"id": ID, "image": {"type": "string", "maxLength": 80}},
        "required": ["id", "image"],
        "additionalProperties": False,
    },
}


def _text(value, limit):
    return value.strip() if isinstance(value, str) and 0 < len(value.strip()) <= limit else None


class LocalProgress:
    def __init__(self):
        self.items = {}
        self.center_checks = {}
        self.focus = None
        self.question = None
        self.grips = {}
        self.last_change = {}
        self.warnings = []

    def begin(self, pos, raw):
        self.warnings.clear()
        step = raw if isinstance(raw, dict) else {}
        rows = step.get("requirements", [])
        if not isinstance(rows, list) or len(rows) > LIMIT:
            self.warnings.append("invalid_requirements")
            rows = []
        for row in rows:
            row = row if isinstance(row, dict) else {}
            key, target = _text(row.get("id"), 48), _text(row.get("target"), 180)
            kind = row.get("kind")
            if not key or not target or kind not in ("event", "condition"):
                self.warnings.append("invalid_requirement")
            elif key in self.items:
                old = self.items[key]
                if (old["target"], old["kind"]) != (target, kind):
                    self.warnings.append("requirement_id_already_bound")
            elif len(self.items) >= LIMIT:
                self.warnings.append("checklist_full")
            else:
                self.items[key] = {"target": target, "kind": kind, "status": "open"}
        if "center_check" in step:
            check = step["center_check"]
            check = check if isinstance(check, dict) else {}
            key = _text(check.get("id"), 48)
            xyz = check.get("target_m")
            tol = check.get("tolerance_m")
            instance = check.get("instance_id")
            if (
                self.items.get(key, {}).get("kind") != "condition"
                or type(instance) is not int
                or instance <= 0
                or not isinstance(xyz, list)
                or len(xyz) not in (2, 3)
                or not all(type(n) in (int, float) and -1e100 < n < 1e100 for n in [*xyz, tol])
                or tol <= 0
            ):
                self.warnings.append("invalid_center_check")
            else:
                self.center_checks[key] = dict(instance_id=instance, target_m=xyz.copy(), tolerance_m=tol)
        if "focus" in step:
            focus = _text(step["focus"], 48)
            if focus in self.items:
                if self.focus != focus:
                    self.question = None
                    pos.local_health.reset()
                self.focus = focus
            else:
                self.warnings.append("unknown_focus")
        if missing := pos.current_step.get("missing"):
            if self.question and self.question["question"] != missing:
                pos.local_health.reset()
            self.question = {
                "goal": pos.active,
                "focus": self.focus,
                "question": missing,
                "asked_at": pos.sequence + 1,
            }
        if "report" in step:
            report = step["report"] if isinstance(step["report"], dict) else {}
            key, ref = _text(report.get("id"), 48), _text(report.get("image"), 80)
            image = pos.evidence.get(ref, {})
            if (
                key not in self.items
                or image.get("type") != "image"
                or not image.get("current_eligible")
                or ref not in pos.image_bytes
                or image["motion_epoch"] != pos.motion_epoch
                or image["sequence"] < 1
            ):
                self.warnings.append("claim_needs_known_item_and_current_image")
            else:
                self.items[key].update(status="claimed", image=ref, epoch=pos.motion_epoch)
        if self.warnings:
            pos._log("local_metadata_warning", sequence=pos.sequence + 1, issues=sorted(set(self.warnings)))

    def observe(self, pos, records):
        for item in self.items.values():
            if (
                item["status"] == "claimed"
                and item["kind"] == "condition"
                and item["epoch"] != pos.motion_epoch
            ):
                item["status"] = "recheck"
            if item.get("image") and item["image"] not in pos.image_bytes:
                item.pop("image")
                item["status"] = "recheck"
        for record in records:
            if not record.stateful:
                continue
            for side in dropped_arms(record):
                for arm in [side] if side else list(self.grips):
                    self._grip(pos, record, arm, "drop_reported")
            for arm, close, holding in grip_reports(record):
                if not arm or type(holding) is not bool:
                    continue
                if holding:
                    event = "hold_reported"
                elif close:
                    event = "empty_close"
                elif self.grips.get(arm, {}).get("event") == "hold_reported":
                    event = "release_reported"
                else:
                    event = "open_or_empty"
                self._grip(pos, record, arm, event)
        if self.question and pos.active != self.question["goal"]:
            self.question = None

    def _grip(self, pos, record, arm, event):
        self.grips[arm] = {
            "event": event,
            "call": record.index,
            "sequence": pos.sequence,
            "epoch": pos.motion_epoch,
        }

    def update_attempt(self, attempt, sequence):
        # These are evidence and action milestones, not a cumulative task score.
        if self.last_change.get("goal") != attempt["goal"]:
            self.last_change = {"goal": attempt["goal"]}
        for key in ("info", "physical"):
            if attempt["progress"][key]:
                self.last_change[key] = sequence

    def context(self, pos):
        data = {}
        if self.items:
            data["executor_requirements"] = deepcopy(self.items)
            if self.focus:
                data["focus"] = self.focus
        if (
            self.question
            and self.question["focus"] == self.focus
            and self.question["goal"] == pos._default_goal(pos._eligible_goals())
        ):
            data["last_question"] = self.question.copy()
        # Only keep current public references. Coordinates and old scene labels
        # stay in their original handoff, never in a persistent checklist.
        current = [
            {
                "id": row["id"],
                "source": row["evidence_id"],
                "call": row["call"],
                "uncertain": bool(row.get("warning")),
            }
            for row in pos.current_measurements.values()
            if row["motion_epoch"] == pos.motion_epoch and row["evidence_id"] in pos.evidence
        ]
        if current:
            data["recent_measurements"] = sorted(current, key=lambda row: row["call"])[-4:]
        if self.grips:
            data["last_grip_reports"] = deepcopy(self.grips)
        if self.last_change and self.last_change["goal"] == pos._default_goal(pos._eligible_goals()):
            data["last_change"] = self.last_change.copy()
        if self.warnings:
            data["issues"] = sorted(set(self.warnings))
        return data
