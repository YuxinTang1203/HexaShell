"""Small public observation history for PoS. No task verdicts or pose propagation."""

import math
import re
from copy import deepcopy
from itertools import combinations

from ..execution import dropped_arms, grip_reports
from .evidence import _PUBLIC_CALL_LIMIT

_MEASURE = {"measure", "openvl_remeasure", "openvl_locate_candidate", "locate_candidate"}
_OBJECTS = 12
_RELATIONS = 24


def _identity(value):
    return type(value) is int and value > 0


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sample(summary):
    center, err = summary.get("center_xyz"), summary.get("err_mm")
    views = summary.get("views") or []
    if (
        summary.get("warning")
        or not isinstance(center, (tuple, list))
        or len(center) != 3
        or not all(map(_number, center))
        or not _number(err)
        or err < 0
        or not isinstance(views, (tuple, list))
        or len({v for v in views if isinstance(v, str) and v}) < 2
    ):
        return None
    return tuple(center), err, summary.get("step")


def _remember(rows, key, row, limit):
    rows.pop(key, None)
    rows[key] = row
    if len(rows) > limit:
        del rows[next(iter(rows))]


def _cross_checks(rows, empty_hands):
    """Compare only simultaneous, visible evidence. Coexistence is not a contradiction."""
    current = [row for row in rows if row["status"] == "current"]
    holds = [row for row in current if row["kind"] == "hold"]
    supports = [row for row in current if row["kind"] == "support"]
    checks = {}

    def note(reason, first, second, *, conflict=False):
        # Retain both source pointers; a fresh measurement or expired receipt
        # automatically removes the check on the next context read.
        row = {
            "id": second["id"],
            "status": "current",
            "provisional": True,
            "epoch": second["epoch"],
            "kind": "conflict" if conflict else "uncertainty",
            "reason": reason,
            "basis": "gripper" if reason == "empty_hand_vs_hold" else second["basis"],
            "source": second["source"],
            "call": second["call"],
            "from_source": first["source"],
            "from_call": first["call"],
        }
        for field in ("arm", "reference_id", "reference"):
            if field in first or field in second:
                row[field] = second.get(field, first.get(field))
                if field in first and first[field] != row[field]:
                    row["other_" + field] = first[field]
        if first.get("id", row["id"]) != row["id"]:
            row["other_id"] = first["id"]
        _remember(checks, (row["id"], reason, row.get("reference_id")), row, 8)

    for hold in holds:
        if empty := empty_hands.get(hold["arm"]):
            note("empty_hand_vs_hold", empty, hold, conflict=True)
        for support in supports:
            if hold["id"] == support["id"] and support.get("consistent", True):
                note("hold_and_support", hold, support)

    for a, b in combinations(holds, 2):
        if a["id"] == b["id"] and a["arm"] != b["arm"]:
            note("two_hand_hold", a, b)
        elif a["arm"] == b["arm"] and a["id"] != b["id"]:
            note("hand_identity", a, b)

    for a, b in combinations(supports, 2):
        if a["id"] != b["id"]:
            continue
        if a.get("reference_id") != b.get("reference_id"):
            if a.get("consistent", True) and b.get("consistent", True):
                note("multiple_supports", a, b)
        elif a["basis"] == "measure" and b.get("consistent") is False:
            note("support_disagreement", a, b, conflict=True)
    return list(checks.values())


class LocalWorld:
    """Keep object measurements distinct from provisional hand links and geometric tests."""

    def __init__(self):
        self.objects = {}
        self.relations = {}
        self.motion = {}
        self.empty_hands = {}

    def _relation(self, source, kind, **info):
        row = dict(source, kind=kind, **info)
        key = (row["id"], kind, row.get("arm"), row.get("reference_id"), row["basis"])
        _remember(self.relations, key, row, _RELATIONS)

    def _measure(self, pos, record, stamp):
        s = record.summary
        identity = s.get("id")
        if not _identity(identity):
            return
        prior, sample = self.objects.get(identity, ({}, None))
        current = pos.current_measurements.get(identity, {})
        eligible = current.get("call") == record.index and current.get("evidence_id") == stamp["source"]
        # A later refresh in this cell owns this instance. Only compare the final
        # sample to the preceding cell, never two fits of one camera snapshot.
        if current.get("call", -1) > record.index:
            return
        status = "current" if eligible else "stale"
        if record.ok and s.get("found") is False:
            status = "missing"
        new = _sample(s) if eligible else None
        label = s.get("label") or ""
        conflict = eligible and label and prior.get("label") and prior["label"] != label
        if eligible and (not new or conflict):
            status = "uncertain"
        for key, relation in list(self.relations.items()):
            basis = relation["basis"]
            if basis not in ("measure", "gaph_query"):
                continue
            # A native "on Thing#N" belongs to the target's measurement.
            # A clear measurement of N preserves that report, but the GAPH
            # comparison must be recomputed whenever either input changes.
            refresh_reference = identity == relation.get("reference_id") and (
                basis == "gaph_query" or status != "current"
            )
            if identity == relation["id"] or refresh_reference:
                del self.relations[key]
        row = dict(stamp, id=identity, status=status, label=label[:80])
        src = dict(stamp, id=identity, basis="measure", provisional=True)
        reason = s.get("warning") or s.get("why_missing") or ""
        if reason:
            row["warning"] = True
        if eligible or status == "missing":
            if re.search(r"occlu|hidden|hide |behind |obscur|only part", reason, re.IGNORECASE):
                self._relation(src, "occluded")
            if conflict or re.search(r"conflict|disagree|inconsistent|ambiguous", reason, re.IGNORECASE):
                self._relation(src, "conflict")
                new = None
                row["status"] = "uncertain"
        on = s.get("on")
        if eligible and on in ("held by left", "held by right"):
            self._relation(src, "hold", arm=on.split()[-1])
            new = None
            row["status"] = "uncertain"
        elif new and not conflict:
            if on == "table":
                self._relation(src, "support", reference="table")
            elif match := re.fullmatch(r"Thing#([1-9]\d*)", on or ""):
                base = int(match[1])
                if base != identity:
                    self._relation(src, "support", reference_id=base)
            if sample and prior["epoch"] < pos.motion_epoch and prior["label"] == label:
                center, err, step = new
                old, old_err, previous_step = sample
                distance = math.dist(center, old) * 1000
                fresh = step is None or previous_step is None or step > previous_step
                if fresh and math.isfinite(distance) and distance > err + old_err:
                    self.motion[identity] = dict(
                        stamp,
                        id=identity,
                        from_epoch=prior["epoch"],
                        from_source=prior["source"],
                        from_call=prior["call"],
                        delta_xyz=[round(b - a, 6) for a, b in zip(old, center)],
                        distance_mm=round(distance, 3),
                        combined_error_mm=err + old_err,
                    )
        _remember(self.objects, identity, (row, new if row["status"] == "current" else None), _OBJECTS)

    def _query(self, record, stamp):
        s = record.summary
        target, base = s.get("instance_id"), s.get("reference_id")
        if not (_identity(target) and _identity(base) and target != base):
            return
        operation = s.get("operation")
        if operation not in ("contain", "place", "stack", "verify_placement"):
            return
        kind = "contain" if operation == "contain" else "support"
        self.relations.pop((target, kind, None, base, "gaph_query"), None)
        consistent = s.get("contained_consistent" if kind == "contain" else "support_consistent")
        if record.ok and s.get("status") == "estimated" and type(consistent) is bool:
            src = dict(stamp, id=target, reference_id=base, basis="gaph_query", provisional=True)
            if type(s.get("placement_consistent")) is bool:
                src["placement_consistent"] = s["placement_consistent"]
            self._relation(src, kind, consistent=consistent)

    def _hands(self, record, stamp):
        drops = dropped_arms(record)
        reports = {
            side: ("hold" if held else "empty" if close else "release")
            for side, close, held in grip_reports(record)
            if side and type(held) is bool
        }
        if None in drops:
            reports.update(left="unknown", right="unknown")
        reports.update(dict.fromkeys((side for side in drops if side), "drop"))
        for arm, kind in reports.items():
            if kind in ("empty", "release", "drop"):
                self.empty_hands[arm] = dict(stamp, arm=arm)
            previous = {}
            for key, row in list(self.relations.items()):
                if row.get("arm") == arm:
                    if row["kind"] == "hold":
                        previous[row["id"]] = row
                    del self.relations[key]
            if kind in ("empty", "unknown"):
                continue
            link = record.summary.get("associations", {}).get(arm)
            identity = link.get("instance_id") if link else None
            origin = {}
            if link is None and kind != "hold" and len(previous) == 1:
                identity, old = next(iter(previous.items()))
                origin = {"from_source": old["source"], "from_call": old["call"]}
            if _identity(identity):
                self._relation(
                    dict(stamp, id=identity),
                    kind,
                    arm=arm,
                    provisional=True,
                    basis=(link or {}).get("basis") or ("prior_hold" if origin else "association"),
                    **origin,
                )

    def observe(self, pos, records):
        self.motion.clear()
        self.objects = {k: v for k, v in self.objects.items() if v[0]["source"] in pos.evidence}
        self.relations = {k: v for k, v in self.relations.items() if v["source"] in pos.evidence}
        source = f"obs-{pos.sequence}"
        last_motion = max((r.index for r in records if r.stateful), default=-1)
        if len(records) > _PUBLIC_CALL_LIMIT and any(r.stateful for r in records[:-_PUBLIC_CALL_LIMIT]):
            self.relations.clear()  # missing public receipts break carry continuity
        for record in records[-_PUBLIC_CALL_LIMIT:]:
            stamp = {"source": source, "call": record.index, "epoch": pos.motion_epoch}
            if record.stateful:
                self.empty_hands.clear()
                self._hands(record, stamp)
            elif record.index > last_motion:
                if record.tool in _MEASURE:
                    self._measure(pos, record, stamp)
                elif record.tool == "gaph_query":
                    self._query(record, stamp)
            if record.index < last_motion:
                for row in self.relations.values():
                    if row["call"] == record.index:
                        row["status"] = "stale"

    def context(self, pos):
        def visible(row):
            return row["source"] in pos.evidence and row.get("from_source", row["source"]) in pos.evidence

        def dated(row):
            status = row.get("status", "current") if row["epoch"] == pos.motion_epoch else "stale"
            return dict(row, status=status)

        objects = [dated(row) for row, _ in self.objects.values() if visible(row)]
        current = {row["id"] for row in objects if row["status"] == "current"}
        relations = [dated(row) for row in self.relations.values() if visible(row)]
        empty = {
            arm: row
            for arm, row in self.empty_hands.items()
            if visible(row) and row["epoch"] == pos.motion_epoch
        }
        checks = _cross_checks(relations, empty)
        return {
            "objects": objects,
            "motion": [
                deepcopy(row)
                for key, row in self.motion.items()
                if key in current
                and row["source"] == f"obs-{pos.sequence}"
                and row["from_source"] in pos.evidence
            ],
            "relations": (relations + checks)[-_RELATIONS:],
        }
