# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.

"""Register cell-local calls, delivered images and feedback as public PoS evidence."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .memory import _bounded_public

if TYPE_CHECKING:
    from .controller import Pos


_PUBLIC_CALL_LIMIT = 40

VISUAL_KEYS = (
    "routed_perception",
    "source",
    "image_contexts",
    "visual_images",
    "visual_geometry_context",
    "binding_ids",
    "candidates",
    "error",
    "automatic_multiview_geometry",
    "measurement_evidence",
)


@dataclass(frozen=True)
class PublicCall:
    index: int
    tool: str
    kwargs: dict
    summary: dict
    error: str | None
    stateful: bool

    @property
    def ok(self):
        return not self.error


def public_calls(records, base):
    """Assign global indices without changing cell-relative image references."""
    trace = []
    for i, r in enumerate(records):
        params = _bounded_public(r.get("kwargs") or {})
        trace.append(
            PublicCall(
                base + i,
                r["name"],
                params,
                _bounded_public(r.get("summary") or {}),
                r.get("error"),
                bool(r.get("stateful")) and not params.get("dry_run", False),
            )
        )
    return trace


def delivered_images(images, records, last_motion):
    """Only successful calls after the last motion can yield a current image."""
    delivered = []
    for label, data, source in images:
        meta = copy.deepcopy(source or {})
        meta.pop("public_call", None)
        call = meta.get("call")
        if call is not None:
            if type(call) is not int or call <= last_motion or call >= len(records) or not records[call].ok:
                meta["current_at_delivery"] = False
            else:
                meta["public_call"] = records[call].index
        delivered.append((label, data, meta))
    return delivered


def public_actions(records):
    return [
        {"index": r.index, "tool": r.tool, "kwargs": r.kwargs, "summary": r.summary, "error": r.error}
        for r in records[-_PUBLIC_CALL_LIMIT:]
    ]


def has_gripper_report(tool, summary):
    """A paired move may include a Grip on just one side, even when the other stops."""
    return tool == "gripper" or (
        tool == "both" and any("holding" in (summary.get(arm) or {}) for arm in ("left", "right"))
    )


def record_reports(pos: Pos, records, last_motion, visual):
    """Expose measurements and actuation in call order without modifying audited world facts."""
    eid = f"obs-{pos.sequence}"
    if last_motion >= 0:
        pos.current_measurements.clear()
    for i, record in enumerate(records):
        if record.tool not in ("measure", "openvl_remeasure", "openvl_locate_candidate", "locate_candidate"):
            continue
        summary = record.summary
        if summary.get("id"):
            # A native Thing remeasurement may have no OpenVL binding.
            pos.measured_at[summary["id"]] = pos.sequence
        eligible = i > last_motion and record.ok and summary.get("found") is True
        links = [
            m for m in visual.get("measurement_evidence", []) if m.get("instance_id") == summary.get("id")
        ]
        if "current_at_measurement" in summary:
            eligible = eligible and summary["current_at_measurement"] is True
        # A successful native lookup cannot refresh an older OpenVL mask.
        if links:
            eligible = eligible and links[-1].get("current_eligible") is True
        pos.latest_measurement = {
            "call": record.index,
            "evidence_id": eid,
            "motion_epoch": pos.motion_epoch,
            "current_eligible": eligible,
            **{
                k: summary[k]
                for k in (
                    "id",
                    "found",
                    "label",
                    "size",
                    "center_xyz",
                    "top",
                    "on",
                    "on_z",
                    "grip_yaw",
                    "step",
                    "err_mm",
                    "warning",
                    "notes",
                )
                if k in summary
            },
        }
        if record.error:
            pos.latest_measurement["error"] = record.error
        # A failed refresh revokes this ID only. Keep the call as well as
        # the observation ID: one Python cell can measure several Things.
        if pos.adaptive and (identity := summary.get("id")):
            if eligible and i >= len(records) - _PUBLIC_CALL_LIMIT:
                pos.current_measurements[identity] = pos.latest_measurement
            else:
                pos.current_measurements.pop(identity, None)
    for outcome in pos.latest_feedback["action_outcomes"]:
        if has_gripper_report(outcome["tool"], outcome["feedback"]):
            pos.last_gripper = {"evidence_id": eid, "motion_epoch": pos.motion_epoch, **outcome}


def record_feedback(pos: Pos, progress):
    """Retain outcomes published by ProgressLite and attach progress to the observation."""
    feedback = {
        k: copy.deepcopy(progress[k])
        for k in (
            "active_subgoal",
            "action_outcomes",
            "last_failure",
            "recovery_guidance",
            "strategy_review_required",
            "no_observed_subgoal_progress_cells",
        )
        if k in progress
    }
    feedback.update(
        sequence=pos.sequence, motion_epoch=pos.motion_epoch, evidence_id="obs-" + str(pos.sequence)
    )
    pos.latest_feedback = feedback
    if feedback.get("action_outcomes"):
        pos.recent_actions.append(
            {
                k: copy.deepcopy(feedback[k])
                for k in ("sequence", "motion_epoch", "evidence_id", "action_outcomes", "last_failure")
            }
        )
    if feedback.get("last_failure"):
        pos.last_failure_sequence = pos.sequence

    entry = pos.evidence.get("obs-" + str(pos.sequence))
    if entry:
        payload = json.loads(entry["text"])
        payload["task_progress"] = {
            k: progress[k] for k in ("active_subgoal", "last_failure", "strategy_review_required", "subgoals")
        }
        if pos.review_feedback:
            payload["component_review_feedback"] = pos.review_feedback
            payload["last_committed_review"] = pos.committed_review_feedback
        entry["text"] = json.dumps(payload, ensure_ascii=False, default=str)


def progress_summary(pos: Pos, progress):
    # Keep the full event in the trace. The detailed handoff is refreshed
    # independently for the next executor request.
    short = {
        key: progress[key]
        for key in (
            "active_subgoal",
            "last_failure",
            "recovery_guidance",
            "strategy_review_required",
            "metadata_warnings",
            "current_outcome_image_calls",
        )
    }
    # Metadata warnings are advisory. Keep the complete event log, but
    # avoid appending the same warning to every tool turn in the history.
    warnings = short["metadata_warnings"]
    short["metadata_warnings"] = [w for w in warnings if w["kind"] not in pos.previous_warnings]
    pos.previous_warnings = {w["kind"] for w in warnings}
    short = {key: value for key, value in short.items() if value}
    return "TASK_PROGRESS\n" + json.dumps(short, ensure_ascii=False, default=str, separators=(",", ":"))


def link_visual_evidence(pos: Pos, visual):
    packet = {k: copy.deepcopy(visual[k]) for k in VISUAL_KEYS if k in visual}
    contexts = []
    for ref in pos.pending:
        item = pos.evidence[ref]
        if item["sequence"] != pos.sequence or item["type"] != "image":
            continue
        source = item["capture_source"]
        if source:
            contexts.append({"pos_evidence_id": ref, "openvl_source": source})
    # A Python error alone is already in action feedback. It must not evict
    # a real measurement from the four-packet visual history.
    if packet.keys() - {"error"} or contexts:
        eid = "obs-" + str(pos.sequence)
        # Keep small semantic links ahead of verbose metadata. Previously
        # only a potentially truncated observation text reached PoS; the
        # root handoff did not carry these visual/source links at all.
        kinds = []
        if packet.get("routed_perception"):
            kinds.append("candidate_or_routing_feedback")
        if packet.get("visual_geometry_context"):
            kinds.append("calibration_with_conditional_projection")
        if contexts:
            kinds.append("delivered_images")
        if packet.get("automatic_multiview_geometry"):
            kinds.append("automatic_calibrated_surface")
        compact = {
            "evidence_id": eid,
            "sequence": pos.sequence,
            "motion_epoch": pos.motion_epoch,
            "delivered_metadata_keys": list(packet),
            "evidence_kinds": kinds,
            "image_links": [
                {
                    "pos_evidence_id": c["pos_evidence_id"],
                    "source": copy.deepcopy(c["openvl_source"]),
                    "eligible_at_delivery": pos.evidence[c["pos_evidence_id"]].get("current_eligible", False),
                }
                for c in contexts
            ],
            "calibration_image_ids": [
                c.get("image_id")
                for c in packet.get("visual_geometry_context", [])
                if isinstance(c, dict) and c.get("image_id")
            ],
            "calibration_ids_are_not_automatically_delivered_pixels": True,
            "automatic_geometry": [
                {
                    k: copy.deepcopy(g[k])
                    for k in (
                        "measurement_id",
                        "status",
                        "reason",
                        "source_step",
                        "views",
                        "accepted_matches",
                        "matcher_inference_calls",
                        "current_eligible",
                        "geometry",
                        "median_conditioning_sigma_m",
                    )
                    if k in g
                }
                for g in packet.get("automatic_multiview_geometry", [])[-8:]
            ],
        }
        if packet.get("measurement_evidence"):
            compact["measurement_evidence"] = copy.deepcopy(packet["measurement_evidence"][-8:])
            kinds.append("measurement_source")
        pos.delivered_visual_packets.append(compact)
        pos._log("fusion_evidence_linked", **compact)
        entry = pos.evidence.get(eid)
        bridge = {
            "delivered_visual_results": packet,
            "image_links": contexts,
            "interpretation": "Candidate regions are hypotheses. Crops retain source time and local pixels; they are not world targets. Executor reflections do not update world facts.",
        }
        # Bound the public metadata without losing the registered evidence ID.
        text = json.dumps(bridge, ensure_ascii=False, default=str)
        if len(text) > 10000:
            bridge = {"image_links": contexts, "visual_metadata_truncated": True, "details": text[:8000]}
        if entry:
            payload = json.loads(entry["text"])
            payload["openvl_evidence"] = bridge
            entry["text"] = json.dumps(payload, ensure_ascii=False, default=str)
        pos._log("visual_evidence_linked", evidence_id=eid, **bridge)
