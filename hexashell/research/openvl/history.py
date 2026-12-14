# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""Passive public history for the visual workspace, with no sensing or policy.

Only values already returned to the robot adapter are copied. Native MemoryStore
owns the bindings; links express provenance or temporal context, never a chosen
action target, object identity, causal effect, or successful task outcome.
"""
import copy
from dataclasses import asdict, is_dataclass
import time


def copied(value):
    if is_dataclass(value):
        return copied(asdict(value))
    if isinstance(value, dict):
        return {str(k): copied(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [copied(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return copy.deepcopy(value)


class PassiveVisualHistory:
    """Append-only, explicitly historical records; errors never affect execution."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.rows, self.aliases = {}, {}
        self.errors, self.error_count = [], 0
        self.cell_ref = None
        self.cell = None
        self.evidence_refs = []
        self.call_index = 0
        self.tool_index = 0

    def trace_error(self, exc):
        # RobotBase calls this from its own audit-error handler. Never raise here.
        self.error_count += 1
        try:
            message = f"{type(exc).__name__}: {exc}"
        except Exception:
            message = "History recording failed (error text unavailable)"
        self.errors.append(message[:1000])
        del self.errors[:-20]

    def safely(self, function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            self.trace_error(exc)
            return None

    def _store(self, kind, *, links=(), **data):
        row = dict(kind=kind, timestamp=time.time(), cell=self.cell,
                   cell_ref=self.cell_ref, historical=True, current_target=False,
                   association="provenance_or_temporal_context_not_target_or_causality",
                   links=list(dict.fromkeys(x for x in (self.cell_ref, *links) if x)),
                   **copied(data))
        ref = self.adapter.memory.store_binding(
            prefix="visual_history", query=kind, value=copied(row),
            source_tool="hexashell.passive_visual_history",
            source_args={"kind": kind, "cell": row["cell"]},
            descriptions={"links": "Recorded provenance/temporal relations, not action targets",
                          "current_target": "Always false: reading history never refreshes geometry"},
        )
        self.rows[ref] = row
        # Retain the in-memory record even when its optional disk archive fails.
        return ref

    def store(self, *args, **kwargs):
        return self.safely(self._store, *args, **kwargs)

    def begin(self, name, arguments):
        self.cell_ref = None
        self.tool_index += 1
        self.cell = self.tool_index
        self.cell_ref = self.store("cell_start", tool=name, arguments=arguments or {},
                                   ledger_start=self.call_index)

    def record(self, name, args, result, error, before, state_before, is_motion):
        """No extra sensing: state is the host's cached public status at each end."""
        index = self.call_index
        if is_motion:
            first = self.store("state", call_index=index, environment_steps=before,
                               relation="cached_before_action_not_refreshed", value=state_before)
            current = self.adapter.host.snap.step
            last = self.store("state", call_index=index, environment_steps=current,
                              relation="cached_after_action", value=self.adapter.host._state())
            contextual = self.evidence_refs[-8:]
            ref = self.store("action", links=[first, last, *contextual],
                             tool=name, call_index=index, arguments=args, result=result,
                             error=error, state_before=first, state_after=last,
                             environment_steps_before=before, environment_steps=current,
                             historical_evidence_context=contextual, target_association="unknown",
                             result_use="not_inferred_from_temporal_proximity")
        elif name in ("find", "measure", "to_pixel", "to_world", "camera", "openvl_locate_candidate", "openvl_remeasure"):
            # Keep structured geometry but avoid duplicating whole mask and image arrays.
            reading = f"measure_{index}"
            links = [reading] if reading in self.aliases else []
            ref = self.store("perception", tool=name, call_index=index, links=links,
                             arguments=args, result=public_result(result), error=error)
            if ref:
                self.evidence_refs.append(ref)
        else:
            ref = self.store("call", tool=name, call_index=index, arguments=args,
                             relation="existing_call_no_new_observation")
        if error:
            self.store("exception", links=[ref], tool=name, call_index=index,
                       scope="primitive", error=error)

    def frame(self, image_id, frame):
        ref = self.store("frame", links=[frame.get("parent_image_id")], image_id=image_id,
                         source=copied(frame), relation="existing_capture_no_new_image_read")
        if ref:
            self.aliases[image_id] = ref
            self.evidence_refs.append(ref)

    def grounding(self, binding_id, source_image_id):
        ref = self.store("grounding", links=[binding_id, source_image_id],
                         binding_id=binding_id, source_image_id=source_image_id,
                         relation="native_grounding_binding_on_recorded_source_image")
        if ref:
            self.aliases[binding_id] = ref
            self.evidence_refs.append(ref)

    def event(self, kind, values):
        if kind not in {"visual_data_read", "visual_candidate_read", "selected_mask_geometry",
                        "visual_plane_projection", "perception_choice_required", "image_recall",
                        "measurement_linked"}:
            return
        links = [values.get("binding_id"), values.get("source_image_id"), values.get("prior_measurement_id")]
        links.extend(values.get("view_image_ids", {}).values())
        links.extend(values.get("image_ids") or [])
        source = values.get("source") or {}
        links.append(source.get("image_id"))
        ref = self.store(kind, links=links, call_index=values.get("primitive_ledger_index", self.call_index),
                         result=values, relation="explicit_helper_or_capability_evidence")
        if ref:
            if kind == "measurement_linked":
                self.aliases[values["measurement_id"]] = ref
            self.evidence_refs.append(ref)

    def finish(self, output, delivered):
        error = output.get("exception") or output.get("error")
        if error:
            self.store("exception", scope="cell", error=error)
        self.store("cell_end", links=delivered, output={
            key: output[key] for key in ("stdout", "stderr", "exception", "error") if key in output},
            delivered_images=delivered, relation="delivered_at_cell_end_source_may_be_historical")
        self.cell_ref, self.cell = None, None

    @staticmethod
    def _limit(limit):
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("limit must be an integer from 1 to 50")

    @staticmethod
    def _summary(ref, row):
        return dict(reference=ref, **{k: row[k] for k in
                    ("kind", "cell", "tool", "call_index", "timestamp", "links") if k in row})

    def find(self, *, kind=None, tool=None, cell=None, call_index=None, limit=10):
        self._limit(limit)
        out = []
        for ref, row in reversed(self.rows.items()):
            if any(value is not None and row.get(key) != value for key, value in
                   (("kind", kind), ("tool", tool), ("cell", cell), ("call_index", call_index))):
                continue
            out.append(self._summary(ref, row))
            if len(out) >= limit:
                break
        return copied(out)

    def context(self, reference, *, limit=10):
        self._limit(limit)
        if not isinstance(reference, str):
            raise TypeError("reference must be a returned history, frame or Grounding binding ID")
        ref = self.aliases.get(reference, reference)
        if ref not in self.rows:
            raise ValueError("Unknown visual history reference")
        row = self.rows[ref]
        related = []
        names = {ref, reference, *(k for k, v in self.aliases.items() if v == ref)}
        linked = {self.aliases.get(x, x) for x in row["links"]}
        for other, value in reversed(self.rows.items()):
            if other != ref and (other in linked or names.intersection(value["links"])):
                related.append(self._summary(other, value))
                if len(related) >= limit:
                    break
        observations = []
        for other, value in reversed(self.rows.items()):
            if row["cell"] is not None and other != ref and value["cell"] == row["cell"] and value["kind"] in {
                "frame", "grounding", "perception", "selected_mask_geometry", "visual_plane_projection"
            }:
                observations.append({**self._summary(other, value), "relation": "same_cell_temporal_only"})
                if len(observations) >= limit:
                    break
        return copied({"reference": ref, "record": row, "related": related,
                       "same_cell_observations": observations,
                       "historical": True, "current_target": False,
                       "interpretation": "Stored public evidence only; nested current/status fields describe their recorded instant, never current validity. Reading history does not refresh geometry or establish object identity, result use, causality or success."})

    def summary(self):
        return {"trace_records": len(self.rows), "trace_error_count": self.error_count,
                "trace_errors": list(self.errors)}


def public_result(value):
    from ...robot.results import Mask, Thing

    if isinstance(value, Thing):
        return {**{k: v for k, v in vars(value).items() if k != "masks"},
                "mask_ids": {cam: mask.id for cam, mask in value.masks.items()}}
    if isinstance(value, Mask):
        return {k: v for k, v in vars(value).items() if k != "pixels"}
    if isinstance(value, list):
        return [public_result(x) for x in value]
    return value
