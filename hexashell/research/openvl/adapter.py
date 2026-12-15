# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""OpenVL's original visual capabilities and evidence memory on a shared RobotHost."""

import copy
import json
from pathlib import Path

from jsonschema import ValidationError
from openvlharness.bootstrap import (
    build_capabilities,
    load_agent_config,
    memory_factory,
)

from ...kernel.host import CallFailed, Stop, brief
from ...robot.host import MOTIONS
from ...vision.cameras import check_cam
from . import GUIDE, tools
from .backend import LocalGroundingClient, LocalZoomClient
from .frames import FrameStore
from .history import PassiveVisualHistory
from .measurements import Measurements
from .routing import assess_ambiguity, validate_ambiguity_thresholds


class OpenVL:
    """One session owns the bindings, camera lineage and the robot that supplies them."""

    def __init__(
        self,
        host,
        log,
        *,
        root=None,
        initial_images=None,
        measured=None,
        ambiguity_score_margin=0.10,
        duplicate_mask_iou=0.90,
        review_identity=True,
    ):
        validate_ambiguity_thresholds(ambiguity_score_margin, duplicate_mask_iou)
        self.host, self.log = host, log
        self.measured = measured
        self.root = Path(root) if root is not None else None
        settings = load_agent_config(Path(__file__).with_name("capabilities_visual.yml"))
        self.memory = memory_factory(settings["memory"])()
        self.memory.start([])
        self.capabilities = build_capabilities(settings)
        self.capabilities["Visual_Grounding_Tool"].client = LocalGroundingClient(host)
        self.capabilities["Zoom_In_Tool"].client = LocalZoomClient()
        self.native_names = frozenset((*self.capabilities, "Recall_Images"))
        self.ambiguity_score_margin = ambiguity_score_margin
        self.duplicate_mask_iou = duplicate_mask_iou
        self.groundings = {}
        self.counts = {}
        self.calls = self.automatic_grounding_calls = self.autonomous_tool_calls = 0
        self.choice_boundaries = self.revision = 0
        self._delivered = []
        self._routes = []
        self.history = PassiveVisualHistory(self)
        self.frame_store = FrameStore(self)
        self.frames = self.frame_store.frames
        self._measurements = Measurements(self, review_identity=review_identity)
        if self.root is not None:
            self.history.safely(self.root.mkdir, parents=True, exist_ok=True)
        self._attach = host.attach
        host.raw_look = True
        host.attach = self.frame_store.capture_look
        for name, image in (initial_images or {}).items():
            self.register_frame(image, camera=check_cam(name), phase="initial")
        self.persist()

    def prompt(self):
        refs = {r["camera"]: k for k, r in self.frames.items() if r["phase"] == "initial"}
        identity = (" On identity conflict or uncertainty compare the baseline and fresh views. "
                    "Select the intended mask explicitly. After an observation gap, current geometry alone cannot verify identity. "
                    if self._measurements.identity else "")
        return GUIDE + identity + (
            f"Ambiguity uses score gap <= {self.ambiguity_score_margin} and duplicate mask "
            f"IoU >= {self.duplicate_mask_iou}. Initial camera frame IDs {json.dumps(refs)}."
        )

    def event(self, kind, **values):
        self.counts[kind] = self.counts.get(kind, 0) + 1
        self.history.safely(self.log, {"kind": "openvl_" + kind, **values})
        self.history.safely(self.history.event, kind, values)

    def register_frame(self, data, *, camera=None, phase, parent=None):
        """Alias one capture independently of memory deduplication."""
        return self.frame_store.register_frame(data, camera=camera, phase=phase, parent=parent)

    def frame_context(self, ref):
        return self.frame_store.frame_context(ref)

    def measurement_source(self, thing):
        """Return evidence for this exact call only."""
        return self._measurements.measurement_source(thing)

    def visual_candidate(self, binding_id, candidate_number):
        """Read a current mask pixel without measuring world geometry."""
        return self._measurements.visual_candidate(binding_id, candidate_number)

    def visual_project(self, image_id, row, col, plane_z, *, pixel_sigma_px=1.0, plane_sigma_m=None):
        """Project a verified current pixel onto the supplied plane."""
        return self.frame_store.visual_project(
            image_id, row, col, plane_z, pixel_sigma_px=pixel_sigma_px, plane_sigma_m=plane_sigma_m
        )

    def locate_candidate(self, binding_id, candidate_number, *, cams="auto"):
        return self._measurements.locate_candidate(binding_id, candidate_number, cams=cams)

    def before_tool(self, name="python", args=None):
        self._delivered = []
        self.frame_store.begin()
        self._routes = []
        self._measurements.begin()
        self.history.safely(self.history.begin, name, args)

    def after_tool(self, output=None):
        """Link only delivered pixels. Re-evaluate freshness after all calls in the cell."""
        output = output if isinstance(output, dict) else {}
        packet = {
            key: copy.deepcopy(output[key])
            for key in ("source", "image_contexts", "binding_ids", "candidates", "error")
            if output.get(key) is not None
        }
        if self._delivered:
            packet["images"] = list(self._delivered)
            packet["visual_images"] = [self.frame_context(r) for r in self._delivered]
        if contexts := list(self.frame_store.geometry_contexts()):
            packet["visual_geometry_context"] = contexts
        for row in self._routes:
            if row.get("source"):
                row["source"] = self.frame_context(row["source"]["image_id"])
                if not row["source"]["current_camera_pixels"]:
                    row.pop("native_masks", None)
                row["selection_hint"] = tools.selection_hint(row)
            row["image_contexts"] = [self.frame_context(ref) for ref in row.get("images", ())]
            packet.setdefault("routed_perception", []).append(row)
        if evidence := list(self._measurements.evidence()):
            packet["measurement_evidence"] = evidence
        self.history.safely(self.history.finish, output, self._delivered)
        self.persist()
        return packet

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s["description"],
                    "parameters": s["input_schema"],
                },
            }
            for s in self.specs()
        ]

    def specs(self):
        return tools.specs(self.capabilities)

    def read_data(self, binding_id):
        if binding_id not in self.groundings:
            raise ValueError("Expected a returned Grounding binding ID")
        row = self.groundings[binding_id]
        self.event("visual_data_read", binding_id=binding_id)
        return {
            "source": self.frame_context(row["source_image_id"]),
            "data": copy.deepcopy(self.memory.state.bindings.bindings[binding_id]),
        }

    def invoke(self, name, args):
        if name not in self.native_names:
            raise ValueError(f"Unknown OpenVL tool {name!r}")
        if self.host.over():
            raise ValueError("The episode has ended")
        self.autonomous_tool_calls += 1
        self._measurements.invalidate_refresh()
        try:
            result = self._invoke(name, args)
        except ValidationError as exc:
            raise ValueError(exc.message) from None
        self.frame_store.deliver(result)
        return result

    def _invoke(self, name, args):
        return tools.invoke(self, name, args)

    def _route(self, name, query, view, proposals):
        """Intercept the exact SAM3 proposals of Scene, before implicit measurement."""
        self.automatic_grounding_calls += 1
        client = self.capabilities["Visual_Grounding_Tool"].client
        client.proposals = (query, view.image, proposals)
        try:
            row = self._invoke("Visual_Grounding_Tool", {"query": query, "camera": view.cam})
            if row.get("error") or not row.get("binding_ids"):
                raise ValueError(row.get("error") or "Visual grounding returned no binding")
            binding = row["binding_ids"][0]
            assessment = assess_ambiguity(
                self.groundings[binding]["data"],
                score_margin=self.ambiguity_score_margin,
                duplicate_mask_iou=self.duplicate_mask_iou,
            )
        except Stop:
            raise
        except Exception as exc:
            message = f"PerceptionRoutingError: {exc}"
            self._routes.append(
                {
                    "route_status": "grounding_error",
                    "error": message,
                    "routing": {"primitive": name, "query": query, "camera": view.cam},
                }
            )
            self.event("grounding_error", primitive=name, error=message)
            if name in ("find", "missing"):
                # A mask list or native not-found result selects nothing.
                # Keep both available if optional annotations fail.
                return None
            raise CallFailed("RobotError", message) from exc
        finally:
            client.proposals = None

        row["routing"] = {
            "trigger": "automatic_text_perception",
            "primitive": name,
            "query": query,
            "camera": view.cam,
            "min_score": client.min_score,
        }
        row["ambiguity_assessment"] = assessment
        row["route_status"] = "original_perception"
        if name == "missing":
            # Even competitive weak proposals that the native instance filters
            # rejected must not turn a not-found result into a choice.
            row["route_status"] = "no_usable_instance"
        elif assessment["choice_required"]:
            self._measurements.invalidate_refresh()
            row["route_status"] = "choice_required" if name == "measure" else "explicit_mask_list"
            try:
                self.frame_store.deliver(row)
            except CallFailed as exc:
                if name != "find":
                    raise
                self.event("annotation_unavailable", primitive=name, error=str(exc))
                row["images"] = []
            # Keep the complete native payload in the event log. Duplicated
            # renderer prose and normalized coordinates can bury the choice.
            self._routes.append(
                {
                    key: row[key]
                    for key in (
                        "route_status",
                        "routing",
                        "source",
                        "binding_ids",
                        "candidates",
                        "ambiguity_assessment",
                        "images",
                    )
                }
            )
        self.event("automatic_perception_result", payload=row)
        if row["route_status"] == "choice_required":
            self.choice_boundaries += 1
            self.event(
                "perception_choice_required",
                primitive=name,
                binding_id=binding,
                candidate_count=len(row["candidates"]),
            )
            raise CallFailed(
                "RobotError",
                f"PerceptionChoiceRequired: inspect the numbered image for "
                f"{binding!r}, then robot.locate_candidate({binding!r}, n) with its "
                "one-based number. No implicit geometry was returned. Do not replay prior actions.",
            )
        return binding

    def dispatch(self, name, args, kwargs):
        """Record public outcomes and motion epochs without issuing extra robot calls."""
        if self.host.over():
            raise Stop(self.host.over_reason())
        self.history.call_index += 1
        before = self.host.snap
        motion = name in MOTIONS and not (name == "goto" and kwargs.get("dry_run"))
        state = self.history.safely(self.host._state) if motion else None
        result = error = None
        try:
            result = self._dispatch(name, args, kwargs)
            self._measurements.record_result(name, result)
            return result
        except (ValueError, TypeError) as exc:
            error = str(exc)
            raise CallFailed("TypeError" if isinstance(exc, TypeError) else "ValueError", error) from exc
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            if motion and (before.seq != self.host.snap.seq or before.step != self.host.snap.step):
                self.revision += 1
            self.history.safely(
                self.history.record, name, brief(args, kwargs), result, error, before.step, state, motion
            )

    def _dispatch(self, name, args, kwargs):
        if name == "openvl_remeasure":
            (identity,) = args
            return self._measurements.remeasure(identity, kwargs)
        if name.startswith("openvl_"):
            functions = {
                "openvl_visual_candidate": self.visual_candidate,
                "openvl_visual_project": self.visual_project,
                "openvl_visual_data": self.read_data,
                "openvl_visual_find": self.history.find,
                "openvl_visual_context": self.history.context,
                "openvl_locate_candidate": self.locate_candidate,
            }
            if name not in functions:
                raise ValueError(f"Unknown OpenVL operation {name!r}")
            return functions[name](*args, **kwargs)

        if name in ("measure", "find") and self.host.scene is not None:
            return self._measurements.dispatch(name, args, kwargs)
        result = self.host.dispatch(name, args, kwargs)
        if name == "camera":
            self.history.safely(self.frame_store.camera_context, result.name)
        return result

    def persist(self):
        if self.root is not None:
            self.history.safely(self._persist)

    def _persist(self):
        bindings = self.memory.state.bindings.bindings
        for key, value in bindings.items():
            path = self.root / f"{key}.json"
            if not path.exists():
                path.write_text(json.dumps(value, default=str) + "\n")
        (self.root / "manifest.json").write_text(
            json.dumps(
                {
                    "frames": self.frames,
                    "groundings": self.groundings,
                    "provenance": self.summary(),
                    "history": {"references": list(self.history.rows), "aliases": self.history.aliases},
                    "binding_files": {key: f"{key}.json" for key in bindings},
                },
                default=str,
                indent=2,
            )
            + "\n"
        )

    def summary(self):
        return {
            "mode": "hexashell_openvl_routed",
            "native_calls": self.calls,
            "automatic_grounding_calls": self.automatic_grounding_calls,
            "autonomous_tool_calls": self.autonomous_tool_calls,
            "ambiguity_score_margin": self.ambiguity_score_margin,
            "duplicate_mask_iou": self.duplicate_mask_iou,
            "choice_boundaries": self.choice_boundaries,
            "image_captures": len(self.frames),
            "grounding_records": len(self.groundings),
            "events": dict(self.counts),
            **self.history.summary(),
        }
