# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""OpenVL's original visual capabilities and evidence memory on a shared RobotHost."""
import base64
import copy
import io
import json
from collections import deque
from pathlib import Path

import numpy as np
from jsonschema import ValidationError, validate
from openvlharness.bootstrap import (
    build_capabilities,
    load_agent_config,
    memory_factory,
)
from openvlharness.contracts import VirtualCall
from PIL import Image

from ...kernel.host import CallFailed, Stop, brief
from ...robot.host import MOTIONS
from ...robot.results import Mask, Thing
from ...state import CAMERAS
from ...vision.cameras import check_cam
from . import GUIDE
from .backend import LocalGroundingClient, LocalZoomClient
from .history import PassiveVisualHistory, public_result
from .routing import assess_ambiguity, validate_ambiguity_thresholds, zoom_arguments


class OpenVL:
    """One session owns the bindings, camera lineage and the robot that supplies them."""

    def __init__(self, host, log, *, root=None, initial_images=None, measured=None,
                 ambiguity_score_margin=.10, duplicate_mask_iou=.90):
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
        self.frames = {}
        self.groundings = {}
        self.counts = {}
        self.calls = self.automatic_grounding_calls = self.autonomous_tool_calls = 0
        self.choice_boundaries = self.revision = 0
        self._delivered = []
        self._geometry_contexts = {}
        self._routes = []
        self._mask_bindings = {}
        self._measurements = deque(maxlen=8)
        self._last_measurement = {}
        self._refresh_id = None
        self.history = PassiveVisualHistory(self)
        if self.root is not None:
            self.history.safely(self.root.mkdir, parents=True, exist_ok=True)
        self._attach = host.attach
        host.raw_look = True
        host.attach = self._capture_look
        for name, image in (initial_images or {}).items():
            self.register_frame(image, camera=check_cam(name), phase="initial")
        self.persist()

    def prompt(self):
        refs = {r["camera"]: k for k, r in self.frames.items() if r["phase"] == "initial"}
        return GUIDE + (f"Ambiguity uses score gap <= {self.ambiguity_score_margin} and duplicate mask "
                        f"IoU >= {self.duplicate_mask_iou}. Initial camera frame IDs {json.dumps(refs)}.")

    def event(self, kind, **values):
        self.counts[kind] = self.counts.get(kind, 0) + 1
        self.history.safely(self.log, {"kind": "openvl_" + kind, **values})
        self.history.safely(self.history.event, kind, values)

    def register_frame(self, data, *, camera=None, phase, parent=None):
        """Alias each capture separately, even when OpenVL deduplicates identical RGB."""
        if not isinstance(data, bytes):
            buf = io.BytesIO()
            Image.fromarray(data).save(buf, format="PNG")
            data = buf.getvalue()
        ref = f"frame_{len(self.frames) + 1:04d}"
        url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        native = self.memory.register_image(url, aliases=(ref,), provenance=phase)
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        source = self.frames[parent] if parent else None
        snap = self.host.snap
        self.frames[ref] = {
            "image_id": ref, "native_image_id": native, "camera": source["camera"] if source else camera,
            "phase": phase, "size_hw": [height, width], "parent_image_id": parent,
            "source_step": source["source_step"] if source else snap.step,
            "source_seq": source["source_seq"] if source else snap.seq,
            "pictures_behind": source["pictures_behind"] if source else snap.pictures_behind,
            "action_revision": source["action_revision"] if source else self.revision,
            "delivery_step": snap.step, "is_original_camera_frame": camera is not None and parent is None,
            "file": f"{ref}.png",
        }
        if self.root is not None:
            self.history.safely((self.root / f"{ref}.png").write_bytes, data)
        self.history.safely(self.history.frame, ref, self.frames[ref])
        return ref

    def _frame_bytes(self, ref):
        url, _, _ = self.memory.resolve_image(self.frames[ref]["native_image_id"])
        if not url or not url.startswith("data:"):
            raise ValueError("Registered image pixels are unavailable")
        return base64.b64decode(url.split(",", 1)[1])

    def frame_context(self, ref):
        if ref is None:
            return {"image_id": None, "current_camera_pixels": False, "current_at_delivery": False}
        if ref not in self.frames:
            raise ValueError(f"Unknown image_id {ref!r}. Use a returned frame ID")
        frame = self.frames[ref].copy()
        frame.pop("file", None)
        frame["actions_since_capture"] = self.revision - frame["action_revision"]
        snap = self.host.snap
        frame["current_camera_pixels"] = bool(
            frame["is_original_camera_frame"] and frame["actions_since_capture"] == 0
            and frame["source_step"] == snap.step and frame["source_seq"] == snap.seq
            and not frame["pictures_behind"] and not snap.pictures_behind)
        frame["current_at_delivery"] = frame["current_camera_pixels"]
        return frame

    def _capture_look(self, kind, image, caption):
        # robot.look may draw marks, crop, zoom or tile. Exact raw frames alone
        # can support candidate selection. Match the named camera and its pixels.
        cam = caption.removeprefix("look: ").split(" ", 1)[0]
        if kind != "look" or cam not in self.host.snap.images or not np.array_equal(
                image, self.host.snap.images[cam]):
            cam = None
        ref = self.history.safely(self.register_frame, image, camera=cam, phase="look")
        self._attach(kind, image, f"{caption} [{ref}]" if ref else caption)
        self._delivered.append(ref)

    def _deliver(self, payload):
        for ref in payload.get("images", ()):
            with Image.open(io.BytesIO(self._frame_bytes(ref))) as image:
                rgb = np.array(image.convert("RGB"))
            context = self.frame_context(ref)
            self._attach("openvl", rgb, f"{ref} {context['phase']} from step {context['source_step']}")
            self._delivered.append(ref)
            if context["current_camera_pixels"]:
                self.host.looked[context["camera"]] = self.host.snap

    def before_tool(self, name="python", args=None):
        self._delivered = []
        self._geometry_contexts = {}
        self._routes = []
        self._measurements.clear()
        self.history.safely(self.history.begin, name, args)

    def after_tool(self, output=None):
        """Link only delivered pixels. Re-evaluate freshness after all calls in the cell."""
        output = output if isinstance(output, dict) else {}
        packet = {key: copy.deepcopy(output[key]) for key in
                  ("source", "image_contexts", "binding_ids", "candidates", "error") if output.get(key) is not None}
        if self._delivered:
            packet["images"] = list(self._delivered)
            packet["visual_images"] = [self.frame_context(r) for r in self._delivered]
        for context in self._geometry_contexts.values():
            if context.get("image_id"):
                source = self.frame_context(context["image_id"])
                context.update(source=source, current_camera_pixels=source["current_camera_pixels"],
                               status="current" if source["current_camera_pixels"] else "historical")
            packet.setdefault("visual_geometry_context", []).append(context)
        for row in self._routes:
            if row.get("source"):
                row["source"] = self.frame_context(row["source"]["image_id"])
                if not row["source"]["current_camera_pixels"]:
                    row.pop("native_masks", None)
                row["selection_hint"] = self._selection_hint(row)
            row["image_contexts"] = [self.frame_context(ref) for ref in row.get("images", ())]
            packet.setdefault("routed_perception", []).append(row)
        # These are links to measurements, not additional delivered pictures.
        # An earlier call may have moved the arm or replaced a Thing at the same step.
        for record in self._measurements:
            source = self.frame_context(record["source_image_id"])
            latest = self._last_measurement.get(record["instance_id"]) == record["measurement_id"]
            current = (record["found"] and latest and source["current_camera_pixels"]
                       and all(self.frame_context(ref)["current_camera_pixels"]
                               for ref in record.get("view_image_ids", {}).values()))
            packet.setdefault("measurement_evidence", []).append(dict(record, current_eligible=current))
        self.history.safely(self.history.finish, output, self._delivered)
        self.persist()
        return packet

    def _candidate_number(self, binding, mask, *, cleaned):
        """Native find orders by score. OpenVL numbers left to right, including duplicates."""
        from pycocotools import mask as mask_utils

        from ...vision.matching import parts

        data = self.groundings[binding]["data"]
        matches = []
        for i, (score, counts) in enumerate(zip(data["scores"], data["masks"]), 1):
            if round(score, 3) != mask.score:
                continue
            pixels = mask_utils.decode({"size": data["size"], "counts": counts}).astype(bool)
            # Scene._instances removes small disconnected specks for text measurements.
            if np.array_equal(parts(pixels) if cleaned else pixels, mask.pixels):
                matches.append(i)
        return matches[0] if len(matches) == 1 else None

    def _link_measurement(self, thing, binding, selection, number=None):
        """Retain no masks, rendered images or 3-D data in the evidence handoff."""
        frame_id = self.groundings[binding]["source_image_id"]
        frame = self.frames[frame_id]
        mask = thing.masks.get(frame["camera"])
        if number is None and mask is not None:
            number = self._candidate_number(binding, mask, cleaned=selection == "automatic")
        if selection == "mask" and number is None:
            # The worker may edit a returned Mask. Never infer a choice from its id alone.
            return
        self._remember_measurement(thing, selection, frame_id, binding, number)

    def _native_measurement(self, thing, selection):
        """Link native remeasurements, clicks and mask lists to the actual views used.

        A Thing id preserves the link to the previous measurement, never the old
        text binding. A lost object has no current pixels. Do not issue a new
        robot observation or SAM request just to attach provenance.
        """
        views = {}
        snap = self.host.snap
        for camera, mask in thing.masks.items():
            registered = self.host.scene.masks.get(mask.id)
            # A native measure can accept an earlier Mask. Its pixels must not be
            # timestamped with the newer observation, even for a stationary camera.
            ref = None
            if registered is not None:
                _, view = registered
                if (view.cam == camera and view.seq == mask.seq == thing.seq == snap.seq
                        and np.array_equal(view.image, snap.images.get(camera))):
                    ref = self.register_frame(view.image, camera=camera, phase="native_measurement")
            views[camera] = ref
        self._remember_measurement(thing, selection, next(iter(views.values()), None), views=views)

    def measurement_source(self, thing):
        """Only the exact call can supply a binding to the object ledger."""
        if self._measurements:
            row = self._measurements[-1]
            if (row["measurement_id"] == f"measure_{self.history.call_index}"
                    and row["instance_id"] == thing.id):
                return dict(row)
        return {}

    def _remember_measurement(self, thing, selection, frame_id, binding=None, number=None, views=None):
        frame = self.frames.get(frame_id, {})
        record = dict(measurement_id=f"measure_{self.history.call_index}", selection=selection,
                      binding_id=binding, candidate_number=number, instance_id=thing.id or None,
                      found=thing.found, source_image_id=frame_id, camera=frame.get("camera"),
                      source_step=frame.get("source_step"), source_seq=frame.get("source_seq"),
                      action_revision=frame.get("action_revision"))
        if views is not None:
            record["view_image_ids"] = views
        previous = self._last_measurement.get(thing.id)
        if previous in self.history.aliases:
            record["prior_measurement_id"] = previous
        self._measurements.append(record)
        self.event("measurement_linked", **record)

    def _camera_context(self, camera):
        previous = self._geometry_contexts.get(camera, {}).get("image_id")
        pixels = self.host.snap.images[camera]
        if previous and self.frame_context(previous)["current_camera_pixels"]:
            with Image.open(io.BytesIO(self._frame_bytes(previous))) as image:
                if np.array_equal(pixels, np.asarray(image)):
                    return
        ref = self.register_frame(pixels, camera=camera, phase="camera_meta_request")
        self._geometry_contexts[camera] = {
            "camera": camera, "image_id": ref,
            "coordinate_contract": "camera-to-world, optical -z, +y up. Pixel order is row,col for visual_project.",
            "projection_hint": "robot.visual_project(image_id, row, col, plane_z) assumes your plane height.",
        }

    def tools(self):
        return [{"type": "function", "function": {
            "name": s["name"], "description": s["description"], "parameters": s["input_schema"]}}
            for s in self.specs()]

    def specs(self):
        out = []
        for name in ("Visual_Grounding_Tool", "Zoom_In_Tool"):
            spec = copy.deepcopy(self.capabilities[name].schema["function"])
            params = spec["parameters"]
            props = params["properties"]
            props["image_id"]["description"] = "An exact returned frame ID. Historical images stay historical."
            if name == "Visual_Grounding_Tool":
                spec["description"] = (
                    "Find ALL matching candidates in an RGB image using SAM3; returns boxes, scores and "
                    "a numbered mask image. Use to distinguish/count similar objects, check which object "
                    "a query selected, or inspect visibility before choosing an action. Candidates are "
                    "hypotheses, not identities or proof of contact. With no image_id, captures the current camera.")
                props["camera"] = {"type": "string", "enum": [*CAMERAS, *("cam_" + c for c in CAMERAS)],
                    "description": "Current camera, default first overview camera; exclusive with image_id."}
            else:
                spec["description"] = (
                    "Inspect an image region. Prefer binding_id + candidate_number from Grounding to avoid "
                    "coordinate conversion. Alternatively use image_id + coords in the declared coord_space. "
                    "A crop retains its source time and does not measure world geometry.")
                props.update({
                    "binding_id": {"type": "string", "description": "Grounding binding ID; use with candidate_number."},
                    "candidate_number": {"type": "integer", "minimum": 1, "description": "The one-based number printed on the Grounding mask image."},
                    "coord_space": {"type": "string", "enum": ["normalized_1000", "pixels"], "default": "normalized_1000"},
                })
                props["coords"].update(minItems=4, maxItems=4,
                    description="[x1,y1,x2,y2] in coord_space (default normalized_1000); no nested list.")
                props["padding"].update(default=50, minimum=0,
                    description="Normalized 0–1000 margin; default 50, smaller values explicitly raised to 50.")
                params.pop("required", None)
                params["oneOf"] = [{"required": ["binding_id", "candidate_number"]}, {"required": ["image_id", "coords"]}]
            params["additionalProperties"] = False
            out.append(dict(name=name, description=spec["description"], input_schema=params))
        out.append({"name": "Recall_Images", "description":
            "Actually view 1–4 saved images together, e.g. initial and current frames to compare changes. "
            "Returns image pixels and source times; does not move, capture new frames or judge task completion.",
            "input_schema": {"type": "object", "properties": {"image_ids": {"type": "array",
                "items": {"type": "string"}, "minItems": 1, "maxItems": 4}},
                "required": ["image_ids"], "additionalProperties": False}})
        return out

    def read_data(self, binding_id):
        if binding_id not in self.groundings:
            raise ValueError("Expected a returned Grounding binding ID")
        row = self.groundings[binding_id]
        self.event("visual_data_read", binding_id=binding_id)
        return {"source": self.frame_context(row["source_image_id"]),
                "data": copy.deepcopy(self.memory.state.bindings.bindings[binding_id])}

    def _current_candidate(self, binding_id, candidate_number):
        """Validate a selected full-frame mask against the current observation."""
        from pycocotools import mask as mask_utils

        if binding_id not in self.groundings:
            raise ValueError("Expected a returned Grounding binding ID")
        if isinstance(candidate_number, bool) or not isinstance(candidate_number, int):
            raise ValueError("candidate_number must be the one-based integer on the mask image")
        record = self.groundings[binding_id]
        source = self.frame_context(record["source_image_id"])
        if not source["current_camera_pixels"] or source["camera"] not in CAMERAS:
            raise ValueError("Candidate geometry requires a current original camera frame; capture fresh Grounding evidence")
        data = record["data"]
        masks, boxes = data.get("masks") or [], data.get("boxes") or []
        if (not 1 <= candidate_number <= len(boxes) or len(masks) != len(boxes)
                or len(data.get("scores") or []) != len(boxes)):
            raise ValueError("candidate_number must identify an available aligned Grounding mask")
        if data.get("size") != source["size_hw"]:
            raise ValueError("Grounding mask dimensions differ from the original camera frame")
        mask = mask_utils.decode({"size": data["size"], "counts": masks[candidate_number - 1]})
        if mask.shape != tuple(source["size_hw"]) or not mask.any():
            raise ValueError("Selected Grounding mask is empty or malformed")
        # Capture metadata can be incomplete for Python image outputs. Compare
        # pixels too, without advancing the simulator or calling the segmenter.
        current = np.asarray(self.host._image(source["camera"]))
        with Image.open(io.BytesIO(self._frame_bytes(record["source_image_id"]))) as image:
            original = np.asarray(image.convert("RGB"))
        if current.ndim != 3 or not np.array_equal(current[..., :3], original):
            raise ValueError("Saved candidate pixels differ from the current camera; capture fresh Grounding evidence")
        return source, data, mask, original

    def visual_candidate(self, binding_id, candidate_number):
        """Return a current selected-mask pixel without measuring robot geometry."""
        import cv2

        source, _data, mask, _ = self._current_candidate(binding_id, candidate_number)
        binary = (mask > 0).astype(np.uint8)
        # Padding treats image edges as boundaries even for a full-frame mask.
        distance = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        choices = np.argwhere(distance == distance.max())
        centre = np.argwhere(binary).mean(axis=0)
        row, col = (int(v) for v in choices[np.argmin(np.sum((choices - centre) ** 2, axis=1))])
        self.event("visual_candidate_read", binding_id=binding_id, candidate_number=candidate_number,
                   row=row, col=col, source_image_id=source["image_id"])
        return {"row": row, "col": col, "camera": source["camera"], "source": source,
                "candidate_number": candidate_number, "mask_area_px": int(binary.sum()),
                "interpretation": "Interior source-mask pixel for robot.to_world before motion. Not world geometry or a grasp pose. Check the returned surface and measurement uncertainty."}

    def visual_project(self, image_id, row, col, plane_z, *, pixel_sigma_px=1.0,
                       plane_sigma_m=None):
        """Project a current original-image pixel onto a caller-supplied z plane."""
        import hashlib

        from .geometry import calibrated_view, project_to_plane

        if not isinstance(image_id, str):
            raise ValueError("Expected an image_id from a returned frame")
        requested, seen = self.frame_context(image_id), set()
        source = requested
        while source["phase"] == "grounding_annotation":
            if source["image_id"] in seen or not source["parent_image_id"]:
                raise ValueError("Incomplete or cyclic annotation source lineage")
            seen.add(source["image_id"])
            parent = self.frame_context(source["parent_image_id"])
            if parent["size_hw"] != source["size_hw"]:
                raise ValueError("Annotation dimensions differ from its original camera image")
            source = parent
        if not source["current_camera_pixels"] or source["camera"] not in CAMERAS:
            raise ValueError("visual_project requires a current original camera frame; crops/stale frames are not supported")
        current = np.asarray(self.host._image(source["camera"]))
        with Image.open(io.BytesIO(self._frame_bytes(source["image_id"]))) as image:
            original = np.asarray(image.convert("RGB"))
        if current.ndim != 3 or not np.array_equal(current[..., :3], original):
            raise ValueError("Saved image pixels differ from the current camera; capture a fresh frame")
        camera = self.host.cameras_now([source["camera"]])[source["camera"]]
        metadata = {"intrinsic_matrix": camera.matrix().tolist(), "extrinsic_matrix": camera.pose.tolist(),
                    "shape": [camera.height, camera.width]}
        view = calibrated_view(metadata)
        if list(view.shape) != source["size_hw"]:
            raise ValueError("Camera calibration shape differs from the original image")
        # Public calibration reads must not turn a historical capture into current evidence.
        if not self.frame_context(source["image_id"])["current_camera_pixels"]:
            raise ValueError("Scene changed while reading camera calibration")
        result = project_to_plane(view, row, col, plane_z, pixel_sigma_px=pixel_sigma_px,
                                  plane_sigma_m=plane_sigma_m)
        result.update(source=source, requested_image_id=image_id, calibration=copy.deepcopy(metadata),
                      calibration_convention="camera_to_world; optical -z; +y up; original row,col pixels",
                      source_rgb_sha256=hashlib.sha256(np.ascontiguousarray(original).tobytes()).hexdigest())
        self.event("visual_plane_projection", **copy.deepcopy(result))
        return result

    def locate_candidate(self, binding_id, candidate_number, *, cams="auto"):
        source, data, pixels, _ = self._current_candidate(binding_id, candidate_number)
        query = self.groundings[binding_id]["query"]
        scene = self.host._need_scene()
        view = scene.view(source["camera"])
        if view.seq != source["source_seq"]:
            raise ValueError("Source frame is no longer registered")
        mask = scene.register(view, pixels.astype(bool), query, data["scores"][candidate_number - 1],
                              {"text": query})
        thing = self.host.dispatch("measure", (mask,), dict(cams=cams))
        if self.measured:
            self.measured(thing)
        self.event("selected_mask_geometry", binding_id=binding_id, candidate_number=candidate_number,
                   source_image_id=source["image_id"], source_step=source["source_step"],
                   primitive_ledger_index=self.history.call_index, geometry_payload=public_result(thing))
        self.history.safely(self._link_measurement, thing, binding_id, "explicit", candidate_number)
        return thing

    def invoke(self, name, args):
        if name not in self.native_names:
            raise ValueError(f"Unknown OpenVL tool {name!r}")
        if self.host.over():
            raise ValueError("The episode has ended")
        self.autonomous_tool_calls += 1
        if name in ("Visual_Grounding_Tool", "Zoom_In_Tool", "Recall_Images"):
            self._refresh_id = None
        try:
            result = self._invoke(name, args)
        except ValidationError as exc:
            raise ValueError(exc.message) from None
        self._deliver(result)
        return result

    def _invoke(self, name, args):
        validate(args, next(s["input_schema"] for s in self.specs() if s["name"] == name))
        args = copy.deepcopy(args)
        if name == "Recall_Images":
            refs = args["image_ids"]
            contexts = [self.frame_context(r) for r in refs]
            self.event("image_recall", image_ids=refs)
            return {"images": refs, "image_contexts": contexts, "pixels_delivered": bool(refs)}
        if name == "Visual_Grounding_Tool":
            if "camera" in args and "image_id" in args:
                raise ValueError("Choose a current camera OR a stored image_id")
            camera = check_cam(args.pop("camera", CAMERAS[0]))
            if "image_id" not in args:
                args["image_id"] = self.register_frame(self.host._image(camera), camera=camera, phase="explicit_grounding_capture")
        else:
            if "binding_id" in args:
                if "image_id" in args or "coords" in args or "coord_space" in args:
                    raise ValueError("Use binding_id+candidate_number OR image_id+coords")
                binding, index = args.pop("binding_id"), args.pop("candidate_number")
                if binding not in self.groundings:
                    raise ValueError("Unknown Grounding binding_id")
                row = self.groundings[binding]
                boxes = row["data"].get("boxes_normalized") or []
                if not 1 <= index <= len(boxes):
                    raise ValueError(f"candidate_number must be from 1 to {len(boxes)}")
                args.update(image_id=row["source_image_id"], coords=boxes[index - 1])
            else:
                if "candidate_number" in args:
                    raise ValueError("candidate_number requires binding_id")
                space = args.pop("coord_space", "normalized_1000")
                if space == "pixels":
                    height, width = self.frame_context(args["image_id"])["size_hw"]
                    box = args["coords"]
                    if any(v < 0 or v > (width if i % 2 == 0 else height) for i, v in enumerate(box)):
                        raise ValueError("Pixel bbox is outside the source image")
                    args["coords"] = [v / (width if i % 2 == 0 else height) * 1000 for i, v in enumerate(box)]
            args, adjustment = zoom_arguments(args)
        source = args["image_id"]
        context = self.frame_context(source)
        native_args = {**args, "image_id": context["native_image_id"]}
        self.calls += 1
        result = self.capabilities[name].invoke(VirtualCall(f"visual_{self.calls}", name, native_args), self.memory)
        self.event("native_capability", name=name, ok=result.ok, source_image_id=source)
        payload = {"source": context, "data": copy.deepcopy(result.data),
                   "artifact_refs": [{"kind": r.kind, "id": r.id} for r in result.artifact_refs],
                   "evidence": [], "images": [], "image_contexts": []}
        if not result.ok:
            payload["error"] = result.error
        aliases = {}
        for part in result.evidence:
            if part.get("type") == "text":
                payload["evidence"].append(part["text"])
            elif part.get("type") == "image_url":
                url = part["image_url"]
                url = url["url"] if isinstance(url, dict) else url
                data_url, _, _ = self.memory.resolve_image(url)
                if data_url:
                    data = base64.b64decode(data_url.split(",", 1)[1])
                    ref = self.register_frame(data, phase="grounding_annotation" if name == "Visual_Grounding_Tool" else "crop", parent=source)
                    aliases[self.frames[ref]["native_image_id"]] = ref
                    payload["images"].append(ref)
                    payload["image_contexts"].append(self.frame_context(ref))
        # Native renderers name native IDs. Expose the immutable capture aliases
        # consistently in their text, canonical image field and artifact list.
        for native_ref, frame_ref in aliases.items():
            payload["evidence"] = [text.replace(native_ref, frame_ref) for text in payload["evidence"]]
            for field in ("image", "rendered_image"):
                if isinstance(payload["data"], dict) and payload["data"].get(field) == native_ref:
                    payload["data"][field] = frame_ref
            for artifact in payload["artifact_refs"]:
                if artifact["id"] == native_ref:
                    artifact["id"] = frame_ref
        if name == "Visual_Grounding_Tool" and result.ok:
            refs = [r.id for r in result.artifact_refs if r.id in self.memory.state.bindings.bindings]
            payload["binding_ids"] = refs
            data = result.data
            payload["candidates"] = [{"number": i + 1, "box_px": box,
                "score": (data.get("scores") or [])[i]}
                for i, box in enumerate(data.get("boxes") or [])]
            payload["interpretation"] = "Candidate regions may overlap or include false positives. Select by visual evidence; their count is not a verified object count."
            payload["evidence"] = [t.replace(f"grounded {len(payload['candidates'])} objects", f"returned {len(payload['candidates'])} candidate regions") for t in payload["evidence"]]
            for ref in refs:
                self.groundings[ref] = {"source_image_id": source, "data": copy.deepcopy(result.data),
                                        "query": args["query"]}
                self.history.safely(self.history.grounding, ref, source)
            # Mask arrays/RLE stay in memory; canonical boxes/scores remain visible.
            if isinstance(payload["data"], dict):
                payload["data"].pop("masks", None)
            payload["selection_hint"] = self._selection_hint(payload)
        elif name == "Zoom_In_Tool" and adjustment:
            payload["argument_adjustment"] = adjustment
        return payload

    @staticmethod
    def _selection_hint(row):
        if not row["source"]["current_camera_pixels"]:
            return "Historical or derived pixels. Ground the current camera before measuring."
        candidates = row.get("candidates", [])
        if not candidates or not row.get("binding_ids"):
            return "No selectable mask. Check visibility, a different camera or a revised description."
        if row.get("native_masks"):
            return ("Inspect the list returned by robot.find. For the chosen zero-based index i, "
                    "use robot.measure(masks[i]) on that list now, without repeating the text query. "
                    "candidate_number is the separate one-based OpenVL number.")
        binding = row["binding_ids"][0]
        number = "1" if len(candidates) == 1 else "n"
        prefix = "" if len(candidates) == 1 else f"Inspect numbers 1–{len(candidates)} and choose n. "
        return prefix + f"Use o = robot.locate_candidate({binding!r}, {number}), then check o.found."

    def _route(self, name, query, view, proposals):
        """Intercept the exact SAM3 proposals of Scene, before implicit measurement."""
        self.automatic_grounding_calls += 1
        client = self.capabilities["Visual_Grounding_Tool"].client
        client.proposals = (query, view.image, proposals)
        try:
            row = self._invoke("Visual_Grounding_Tool", dict(query=query, camera=view.cam))
            if row.get("error") or not row.get("binding_ids"):
                raise ValueError(row.get("error") or "Visual grounding returned no binding")
            binding = row["binding_ids"][0]
            assessment = assess_ambiguity(self.groundings[binding]["data"],
                                          score_margin=self.ambiguity_score_margin,
                                          duplicate_mask_iou=self.duplicate_mask_iou)
        except Stop:
            raise
        except Exception as exc:
            message = f"PerceptionRoutingError: {exc}"
            self._routes.append({"route_status": "grounding_error", "error": message,
                                 "routing": {"primitive": name, "query": query, "camera": view.cam}})
            self.event("grounding_error", primitive=name, error=message)
            if name in ("find", "missing"):
                # A mask list or native not-found result selects nothing.
                # Keep both available if optional annotations fail.
                return None
            raise CallFailed("RobotError", message) from exc
        finally:
            client.proposals = None

        row["routing"] = dict(trigger="automatic_text_perception", primitive=name,
                              query=query, camera=view.cam, min_score=client.min_score)
        row["ambiguity_assessment"] = assessment
        row["route_status"] = "original_perception"
        if name == "missing":
            # Even competitive weak proposals that the native instance filters
            # rejected must not turn a not-found result into a choice.
            row["route_status"] = "no_usable_instance"
        elif assessment["choice_required"]:
            self._refresh_id = None
            row["route_status"] = "choice_required" if name == "measure" else "explicit_mask_list"
            try:
                self._deliver(row)
            except CallFailed as exc:
                if name != "find":
                    raise
                self.event("annotation_unavailable", primitive=name, error=str(exc))
                row["images"] = []
            # Keep the complete native payload in the event log. Duplicated
            # renderer prose and normalized coordinates can bury the choice.
            self._routes.append({key: row[key] for key in (
                "route_status", "routing", "source", "binding_ids", "candidates",
                "ambiguity_assessment", "images")})
        self.event("automatic_perception_result", payload=row)
        if row["route_status"] == "choice_required":
            self.choice_boundaries += 1
            self.event("perception_choice_required", primitive=name, binding_id=binding,
                       candidate_count=len(row["candidates"]))
            raise CallFailed("RobotError", f"PerceptionChoiceRequired: inspect the numbered image for "
                             f"{binding!r}, then robot.locate_candidate({binding!r}, n) with its "
                             "one-based number. No implicit geometry was returned. Do not replay prior actions.")
        return binding

    def _link_find(self, masks, binding):
        """Link the actual native list, after Scene's score and duplicate filters."""
        if not masks or not self._routes:
            return
        route = self._routes[-1]
        if route.get("route_status") != "explicit_mask_list" or route["binding_ids"] != [binding]:
            return
        # Never infer a candidate from index or similarity. Ties stay unknown.
        route["native_masks"] = [
            {"index": i, "mask_id": m.id, "candidate_number": self._candidate_number(binding, m, cleaned=False)}
            for i, m in enumerate(masks)
        ]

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
            if name == "find" and result:
                self._refresh_id = None
            if isinstance(result, Thing):
                self._refresh_id = result.id if result.found else None
            if isinstance(result, Thing) and result.id:
                # A failed remeasurement also supersedes an earlier success.
                self._last_measurement[result.id] = f"measure_{self.history.call_index}"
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
            self.history.safely(self.history.record, name, brief(args, kwargs), result, error,
                                before.step, state, motion)

    def _dispatch(self, name, args, kwargs):
        if name == "openvl_remeasure":
            identity, = args
            if type(identity) is not int or identity not in self._last_measurement:
                raise ValueError("Expected a saved Thing.id. Use locate_candidate for numbered masks.")
            matches = [t for t in self.host._need_scene().things() if t.id == identity]
            if len(matches) != 1:
                raise ValueError("Instance no longer unique in the scene. Select a fresh mask.")
            # Use the native refresh and provenance path, never return the cached pose.
            return self._dispatch("measure", (matches[0],), kwargs)
        if name.startswith("openvl_"):
            functions = {"openvl_visual_candidate": self.visual_candidate,
                         "openvl_visual_project": self.visual_project,
                         "openvl_visual_data": self.read_data,
                         "openvl_visual_find": self.history.find,
                         "openvl_visual_context": self.history.context,
                         "openvl_locate_candidate": self.locate_candidate}
            if name not in functions:
                raise ValueError(f"Unknown OpenVL operation {name!r}")
            return functions[name](*args, **kwargs)

        if name in ("measure", "find") and self.host.scene is not None:
            idx = 0 if name == "measure" else 1
            target = args[idx] if len(args) > idx else kwargs.get("target" if name == "measure" else "text")
            if isinstance(target, str):
                scene = self.host.scene
                previous = scene.text_proposals
                binding = None

                def route(*proposal):
                    nonlocal binding
                    binding = self._route(*proposal)

                scene.text_proposals = route
                try:
                    result = self.host.dispatch(name, args, kwargs)
                finally:
                    scene.text_proposals = previous
                if binding is not None:
                    if name == "measure":
                        self.history.safely(self._link_measurement, result, binding, "automatic")
                    else:
                        self._mask_bindings = {k: v for k, v in self._mask_bindings.items() if k in scene.masks}
                        self._mask_bindings.update({m.id: binding for m in result})
                        self.history.safely(self._link_find, result, binding)
                return result
            if name == "measure":
                # Fast and AGP take integer instance IDs. Recover that spelling
                # only for one previously measured, unambiguous object. Never
                # resolve a candidate number or list index, or reuse old poses.
                if type(target) is int:
                    known = self.host.scene.things()
                    if (target != self._refresh_id or len(known) != 1 or known[0].id != target
                            or set(self._last_measurement) != {target}):
                        raise ValueError("Pass the measured Thing to robot.measure(o), or use "
                                         "robot.remeasure(saved_thing_id). For a numbered mask "
                                         "use robot.locate_candidate(binding_id, n).")
                    self.event("instance_id_resolved", instance_id=target,
                               prior_measurement_id=self._last_measurement[target])
                    target = known[0]
                    if args:
                        args = (target, *args[1:])
                    else:
                        kwargs = {**kwargs, "target": target}
                result = self.host.dispatch(name, args, kwargs)
                binding = self._mask_bindings.get(target.id) if isinstance(target, Mask) else None
                if binding is not None:
                    self.history.safely(self._link_measurement, result, binding, "mask")
                else:
                    if isinstance(target, Thing):
                        selection = "remeasure"
                    elif isinstance(target, (tuple, list)) and target and isinstance(target[0], str):
                        selection = "pixel"
                    else:
                        selection = "native_mask"
                    self.history.safely(self._native_measurement, result, selection)
                return result
        result = self.host.dispatch(name, args, kwargs)
        if name == "camera":
            self.history.safely(self._camera_context, result.name)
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
        (self.root / "manifest.json").write_text(json.dumps({
            "frames": self.frames, "groundings": self.groundings, "provenance": self.summary(),
            "history": {"references": list(self.history.rows), "aliases": self.history.aliases},
            "binding_files": {key: f"{key}.json" for key in bindings}}, default=str, indent=2) + "\n")

    def summary(self):
        return {"mode": "hexashell_openvl_routed", "native_calls": self.calls,
                "automatic_grounding_calls": self.automatic_grounding_calls,
                "autonomous_tool_calls": self.autonomous_tool_calls,
                "ambiguity_score_margin": self.ambiguity_score_margin,
                "duplicate_mask_iou": self.duplicate_mask_iou,
                "choice_boundaries": self.choice_boundaries,
                "image_captures": len(self.frames), "grounding_records": len(self.groundings),
                "events": dict(self.counts), **self.history.summary()}
