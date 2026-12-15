# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""Native Scene measurements, candidate selection and per-call evidence links."""

from collections import deque

import numpy as np

from ...robot.results import Mask, Thing
from ...state import CAMERAS
from .history import public_result
from .identity import IdentityReview


class Measurements:
    """Track provenance without promoting previous poses or reusing old pixels."""

    def __init__(self, adapter, *, review_identity=True):
        self.identity = IdentityReview(adapter) if review_identity else None
        self.adapter = adapter
        self.host = adapter.host
        self.history = adapter.history
        self._mask_bindings = {}
        self._recent = deque(maxlen=8)
        self._last_measurement = {}
        self._refresh_id = None

    def begin(self):
        self._recent.clear()

    def invalidate_refresh(self):
        self._refresh_id = None

    def record_result(self, name, result):
        if name == "find" and result:
            self.invalidate_refresh()
        if isinstance(result, Thing):
            if self.identity and not result.found and result.id in self.identity.anchors:
                if result.id not in self.identity.blocked:
                    self.identity.anchors[result.id].interrupted = True
            self._refresh_id = result.id if result.found else None
            if result.id:
                # A failed remeasurement also supersedes an earlier success.
                self._last_measurement[result.id] = f"measure_{self.history.call_index}"

    def evidence(self):
        """Re-evaluate freshness after the entire cell, including later measurements."""
        for record in self._recent:
            source = self.adapter.frame_context(record["source_image_id"])
            latest = self._last_measurement.get(record["instance_id"]) == record["measurement_id"]
            current = (
                record["found"]
                and latest
                and source["current_camera_pixels"]
                and all(
                    self.adapter.frame_context(ref)["current_camera_pixels"]
                    for ref in record.get("view_image_ids", {}).values()
                )
            )
            yield dict(record, current_eligible=current)

    def remeasure(self, identity, kwargs):
        if type(identity) is not int or identity not in self._last_measurement:
            raise ValueError("Expected a saved Thing.id. Use locate_candidate for numbered masks.")
        matches = [t for t in self.host._need_scene().things() if t.id == identity]
        if len(matches) != 1:
            raise ValueError("Instance no longer unique in the scene. Select a fresh mask.")
        # Use the native refresh and provenance path, never return the cached pose.
        return self._measure(matches[0], (matches[0],), kwargs)

    def dispatch(self, name, args, kwargs):
        idx = 0 if name == "measure" else 1
        target = args[idx] if len(args) > idx else kwargs.get("target" if name == "measure" else "text")
        if isinstance(target, str):
            return self._text(name, args, kwargs)
        if name == "measure":
            return self._measure(target, args, kwargs)
        return self.host.dispatch(name, args, kwargs)

    def _dispatch(self, name, args, kwargs):
        if name != "measure" or self.identity is None:
            return self.host.dispatch(name, args, kwargs)
        scene = self.host._need_scene()
        previous = getattr(scene, "identity_review", None)
        self.identity.report = self.identity.rejected = None
        scene.identity_review = self.identity.review
        try:
            return self.host.dispatch(name, args, kwargs)
        finally:
            scene.identity_review = previous

    def _text(self, name, args, kwargs):
        """Intercept only the host's own proposals and always restore the previous hook."""
        scene = self.host.scene
        previous = scene.text_proposals
        binding = None

        def route(*proposal):
            nonlocal binding
            binding = self.adapter._route(*proposal)

        scene.text_proposals = route
        try:
            result = self._dispatch(name, args, kwargs)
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

    def _measure(self, target, args, kwargs):
        # Fast and AGP take integer instance IDs. Recover that spelling
        # only for one previously measured, unambiguous object. Never
        # resolve a candidate number or list index, or reuse old poses.
        if type(target) is int:
            known = self.host.scene.things()
            if (
                target != self._refresh_id
                or len(known) != 1
                or known[0].id != target
                or set(self._last_measurement) != {target}
            ):
                raise ValueError(
                    "Pass the measured Thing to robot.measure(o), or use "
                    "robot.remeasure(saved_thing_id). For a numbered mask "
                    "use robot.locate_candidate(binding_id, n)."
                )
            self.adapter.event(
                "instance_id_resolved",
                instance_id=target,
                prior_measurement_id=self._last_measurement[target],
            )
            target = known[0]
            if args:
                args = (target, *args[1:])
            else:
                kwargs = {**kwargs, "target": target}
        result = self._dispatch("measure", args, kwargs)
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

    def _candidate_number(self, binding, mask, *, cleaned):
        """Native find orders by score. OpenVL numbers left to right, including duplicates."""
        from pycocotools import mask as mask_utils

        from ...vision.matching import parts

        data = self.adapter.groundings[binding]["data"]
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
        frame_id = self.adapter.groundings[binding]["source_image_id"]
        frame = self.adapter.frames[frame_id]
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
        # Archive the actual views for comparison without exposing the rejected
        # candidate's coordinates or masks as the original object's geometry.
        candidate = self.identity.rejected if self.identity else None
        for camera, mask in (candidate or thing).masks.items():
            registered = self.host.scene.masks.get(mask.id)
            # A native measure can accept an earlier Mask. Its pixels must not be
            # timestamped with the newer observation, even for a stationary camera.
            ref = None
            if registered is not None:
                _, view = registered
                if (
                    view.cam == camera
                    and view.seq == mask.seq == thing.seq == snap.seq
                    and np.array_equal(view.image, snap.images.get(camera))
                ):
                    ref = self.adapter.register_frame(view.image, camera=camera, phase="native_measurement")
            views[camera] = ref
        self._remember_measurement(thing, selection, next(iter(views.values()), None), views=views)

    def measurement_source(self, thing):
        """Only the exact call can supply a binding to the object ledger."""
        if self._recent:
            row = self._recent[-1]
            if (
                row["measurement_id"] == f"measure_{self.history.call_index}"
                and row["instance_id"] == thing.id
            ):
                return dict(row)
        return {}

    def _remember_measurement(self, thing, selection, frame_id, binding=None, number=None, views=None):
        frame = self.adapter.frames.get(frame_id, {})
        record = {
            "measurement_id": f"measure_{self.history.call_index}",
            "selection": selection,
            "binding_id": binding,
            "candidate_number": number,
            "instance_id": thing.id or None,
            "found": thing.found,
            "source_image_id": frame_id,
            "camera": frame.get("camera"),
            "source_step": frame.get("source_step"),
            "source_seq": frame.get("source_seq"),
            "action_revision": frame.get("action_revision"),
        }
        if self.identity and self.identity.report:
            report = self.identity.report
            if report["status"] == "consistent":
                record["identity_check"] = {"status": "consistent"}
            else:
                record["identity_check"] = report.copy()
            if self.identity.report["status"] in ("conflict", "uncertain"):
                record["identity_conflict"] = self.identity.report["reason"]
        if views is not None:
            record["view_image_ids"] = views
        previous = self._last_measurement.get(thing.id)
        if previous in self.history.aliases:
            record["prior_measurement_id"] = previous
        self._recent.append(record)
        self.adapter.event("measurement_linked", **record)

    def _link_find(self, masks, binding):
        """Link the actual native list, after Scene's score and duplicate filters."""
        if not masks or not self.adapter._routes:
            return
        route = self.adapter._routes[-1]
        if route.get("route_status") != "explicit_mask_list" or route["binding_ids"] != [binding]:
            return
        # Never infer a candidate from index or similarity. Ties stay unknown.
        route["native_masks"] = [
            {
                "index": i,
                "mask_id": m.id,
                "candidate_number": self._candidate_number(binding, m, cleaned=False),
            }
            for i, m in enumerate(masks)
        ]

    def _current_candidate(self, binding_id, candidate_number):
        """Validate a selected full-frame mask against the current observation."""
        from pycocotools import mask as mask_utils

        if binding_id not in self.adapter.groundings:
            raise ValueError("Expected a returned Grounding binding ID")
        if isinstance(candidate_number, bool) or not isinstance(candidate_number, int):
            raise ValueError("candidate_number must be the one-based integer on the mask image")  # noqa: TRY004 - public ValueError contract
        record = self.adapter.groundings[binding_id]
        source = self.adapter.frame_context(record["source_image_id"])
        if not source["current_camera_pixels"] or source["camera"] not in CAMERAS:
            raise ValueError(
                "Candidate geometry requires a current original camera frame; capture fresh Grounding evidence"
            )
        data = record["data"]
        masks, boxes = data.get("masks") or [], data.get("boxes") or []
        if (
            not 1 <= candidate_number <= len(boxes)
            or len(masks) != len(boxes)
            or len(data.get("scores") or []) != len(boxes)
        ):
            raise ValueError("candidate_number must identify an available aligned Grounding mask")
        if data.get("size") != source["size_hw"]:
            raise ValueError("Grounding mask dimensions differ from the original camera frame")
        mask = mask_utils.decode({"size": data["size"], "counts": masks[candidate_number - 1]})
        if mask.shape != tuple(source["size_hw"]) or not mask.any():
            raise ValueError("Selected Grounding mask is empty or malformed")
        self.adapter.frame_store.current_rgb(
            source, "Saved candidate pixels differ from the current camera; capture fresh Grounding evidence"
        )
        return source, data, mask

    def visual_candidate(self, binding_id, candidate_number):
        """Return a current selected-mask pixel without measuring robot geometry."""
        import cv2

        source, _, mask = self._current_candidate(binding_id, candidate_number)
        binary = (mask > 0).astype(np.uint8)
        # Padding treats image edges as boundaries even for a full-frame mask.
        distance = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        choices = np.argwhere(distance == distance.max())
        centre = np.argwhere(binary).mean(axis=0)
        row, col = (int(v) for v in choices[np.argmin(np.sum((choices - centre) ** 2, axis=1))])
        self.adapter.event(
            "visual_candidate_read",
            binding_id=binding_id,
            candidate_number=candidate_number,
            row=row,
            col=col,
            source_image_id=source["image_id"],
        )
        return {
            "row": row,
            "col": col,
            "camera": source["camera"],
            "source": source,
            "candidate_number": candidate_number,
            "mask_area_px": int(binary.sum()),
            "interpretation": "Interior source-mask pixel for robot.to_world before motion. Not world geometry or a grasp pose. Check the returned surface and measurement uncertainty.",
        }

    def locate_candidate(self, binding_id, candidate_number, *, cams="auto"):
        source, data, pixels = self._current_candidate(binding_id, candidate_number)
        query = self.adapter.groundings[binding_id]["query"]
        scene = self.host._need_scene()
        view = scene.view(source["camera"])
        if view.seq != source["source_seq"]:
            raise ValueError("Source frame is no longer registered")
        mask = scene.register(
            view, pixels.astype(bool), query, data["scores"][candidate_number - 1], {"text": query}
        )
        thing = self._dispatch("measure", (mask,), {"cams": cams})
        if self.adapter.measured:
            self.adapter.measured(thing)
        self.adapter.event(
            "selected_mask_geometry",
            binding_id=binding_id,
            candidate_number=candidate_number,
            source_image_id=source["image_id"],
            source_step=source["source_step"],
            primitive_ledger_index=self.history.call_index,
            geometry_payload=public_result(thing),
        )
        self.history.safely(self._link_measurement, thing, binding_id, "explicit", candidate_number)
        return thing
