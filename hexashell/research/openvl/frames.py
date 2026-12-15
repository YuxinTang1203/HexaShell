# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""Frame aliases, camera lineage and projections from verified current pixels."""

import base64
import copy
import hashlib
import io

import numpy as np
from PIL import Image

from ...state import CAMERAS


class FrameStore:
    """Share one capture timeline with the native host and OpenVL memory."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.host = adapter.host
        self.history = adapter.history
        self.frames = {}
        self._geometry_contexts = {}

    def begin(self):
        self._geometry_contexts.clear()

    def geometry_contexts(self):
        for context in self._geometry_contexts.values():
            if context.get("image_id"):
                source = self.frame_context(context["image_id"])
                context.update(
                    source=source,
                    current_camera_pixels=source["current_camera_pixels"],
                    status="current" if source["current_camera_pixels"] else "historical",
                )
            yield context

    def register_frame(self, data, *, camera=None, phase, parent=None):
        """Alias each capture separately, even when OpenVL deduplicates identical RGB."""
        if not isinstance(data, bytes):
            buf = io.BytesIO()
            Image.fromarray(data).save(buf, format="PNG")
            data = buf.getvalue()
        ref = f"frame_{len(self.frames) + 1:04d}"
        url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        native = self.adapter.memory.register_image(url, aliases=(ref,), provenance=phase)
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        source = self.frames[parent] if parent else None
        snap = self.host.snap
        self.frames[ref] = {
            "image_id": ref,
            "native_image_id": native,
            "camera": source["camera"] if source else camera,
            "phase": phase,
            "size_hw": [height, width],
            "parent_image_id": parent,
            "source_step": source["source_step"] if source else snap.step,
            "source_seq": source["source_seq"] if source else snap.seq,
            "pictures_behind": source["pictures_behind"] if source else snap.pictures_behind,
            "action_revision": source["action_revision"] if source else self.adapter.revision,
            "delivery_step": snap.step,
            "is_original_camera_frame": camera is not None and parent is None,
            "file": f"{ref}.png",
        }
        if self.adapter.root is not None:
            self.history.safely((self.adapter.root / f"{ref}.png").write_bytes, data)
        self.history.safely(self.history.frame, ref, self.frames[ref])
        return ref

    def _frame_bytes(self, ref):
        url, _, _ = self.adapter.memory.resolve_image(self.frames[ref]["native_image_id"])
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
        frame["actions_since_capture"] = self.adapter.revision - frame["action_revision"]
        snap = self.host.snap
        frame["current_camera_pixels"] = bool(
            frame["is_original_camera_frame"]
            and frame["actions_since_capture"] == 0
            and frame["source_step"] == snap.step
            and frame["source_seq"] == snap.seq
            and not frame["pictures_behind"]
            and not snap.pictures_behind
        )
        frame["current_at_delivery"] = frame["current_camera_pixels"]
        return frame

    def capture_look(self, kind, image, caption):
        # robot.look may draw marks, crop, zoom or tile. Exact raw frames alone
        # can support candidate selection. Match the named camera and its pixels.
        cam = caption.removeprefix("look: ").split(" ", 1)[0]
        if (
            kind != "look"
            or cam not in self.host.snap.images
            or not np.array_equal(image, self.host.snap.images[cam])
        ):
            cam = None
        ref = self.history.safely(self.register_frame, image, camera=cam, phase="look")
        self.adapter._attach(kind, image, f"{caption} [{ref}]" if ref else caption)
        self.adapter._delivered.append(ref)

    def deliver(self, payload):
        for ref in payload.get("images", ()):
            with Image.open(io.BytesIO(self._frame_bytes(ref))) as image:
                rgb = np.array(image.convert("RGB"))
            context = self.frame_context(ref)
            self.adapter._attach("openvl", rgb, f"{ref} {context['phase']} from step {context['source_step']}")
            self.adapter._delivered.append(ref)
            if context["current_camera_pixels"]:
                self.host.looked[context["camera"]] = self.host.snap

    def camera_context(self, camera):
        previous = self._geometry_contexts.get(camera, {}).get("image_id")
        pixels = self.host.snap.images[camera]
        if previous and self.frame_context(previous)["current_camera_pixels"]:
            with Image.open(io.BytesIO(self._frame_bytes(previous))) as image:
                if np.array_equal(pixels, np.asarray(image)):
                    return
        ref = self.register_frame(pixels, camera=camera, phase="camera_meta_request")
        self._geometry_contexts[camera] = {
            "camera": camera,
            "image_id": ref,
            "coordinate_contract": "camera-to-world, optical -z, +y up. Pixel order is row,col for visual_project.",
            "projection_hint": "robot.visual_project(image_id, row, col, plane_z) assumes your plane height.",
        }

    def current_rgb(self, source, mismatch):
        """Metadata alone cannot detect changed pixels with unchanged step and sequence."""
        current = np.asarray(self.host._image(source["camera"]))
        with Image.open(io.BytesIO(self._frame_bytes(source["image_id"]))) as image:
            original = np.asarray(image.convert("RGB"))
        if current.ndim != 3 or not np.array_equal(current[..., :3], original):
            raise ValueError(mismatch)
        return original

    def visual_project(self, image_id, row, col, plane_z, *, pixel_sigma_px=1.0, plane_sigma_m=None):
        """Project a current original-image pixel onto a caller-supplied z plane."""
        from .geometry import calibrated_view, project_to_plane

        if not isinstance(image_id, str):
            raise ValueError("Expected an image_id from a returned frame")  # noqa: TRY004 - public ValueError contract
        source, seen = self.frame_context(image_id), set()
        while source["phase"] == "grounding_annotation":
            if source["image_id"] in seen or not source["parent_image_id"]:
                raise ValueError("Incomplete or cyclic annotation source lineage")
            seen.add(source["image_id"])
            parent = self.frame_context(source["parent_image_id"])
            if parent["size_hw"] != source["size_hw"]:
                raise ValueError("Annotation dimensions differ from its original camera image")
            source = parent
        if not source["current_camera_pixels"] or source["camera"] not in CAMERAS:
            raise ValueError(
                "visual_project requires a current original camera frame; crops/stale frames are not supported"
            )
        original = self.current_rgb(
            source, "Saved image pixels differ from the current camera; capture a fresh frame"
        )
        camera = self.host.cameras_now([source["camera"]])[source["camera"]]
        metadata = {
            "intrinsic_matrix": camera.matrix().tolist(),
            "extrinsic_matrix": camera.pose.tolist(),
            "shape": [camera.height, camera.width],
        }
        view = calibrated_view(metadata)
        if list(view.shape) != source["size_hw"]:
            raise ValueError("Camera calibration shape differs from the original image")
        # Public calibration reads must not turn a historical capture into current evidence.
        if not self.frame_context(source["image_id"])["current_camera_pixels"]:
            raise ValueError("Scene changed while reading camera calibration")
        result = project_to_plane(
            view, row, col, plane_z, pixel_sigma_px=pixel_sigma_px, plane_sigma_m=plane_sigma_m
        )
        result.update(
            source=source,
            requested_image_id=image_id,
            calibration=copy.deepcopy(metadata),
            calibration_convention="camera_to_world; optical -z; +y up; original row,col pixels",
            source_rgb_sha256=hashlib.sha256(np.ascontiguousarray(original).tobytes()).hexdigest(),
        )
        self.adapter.event("visual_plane_projection", **copy.deepcopy(result))
        return result
