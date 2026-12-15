# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""OpenVL tool schemas, argument validation and native evidence conversion."""

import base64
import copy

from jsonschema import validate
from openvlharness.contracts import VirtualCall

from ...state import CAMERAS
from ...vision.cameras import check_cam
from .routing import zoom_arguments


def specs(capabilities):
    out = []
    for name in ("Visual_Grounding_Tool", "Zoom_In_Tool"):
        spec = copy.deepcopy(capabilities[name].schema["function"])
        params = spec["parameters"]
        props = params["properties"]
        props["image_id"]["description"] = "An exact returned frame ID. Historical images stay historical."
        if name == "Visual_Grounding_Tool":
            spec["description"] = (
                "Find ALL matching candidates in an RGB image using SAM3; returns boxes, scores and "
                "a numbered mask image. Use to distinguish/count similar objects, check which object "
                "a query selected, or inspect visibility before choosing an action. Candidates are "
                "hypotheses, not identities or proof of contact. With no image_id, captures the current camera."
            )
            props["camera"] = {
                "type": "string",
                "enum": [*CAMERAS, *("cam_" + c for c in CAMERAS)],
                "description": "Current camera, default first overview camera; exclusive with image_id.",
            }
        else:
            spec["description"] = (
                "Inspect an image region. Prefer binding_id + candidate_number from Grounding to avoid "
                "coordinate conversion. Alternatively use image_id + coords in the declared coord_space. "
                "A crop retains its source time and does not measure world geometry."
            )
            props.update(
                {
                    "binding_id": {
                        "type": "string",
                        "description": "Grounding binding ID; use with candidate_number.",
                    },
                    "candidate_number": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "The one-based number printed on the Grounding mask image.",
                    },
                    "coord_space": {
                        "type": "string",
                        "enum": ["normalized_1000", "pixels"],
                        "default": "normalized_1000",
                    },
                }
            )
            props["coords"].update(
                minItems=4,
                maxItems=4,
                description="[x1,y1,x2,y2] in coord_space (default normalized_1000); no nested list.",
            )
            props["padding"].update(
                default=50,
                minimum=0,
                description="Normalized 0–1000 margin; default 50, smaller values explicitly raised to 50.",
            )
            params.pop("required", None)
            params["oneOf"] = [
                {"required": ["binding_id", "candidate_number"]},
                {"required": ["image_id", "coords"]},
            ]
        params["additionalProperties"] = False
        out.append({"name": name, "description": spec["description"], "input_schema": params})
    out.append(
        {
            "name": "Recall_Images",
            "description": "Actually view 1–4 saved images together, e.g. initial and current frames to compare changes. "
            "Returns image pixels and source times; does not move, capture new frames or judge task completion.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "image_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4}
                },
                "required": ["image_ids"],
                "additionalProperties": False,
            },
        }
    )
    return out


def selection_hint(row):
    if not row["source"]["current_camera_pixels"]:
        return "Historical or derived pixels. Ground the current camera before measuring."
    candidates = row.get("candidates", [])
    if not candidates or not row.get("binding_ids"):
        return "No selectable mask. Check visibility, a different camera or a revised description."
    if row.get("native_masks"):
        return (
            "Inspect the list returned by robot.find. For the chosen zero-based index i, "
            "use robot.measure(masks[i]) on that list now, without repeating the text query. "
            "candidate_number is the separate one-based OpenVL number."
        )
    binding = row["binding_ids"][0]
    number = "1" if len(candidates) == 1 else "n"
    prefix = "" if len(candidates) == 1 else f"Inspect numbers 1–{len(candidates)} and choose n. "
    return prefix + f"Use o = robot.locate_candidate({binding!r}, {number}), then check o.found."


def _zoom(adapter, args):
    if "binding_id" in args:
        if "image_id" in args or "coords" in args or "coord_space" in args:
            raise ValueError("Use binding_id+candidate_number OR image_id+coords")
        binding, index = args.pop("binding_id"), args.pop("candidate_number")
        if binding not in adapter.groundings:
            raise ValueError("Unknown Grounding binding_id")
        row = adapter.groundings[binding]
        boxes = row["data"].get("boxes_normalized") or []
        if not 1 <= index <= len(boxes):
            raise ValueError(f"candidate_number must be from 1 to {len(boxes)}")
        args.update(image_id=row["source_image_id"], coords=boxes[index - 1])
    else:
        if "candidate_number" in args:
            raise ValueError("candidate_number requires binding_id")
        space = args.pop("coord_space", "normalized_1000")
        if space == "pixels":
            height, width = adapter.frame_context(args["image_id"])["size_hw"]
            box = args["coords"]
            if any(v < 0 or v > (width if i % 2 == 0 else height) for i, v in enumerate(box)):
                raise ValueError("Pixel bbox is outside the source image")
            args["coords"] = [v / (width if i % 2 == 0 else height) * 1000 for i, v in enumerate(box)]
    return zoom_arguments(args)


def _payload(adapter, name, result, context):
    source = context["image_id"]
    payload = {
        "source": context,
        "data": copy.deepcopy(result.data),
        "artifact_refs": [{"kind": r.kind, "id": r.id} for r in result.artifact_refs],
        "evidence": [],
        "images": [],
        "image_contexts": [],
    }
    if not result.ok:
        payload["error"] = result.error
    aliases = {}
    for part in result.evidence:
        if part.get("type") == "text":
            payload["evidence"].append(part["text"])
        elif part.get("type") == "image_url":
            url = part["image_url"]
            url = url["url"] if isinstance(url, dict) else url
            data_url, _, _ = adapter.memory.resolve_image(url)
            if data_url:
                data = base64.b64decode(data_url.split(",", 1)[1])
                ref = adapter.register_frame(
                    data,
                    phase="grounding_annotation" if name == "Visual_Grounding_Tool" else "crop",
                    parent=source,
                )
                aliases[adapter.frames[ref]["native_image_id"]] = ref
                payload["images"].append(ref)
                payload["image_contexts"].append(adapter.frame_context(ref))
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
    return payload


def _grounding(adapter, payload, query, result):
    source = payload["source"]["image_id"]
    refs = [r.id for r in result.artifact_refs if r.id in adapter.memory.state.bindings.bindings]
    payload["binding_ids"] = refs
    data = result.data
    payload["candidates"] = [
        {"number": i + 1, "box_px": box, "score": (data.get("scores") or [])[i]}
        for i, box in enumerate(data.get("boxes") or [])
    ]
    payload["interpretation"] = (
        "Candidate regions may overlap or include false positives. Select by visual evidence; their count is not a verified object count."
    )
    payload["evidence"] = [
        t.replace(
            f"grounded {len(payload['candidates'])} objects",
            f"returned {len(payload['candidates'])} candidate regions",
        )
        for t in payload["evidence"]
    ]
    for ref in refs:
        adapter.groundings[ref] = {
            "source_image_id": source,
            "data": copy.deepcopy(result.data),
            "query": query,
        }
        adapter.history.safely(adapter.history.grounding, ref, source)
    # Mask arrays/RLE stay in memory; canonical boxes/scores remain visible.
    if isinstance(payload["data"], dict):
        payload["data"].pop("masks", None)
    payload["selection_hint"] = selection_hint(payload)


def invoke(adapter, name, args):
    validate(args, next(s["input_schema"] for s in adapter.specs() if s["name"] == name))
    args = copy.deepcopy(args)
    if name == "Recall_Images":
        refs = args["image_ids"]
        contexts = [adapter.frame_context(r) for r in refs]
        adapter.event("image_recall", image_ids=refs)
        return {"images": refs, "image_contexts": contexts, "pixels_delivered": bool(refs)}
    if name == "Visual_Grounding_Tool":
        if "camera" in args and "image_id" in args:
            raise ValueError("Choose a current camera OR a stored image_id")
        camera = check_cam(args.pop("camera", CAMERAS[0]))
        if "image_id" not in args:
            args["image_id"] = adapter.register_frame(
                adapter.host._image(camera), camera=camera, phase="explicit_grounding_capture"
            )
    else:
        args, adjustment = _zoom(adapter, args)
    source = args["image_id"]
    context = adapter.frame_context(source)
    native_args = {**args, "image_id": context["native_image_id"]}
    adapter.calls += 1
    result = adapter.capabilities[name].invoke(
        VirtualCall(f"visual_{adapter.calls}", name, native_args), adapter.memory
    )
    adapter.event("native_capability", name=name, ok=result.ok, source_image_id=source)
    payload = _payload(adapter, name, result, context)
    if name == "Visual_Grounding_Tool" and result.ok:
        _grounding(adapter, payload, args["query"], result)
    elif name == "Zoom_In_Tool" and adjustment:
        payload["argument_adjustment"] = adjustment
    return payload
