# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""OpenVL capability clients, using the active Scene's SAM3 client and CPU Zoom."""
import base64
import io

import numpy as np
from PIL import Image

from ...vision.overlay import render


def _render_candidates(image, masks):
    """Number the exact source masks in binding order, without loading a second ML runtime."""
    pixels = np.asarray(image.convert("RGB"))
    outlines = [(m.astype(bool), str(i + 1)) for i, m in enumerate(masks)]
    result, _ = render(pixels, cam="OpenVL", outlines=outlines)
    out = io.BytesIO()
    Image.fromarray(result).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


class LocalZoomClient:
    """Run the upstream CPU crop backend without a router round trip."""

    def execute(self, tool_name, args, *, tool_call_id):
        from openvlharness.services.envelope import _build_success_payload
        from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool

        return _build_success_payload(tool_name, tool_call_id, Zoom_In_Tool().execute(**args))


class LocalGroundingClient:
    """Apply the current Scene's SAM3 service even to historical/derived frames."""

    def __init__(self, host, min_score=0.2):
        self.host = host
        self.min_score = min_score
        self.proposals = None

    def execute(self, tool_name, args, *, tool_call_id):
        from openvlharness.services.envelope import _build_success_payload
        from openvlharness.services.tools.image_utils import load_image_base64
        import pycocotools.mask as mask_utils

        if tool_name != "Visual_Grounding_Tool":
            raise ValueError(f"Unsupported local grounding tool: {tool_name!r}")
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty object name or noun phrase")
        # Native capability resolves registered image IDs into this inline field.
        # No fallback to a live camera or invented local image path is performed.
        image = load_image_base64(args.get("image_base64"))
        pixels = np.array(image, dtype=np.uint8, copy=True)
        scene = self.host._need_scene()
        if self.proposals is not None:
            prompt, original, candidates = self.proposals
            if query.strip() != prompt or not np.array_equal(pixels, original):
                raise ValueError("The routed proposals and their source image do not match")
        else:
            candidates = scene.sam.segment(pixels, text=query.strip(), min_score=self.min_score, max_masks=8)
        width, height = image.size
        rows = []
        for candidate in candidates:
            mask = np.asarray(candidate.mask)
            # HexaShell uses inclusive boxes, OpenVL uses exclusive right and bottom.
            x0, y0, x1, y1 = candidate.box
            box = (x0, y0, x1 + 1, y1 + 1)
            score = candidate.score
            if (mask.shape != (height, width) or not mask.any()
                    or not np.isfinite(box).all()
                    or score is None or not np.isfinite(score) or not 0 <= score <= 1
                    or not 0 <= box[0] < box[2] <= width
                    or not 0 <= box[1] < box[3] <= height):
                raise ValueError("SAM3 returned an invalid or unaligned pixel candidate")
            if score < self.min_score:
                continue
            binary = np.asfortranarray(mask > 0, dtype=np.uint8)
            rle = mask_utils.encode(binary)
            rows.append(([float(v) for v in box], float(score), binary,
                         {"size": [height, width], "counts": rle["counts"].decode("ascii")}))
        # A stable left-to-right order keeps the visible numbers aligned with
        # boxes, scores and masks; it does not establish cross-frame identity.
        rows.sort(key=lambda item: (item[0][0], item[0][1]))
        boxes = [row[0] for row in rows]
        scores = [row[1] for row in rows]
        masks = [row[2] for row in rows]
        rles = [row[3] for row in rows]
        model = "sam3-image-hexashell-upstream"
        result = {
            "model": model, "prompt": query.strip(),
            "pred_boxes": boxes, "pred_scores": scores,
            "pred_masks": [rle["counts"] for rle in rles],
            "orig_img_h": height, "orig_img_w": width, "num_masks": len(rows),
            "rendered_image_b64": _render_candidates(image, masks) if rows else "",
        }
        return _build_success_payload(tool_name, tool_call_id, result, meta={
            "execution": "local_shared_sam3", "min_score": self.min_score,
            "coordinates": "source-image pixel xyxy; no world geometry",
            "candidate_policy": "all nonempty candidates above threshold; overlaps retained",
            "processor_scoring": "unchanged scores from " + model,
        })
