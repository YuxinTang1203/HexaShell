"""Re-run recorded OpenVL text queries on their original PNGs, without a policy or simulator."""

import argparse
import base64
import json
from pathlib import Path
from types import SimpleNamespace

from hexashell.research.openvl.backend import LocalGroundingClient
from hexashell.research.openvl.routing import assess_ambiguity
from hexashell.vision.sam3_client import Sam3Client


def replay(folder, client):
    archive = folder / "openvl_visual"
    manifest = json.loads((archive / "manifest.json").read_text())
    for binding, record in manifest["groundings"].items():
        expected = record["data"]
        frame = record["source_image_id"]
        if not frame.startswith("frame_") or not frame[6:].isdigit():
            raise ValueError("Not an archived frame ID")
        raw = (folder / "openvl_visual" / (frame + ".png")).read_bytes()
        args = dict(query=expected["query"], image_base64=base64.b64encode(raw).decode("ascii"))
        result = client.execute("Visual_Grounding_Tool", args, tool_call_id=frame)["result"]
        boxes, scores = result["pred_boxes"], result["pred_scores"]
        size = [result["orig_img_h"], result["orig_img_w"]]
        decision = assess_ambiguity(dict(size=size, boxes=boxes, scores=scores, masks=result["pred_masks"]))
        aligned = size == expected["size"] and boxes == expected["boxes"]
        same_scores = len(scores) == len(expected["scores"]) and all(
            abs(a - b) <= .00005 for a, b in zip(scores, expected["scores"])
        )
        yield dict(run=folder.name, frame=frame, binding=binding, query=expected["query"], count=len(scores),
                   masks_in_order=result["pred_masks"] == expected["masks"],
                   boxes_in_order=aligned, scores_match=same_scores,
                   choice_required=decision["choice_required"],
                   candidates=decision["competitive_candidate_numbers"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Local SAM3 endpoint")
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    sam = Sam3Client(args.url)
    try:
        client = LocalGroundingClient(SimpleNamespace(_need_scene=lambda: SimpleNamespace(sam=sam)))
        matches = []
        for root in args.roots:
            for manifest in sorted(root.rglob("openvl_visual/manifest.json")):
                folder = manifest.parent.parent
                if not (folder / "result.json").is_file():
                    continue
                for row in replay(folder, client):
                    print(json.dumps(row), flush=True)
                    matches.append(row["boxes_in_order"] and row["scores_match"] and row["masks_in_order"])
        if not matches or not all(matches):
            raise SystemExit("No comparable events or at least one mismatch")
    finally:
        sam.close()


if __name__ == "__main__":
    main()
