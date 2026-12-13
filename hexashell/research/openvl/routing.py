# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0. Adapted for native HexaShell.

"""Text-query ambiguity and zoom validation shared with the original OpenVL fusion."""
import copy
import math


def validate_ambiguity_thresholds(score_margin, duplicate_mask_iou):
    """Validate generic routing heuristics; scores are not calibrated odds."""
    for name, value in (("ambiguity_score_margin", score_margin),
                        ("duplicate_mask_iou", duplicate_mask_iou)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number between 0 and 1")
    if duplicate_mask_iou == 0:
        raise ValueError("duplicate_mask_iou must be greater than zero")


def assess_ambiguity(data, *, score_margin=.10, duplicate_mask_iou=.90):
    """Group competitive masks without deleting or renumbering source proposals.

    Highest-score-first representatives merge proposals whose mask IoU reaches
    ``duplicate_mask_iou``. A chain of overlapping proposals does not collapse
    distinct representatives. Neither SAM scores nor this grouping establish
    target identity, correctness or calibrated uncertainty.
    """
    import numpy as np
    from pycocotools import mask as mask_utils

    validate_ambiguity_thresholds(score_margin, duplicate_mask_iou)
    boxes, scores, masks = data.get("boxes") or [], data.get("scores") or [], data.get("masks") or []
    if not (len(boxes) == len(scores) == len(masks)):
        raise ValueError("Grounding boxes/scores/masks must be aligned for ambiguity assessment")
    size = data.get("size")
    decoded, empty = {}, []
    for i, score in enumerate(scores):
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Grounding scores must be finite numbers between 0 and 1")
        mask = np.asarray(mask_utils.decode({"size": size, "counts": masks[i]}), dtype=bool)
        if mask.shape != tuple(size):
            raise ValueError("Grounding mask shape is not the source image shape")
        if mask.any():
            decoded[i] = mask
        else:
            empty.append(i + 1)
    top = max((scores[i] for i in decoded), default=None)
    competitive = [i for i in decoded if top - scores[i] <= score_margin + 1e-12]
    competitive.sort(key=lambda i: (-scores[i], i))
    groups = []
    for index in competitive:
        for group in groups:
            representative = group["representative_number"] - 1
            intersection = np.count_nonzero(decoded[index] & decoded[representative])
            union = np.count_nonzero(decoded[index] | decoded[representative])
            iou = intersection / union
            if iou >= duplicate_mask_iou:
                group["candidate_numbers"].append(index + 1)
                break
        else:
            groups.append({"representative_number": index + 1, "candidate_numbers": [index + 1]})
    return {"choice_required": len(groups) > 1, "top_score": top,
            "score_margin": score_margin, "duplicate_mask_iou": duplicate_mask_iou,
            "competitive_candidate_numbers": [i + 1 for i in competitive],
            "hypothesis_groups": groups, "empty_candidate_numbers": empty,
            "source_candidate_count": len(boxes),
            "reason": ("no_valid_candidates" if not groups else
                       "distinct_competitive_hypotheses" if len(groups) > 1 else "one_competitive_hypothesis"),
            "interpretation": "Uncalibrated score-gap/mask-overlap heuristic; not a guarantee of target identity or correctness. All original candidates remain available."}


def zoom_arguments(args):
    args = copy.deepcopy(args)
    box = args.get('coords')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError('coords must be [x1,y1,x2,y2] in source-image 0–1000 coordinates')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000 for v in box):
        raise ValueError('coords must contain four finite numbers in [0,1000]')
    if not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError('coords require x1<x2 and y1<y2')
    margin = args.get('padding', 50)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
        raise ValueError('padding must be a finite nonnegative number; minimum effective margin is 50')
    args['padding'] = max(50, margin)
    return args, ({'requested_padding': margin, 'effective_padding': 50} if margin < 50 else None)
