# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from the original composition parity tests for the native HexaShell adapter.
"""Compare PoS against a reference checkout on shared, deterministic public observations.

Run from the HexaShell root using the original project's environment:
    python -B bench/check_pos_parity.py --reference ../pos-openvl-perception-transfer-study

The reference code is only imported by this optional check. No simulator, network,
or robot calls are made. This tests contract and state parity, not model performance.
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def reviewer(*, role, prompt, payload, images):
    """A fixed valid state with a persistent unmet goal triggers trapping recovery."""
    if role == "pos_belief":
        return copy.deepcopy(payload["previous_belief"])
    if role != "pos_sentinel":
        raise AssertionError(f"Unexpected review stage {role}")
    return {
        "accepted": True,
        "progress": False,
        "issues": [],
        "progress_reason": "Object still on the table.",
        "directive": {
            "goal_id": "a-root",
            "mode": "act",
            "next_step": "Pick up the block.",
            "decision_critical_missing": None,
            "why_change": "Try a different angle.",
        },
    }


def check(a, b, key):
    if a != b:
        raise AssertionError(f"Mismatch in {key}: {a!r} vs {b!r}")


def compare(reference):
    source = reference.resolve() / "source/src"
    if not (source / "pyrualean/composite_harness.py").is_file():
        raise ValueError(
            "Expected a transfer-study checkout containing source/src/pyrualean/composite_harness.py"
        )
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(source)]
    from pyrualean.arms import ArmResult
    from pyrualean.composite_harness import CompositeHarness

    from hexashell.research.pos import Pos

    counts = {"schemas": 0, "state_transitions": 0, "scheduler_decisions": 0, "visual_handoffs": 0}
    with TemporaryDirectory() as scratch:
        kit = SimpleNamespace(
            arm="cells",
            workspace=Path(scratch) / "workspace",
            finish=None,
            evidence_adapter=SimpleNamespace(frames={}),
            robo=SimpleNamespace(_ledger=SimpleNamespace(records=[]), CAMERAS={}, IMAGE_ARTIFACTS={}),
        )
        initial = {"head": b"initial"}
        cfg = {
            "kind": "openvl_pos_reflact",
            "pos": {},
            "reflact": {"enabled": False},
            "openvl": {
                "enabled": True,
                "config": str(reference / "source/integrations/migrations/openvl/capabilities_visual.yml"),
            },
        }
        task = "Pick up the red block."
        old = CompositeHarness(kit, cfg, task, initial)
        new = Pos(task, initial, lambda _: None)
        for final, role in (
            (False, "pos_belief"),
            (False, "pos_repair"),
            (False, "pos_sentinel"),
            (True, "pos_sentinel"),
        ):
            old.finish_requested = new.finish_requested = final
            check(old.response_schema(role), new.response_schema(role), role)
            counts["schemas"] += 1
        old.finish_requested = new.finish_requested = False
        for i in range(6):
            old.before_request(reviewer)
            new.before_request(reviewer)
            check(old.revision, i + 1, "reference revision")
            check(old.context(), new.context(), "belief and trapping state")
            check(old.decision_context(), new.decision_context(), "audited decision and feedback")
            counts["state_transitions"] += 1
            source_frame = {"image_id": f"frame_{i}", "current_camera_pixels": i % 2 == 0, "source_step": 0}
            packet = {"visual_images": [source_frame], "images": [source_frame["image_id"]]}
            old.after_tool("python", ArmResult({"stdout": "look", **packet}, [b"image"]), [])
            new.after_cell("look", [], [(source_frame["image_id"], b"image", source_frame)], visual=packet)
            check(old.visual_handoff(), new.visual_handoff(), "current and historical pixel links")
            counts["visual_handoffs"] += 1
        if not new.health["trapped"]:
            raise AssertionError("Stationary episode failed to trigger recovery")
        # Same pacing boundaries and stale-state branches as test_composite_parity.py.
        for spent, remaining in [
            (0, 5400),
            (232, 4453),
            (414, 4172),
            (623.1386202406138, 3702.49),
            (752.613, 3378),
            (910.825, 3000),
            (733, 1100),
            (1000, 500),
        ]:
            for trigger in ("initial", "error", "stale", "normal"):
                for state in (old, new):
                    state.sequence = 15
                    state.motion_epoch = 3
                    state.error_event = trigger == "error"
                    state.important_event = False
                    state.schedule.attempted = trigger != "initial"
                    state.schedule.last_sequence = 7 if trigger == "stale" else 13
                    state.schedule.last_elapsed = 1227.931
                limits = {
                    "spent": spent,
                    "remaining": remaining,
                    "total": 5400,
                    "auxiliary": 1080,
                    "round_limit": 480,
                    "minimum": 240,
                }
                check(old.maintenance_plan(**limits), new.maintenance_plan(**limits), "maintenance admission")
                counts["scheduler_decisions"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(compare(parser.parse_args().reference), indent=2))
