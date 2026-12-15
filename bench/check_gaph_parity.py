"""Optional numerical comparison with archived RoboDojo RGB measurements.

Run with Python from the original transfer-study environment, for example:

    python bench/check_gaph_parity.py --reference ../pos-openvl-perception-transfer-study

The reference checkout and archives are only needed for this comparison. No model,
robot, simulation, or generated files are involved. These are geometry checks, not
a task success estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _minimal_pair(host, target, archived, frames):
    """Run the frozen two-tool installer, substituting only its episode and motion wiring."""
    from unittest.mock import patch

    from hexashell.research.gaph import Gaph
    from hexashell.research.gaph.proxy import MinimalGaphMixin
    from hexashell.research.gaph.workspace import MinimalWorkspace
    from hexashell.robot.proxy import Robot
    from pyrualean import minimal_gaph

    class MinimalRobot(MinimalGaphMixin, Robot):
        pass

    kit = SimpleNamespace(robo=SimpleNamespace(OPEN=-1))
    harness = SimpleNamespace(provenance={}, prompt=lambda: "")
    provider = SimpleNamespace(
        host=host, log=lambda event: None, _thing=lambda identity: target if str(target.id) == str(identity) else None,
        shared_frames=lambda thing: archived,
        primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": target.step})),
    )
    with patch.object(minimal_gaph, "bind_planner"), patch.object(minimal_gaph, "install_native"):
        minimal_gaph.install(kit, harness, provider)
    current = MinimalRobot(Gaph(host, provider.log, minimal=True).dispatch)
    for arm in (None, "left", "right"):
        expected = kit.robo.fast_grasp(str(target.id), arm=arm)
        if expected:
            for leg in expected.values():
                assert leg.pop("gripper") == kit.robo.OPEN
                leg["grip"] = "open"
        np.testing.assert_equal(current.fast_grasp(target, arm=arm), expected)
    old = kit.robo.agp(str(target.id))
    new = MinimalWorkspace(frames, target.center, (target.id, target.step), check_current=lambda: None)
    return old, new


def compare(reference, paths, *, minimal=False):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(reference / "source/src")]
    from hexashell.motion.rig import ROBODOJO
    from hexashell.research.gaph import Gaph
    from hexashell.research.gaph.proxy import Robot
    from hexashell.research.gaph.workspace import GeometryWorkspace
    from hexashell.robot.results import Thing

    from pyrualean.geometry_program import legal_pairs
    from pyrualean.geometry_workspace import GeometryWorkspace as ReferenceWorkspace
    from pyrualean.hexashell_grasp import measured_top
    from pyrualean.hosts.robodojo_sight import View

    equal = np.testing.assert_equal
    counts = Counter()
    layouts = Counter()
    for path in paths:
        def load(entry):
            return np.load(path.parent / entry["npy"], allow_pickle=False)

        for record in map(json.loads, path.read_text().splitlines()):
            if (record.get("kind") != "primary" or not record["measurement"].get("found")
                    or not record.get("frames")):
                continue
            m = record["measurement"]
            target = Thing(id=int(record["instance_id"]), label=m["label"], found=True,
                           center_xyz=m["center_xyz"], grip_yaw=m["grasp_yaw"], top=m["top_z"],
                           step=record["source_step"], on_z=m.get("support_z"))
            host = SimpleNamespace(scene=SimpleNamespace(things=lambda: [target]), rig=ROBODOJO,
                                   snap=SimpleNamespace(seq=target.seq, step=target.step))
            plan = Robot(Gaph(host, lambda event: None).dispatch).fast_grasp(target)
            pose = measured_top(m, max(ROBODOJO.table_z, target.on_z or ROBODOJO.table_z))
            if pose and target.grip_yaw is not None and np.isfinite(target.grip_yaw):
                equal(plan["contact"]["xyz"], pose[0])
                equal(plan["pregrasp"]["xyz"], pose[1])
                counts["fast_poses"] += 1
            else:
                equal(plan, None)
                counts["fast_unavailable"] += 1

            archived = {}
            frames = {}
            for name, frame in record["frames"].items():
                v = frame["view"]
                k, pose = v["K"], load(v["camera_to_world"])
                mask, robot = load(frame["mask"]), load(frame["robot"])
                archived[name] = dict(view=View(k, pose, v["shape"]), mask=mask, robot=robot)
                frames[name] = dict(k=k, pose=pose, mask=mask, robot=robot)
            snapshot = (target.id, target.step)
            data = dict(snapshot_id=snapshot, sources={}, legal_pairs=legal_pairs(archived, target.center))
            old = ReferenceWorkspace(archived, data, check_current=lambda: None)
            if minimal:
                target.size = (m["length_m"], m["width_m"], m["height_m"])
                target.views = m["camera_views"]
                old, baseline = _minimal_pair(host, target, archived, frames)
                counts["minimal_fast_comparisons"] += 3
            section = dict(open_gap_m=ROBODOJO.gripper.open_gap_m,
                           xyz=plan["contact"]["xyz"] if plan else None, yaw=target.grip_yaw)
            new = GeometryWorkspace(frames, target.center, snapshot, check_current=lambda: None, section=section)
            # This optional overlay is new. Track its coverage separately from
            # comparisons against the original Fast and AGP implementations.
            check = new.grip_section()
            if check["status"] == "estimated":
                assert check["projected_width_m"] > 0 and np.isfinite(check["centered_xyz"]).all()
                np.testing.assert_allclose(check["opening_margin_m"] + check["projected_width_m"],
                                           ROBODOJO.gripper.open_gap_m)
                counts["section_estimated"] += 1
            else:
                assert check["status"] == "unknown" and check["projected_width_m"] is None
                counts["section_unknown_" + check["reason"]] += 1
            if minimal:
                new = baseline
            equal(old.cameras, new.cameras)
            equal(old.pairs, new.pairs)
            layouts[path.parents[2].name] += 1
            counts["measurements"] += 1
            for cam in old.cameras:
                counts["frames"] += 1
                equal(old.mask(cam), new.mask(cam))
                pixels = old.pixels(cam)
                counts["target_pixels"] += len(pixels)
                equal(pixels, new.pixels(cam))
                hit = old.on_plane(cam, pixels, target.top)
                equal(hit, new.on_plane(cam, pixels, target.top))
                xyz = hit["xyz"][hit["valid"]][:200]
                if len(xyz):
                    equal(old.project(cam, xyz), new.project(cam, xyz))
                    equal(old.fit_axis(xyz), new.fit_axis(xyz))
                    equal(old.fit_plane(xyz), new.fit_plane(xyz))
                    equal(old.extent(xyz, [1, 1, 0]), new.extent(xyz, [1, 1, 0]))
                    equal(old.slice_points(xyz, [1, 1, 0], .3, .9), new.slice_points(xyz, [1, 1, 0], .3, .9))
                    counts["fit_points"] += len(xyz)
            for key, (a, b) in old.pairs.items():
                rc_a = old.project(a, target.center)["rc"]
                rc_b = old.project(b, target.center)["rc"]
                equal(old.triangulate(key, rc_a, rc_b), new.triangulate(key, rc_a, rc_b))
                counts["stereo_pairs"] += 1
    if not counts["measurements"]:
        raise ValueError("Archive contains no primary measurements with masks")
    return dict(status="matched", layouts=layouts, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Root of the original transfer study")
    parser.add_argument("--minimal", action="store_true", help="Also exercise PyRUA minimal_gaph.install and both arms")
    parser.add_argument("--panel", type=Path, help="Defaults to outputs/reach/pickup-six-v1 under the reference")
    args = parser.parse_args()
    reference = args.reference.resolve()
    panel = args.panel or reference / "outputs/reach/pickup-six-v1"
    paths = sorted(panel.glob("*/fast_deferred/geometry-inputs/events.jsonl"))
    if not paths or not (reference / "source/src/pyrualean").is_dir():
        print(json.dumps(dict(status="skipped", reason="Reference source or panel absent",
                              reference=str(reference), panel=str(panel))))
        return
    print(json.dumps(compare(reference, paths, minimal=args.minimal), sort_keys=True))


if __name__ == "__main__":
    main()
