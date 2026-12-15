"""Read-only native IK, alternative openings, approach and retreat selection."""

from collections import Counter
from copy import deepcopy

import numpy as np

from ...geometry import homogeneous
from ...motion import ik
from ...motion.driver import MotionError, parse_opening, stretch
from ...motion.pose import angles_of, rotation_of
from .arm_sweep import validate_arm_trajectory
from .constraints import _poses, check_constraints
from .workspace import GeometryWorkspace


def _width(driver, arm):
    return min(0.089, driver.rig.gripper.gap(float(driver.now.arms[arm].gripper), driver.squeezing(arm)))


def _sweep(gaph, paths, gaps, excluded):
    driver = gaph.host.driver
    carried = {
        arm: gaph.held_pose.envelope(arm) if gaph.held_pose else None
        for arm in driver.chains
        if driver.holding(arm) is not False
    }
    ignored = excluded | {item["instance_id"] for item in carried.values() if item}
    obstacles = gaph.map.obstacles(ignored)
    if max(map(len, paths.values())) > 512 or len(obstacles) > 128:
        return dict(
            status="needs_observation",
            reason="path_or_scene_limit",
            advice="Split the path or inspect the scene.",
        )
    for arm in driver.chains:
        if arm not in paths:
            paths[arm] = [driver.now.arms[arm].joints]
            gaps[arm] = _width(driver, arm)
    check = validate_arm_trajectory(
        driver.chains, paths, gaps, obstacles=obstacles, support_z=driver.rig.table_z, carried=carried
    )
    check["checked_ids"] = [o["instance_id"] for o in obstacles]
    check["retained_ids"] = [o["instance_id"] for o in obstacles if o.get("state") == "retained"]
    check["unlocated_ids"] = [
        r["instance_id"]
        for r in gaph.map.view()["objects"]
        if r["state"] == "unknown" and r["instance_id"] not in ignored
    ]
    return check


def native_plan_hook(gaph, name, params, pending):
    """Observe the exact joint commands before a goto, or the synchronized pair of previews."""
    driver = gaph.host.driver
    specs = (
        {side: params.get(side) for side in driver.chains}
        if name == "both"
        else {params.get("arm"): params}
        if isinstance(params.get("arm"), str)
        else {}
    )
    expected = {a for a, s in specs.items() if isinstance(s, dict) and set(s) != {"grip"}}
    plans = {}

    def collect(arm, path, opening):
        plans[arm] = (path, opening)
        if not plans.keys() >= expected:
            return
        count = max(len(p) for p, _ in plans.values())
        paths, gaps = {}, {}
        for a, (p, goal) in plans.items():
            if name == "both" and params.get("together"):
                p = [p[0], *stretch(p[1:], p[0], count - 1)]
            paths[a] = p + [p[-1]] * (count - len(p))
            gap = min(0.089, driver.rig.gripper.gap(goal, False))
            gaps[a] = [_width(driver, a)] + [gap] * (count - 1)
        for a, s in specs.items():
            if a not in paths and s:
                paths[a] = [driver.now.arms[a].joints] * count
                gaps[a] = [_width(driver, a)] + [driver.rig.gripper.gap(parse_opening(s["grip"]), False)] * (
                    count - 1
                )
        excluded = {r.report["instance_id"] for r in pending.values() if "instance_id" in r.report}
        try:
            check = _sweep(gaph, paths, gaps, excluded)
        except ValueError as exc:
            # Driver owns motion errors. Advisory geometry must represent missing model inputs explicitly.
            check = dict(
                status="needs_observation",
                reason="invalid_sweep_inputs",
                detail=str(exc),
                advice="Check arm calibration, gripper and object dimensions before relying on the path.",
            )
        collect.result = check
        check["excluded_targets"] = sorted(excluded)
        for review in pending.values():
            review.report["arm_sweep"] = check
        gaph.log(dict(kind="gaph_arm_sweep", step=gaph.host.snap.step, arms=sorted(plans), **check))

    collect.result = None
    return collect


def check_path(
    gaph, arm, waypoints, *, target=None, constraints=(), T_hand_tool=None, error_m=0.0, error_deg=0.0
):
    """Check actual joint-space interpolation and achieved tool-centre positions, without dispatching."""
    driver = gaph.host.driver
    if (
        not isinstance(arm, str)
        or arm not in driver.chains
        or not isinstance(waypoints, (list, tuple))
        or not 1 <= len(waypoints) <= 130
    ):
        raise ValueError("specify a valid arm and 1..130 native absolute waypoints")
    ignore = set()
    if target is not None:
        ignore.add(gaph._current(target).id)
    chain = driver.chains[arm]
    joints = [driver.now.arms[arm].joints.copy()]
    gaps = [_width(driver, arm)]
    poses = []
    for index, leg in enumerate(waypoints):
        if (
            not isinstance(leg, dict)
            or leg.get("arm", arm) != arm
            or not {"xyz", "pitch", "yaw"} <= leg.keys()
            or set(leg) - {"xyz", "pitch", "yaw", "roll", "arm", "grip", "path"}
            or leg.get("path", "line") != "line"
        ):
            raise ValueError("use absolute line waypoints with xyz, pitch, yaw and optional roll and grip")
        xyz = np.asarray(leg["xyz"], float)
        angles = [float(leg.get(k, 0.0)) for k in ("pitch", "yaw", "roll")]
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isfinite(angles).all():
            raise ValueError("expected finite position and angles")
        pose = homogeneous(rotation_of(*angles), xyz)
        (_, _, _, sol), _ = driver._solve(arm, pose, joints[-1], flip=False)
        if not sol.reached or not sol.clear:
            return dict(status="needs_revision", reason="ik_or_clearance", leg=index)
        end = chain.grasp_pose(sol.q)
        path, why = ik.line_path(chain, joints[-1], sol.q, end, driver.speed)
        if path is None:
            return dict(status="needs_revision", reason="line_path", detail=why, leg=index)
        poses.append(end)
        gap = gaps[-1]
        closing = False
        if "grip" in leg:
            try:
                goal = parse_opening(leg["grip"])
                closing = goal <= 0.05
                gap = driver.rig.gripper.gap(goal, False)
            except MotionError as exc:
                raise ValueError(str(exc)) from None
        steps = ik.actions_for(path, driver.speed, empty=driver.holding(arm) is False and not closing)
        if not steps:
            steps = [sol.q]
        joints.extend(steps)
        gaps.extend([gap] * len(steps))
        if len(joints) > 512:
            return dict(status="needs_observation", reason="split_path", leg=index)
    offset = _poses(np.eye(4) if T_hand_tool is None else T_hand_tool)
    if len(offset) != 1:
        raise ValueError("use one T_hand_tool")
    tools = np.asarray(poses) @ offset[0]
    check = check_constraints(tools, constraints, error_m=error_m, error_deg=error_deg)
    sweep = _sweep(gaph, {arm: joints}, {arm: gaps}, ignore)
    status, reason = sweep["status"], sweep["reason"]
    if check["status"] not in ("unchecked", "satisfied"):
        status, reason = check["status"], "constraints"
    return dict(
        status=status,
        reason=reason,
        arm=arm,
        step=gaph.host.snap.step,
        steps=len(joints) - 1,
        excluded_targets=sorted(ignore),
        arm_sweep=sweep,
        constraints=check,
        achieved_poses=np.asarray(poses).tolist(),
        tool_poses=tools.tolist(),
        scope="Read-only straight IK with known rigid payloads. Check actual tracking and physical contact.",
    )


def _opening(model, width):
    low, high = 0.0, 1.0
    if model.gap(high, False) < width:
        return None
    for _ in range(18):
        middle = (low + high) / 2
        if model.gap(middle, False) < width:
            low = middle
        else:
            high = middle
    return high


def plan_grasps(gaph, identity, *, arm=None, limit=3, **options):
    t = gaph._current(identity)
    driver = gaph.host.driver
    if arm is not None and arm not in driver.chains or type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("expected a native arm and 1..8 plans")
    result = dict(instance_id=t.id, step=t.step, seq=t.seq, candidates=[], status="needs_observation")
    if t.warning or len(t.masks) < 2 or set(t.masks) != set(t.views) or (t.on or "").startswith("held by"):
        return dict(result, reason="need_unoccluded_multiview_target")
    data = gaph._workspace(t, gaph._geometry(t))
    if len(data["frames"]) != len(t.masks):
        return dict(result, reason="unregistered_masks")
    data["section"].update(gaph.scene_constraints(t))
    if data["section"]["xyz"] is None and options.get("stations") is None:
        options["stations"] = [t.center_xyz]
    workspace = GeometryWorkspace(**data, check_current=lambda: None)
    if options.get("stations") is None and t.grip_yaw is not None:
        seed = data["section"]["xyz"]
        if workspace.grip_section(seed, t.grip_yaw)["reason"] == "center_not_visible_in_all_masks":
            repair = workspace.refine_grasp(seed, t.grip_yaw)
            result["refinement"] = repair
            if repair["revised"]:
                # Change the default seed only. Caller-supplied stations remain authoritative.
                workspace._section["xyz"] = repair["xyz"]
    candidates = workspace.search_grasps(limit=max(8, limit * 2), **options)
    rejected = Counter(candidates["rejections"])
    result["geometry_feasible"] = candidates["feasible"]
    result["ik_shortlist"] = len(candidates["candidates"])
    sides = [arm] if arm else list(driver.chains)
    for source in candidates["candidates"]:
        opening = _opening(driver.rig.gripper, source["opening_m"])
        if opening is None:
            rejected["opening_limit"] += 1
            continue
        for side in sides:
            if driver.holding(side) is not False:
                rejected["loaded_arm"] += 1
                continue
            p = deepcopy(source)
            legs = [p[k] for k in ("pregrasp", "contact", "retreat")]
            for leg in legs:
                leg["arm"] = side
            for leg in legs[:2]:
                leg["grip"] = opening
            preview = check_path(gaph, side, legs, target=t.id)
            if preview["status"] != "estimated":
                rejected[preview["reason"]] += 1
                continue
            actual = np.asarray(preview["achieved_poses"])
            fit = workspace.validate_grasp(
                actual[1, :3, 3],
                angles_of(actual[1, :3, :3]),
                gap_m=min(data["section"]["open_gap_m"], driver.rig.gripper.gap(opening, False)),
            )
            if fit["status"] != "estimated":
                rejected["achieved_" + fit["reason"]] += 1
                continue
            rules = check_constraints(
                actual[1], options.get("constraints", ()), error_m=data["section"]["error_m"] or 0.0
            )
            if rules["status"] not in ("unchecked", "satisfied"):
                rejected["achieved_constraints"] += 1
                continue
            p.update(
                arm=side,
                preview=preview,
                opening_control=opening,
                achieved_fit=fit,
                achieved_constraints=rules,
            )
            result["candidates"].append(p)
        if len(result["candidates"]) >= limit:
            break
    result["candidates"].sort(key=lambda p: p["preview"]["steps"])
    result["candidates"] = result["candidates"][:limit]
    result.update(
        rejections=dict(rejected),
        evaluated=candidates["evaluated"],
        status="estimated" if result["candidates"] else "no_candidate",
        scope="No movement. Open before approach, verify contact and grip separately. Retreat is an empty-hand preview.",
    )
    return result
