"""Compact views of existing evidence. No perception calls or action decisions."""

from .research.gaph import clearance, overflight

GUIDE = {
    "openvl": "Measured Things show .identity (evidence status), .identity_reason and .displacement (mm from reference). Check .current first. A matching number alone cannot prove identity.",
    "gaph": "Straight dry-run moves report .reachable and optional .clearance in mm for the carried box versus measured objects. Negative means estimated overlap. Assumes fixed orientation and stationary obstacles, excludes arm and fingers.",
    "pos": "robot.state() summarizes watched goals and recent closes. Candidate measurements do not confirm identity or contact. robot.history(limit=10,action=None) and robot.progress(goal=None) read the records. pos.remember(name,objects=[top,base]) watches an on relation.",
}


def _goal_summary(goal):
    summary = {
        k: goal[k]
        for k in ("goal", "previous", "previous_step", "current", "reason")
        if k in goal
    }
    if goal["current"] != "unknown":
        return summary
    # A disputed handle can land on the base itself. Never present this
    # measurement as an established fact about the original object.
    evidence = goal.get("evidence", {})
    candidate = {}
    if "native_on" in goal:
        candidate["on"] = goal["native_on"]
    if all(obs["current"] for obs in goal["observations"].values()):
        candidate.update({k: evidence[k] for k in ("xy_mm", "weak") if k in evidence})
    if candidate:
        summary["candidate"] = candidate
    return summary


def annotate(queries, host, name, result, kwargs):
    if name == "measure" and "openvl" in queries.modules and result.id and result.found:
        r = queries.ask(host.snap, "openvl", result.id)
        detail = r["comparison"] or {}
        result.identity = r["status"]
        result.identity_reason = detail.get("reason")
        result.displacement = detail.get("displacement_mm")
    elif name == "state" and queries.pos:
        goals = queries.ask(host.snap, "pos", operation="check")
        result.progress = [_goal_summary(goal) for goal in goals[:4]]
        result.recent_closes = [
            (a["step"], a["arm"], a.get("height_mm"), a["outcome"])
            for a in queries.pos.history(64, "gripper")
            if a.get("goal", 1) <= 0.05
        ][-3:]
    elif name == "goto" and kwargs.get("dry_run") and "gaph" in queries.modules:
        preview(queries, host, result, kwargs)


def preview(queries, host, move, kwargs):
    scene = host.scene
    if not move.dry_run or kwargs.get("path") != "line" or scene is None:
        return
    if any(kwargs.get(k) is not None for k in ("pitch", "yaw", "roll", "grip")):
        return
    carry = _carried(queries, host, move.arm)
    if carry is None:
        return
    item, obstacles, solid, tcp, stale = carry
    start = solid.mean(axis=0)
    end = start + (move.target - tcp)
    result = clearance(item, start, end, obstacles)
    move.clearance = result["gap_mm"]
    move.clearance_sources = {k: v["step"] for k, v in obstacles.items()}
    move.clearance_stale = stale


def carry_route(queries, host, arm, goal, margin, native_hit):
    from .research import gaph

    carry = _carried(queries, host, arm) if host.scene is not None else None
    if carry is None:
        return
    item, obstacles, solid, tcp, stale = carry
    route = gaph.carry_route(item, solid.mean(axis=0), tcp, goal, obstacles, margin)
    route.update(stale=stale, sources={k: v["step"] for k, v in obstacles.items()})
    return route


def _carried(queries, host, arm):
    scene = host.scene
    ids = list(scene.carried.get(arm, {}))
    if len(ids) != 1 or host.driver.holding(arm) is not True:
        return
    key = ids[0]
    if key not in scene.records or scene._carrier(key) != arm:
        return
    row = queries._row(host.snap)
    item = row["last_seen"].get(str(key))
    if not item or not item.get("size"):
        return
    obstacles = {
        k: v
        for k, v in row["last_seen"].items()
        if k != str(key) and v.get("size") and v.get("center")
    }
    solid = scene._solid_now(key, scene.records[key])
    tcp = host.driver.grasp_pose(arm)[:3, 3]
    stale = any(not row["world"][k]["current"] for k in obstacles)
    return item, obstacles, solid, tcp, stale


def cell_evidence(host, queries, changes):
    """Only new evidence from this cell. No new robot calls or movement."""
    lines = []
    modules = queries.modules if queries else ()
    grips = [g for (name, _), g in changes.items() if name == "gripper"]
    measured = [m for (name, _), m in changes.items() if name == "measure"]
    if grips and "pos" in modules:
        closes = [
            a for a in queries.pos.history(64, "gripper") if a.get("goal", 1) <= 0.05
        ]
        if closes:
            lines.append(
                "Recent closes: "
                + ", ".join(
                    f"{a['arm']} step {a['step']} z={a.get('height_mm')}mm {a['outcome']}"
                    for a in closes[-3:]
                )
            )
    else:
        for g in grips:
            if g.goal <= 0.05:
                lines.append(f"{g.arm} close holding={g.holding}")
    if "openvl" in modules:
        for m in measured[-3:]:
            same = (m.step, m.seq) == (
                host.snap.step,
                host.snap.seq,
            ) and not host.snap.pictures_behind
            age = "current" if same else "historical"
            if not m.found:
                lines.append(f"#{m.id} not found")
            elif m.identity != "initial":
                lines.append(
                    f"#{m.id} {age} step {m.step} center={m.center} identity={m.identity} ({m.identity_reason})"
                )
    if "pos" in modules and measured and queries.pos.goals:
        ids = {m.id for m in measured}
        for name, goal in queries.pos.goals.items():
            if ids.intersection(goal[1:3]):
                status = queries.ask(host.snap, "pos", operation="check", goal=name)
                lines.append(f"Goal: {_goal_summary(status)}")
                break
    if (
        "gaph" in modules
        and host.scene is not None
        and (grips or ("motion", None) in changes)
    ):
        for arm in host.scene.carried:
            carry = _carried(queries, host, arm)
            if carry is None:
                continue
            item, obstacles, solid, tcp, stale = carry
            limits = overflight(item, solid[:, 2].min(), tcp[2], obstacles)
            if limits:
                key = max(limits, key=limits.get)
                age = "historical" if stale else "current"
                lines.append(
                    f"{arm} carried box over tallest measured obstacle #{key}: zero vertical gap at pad z~{limits[key]:.4f}m ({age} obstacles, fixed orientation, excludes fingers/arm)"
                )
    return "\n".join(lines) or None
