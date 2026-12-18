"""Measured components of a relation, independent of its aggregate estimate."""

from math import dist, isfinite

from .world import same_frame, sample


def components(row, goal, *, gaph=False):
    kind, a, b, *radius = goal
    x = sample(row, a, partial=True)
    y = None if kind == "at" else sample(row, b, partial=True)
    info = {}
    # Keep each endpoint's provenance, including when only one is visible.
    keys = [str(a)] if kind == "at" else [str(a), str(b)]
    for key, measurement in zip(keys, (x, y)):
        state = row["world"].get(key, {})
        source = {"position": state.get("position", "unseen")}
        if not measurement and source["position"] in ("weak", "observed") and not state.get("attributes"):
            source["position"] = "expired"
        if measurement:
            source.update(
                views=measurement["views"],
                err_mm=measurement["err_mm"],
                height=state["attributes"]["height"],
                appearance=state["appearance"],
            )
        elif state.get("last_position"):
            source["last_seen_step"] = state["last_position"]["step"]
        info.setdefault("sources", {})[key] = source
    if x and y and not same_frame(x, y):
        info["frame_mismatch"] = True
    for arm, grasp in row.get("grasps", {}).items():
        if grasp["handle"] == a:
            info.setdefault("grasp_history", {})[arm] = grasp
    if kind == "on":
        info.update(contact=None, stable=None)
        if x:
            info["native_on"] = x.get("on")
    if not x or (kind != "at" and not y) or info.get("frame_mismatch"):
        return info
    target = b if kind == "at" else y["center"]
    info["seq"] = x["seq"]
    info["xy_mm"] = round(1000 * dist(x["center"][:2], target[:2]), 1)
    info["dz_mm"] = round(1000 * (x["center"][2] - target[2]), 1)
    if radius:
        info["distance_mm"] = round(1000 * dist(x["center"], target), 1)
        info["limit_mm"] = round(1000 * radius[0], 1)
    else:
        if gaph and kind == "on":
            from .research.gaph import measure

            info.update(measure(x, y))
        sizes = x.get("size"), y.get("size")
        if all(s and len(s) == 3 and isfinite(s[2]) and s[2] > 0 for s in sizes):
            # Signed fitted-box gap, not a physical separation (especially on nesting objects).
            info["box_gap_mm"] = round(1000 * (x["center"][2] - target[2] - sum(s[2] for s in sizes) / 2), 1)
    info["weak"] = any(row["world"][k]["position"] == "weak" for k in keys)
    info["appearance_disagrees"] = any(
        row["world"][k].get("appearance") in ("mixed", "changed") for k in keys
    )
    return info


def partial_note(index, info):
    if "xy_mm" not in info:
        return None
    if "distance_mm" in info:
        text = f"distance {info['distance_mm']:g} mm vs {info['limit_mm']:g} mm"
    else:
        text = f"XY offset {info['xy_mm']:g} mm, Δz {info['dz_mm']:+g} mm, contact unknown"
    if "inset_mm" in info:
        text += f", fitted footprint inset {info['inset_mm']:+g} mm ({info['shape_source']})"
    for handle, source in info["sources"].items():
        if source["position"] == "weak":
            count = len(set(source["views"] or []))
            text += f", #{handle} weak ({count} view{'s' if count != 1 else ''})"
            if source["height"] == "inherited":
                text += ", height from history"
        if source.get("appearance") in ("changed", "mixed"):
            text += f", #{handle} appearance differs"
    return f"{index}: measured {text}"
