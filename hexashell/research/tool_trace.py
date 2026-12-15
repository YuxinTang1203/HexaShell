"""Bounded public tool receipts and image provenance for one research cell."""

from ..kernel.host import brief
from ..robot.host import BOTH_ARGS
from ..robot.results import Both, Grip, Homing, Move, Thing

_POSITIONAL = {
    "goto": ("arm", "xyz"),
    "gripper": ("arm", "opening"),
    "home": ("arm",),
    "both": ("left", "right"),
    "wait": ("n",),
    "gaph_scene": ("instance_id",),
    "gaph_grasps": ("instance_id",),
    "gaph_path": ("arm","waypoints"),
    "gaph_fast": ("instance_id",),
    "gaph_query": ("instance_id",),
    "gaph_view_pose": ("instance_id",),
    "wrist_view_pose": ("instance_id",),
    "adaptive_memory": ("instance_id",),
    "adaptive_status": ("arm",),
    "adaptive_confirm": ("arm",),
    "adaptive_held_pose": ("arm",),
    "adaptive_carry": ("arm",),
    "adaptive_approach": ("instance_id",),
    "adaptive_operation": ("arm",),
    "adaptive_recovery_check": ("arm",),
    "adaptive_focus": ("instance_id",),
    "gaph_agp": ("instance_id",),
    "measure": ("target",),
    "openvl_remeasure": ("instance_id",),
    "openvl_locate_candidate": ("binding_id", "candidate_number"),
    "look": ("cams",),
    "find": ("cam", "text"),
}


def _parameters(name, args, kwargs):
    return {**dict(zip(_POSITIONAL.get(name, ()), args)), **kwargs}


def _arguments(name, args, kwargs):
    data = _parameters(name, args, kwargs)

    def public(k, v):
        # Preserve a moving gripper's command when a paired Move has no Grip.goal.
        if name == "both" and k in ("left", "right") and isinstance(v, dict) and v.keys() <= BOTH_ARGS:
            return _arguments("goto", (), v)
        if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 200):
            return v
        if isinstance(v, (tuple, list)) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
            return v
        return brief((v,), {})

    return {k: public(k, v) for k, v in data.items() if v is not None}


def _summary(value, *, arrival=False):
    """Public return fields only. In particular a planned path has no executed steps."""
    if isinstance(value, Both):
        return {arm: _summary(getattr(value, arm), arrival=arrival) for arm in ("left", "right")}
    fields = (
        "arm",
        "reached",
        "blocked",
        "dropped",
        "lag_mm",
        "err_mm",
        "err_deg",
        "at",
        "angles",
        "holding",
        "opening",
        "goal",
        "width_m",
        "refused",
        "dry_run",
        "alternatives",
        "found",
        "id",
        "center_xyz",
        "top",
        "grip_yaw",
        "step",
        "notes",
    )
    if isinstance(value, (Move, Homing)) and value.dropped_arms:
        fields += ("dropped_arms",)
    if isinstance(value, (Move, Grip)) and value.halt:
        # The shared exception identifies the stop type, but only the
        # individual receipts tell us which side(s) stopped.
        fields += ("halt",)
    if isinstance(value, Thing):
        fields += ("label", "size", "on", "on_z", "warning", "why_missing", "views", "seq")
    if arrival and isinstance(value, Move):
        fields += ("target", "target_angles")
        if getattr(value, "alternative_preview", None):
            fields += ("alternative_preview",)
    if isinstance(value, Move) and value.release_report:
        fields += ("release_report",)
    return {k: getattr(value, k) for k in fields if hasattr(value, k)}


def current_measurement(thing, snap):
    """A measurement and all of its masks must describe this camera snapshot."""
    return bool(
        thing.found
        and not snap.pictures_behind
        and thing.seq == snap.seq
        and thing.step == snap.step
        and all(mask.seq == snap.seq for mask in thing.masks.values())
    )


def picture_sources(pictures, call, *, raw, cameras):
    """Preserve tool ordering so motion later in a cell can invalidate earlier frames."""
    for index, pic in enumerate(pictures):
        source = {"call": call, "current_at_delivery": raw}
        if raw and index < len(cameras):
            source.update(camera=cameras[index], current_camera_pixels=True)
        yield pic.number, source


def delivered_images(pictures, sources, visual, aliases):
    """Join OpenVL image aliases without promoting a lagged or annotated capture."""
    delivered = []
    for i, pic in enumerate(pictures):
        source = sources.get(pic.number, {}).copy()
        if visual and i < len(aliases):
            alias = aliases[i]
            ctx = visual.frame_context(alias)
            eligible = source.get("current_at_delivery", True)
            source.update(ctx, image_id=alias)
            if not eligible:
                source["current_at_delivery"] = False
            if not ctx.get("current_camera_pixels") or ctx.get("pictures_behind", 0):
                source["current_at_delivery"] = False
        source["picture"] = pic.number
        delivered.append((pic.caption, pic.data, source))
    return delivered
