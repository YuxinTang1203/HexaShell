# Copyright 2026 PyRUA-Lean Contributors. Licensed under Apache-2.0.
"""Minimal GAPH on the current HexaShell measurement. No extra sensing or actions.

Adapted from the PyRUA-Lean minimal_gaph and HexaShell perception adapters.
"""

from __future__ import annotations

import math
import weakref

from ...robot.results import Thing

MINIMAL_GUIDE = """
Use robot.measure(text) or robot.locate_candidate(binding_id, number) on the chosen
OpenVL outline. A single view gives uncertain height. If the measurement suggests a
wrist pose, robot.reobserve(o.id) optionally MOVES there and remeasures the same
instance on arrival. It returns a dict with move and measurement. Without motion,
robot.remeasure(o.id) refreshes from the current images. robot.things may contain
older observations. robot.to_world(cam, (x,y), z=...) uses an assumed height.

Optional GAPH tools use the latest HexaShell measurement. Neither moves the robot.
Fast: p=robot.fast_grasp(o) gives one editable top grip or None. Inspect it.
If appropriate, use robot.goto(**p['pregrasp']) and, after checking the move,
robot.goto(**p['contact']). Close and lift with the normal driver.
The suggestion is approximate. You can change it or choose your own pose.
AGP: w=robot.agp(o) opens calibrated geometry for your own Python reasoning, even
without Fast. Inspect w.cameras, w.mask(cam), w.pixels(cam) (row,col), w.pairs.
Use w.on_plane(cam,rc,z) at an assumed height or w.triangulate(pair_id,rc_a,rc_b)
with corresponding pixels. Both return arrays ['xyz'] and ['valid']. Use valid
points to refine grip location or angle. After motion, remeasure if needed and
check identity before using new geometry. Both helpers also accept o.id.
"""

PICKUP_GUIDE = """
# 3. Pickup controls

Use robot.look('head'), robot.look('left_wrist') or robot.look('right_wrist').
o=robot.measure(text, cams='auto') returns a Thing. Inspect o.found, o.id,
o.center_xyz, o.top, o.size, o.grip_yaw, o.views and o.warning. Check arm state
with robot.state().left or .right, including .at, .angles and .gripper.
robot.goto(arm, xyz, pitch=..., yaw=..., roll=..., path='auto') keeps the grip
unless grip is given. grip='open' opens at the START. path='line' is straight,
'swing' is a joint swing. Use dry_run=True to preview from the actual pose.
Use by=(dx,dy,dz) for relative motion. Check Move.ok, .reached, .blocked, .at,
.angles and .notes. A refused pose needs a different pose, approach or arm.
robot.gripper(arm, 'open') opens. A numeric opening ranges from 0 closed to 1 open.
Use help(robot) for the other native calls.

Check the mask against the task after wrist views or large position changes.
A coarse extent can exceed the width at a local grip. Check the actual arrival,
wrist orientation, blocked flag and notes before continuing. Close with
robot.gripper(arm, 'close') and check holding and width_m. Keep the grip while
lifting. Verify the requested object displacement from contact, allowing for
tracking error and slip. If vertical reach runs out, consider moving inward as
you lift. Preserve the requested hold. Do not release or home unless required.
"""


def pickup_prompt(prompt):
    """Keep the native rules, coordinate system and recovery guide around the short API reference."""
    intro, api, rest = prompt.partition("# 3. The `robot` API\n")
    _, recovery, tail = rest.partition("# 6. Checking and recovering\n")
    if not api or not recovery:
        return prompt
    return intro + PICKUP_GUIDE.strip() + "\n\n" + recovery + tail

GUIDE = """
For a pickup, consider Fast before hand-writing a grip. Both helpers accept a current
measured Thing o or its ID. For remeasurement use robot.measure(o) with the Thing.
p=robot.fast_grasp(o) gives one editable vertical grip or None (missing geometry or yaw).
Both GAPH helpers are optional and read-only. Inspect p before using it. For each leg,
print(robot.goto(**p['pregrasp'], dry_run=True)) or, from the pregrasp, preview p['contact'].
Check Move.reached, notes and alternatives. A preview only checks from the current pose.
Use robot.goto(**p['pregrasp']) if suitable. Check actual arrival, identity and clearance
before robot.goto(**p['contact']). Keep the support clearance when editing a grip,
especially for thin objects. Remeasure and refresh the plan if the target may have moved.
Close separately at contact. If holding, avoid opening on a new approach. Keep the actual
heading if the wrist flipped. Preview the lift from contact before changing pitch under load.
When the box is too wide, ambiguous or lacks yaw, consider inspecting a local grip using
w=robot.agp(o). Print w.grip_section() to inspect the Fast contact or pass xyz= and yaw=
to test your own location and closing direction (degrees). This estimates a projected mask
width only. If estimated, inspect centered_xyz[:2] before editing XY on both waypoints.
Inspect w.cameras, w.mask(cam), w.pixels(cam), w.pairs. AGP pixels are
(row,column), the reverse of robot's (x,y). w.on_plane(cam,rc,z) assumes a height.
w.triangulate(pair_id,rc_a,rc_b) requires corresponding points. Both return ['xyz'] and
['valid']. Use valid world points (m) with w.project, w.fit_axis, w.fit_plane, w.extent
or w.slice_points. Motion or new measurements invalidate w. A plan is a static copy.
"""

TASK_GUIDE = """
For a pickup use robot.task_geometry(o, lift_m=desired_rise). Omit arm to allow either empty arm.
Without lift_m the 0.10 m clearance probe is not a task requirement. Candidates test straight
pregrasp, contact, trial_lift (up to 30 mm) and lift paths. Check actual arrival and blockage
before closing. Only lift if holding. Preview each leg from its actual start. Lift waypoints
keep the grip and specify absolute heights. trial_only means the final vertical lift failed.
Optional tilt_preview changes orientation. Check grip, object tilt tolerance and obstacles.
After a trial, recheck from the actual pose. Do not replay the predicted tilt blindly.
These checks cannot verify contact, obstacle clearance or actual object displacement.
For two freshly measured objects use robot.task_geometry(o,'stack',reference=base) for
offset, overlap and support estimates, or 'compare_size' with metric='height', 'length',
'width' or 'volume'. A box fit is not proof of contact, stability, identity or task success.
If status is needs_observation, obtain a clearer view before relying on the estimates.
"""


class Gaph:
    """One per episode. Only server-side Scene records can supply geometry."""

    def __init__(self, host, log, *, minimal=False, adaptive=False):
        self.host = host
        self.log = log
        self.minimal = minimal
        self.adaptive = adaptive
        self.center_advice = False
        self.box_priors = {}
        self.held_pose = None
        self.map = None
        if not minimal:
            from .scene_map import SceneMap
            self.map = SceneMap(host, log)
        self._versions = {}
        self._failed = {}
        self.failure_history = None
        self.log(dict(kind="gaph_initialized", options=dict(
            profile="minimal" if minimal else "extended", motion="hexashell")))

    def dispatch(self, name, args, kwargs):
        from ...kernel.host import CallFailed

        method = {"gaph_fast": self._fast, "gaph_agp": self._agp, "gaph_check": self._check,
                  "gaph_query": self._query}.get(name)
        if self.map:
            if name == "gaph_scene":
                method = self.map.view
            elif name == "gaph_path":
                from .planning import check_path
                from functools import partial
                method = partial(check_path, self)
            elif name == "gaph_grasps":
                from .planning import plan_grasps
                from functools import partial
                method = partial(plan_grasps, self)
        if (self.minimal or self.adaptive) and name == "gaph_view_pose":
            method = self._view_pose
        if method is None or (self.minimal and name == "gaph_query"):
            raise CallFailed("RobotError", f"Unknown GAPH operation {name!r}")
        try:
            return method(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            raise CallFailed("TypeError" if isinstance(exc, TypeError) else "ValueError", str(exc)) from None

    def _view_pose(self, identity):
        thing = self._current(identity)
        pose = self.host.scene.records[thing.id].view_pose
        if not pose:
            raise ValueError("No current wrist-view suggestion for this measurement")
        if not self.minimal and self.host.driver.holding(pose["arm"]) is not False:
            raise ValueError("Wrist view requires an empty arm. Check the grip first.")
        return dict(pose, xyz=list(pose["xyz"]))

    def _query(self, identity, **kwargs):
        from .query import task_geometry

        result = task_geometry(self, self._current(identity), **kwargs)
        self.log(dict(kind="gaph_query", **result))
        return result

    def measured(self, result):
        """Failed remeasurements can leave the last good Thing in Scene.records."""
        if self.map and isinstance(result, Thing):
            self.map.observe(result)
        if isinstance(result, Thing) and result.id and not result.found and self.host.scene is not None:
            old = next((t for t in self.host.scene.things() if t.id == result.id), None)
            if old is not None:
                self._failed[result.id] = weakref.ref(old)

    def _current(self, identity):
        if self.host.scene is None:
            raise ValueError("GAPH requires a HexaShell scene. Enable perception first.")
        if type(identity) not in (int, str):
            raise ValueError("Pass a measured Thing or its id")
        thing = next((t for t in self.host.scene.things() if str(t.id) == str(identity)), None)
        snap = self.host.snap
        if (thing is None or not thing.found or getattr(snap, "pictures_behind", 0)
                or thing.step != snap.step or thing.seq != snap.seq
                # A native multi-mask result can inherit its first view's seq.
                # The center and yaw depend on the whole measurement.
                or any(mask.seq != snap.seq for mask in thing.masks.values())
                or (thing.id in self._failed and self._failed[thing.id]() is thing)):
            raise ValueError("Measure this instance in the current view first")
        return thing

    def is_current(self, thing):
        """True only for the actual, still-current Scene measurement, including same-step renewals."""
        if not isinstance(thing, Thing):
            return False
        try:
            return self._current(thing.id) is thing
        except ValueError:
            return False

    def _geometry(self, thing):
        """Minimal Fast heights in metres, also respecting this rig's fingertip clearance."""
        from ...motion.ik import lowest_z
        from ...motion.pose import rotation_of

        rig = self.host.rig
        center, top, yaw = thing.center_xyz, thing.top, thing.grip_yaw
        support = thing.on_z if thing.on_z is not None else rig.table_z
        if (center is None or len(center) != 3 or top is None or yaw is None
                or not all(map(math.isfinite, (*center, top, yaw, support)))):
            return None
        support = max(rig.table_z, support)
        if self.minimal:
            return center[0], center[1], top + .090, max(top - .020, support + .015), yaw
        if top <= support:
            return None
        floor = max(support + .015, lowest_z(rotation_of(90., yaw, 0.), rig))
        contact_z = max(top - .020, floor)
        if contact_z >= top + .090:
            return None
        return center[0], center[1], top + .090, contact_z, yaw

    def _section_hint(self, thing, geometry):
        """Use the same registered masks and closing line as the public AGP tool."""
        from .workspace import GeometryWorkspace

        try:
            data = self._workspace(thing, geometry)
            section = GeometryWorkspace(**data, check_current=lambda: None).grip_section()
        except (KeyError, ValueError):
            return " Mask section unavailable. Recheck the view."
        if section["status"] != "estimated":
            return f" Mask section unknown ({section['reason']}). Check the contact in another view."
        margin = section["min_side_margin_m"] * 1000
        width = section["projected_width_m"] * 1000
        dx, dy = [(c - p) * 1000 for c, p in zip(section["centered_xyz"][:2], geometry[:2])]
        text = (f" Conditional mask slice at z={geometry[3]:.4f} m, yaw={geometry[4]:.1f} deg: "
                f"width {width:.1f} mm, minimum side margin {margin:.1f} mm, "
                f"midpoint offset XY ({dx:+.1f},{dy:+.1f}) mm. Verify before editing.")
        if margin <= 0:
            text += " The projected section does not clear both jaws. Test a different center or angle."
        return text

    def hint(self, thing):
        """Short, advisory feedback derived only from the current public Thing and the rig."""
        if not self.is_current(thing):
            return ""
        identity = thing.id
        prefix = f"Thing#{identity}: "
        if (thing.on or "").startswith("held by "):
            return (prefix + f"reported {thing.on}. Check retention and preview a lift or transport "
                    "from the actual pose. Executing a Fast approach opens the gripper.")
        geometry = self._geometry(thing)
        if geometry is None:
            missing = thing.grip_yaw is None or not math.isfinite(thing.grip_yaw)
            reason = "no grip yaw" if missing else "incomplete or inconsistent geometry"
            return (prefix + f"Fast unavailable ({reason}). Check the masks with w=robot.agp({identity}). "
                    "Test w.grip_section(xyz=point, yaw=angle) using your own estimates.")
        if len(thing.views) == 1:
            prefix += "Single view. Check height and identity before relying on this grip. "
        width = thing.size[1] if thing.size is not None else None
        gap = self.host.rig.gripper.open_gap_m
        section = self._section_hint(thing, geometry)
        if width is not None and width > gap:
            return (prefix + f"Box width {1000 * width:.0f} mm exceeds opening {1000 * gap:.0f} mm. "
                    f"Inspect a local slice with print(robot.agp({identity}).grip_section()). "
                    "A projected width alone cannot establish a grasp." + section)
        support = max(self.host.rig.table_z, thing.on_z or self.host.rig.table_z)
        z = geometry[3]
        advice = (f"Thin target. Keep the vertical contact floor z={z:.4f} m when editing."
                  if z > thing.top - .020 and z >= support + .015 else "Keep contact above the support.")
        return (prefix + f"Optional p=robot.fast_grasp({identity}). If p, preview "
                f"robot.goto(**p['pregrasp'], dry_run=True). {advice}" + section)

    def _fast(self, identity, *, arm=None):
        thing = self._current(identity)
        if arm is not None and arm not in self.host.rig.arms:
            raise ValueError("arm must be left or right")
        plan = self.fast_plan(thing, arm)
        self.log(dict(kind="minimal_fast", instance_id=str(thing.id), step=thing.step, plan=plan))
        return plan

    def fast_plan(self, thing, arm=None):
        """Build a cheap, editable reference without choosing an operation or issuing a tool call."""
        geometry = self._geometry(thing)
        plan = None
        if geometry:
            x, y, pre_z, contact_z, yaw = geometry
            # RoboDojo places the left base at negative world x and the right at positive x.
            # Leave roll unspecified so Driver v2 can use its symmetric wrist alternative.
            params = dict(arm=arm or ("left" if x < 0 else "right"), pitch=90., yaw=yaw, grip="open")
            plan = dict(pregrasp=dict(**params, xyz=[x, y, pre_z]),
                        contact=dict(**params, xyz=[x, y, contact_z], path="line"))
        return plan

    def _workspace(self, thing, geometry):
        frames = {}
        for name, mask in thing.masks.items():
            registered, view = self.host.scene.mask_and_view(mask)
            if (registered.seq != thing.seq or view.seq != thing.seq or view.cam != name
                    or registered.pixels.shape != view.image.shape[:2]):
                continue
            frames["cam_" + name] = dict(k=view.camera.matrix(), pose=view.camera.pose.copy(),
                                         mask=registered.pixels.copy(), robot=view.blind.copy())
        if not frames:
            raise ValueError("No registered mask in this view")
        if self.minimal:
            return dict(frames=frames, center=thing.center_xyz, snapshot_id=(thing.id, thing.step))
        section = dict(open_gap_m=self.host.rig.gripper.open_gap_m, center=thing.center_xyz,
                       xyz=(geometry[0], geometry[1], geometry[3]) if geometry else None,
                       yaw=thing.grip_yaw)
        return dict(frames=frames, center=thing.center_xyz, snapshot_id=(thing.id, thing.step),
                    section=section)

    def scene_constraints(self, thing):
        """Use current measurements and separately marked retained neighbours."""
        from .query import _complete, _error

        rig = self.host.rig
        obstacles = []
        for other in self.host.scene.things():
            if other.id == thing.id or not self.is_current(other) or not _complete(other):
                continue
            if other.grip_yaw is None and not other.round:
                continue
            obstacles.append(dict(instance_id=other.id, center=list(other.center_xyz), size=list(other.size),
                                  yaw=other.grip_yaw or 0., error_m=_error(other) or 0.))
        if self.map:
            seen = {thing.id, *(o["instance_id"] for o in obstacles)}
            obstacles.extend(o for o in self.map.obstacles(seen) if o["state"]=="retained")
        return dict(error_m=_error(thing), top_z=thing.top, obstacles=obstacles,
                    support_z=max(rig.table_z, thing.on_z if thing.on_z is not None else rig.table_z),
                    tip_offset_m=rig.tip_reach - rig.grasp_reach)

    def _agp(self, identity):
        thing = self._current(identity)
        data = self._workspace(thing, None if self.minimal else self._geometry(thing))
        if not self.minimal:
            data["section"].update(self.scene_constraints(thing), live_scene=True,
                                   complete_views=len(data["frames"]) == len(thing.masks) == len(thing.views))
        # Two AGP handles opened on the same measurement may coexist. A new
        # Thing at the same step must invalidate both, even with identical pixels.
        previous, version = self._versions.get(thing.id, (None, 0))
        if previous is None or previous() is not thing:
            version += 1
            self._versions[thing.id] = weakref.ref(thing), version
        self.log(dict(kind="minimal_agp", instance_id=str(thing.id), step=thing.step, cameras=list(data["frames"])))
        return dict(data, version=version)

    def _check(self, identity, version, *, scene=False):
        thing = self._current(identity)
        ref, current = self._versions.get(thing.id, (None, None))
        if ref is None or ref() is not thing or version != current:
            raise ValueError("Measurement replaced. Reopen the geometry workspace")
        if scene and not self.minimal:
            return self.scene_constraints(thing)["obstacles"]
