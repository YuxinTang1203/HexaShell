# Copyright 2026 PyRUA-Lean Contributors. Licensed under Apache-2.0.
"""Minimal GAPH on the current HexaShell measurement. No extra sensing or actions.

Adapted from the PyRUA-Lean minimal_gaph and HexaShell perception adapters.
"""

from __future__ import annotations

import math
import weakref

from ...robot.results import Thing


GUIDE = """
Optional GAPH tools use the latest successful robot.measure result o. Neither moves the robot.
p=robot.fast_grasp(o) returns one editable, unchecked top grip or None. Inspect it.
You can preview robot.goto(**p['pregrasp'], dry_run=True). If appropriate, use
robot.goto(**p['pregrasp']) and, after checking arrival, robot.goto(**p['contact']).
Close and lift with the normal driver. The plan is a copy and can become stale.
w=robot.agp(o) opens calibrated geometry even without Fast. Inspect w.cameras,
w.mask(cam), w.pixels(cam), w.pairs. AGP pixels use (row,column), the reverse of
robot's (x,y). w.on_plane(cam,rc,z) at an assumed height and
w.triangulate(pair_id,rc_a,rc_b) on corresponding points return arrays ['xyz']
and ['valid']. Use valid world points (m) with w.project, w.fit_axis, w.fit_plane,
w.extent or w.slice_points. After moving or remeasuring, check identity and reopen w.
"""


class Gaph:
    """One per episode. Only server-side Scene records can supply geometry."""

    def __init__(self, host, log):
        self.host = host
        self.log = log
        self._versions = {}
        self._failed = {}
        self.log(dict(kind="gaph_initialized", options=dict(profile="minimal", motion="hexashell")))

    def dispatch(self, name, args, kwargs):
        from ...kernel.host import CallFailed

        method = {"gaph_fast": self._fast, "gaph_agp": self._agp, "gaph_check": self._check}.get(name)
        if method is None:
            raise CallFailed("RobotError", f"Unknown GAPH operation {name!r}")
        try:
            return method(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            raise CallFailed("TypeError" if isinstance(exc, TypeError) else "ValueError", str(exc)) from None

    def measured(self, result):
        """Failed remeasurements can leave the last good Thing in Scene.records."""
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
        if (thing is None or not thing.found or getattr(snap, "pictures_behind", 0) or thing.step != snap.step or thing.seq != snap.seq
                or (thing.id in self._failed and self._failed[thing.id]() is thing)):
            raise ValueError("Measure this instance in the current view first")
        return thing

    def _fast(self, identity, *, arm=None):
        thing = self._current(identity)
        if arm is not None and arm not in self.host.rig.arms:
            raise ValueError("arm must be left or right")
        center, top, yaw = thing.center_xyz, thing.top, thing.grip_yaw
        base = self.host.rig.table_z
        plan = None
        if (center is not None and top is not None and yaw is not None
                and all(map(math.isfinite, (*center, top, yaw)))):
            support = max(base, thing.on_z or base)
            x, y = center[:2]
            params = dict(arm=arm or ("left" if x < 0 else "right"), pitch=90., yaw=yaw, grip="open")
            plan = dict(pregrasp=dict(**params, xyz=[x, y, top + .090]),
                        contact=dict(**params, xyz=[x, y, max(top - .020, support + .015)], path="line"))
        self.log(dict(kind="minimal_fast", instance_id=str(thing.id), step=thing.step, plan=plan))
        return plan

    def _agp(self, identity):
        thing = self._current(identity)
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
        # Two AGP handles opened on the same measurement may coexist. A new
        # Thing at the same step must invalidate both, even with identical pixels.
        previous, version = self._versions.get(thing.id, (None, 0))
        if previous is None or previous() is not thing:
            version += 1
            self._versions[thing.id] = weakref.ref(thing), version
        self.log(dict(kind="minimal_agp", instance_id=str(thing.id), step=thing.step, cameras=list(frames)))
        return dict(frames=frames, center=thing.center_xyz, snapshot_id=(thing.id, thing.step), version=version)

    def _check(self, identity, version):
        thing = self._current(identity)
        ref, current = self._versions.get(thing.id, (None, None))
        if ref is None or ref() is not thing or version != current:
            raise ValueError("Measurement replaced. Reopen the geometry workspace")
