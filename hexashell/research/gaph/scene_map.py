"""Persistent, versioned geometry in the native world frame, without owning perception."""

from copy import deepcopy
import math

import numpy as np

from .query import _complete, _error


class SceneMap:
    """Preserve observations separately from predictions. Predictions never authorize grasping."""

    def __init__(self, host, log):
        self.host = host
        self.log = log
        self.objects = {}
        self.traces = {}
        self.revision = 0

    def observe(self, t):
        if not t.id:
            return
        old = self.objects.get(t.id, {})
        self.revision += 1
        if not t.found or not _complete(t):
            if old:
                old.update(state="unknown", reason="measurement_failed", revision=self.revision)
            return
        usable = (
            not t.warning
            and len(t.masks) >= 2
            and set(t.masks) == set(t.views)
            and all(mask.seq == t.seq for mask in t.masks.values())
            and _error(t) is not None
        )
        row = dict(
            instance_id=t.id,
            label=t.label,
            step=t.step,
            seq=t.seq,
            revision=self.revision,
            center=list(t.center_xyz),
            size=list(t.size),
            yaw=t.grip_yaw,
            round=t.round,
            error_m=_error(t),
            state="measured" if usable else "uncertain",
            reason="current" if usable else "weak_measurement",
            support=t.on,
            top=t.top,
        )
        if old:
            row["displacement_m"] = math.dist(row["center"], old["center"])
        self.objects[t.id] = row

    def begin(self):
        self.traces = {arm: [] for arm in self.host.rig.arms}
        self.sample()

    def sample(self):
        for arm, trace in self.traces.items():
            trace.append(self.host.driver.grasp_pose(arm)[:3, 3].copy())

    def _exposed(self, row, span):
        # Segment versus expanded box. Use a diagonal bound for unknown rotations.
        radius = np.linalg.norm(row["size"][:2]) / 2 + (row["error_m"] or 0.01)
        for arm, points in self.traces.items():
            if len(points) < 2:
                continue
            p = np.asarray(points) - row["center"]
            allowance = np.array([radius, radius, row["size"][2] / 2]) + span.get(arm, 0.10)
            lo, hi = np.minimum(p[1:], p[:-1]), np.maximum(p[1:], p[:-1])
            if ((lo <= allowance) & (hi >= -allowance)).all(axis=1).any():
                return True
        return False

    def advance(self, record, held, loaded):
        if not record["stateful"]:
            self.traces.clear()
            return
        self.revision += 1
        changes = {}
        span = {}
        for row in self.objects.values():
            if row.get("arm"):
                span[row["arm"]] = (
                    0.10
                    + math.dist(row["center"], self.traces[row["arm"]][0])
                    + np.linalg.norm(row["size"]) / 2
                )
        for i, row in self.objects.items():
            prev = row["state"]
            side = next((a for a, j in loaded.items() if j == i), None)
            old_arm = row.pop("arm", None)
            if side:
                fit = held.get(side, {})
                row["arm"] = side
                if (
                    fit.get("instance_id") == i
                    and fit.get("center_xyz") is not None
                    and fit.get("status") in ("observed", "predicted")
                ):
                    row.update(
                        center=list(fit["center_xyz"]),
                        yaw=fit.get("yaw"),
                        error_m=fit["uncertainty_m"],
                        state="carried",
                        reason="hand_relative_prediction",
                        support=None,
                        top=None,
                    )
                else:
                    row.update(state="unknown", reason="unverified_hold")
            elif old_arm:
                row.update(state="unknown", reason="release_or_lost_hold")
            elif prev in ("measured", "retained"):
                if self._exposed(row, span) or record["summary"].get("dropped_arms"):
                    row.update(state="unknown", reason="possible_disturbance")
                else:
                    row.update(state="retained", reason="outside_hand_trace")
            if prev != row["state"] or side:
                row["revision"] = self.revision
                changes[i] = row["state"]
        self.traces.clear()
        if changes:
            self.log(dict(kind="gaph_scene_update", step=self.host.snap.step, changes=changes))

    def view(self, identity=None):
        rows = []
        for i, source in self.objects.items():
            if identity is not None and str(identity) != str(i):
                continue
            item = deepcopy(source)
            if item["state"] == "measured" and (
                item["seq"] != self.host.snap.seq
                or item["step"] != self.host.snap.step
                or self.host.snap.pictures_behind
            ):
                item.update(state="retained", reason="frame_changed")
            item["requires_measurement"] = item["state"] != "measured"
            item["age_steps"] = max(0, self.host.snap.step - item["step"])
            rows.append(item)
        if identity is not None and not rows:
            raise ValueError("Unknown measured instance")
        return dict(
            step=self.host.snap.step,
            revision=self.revision,
            objects=rows,
            refresh_ids=[r["instance_id"] for r in rows if r["requires_measurement"]],
        )

    def obstacles(self, exclude=()):
        out = []
        for obj in self.view()["objects"]:
            if obj["instance_id"] in exclude or obj["state"] not in ("measured", "retained", "uncertain"):
                continue
            if obj["yaw"] is None and not obj["round"]:
                obj["size"][:2] = [math.hypot(*obj["size"][:2])] * 2
            obj.update(yaw=obj["yaw"] or 0.0, error_m=(obj["error_m"] or 0.01))
            out.append(obj)
        return out
