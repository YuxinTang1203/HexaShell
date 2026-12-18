"""Read-only queries over native measurements. No environment or evaluator access."""

from .evidence import measure
from .physical import _handle, _number, estimate
from .progress import Progress
from .records import _plain
from .relations import components
from .shadow import Shadow
from .task_memory import TaskMemory
from .world import sample

LEGACY_OPENVL = "robot.query('openvl', a) compares a remeasured handle with its first clear appearance. Compatibility cannot prove identity."

LEGACY_POS = "robot.query('pos', a, base) checks whether a is on base now and recalls the last clear check of that pair. + match, - mismatch, ? unknown. No stability or completion verdict."

HELP = {
    "openvl": "Every robot.measure updates visual memory. openvl.find(target) is the same measurement. openvl.track(a) returns instance_id for the original when supported, else None. original=False accepts the current candidate without claiming continuity. openvl.compare(a) includes changes from the reference view. Appearance cannot prove identity.",
    "gaph": (
        "gaph.grasp(a, arm='right') returns editable pregrasp/contact kwargs for robot.goto, if status is candidate. Preview with dry_run=True. "
        "gaph.place(a, base, offset=(0,0), yaw=45)['inset_mm'] gives footprint margin, negative means overhang. Offset in world XY metres, optional short-axis yaw in degrees. "
        "gaph.clearance(a, goal_xyz, [obstacle], start=xyz) returns gap_mm along a straight object-center path, fixed orientation, table and listed objects only. Start defaults to measured center. "
        "These are fitted geometry estimates. Missing data can give status only."
    ),
    "pos": "pos.remember('stack', relation='on', objects=[top,base]) watches measured relations (also near with radius in metres). pos.check() returns current and previous estimates. pos.history(10, action='gripper') reads automatic action records with actual height_mm. Omit action for all. No goal approval.",
}


# Preserve the original query-only prompt for replay of archived benchmark requests.
LEGACY_GAPH = "robot.query('gaph', a, base, offset=(0,0), yaw=0) previews a fitted footprint relative to base XY in world metres. Yaw in degrees, defaults to measured short axis. Negative inset means overhang. Historical fits are conditional."


class Queries:
    def __init__(self, names, *, inline=False):
        self.inline = inline
        self.modules = frozenset(n.strip() for n in names.split(",") if n.strip())
        if not self.modules or self.modules - HELP.keys():
            raise ValueError("HEXASHELL_QUERIES expects openvl,gaph,pos or a subset")
        self.identity = None
        self.shadow = Shadow()
        self.history = {}
        self.pos = TaskMemory() if "pos" in self.modules else None
        self.api_guide = "\n".join(
            [
                "Optional queries use measured Things or IDs. No motion or sensing."
                if "openvl" not in self.modules
                else "Optional tools. Only find senses."
            ]
            + [text for name, text in HELP.items() if name in self.modules]
        )

        if inline:
            from .inline import GUIDE
            self.api_guide="\n".join(GUIDE[k] for k in GUIDE if k in self.modules)

    @property
    def guide(self):
        return (
            self.api_guide.replace(HELP["gaph"], LEGACY_GAPH)
            .replace(HELP["openvl"], LEGACY_OPENVL)
            .replace(HELP["pos"], LEGACY_POS)
            .replace(
                "Optional tools. Only find senses.",
                "Optional queries use measured Things or IDs. No motion or sensing.",
            )
        )

    def measure_native(self, host, args, kwargs, log):
        from .research.openvl import IdentityReview

        scene = host.scene
        if scene is None:
            return host.dispatch("measure", args, kwargs)
        if self.identity is None:
            self.identity = IdentityReview(host)
        review = self.identity
        review.report = None

        def associate(thing, **options):
            try:
                return review.resolve(thing, **options)
            except Exception as exc:
                log({"kind": "query_capture_error", "error": str(exc)})
                review.report = {"status": "unverified", "reason": "missing_evidence"}
                return thing.id

        previous = scene.identity_review
        scene.identity_review = associate
        try:
            result = host.dispatch("measure", args, kwargs)
        finally:
            scene.identity_review = previous
        if not result.found and result.id in review.anchors:
            review.anchors[result.id].interrupted = True
        return result

    def observe(self, thing, snap, scene):
        live = "openvl" in self.modules and hasattr(scene, "masks")
        event = _plain(measure(thing, snap, scene, appearance=not live))
        if self.identity is not None:
            event["identity_review"] = self.identity.report
            anchor = self.identity.anchors.get(thing.id)
            event["visual_reference"] = anchor.seq if anchor else None
        elif live:
            from .research.openvl import sample as visual_sample

            event["visual_sample"] = visual_sample(scene, thing, str(thing.seq))
        event["stale"] = bool(
            snap.pictures_behind or (thing.seq, thing.step) != (snap.seq, snap.step)
        )
        self.shadow.event(event, openvl="openvl" in self.modules)

        if (
            "gaph" in self.modules
            and thing.found
            and str(thing.id) in self.shadow.sightings
        ):
            self.shadow.sightings[str(thing.id)].update(top=thing.top, on_z=thing.on_z)

        if self.pos and self.pos.goals:
            affected = {g for g in self.pos.goals.values() if thing.id in g[1:3]}
            if affected:
                row = self._row(snap)
                for condition in affected:
                    self._evaluate(row, condition)

    def ask(self, snap, module, *ids, **options):
        if not isinstance(module, str) or module not in self.modules:
            raise ValueError(self.api_guide)
        op = options.pop("operation", "place") if module == "gaph" else None
        if not all(map(_handle, ids)) or len(set(ids)) != len(ids):
            raise ValueError(HELP[module])
        if module == "pos" and "operation" in options:
            operation = options.pop("operation")
            if operation == "history" and not ids:
                return self.pos.history(**options)
            if operation == "remember":
                options = {"goal": self.pos.remember(ids, **options)}
            elif operation != "check" or ids:
                raise ValueError(HELP[module])
            row = self._row(snap)

            def inspect(goal):
                result = self._evaluate(row, goal)
                # Compute details only on request. Never run geometry during a motion.
                evidence = components(row, goal)
                result["evidence"] = {
                    key: evidence[key]
                    for key in (
                        "xy_mm",
                        "dz_mm",
                        "box_gap_mm",
                        "weak",
                        "frame_mismatch",
                        "distance_mm",
                        "limit_mm",
                    )
                    if key in evidence
                }
                result["observations"] = {
                    k: {
                        "current": src.get("current", False),
                        "last_seen_step": row["last_seen"].get(k, {}).get("step"),
                        "identity": src.get("openvl", {}).get("status"),
                        "reason": src.get("openvl", {}).get("reason"),
                    }
                    for k in map(str, goal[1:3])
                    for src in [row["world"].get(k, {})]
                }
                return result

            return self.pos.check(inspect, **options)
        if module == "gaph":
            if not isinstance(op, str) or op not in ("grasp", "place", "clearance"):
                raise ValueError(HELP[module])
            allowed = {
                "grasp": {"arm"},
                "place": {"offset", "yaw"},
                "clearance": {"start", "goal"},
            }[op]
            if (
                not ids
                or (op != "clearance" and len(ids) != (2 if op == "place" else 1))
                or options.keys() - allowed
            ):
                raise ValueError(HELP[module])
        elif module == "openvl":
            original = options.pop("original", True)
            if options or len(ids) != 1 or type(original) is not bool:
                raise ValueError(HELP[module])
        elif options or len(ids) != 2:
            raise ValueError(HELP[module])
        keys = list(map(str, ids))
        s = self.shadow
        row = self._row(snap)

        def fresh(k):
            return row["world"].get(k, {}).get("current", False)

        if module == "openvl":
            state = row["world"].get(keys[0], {})
            comparison = state.get("openvl")
            current = fresh(keys[0])
            pos = state.get("position", "missing")
            status = "unknown"
            if (
                current
                and (pos == "observed" or self.identity is not None)
                and comparison
                and (
                    comparison.get("baseline_seq") != snap.seq
                    or comparison["status"] != "consistent"
                )
            ):
                status = comparison["status"]
            elif current and state.get("reference_seq") == snap.seq:
                status = "initial"
            associated = current and (
                not original or status in ("initial", "consistent")
            )
            return {
                "instance_id": ids[0] if associated else None,
                "original": original,
                "status": status,
                "last_seen_seq": s.sightings.get(keys[0], {}).get("seq"),
                "current": current,
                "reference_seq": state.get("reference_seq"),
                "appearance": state.get("appearance", "unknown"),
                "comparison": state.get("openvl"),
                "position": state.get("position", "missing"),
                "identity_verified": False,
            }
        if module == "gaph":
            from .research import gaph

            def vector(value, n):
                return (
                    isinstance(value, (list, tuple))
                    and len(value) == n
                    and all(map(_number, value))
                )

            if any(k not in s.sightings for k in keys):
                return {"status": "missing measurement"}
            fits = [s.sightings[k] for k in keys]
            if not all(
                vector(m.get("center"), 3)
                and vector(m.get("size"), 3)
                and min(m["size"]) > 0
                and (m.get("yaw") is None or _number(m["yaw"]))
                for m in fits
            ):
                return {"status": "insufficient shape"}
            sources = [
                {
                    "id": i,
                    "step": m["step"],
                    "current": fresh(k),
                    "warning": m.get("warning"),
                }
                for i, k, m in zip(ids, keys, fits)
            ]
            a = fits[0]
            if op == "grasp":
                arm = options.get("arm")
                if arm not in (None, "left", "right"):
                    raise ValueError(HELP[module])
                result = (
                    gaph.grasp(a, arm) if fresh(keys[0]) else {"status": "stale target"}
                )
            elif op == "clearance":
                start = options.get("start")
                goal = options.get("goal")
                if not vector(goal, 3) or (start is not None and not vector(start, 3)):
                    raise ValueError(HELP[module])
                if not all(fresh(k) for k in keys[1:]) or (
                    start is None and not fresh(keys[0])
                ):
                    result = {"status": "stale position"}
                else:
                    result = gaph.clearance(
                        a, start or a["center"], goal, dict(zip(keys[1:], fits[1:]))
                    )
            else:
                offset = options.get("offset", (0, 0))
                yaw = options.get("yaw")
                if not vector(offset, 2) or (yaw is not None and not _number(yaw)):
                    raise ValueError(HELP[module])
                proposed = dict(
                    a, center=[*offset, 0], yaw=a.get("yaw") if yaw is None else yaw
                )
                result = gaph.measure(proposed, dict(fits[1], center=[0, 0, 0]))
                result.update(
                    status="conditional" if result else "insufficient shape",
                    offset_m=offset,
                    yaw=proposed["yaw"],
                    stable=None,
                )
            return {**result, "sources": sources}
        goal = ("on", *ids)
        result = self._evaluate(row, goal)
        return {k: result[k] for k in ("estimate", "step", "last_observed")} | {
            "evidence": components(row, goal)
        }

    def _row(self, snap):
        s = self.shadow

        def fresh(k):
            m = s.sightings.get(k)
            return bool(
                m
                and k in s.current
                and not snap.pictures_behind
                and (m["step"], m["seq"]) == (snap.step, snap.seq)
            )

        return {
            "step": snap.step,
            "last_seen": s.sightings,
            "world": {
                k: dict(t.report(fresh(k)), current=fresh(k))
                for k, t in s.tracks.items()
            },
        }

    def _evaluate(self, row, goal):
        _, a, b, *_ = goal
        sources = [row["world"].get(str(i), {}) for i in (a, b)]
        reason = None
        if not all(src.get("current") for src in sources):
            reason = "missing or stale observation"
        elif any(
            src.get("appearance") in ("mixed", "changed")
            or src.get("openvl", {}).get("status", "consistent") != "consistent"
            for src in sources
        ):
            reason = "identity disputed"
        state = estimate(row, goal) if not reason else "?"
        if (
            not reason
            and state == "?"
            and any(src.get("position") == "weak" for src in sources)
        ):
            reason = "weak measurement"
        progress = self.history.setdefault(goal, Progress())
        geometric = (
            [0]
            if goal[0] == "on" and state == "+" and sample(row, a)["on"] != f"Thing#{b}"
            else []
        )
        progress.observe_condition(row, goal, state, geometric)
        return {
            "estimate": state,
            "step": row["step"],
            "previous": progress.prior,
            "native_on": row["last_seen"].get(str(a), {}).get("on")
            if goal[0] == "on" and sources[0].get("current")
            else None,
            "last_observed": row["tracked"]["last_observed"][0],
            "reason": reason or "insufficient relation evidence",
        }
