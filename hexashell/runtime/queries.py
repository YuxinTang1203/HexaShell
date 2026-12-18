"""Read-only queries over native measurements. No environment or evaluator access."""

from .evidence import measure
from .physical import _handle, _number, estimate
from .progress import Progress
from .records import _plain
from .relations import components
from .shadow import Shadow
from .world import sample

LEGACY_OPENVL = "robot.query('openvl', a) compares a remeasured handle with its first clear appearance. Compatibility cannot prove identity."

HELP = {
    "openvl": "Every robot.measure updates visual memory. openvl.find(target) is the same measurement. openvl.track(a) reads status and last seen frame. openvl.compare(a) includes changes from first clear view. Appearance cannot prove identity.",
    "gaph": (
        "gaph.grasp(a, arm='right') returns editable pregrasp/contact kwargs for robot.goto, if status is candidate. Preview with dry_run=True. "
        "gaph.place(a, base, offset=(0,0), yaw=45)['inset_mm'] gives footprint margin, negative means overhang. Offset in world XY metres, optional short-axis yaw in degrees. "
        "gaph.clearance(a, goal_xyz, [obstacle], start=xyz) returns gap_mm along a straight object-center path, fixed orientation, table and listed objects only. Start defaults to measured center. "
        "These are fitted geometry estimates. Missing data can give status only."
    ),
    "pos": "robot.query('pos', a, base) checks whether a is on base now and recalls the last clear check of that pair. + match, - mismatch, ? unknown. No stability or completion verdict.",
}


# Preserve the original query-only prompt for replay of archived benchmark requests.
LEGACY_GAPH = "robot.query('gaph', a, base, offset=(0,0), yaw=0) previews a fitted footprint relative to base XY in world metres. Yaw in degrees, defaults to measured short axis. Negative inset means overhang. Historical fits are conditional."


class Queries:
    def __init__(self, names):
        self.modules = frozenset(n.strip() for n in names.split(",") if n.strip())
        if not self.modules or self.modules - HELP.keys():
            raise ValueError("HEXASHELL_QUERIES expects openvl,gaph,pos or a subset")
        self.shadow = Shadow()
        self.history = {}
        self.api_guide = "\n".join(
            [
                "Optional queries use measured Things or IDs. No motion or sensing."
                if "openvl" not in self.modules
                else "Optional tools. Only find senses."
            ]
            + [text for name, text in HELP.items() if name in self.modules]
        )

    @property
    def guide(self):
        return (
            self.api_guide.replace(HELP["gaph"], LEGACY_GAPH)
            .replace(HELP["openvl"], LEGACY_OPENVL)
            .replace(
                "Optional tools. Only find senses.",
                "Optional queries use measured Things or IDs. No motion or sensing.",
            )
        )

    def observe(self, thing, snap, scene):
        live = "openvl" in self.modules and hasattr(scene, "masks")
        event = _plain(measure(thing, snap, scene, appearance=not live))
        if live:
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

    def ask(self, snap, module, *ids, **options):
        if not isinstance(module, str) or module not in self.modules:
            raise ValueError(self.api_guide)
        op = options.pop("operation", "place") if module == "gaph" else None
        if not all(map(_handle, ids)) or len(set(ids)) != len(ids):
            raise ValueError(HELP[module])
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
        elif options or len(ids) != (1 if module == "openvl" else 2):
            raise ValueError(HELP[module])
        keys = list(map(str, ids))
        s = self.shadow

        def fresh(k):
            m = s.sightings.get(k)
            return bool(
                m
                and k in s.current
                and not snap.pictures_behind
                and (m["step"], m["seq"]) == (snap.step, snap.seq)
            )

        row = {
            "step": snap.step,
            "last_seen": s.sightings,
            "world": {k: t.report(fresh(k)) for k, t in s.tracks.items()},
        }
        if module == "openvl":
            state = row["world"].get(keys[0], {})
            comparison = state.get("openvl")
            current = fresh(keys[0])
            pos = state.get("position", "missing")
            status = "unknown"
            if (
                current
                and pos == "observed"
                and comparison
                and comparison["baseline_seq"] != snap.seq
            ):
                status = comparison["status"]
            return {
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
        state = estimate(row, goal)
        progress = self.history.setdefault(goal, Progress())
        geometric = (
            [0]
            if state == "+" and sample(row, ids[0])["on"] != f"Thing#{ids[1]}"
            else []
        )
        progress.update(row, [goal], [state], [], geometric=geometric)
        return {
            "estimate": state,
            "step": snap.step,
            "last_observed": row["tracked"]["last_observed"][0],
            "evidence": components(row, goal),
        }
