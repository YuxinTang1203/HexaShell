"""Short, descriptive feedback from native receipts and fresh measurements only."""

from math import dist, hypot

from .progress import Progress
from .recall import Recall
from .relations import components, partial_note
from .world import same_frame, sample

GUIDE = """Optional robot.track(('on', a, b), ('near', a, b, radius_m), ('at', a, (x,y,z), radius_m))
replaces up to 8 watched conditions. Use Things, IDs or roles, e.g. robot.track(('on','part','base'), part=a, base=b).
robot.track() clears. No extra sensing. + match, - mismatch, ? unknown. Estimates concern current handles,
not verified identity, stability or task success. Dated estimates are historical.
Optional robot.expect('grasp'|'carry'|'release', arm, target=None) checks the next non-preview
goto/gripper/both on that arm in this cell. target is a Thing or ID. No motion.
robot.recent() returns key events, tracked evidence and current framing through the previous cell.
If geometry matters, a full outline can help. A top view can show footprint, an oblique view can show height."""


def _number(x):
    return type(x) in (float, int) and abs(x) < 1e100


def _handle(x):
    return type(x) is int and 0 < x < 2**63


def valid(goal):
    if not isinstance(goal, (tuple, list)) or len(goal) not in (3, 4):
        return False
    kind, a, b, *rest = goal
    if not _handle(a):
        return False
    if kind == "on":
        return not rest and _handle(b) and b != a
    if not rest or not _number(rest[0]) or rest[0] <= 0:
        return False
    if kind == "near":
        return _handle(b) and b != a
    return kind == "at" and isinstance(b, (tuple, list)) and len(b) == 3 and all(map(_number, b))


def resolve(conditions, roles):
    """Resolve symbolic names once when declared. Never infer identity from a role name."""
    if len(conditions) > 8 or len(roles) > 16:
        return None
    if any(
        not name.isidentifier() or len(name) > 32 or not _handle(handle) for name, handle in roles.items()
    ):
        return None
    goals = []
    for condition in conditions:
        if not isinstance(condition, (tuple, list)) or len(condition) not in (3, 4):
            return None
        kind, a, b, *rest = condition
        goal = [
            kind,
            roles.get(a) if isinstance(a, str) else a,
            roles.get(b) if isinstance(b, str) else b,
            *rest,
        ]
        if not valid(goal):
            return None
        if goal not in goals:
            goals.append(goal)
    return {"roles": roles, "conditions": goals} if roles and goals else goals


def _aligned_surfaces(top, base):
    """A geometry clue only: adjacent vertical extents and a central horizontal projection."""
    if (base.get("on") or "").startswith("held"):
        return False
    sizes = top.get("size"), base.get("size")
    errors = top.get("err_mm"), base.get("err_mm")
    if not all(s and len(s) == 3 and all(_number(v) and v > 0 for v in s) for s in sizes):
        return False
    if not all(_number(v) and v >= 0 for v in errors):
        return False
    a, b = top["center"], base["center"]
    uncertainty = sum(errors) / 1000
    gap = a[2] - b[2] - (sizes[0][2] + sizes[1][2]) / 2
    return (
        a[2] - b[2] > uncertainty
        and abs(gap) <= uncertainty
        and dist(a[:2], b[:2]) + uncertainty < min(sizes[1][:2]) / 2
    )


def estimate(row, goal):
    kind, a, b, *rest = goal
    x = sample(row, a)
    y = None if kind == "at" else sample(row, b)
    if not x or (kind != "at" and (not y or not same_frame(x, y))):
        return "?"
    if kind == "on":
        label = x["on"] or ""
        if label == f"Thing#{b}":
            return "+"
        if label == "table" or label.startswith("Thing#"):
            return "-"
        # Scene can name an earlier measurement only. Revisit an unnamed surface
        # once the base has also been measured, without re-running perception.
        if label.startswith("something at z ") and _aligned_surfaces(x, y):
            candidates = []
            for key in row["world"]:
                if key == str(a):
                    continue
                other = sample(row, key)
                if other and same_frame(x, other) and _aligned_surfaces(x, other):
                    candidates.append(key)
            if candidates == [str(b)]:
                return "+"
        return "?"
    errors = [x["err_mm"]] + ([y["err_mm"]] if y else [])
    if not all(_number(e) and e >= 0 for e in errors):
        return "?"
    margin = rest[0] - dist(x["center"], y["center"] if y else b)
    if abs(margin) <= sum(errors) / 1000:
        return "?"
    return "+" if margin > 0 else "-"


def support_clues(row, goals, states):
    for goal, state in zip(goals, states):
        if goal[0] != "on" or state != "?":
            continue
        _, a, b = goal
        top = sample(row, a)
        if not top or top["on"] != f"Thing#{b}":
            continue
        base = row["world"].get(str(b))
        reason = base["position"] if base else "unobserved"
        if reason == "observed":
            reason = "inconsistent evidence"
        yield f"native Thing#{a}.on=Thing#{b}, base {reason}"


def receipts(row, visible):
    # Number actions within a multi-motion cell, even when one was not printed.
    actions = row["effects"]["actions"]
    order = {a["index"]: f"motion {i} " for i, a in enumerate(actions, 1)} if len(actions) > 1 else {}
    checked_drops = {
        (a["index"], c["arm"]) for a in actions for c in a.get("checks", []) if c["reason"] == "drop recorded"
    }
    for change in row["changes"]:
        if change["event"] == "drop" and (change.get("call"), change["arm"]) in checked_drops:
            continue
        arm = order.get(change.get("call"), "") + (change["arm"] or "gripper")
        if change["event"] == "drop" and "Dropped" not in visible and "slipped out" not in visible:
            yield f"{arm} drop recorded"
        elif change["event"] == "shift" and "shifted in the fingers" not in visible:
            a, b = change["width_mm"]
            yield f"{arm} grip {a:g}→{b:g} mm"
    for action in actions:
        prefix = order.get(action.get("index"), "")
        for check in action.get("checks", []):
            target = "" if check["target"] is None else f" #{check['target']}"
            yield f"{prefix}{check['arm']} {check['intent']}{target} {check['status']}: {check['reason']}"
        if action["error"]:
            continue  # native exception is already returned
        for part in action["parts"]:
            arm = part.get("arm")
            if part.get("blocked") or part.get("reached") is False:
                status = "blocked" if part.get("blocked") else "short of target"
                if ("BLOCKED" if part.get("blocked") else status) not in visible:
                    yield f"{prefix}{arm} {action['name']} {status} ({part['position_error_mm']:.1f} mm error)"
            elif (
                part.get("goal") is not None
                and part["goal"] <= 0.05
                and part.get("holding") is not True
                and not any(c["arm"] == arm for c in action.get("checks", []))
                and f"Grip {arm}:" not in visible
            ):
                yield f"{prefix}{arm} close: holding={part.get('holding')}"


def changes(row):
    # Multiple intervals can end in one cell. Only report the latest, still current observation.
    latest = {c["handle"]: c for c in row["effects"]["comparisons"]}
    for key, check in latest.items():
        m = sample(row, key)
        delta = check.get("center_delta_mm")
        if not m or not delta or m["seq"] != check["after_seq"]:
            continue
        errors = check["errors_mm"]
        if all(_number(e) and e >= 0 for e in errors) and hypot(*delta) > sum(errors):
            text = f"Thing#{key} measured Δxyz ({','.join(f'{x:+.1f}' for x in delta)}) mm"
            size = check.get("size_delta_mm")
            if size and any(size):
                text += f", Δsize ({','.join(f'{x:+.1f}' for x in size)}) mm"
            yield key, (check["end"], check["after_seq"]), text


class Physical:
    def __init__(self, modules=None):
        if modules is None:
            import os
            modules = filter(None, os.getenv("HEXASHELL_RESEARCH_MODULES", "").split(","))
        self.modules = frozenset(modules)
        if self.modules - {"openvl", "gaph", "pos", "fusion"}:
            raise ValueError("Expected comma-separated openvl,gaph,pos,fusion")
        self.geometry = None
        if "fusion" in self.modules:
            from .research.fusion import Geometry

            self.geometry = Geometry()
        if "pos" in self.modules:
            from .research.pos import AttemptTracker
            self.attempts = AttemptTracker()
        self.progress = Progress()
        self.last_delta = {}
        self.last_edges = {}
        self.memory = Recall()

    def recent(self):
        return self.memory.read()

    def framing_notes(self, row):
        for key in row.get("measured", ()):
            framing = row["last_seen"][key].get("framing")
            if not framing:
                continue
            edges = {cam: v["edges"] for cam, v in framing.items() if v["edges"]}
            if self.last_edges.get(key) == edges:
                continue
            self.last_edges[key] = edges
            if edges:
                detail = ", ".join(f"{cam} {'/'.join(sides)}" for cam, sides in edges.items())
                yield f"Thing#{key} outline touches {detail} edge; fit may be partial"

    def describe(self, row, visible, goals):
        roles = {}
        if isinstance(goals, dict):
            roles, goals = goals["roles"], goals["conditions"]
        states = [estimate(row, goal) for goal in goals]
        notes = list(dict.fromkeys(receipts(row, visible)))
        if "openvl" in self.modules:
            for key in row["measured"]:
                review = row["world"][key].get("openvl")
                if review and review["status"] in ("conflict", "uncertain"):
                    notes.append(f"Thing#{key} identity unverified ({review['reason']})")
        if "pos" in self.modules:
            row["attempts"] = list(self.attempts.observe(row, goals))
            for result in row["attempts"]:
                if result["failures"] > 1:
                    notes.append(f"{result['arm']} {result['outcome']} ×{result['failures']} (recent)")
        clues = list(support_clues(row, goals, states))
        evidence = [components(row, goal, gaph="gaph" in self.modules) for goal in goals]
        for i, (info, state) in enumerate(zip(evidence, states), 1):
            if state == "?" and (
                "inset_mm" in info
                or info.get("weak")
                or info.get("appearance_disagrees")
                or self.progress.seen_before(goals[i - 1], row["step"])
            ):
                note = partial_note(i, info)
                if note:
                    clues.append(note)
        geometric = [
            i
            for i, (goal, state) in enumerate(zip(goals, states))
            if goal[0] == "on" and state == "+" and row["last_seen"][str(goal[1])]["on"] != f"Thing#{goal[2]}"
        ]
        progress = self.progress.update(row, goals, states, clues, roles=roles, geometric=geometric)
        if goals:
            row["tracked"]["evidence"] = evidence
        if self.geometry:
            for key in row["current"]:
                candidate = self.geometry.results.get(key)
                if candidate:
                    row["world"][key]["dimension_candidate"] = candidate
                    if key in row["measured"] and not row["world"][key]["same_frame_repeat"]:
                        dims = "×".join(f"{v * 1000:.1f}" for v in candidate["size_m"])
                        notes.append(f"Thing#{key} size candidate {dims} mm (overhead L/W, oblique H; assumes same object and pose)")
        notes.extend(self.framing_notes(row))
        self.memory.update(row, progress)
        if progress:
            notes.insert(0, progress[0])
            notes.extend(progress[1:])
        if not goals:
            for key, interval, text in changes(row):
                if self.last_delta.get(key) != interval:
                    notes.append(text)
                    self.last_delta[key] = interval
        if notes:
            return "Physical: " + " | ".join(notes[:5]) + (" | …" if len(notes) > 5 else "")
