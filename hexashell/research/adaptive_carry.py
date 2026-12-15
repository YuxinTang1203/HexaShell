"""Per-arm carry evidence for adaptive episodes. Grip reports never certify task success."""

from types import SimpleNamespace

from .execution import dropped_arms, grip_reports


class CarryState:
    def __init__(self, host):
        self.host = host
        self.loaded = {}  # The arm may hold something even when its identity is unknown.
        self.close_points = {}
        self.pending = {}
        self.partial_opening = None

    def revoke(self, arm):
        identity = self.loaded.pop(arm, None)
        if self.host.driver.holding(arm) is True:
            self.loaded[arm] = None
        self.close_points.pop(arm, None)
        self.pending.pop(arm, None)
        return identity

    def rebind(self, arm, link, step):
        self.loaded[arm] = link["instance_id"]
        self.close_points[arm] = self.host._state().arms[arm].at
        event = dict(link, arm=arm, step=step, outcome="holding")
        self.pending[arm] = event
        return event

    def outcomes(self, record):
        """Resolve both sides before changing either arm's association."""
        receipt = SimpleNamespace(tool=record["name"], **record)
        drops = dropped_arms(receipt)
        if None in drops:
            # A legacy paired halt does not say which hand slipped. Only a
            # previously loaded hand now known to be empty supports a loss.
            drops = [side for side in self.loaded if self.host.driver.holding(side) is False]
        outcomes = dict.fromkeys(drops, "dropped")
        for side, close, held in grip_reports(receipt):
            if side in outcomes:
                continue
            if self.partial_opening and self.partial_opening["arm"] == side:
                self.partial_opening = None
            if close and held is not None:
                outcomes[side] = "holding" if held else "empty_grasp"
            elif not close and held is False:
                if side in self.loaded:
                    outcomes[side] = "release"
                else:
                    part = receipt.summary[side] if receipt.tool == "both" else receipt.summary
                    goal = part.get("goal")
                    if isinstance(goal, (float, int)) and goal < 1:
                        self.partial_opening = {"arm": side, "goal": goal, "opening": part.get("opening")}
        if self.partial_opening and self.partial_opening["arm"] in outcomes:
            self.partial_opening = None
        return outcomes

    def native_links(self, outcomes):
        """Only use the native carry bookkeeping when visual association is disabled."""
        links = {}
        for side, effect in outcomes.items():
            carried = self.host.scene.carried.get(side, {})
            identity = next(iter(carried)) if effect == "holding" and len(carried) == 1 else None
            if effect in ("release", "dropped"):
                identity = self.loaded.get(side)
            links[side] = {
                "instance_id": identity,
                "provisional": identity is not None,
                "basis": "native_only",
            }
            if effect == "holding" and side in self.loaded and self.loaded[side] == identity:
                links[side]["continued"] = True
        return links

    def apply(self, arm, effect, link, step, *, intent, paired, simultaneous):
        """Keep the original close pose and reminder while a squeeze continues a hold."""
        identity = link["instance_id"]
        continued = link.get("continued")
        if effect == "holding":
            self.loaded[arm] = identity
            if not continued:
                self.close_points[arm] = self.host._state().arms[arm].at
        else:
            self.loaded.pop(arm, None)
            self.close_points.pop(arm, None)

        event = {
            "arm": arm,
            "instance_id": identity,
            "outcome": effect,
            "step": step,
            "basis": link["basis"],
            "provisional": link["provisional"],
        }
        if simultaneous:
            event["simultaneous"] = True
        for key in (
            "possible_part_of",
            "native_carrier_id",
            "measurement_id",
            "continued",
            "intended_instance_id",
            "close_step",
        ):
            if key in link:
                event[key] = link[key]
        if effect == "holding" and identity is None:
            if (
                intent
                and not continued
                and (intent.get("arm") == arm or not paired and not intent.get("arm"))
            ):
                event["intended_instance_id"] = intent["instance_id"]
            event["unverified_carry_ids"] = list(self.host.scene.carried.get(arm, {}))[:4]
        if not continued:
            self.pending.pop(arm, None)
            if effect != "empty_grasp":
                self.pending[arm] = event
        return event

    def reminder(self, raw):
        if raw or not self.pending:
            return None
        if any(event["outcome"] == "dropped" for event in self.pending.values()):
            return "dropped"
        event = next(iter(self.pending.values()))
        arm = event["arm"]
        # A tilted or occluded image may leave a reminder pending. Avoid
        # repeatedly requesting a trial lift when the gripper has already risen.
        if (
            event["outcome"] == "holding"
            and arm in self.close_points
            and self.host._state().arms[arm].at[2] - self.close_points[arm][2] >= 0.01
        ):
            return "lifted_unverified"
        return event["outcome"]

    def delivered(self, raw):
        # Showing a view retires a reminder only. It does not establish the effect.
        self.partial_opening = None
        if raw:
            self.pending.clear()
