"""Check an explicit hand expectation against one call, not the cell's final state."""


def consume(pending, name, args, kwargs):
    if not pending or kwargs.get("dry_run"):
        return {}
    if name == "both":
        arms = [arm for arm in ("left", "right") if kwargs.get(arm) is not None]
    elif name in ("goto", "gripper"):
        arms = [args[0] if args else kwargs.get("arm")]
    else:
        return {}
    return {arm: pending.pop(arm) for arm in arms if isinstance(arm, str) and arm in pending}


def compare(call, previous, arm, expected):
    intent, target = expected
    before = previous.get(arm, {})
    after = call["hands"].get(arm, {})
    events = [e for e in call["events"] if e.get("arm") == arm and not e.get("dry_run")]
    dropped = any(e.get("dropped") for e in events)
    shifted = any(e["kind"] == "grip_shift" for e in events)
    holding = after.get("holding")
    old = before.get("candidate")
    new = after.get("candidate")
    if dropped:
        status, reason = "-", "drop recorded"
    elif call.get("error"):
        status, reason = "?", call["error"]
    elif intent == "release":
        if holding is True:
            status, reason = "-", "still holding"
        elif before.get("holding") is not True or holding is not False:
            status, reason = "?", "release transition unconfirmed"
        elif target is not None and old != target:
            status, reason = "?", "prior candidate differs or unknown"
        elif (after.get("goal") or 0) <= 0.05:
            status, reason = "?", "no opening command"
        else:
            status, reason = "+", "holding ended after opening"
    elif holding is False:
        status, reason = "-", "holding=False"
    elif holding is not True:
        status, reason = "?", "holding unknown"
    elif target is not None and new != target:
        status, reason = "?", "holding, target association unconfirmed"
    elif intent == "carry" and (
        before.get("holding") is not True
        or old != new
        or before.get("caught_step") != after.get("caught_step")
        or after.get("caught_step") is None
    ):
        status, reason = "?", "continuous grasp unconfirmed"
    elif (
        intent == "grasp"
        and before.get("holding") is True
        and before.get("caught_step") == after.get("caught_step")
    ):
        status, reason = "?", "already holding"
    else:
        status, reason = "+", "holding" if new is None else f"holding candidate #{new}"
    return {
        "arm": arm,
        "intent": intent,
        "target": target,
        "status": status,
        "reason": reason,
        "shifted": shifted,
    }
