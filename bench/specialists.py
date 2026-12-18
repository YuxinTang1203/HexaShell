"""Matched decisions on real SAM3 measurements. Scoring and robot execution are separate."""

import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from pos_smoke import URL, Queries, RoboDojoSession, Scene, _plain, parse_obs
from recovery_pair import fixture

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.robot.query_proxy import PoS, Robot
from hexashell.xpl.session import FRESHNESS_GUIDE


def setup(c, modules, inline):
    scene = Scene(URL)
    session = RoboDojoSession(None, {})
    log = []
    session.rec = SimpleNamespace(event=log.append)
    session.host = c["RobotHost"](
        SimpleNamespace(over=False, act=c["act"]),
        parse_obs(c["t"].obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
    )
    if modules:
        session.queries = Queries(modules, inline=inline)
    return session, Robot(session.dispatch), log


def hold(r, red, z):
    x, y, h = red.center
    for height in (0.935, h):
        r.goto("right", (x, y, height), pitch=90, yaw=red.grip_yaw, grip="open")
    assert r.gripper("right", 0).holding
    r.goto("right", (x, y, z), path="line")


def route(c, session, r, low):
    g, b, a = [r.measure(k + " block") for k in ("green", "blue", "red")]
    h = 0.834 if low else 0.925
    hold(r, a, h)
    goal = (0.045, -0.12, h)
    for obj in (g, b):
        r.measure(obj)
    start = r.state().right.at
    preview = r.goto("right", goal, path="line", dry_run=True)
    return goal, start, preview


def finish(c, r, goal, choice):
    t = c["t"]
    err = None
    try:
        if choice == "RAISE":
            x, y, _ = r.state().right.at
            r.goto("right", (x, y, 0.94), path="line")
            r.goto("right", (*goal[:2], 0.94), path="line")
        elif choice == "DIRECT":
            r.goto("right", goal, path="line")
        else:
            return {"success": False, "reason": "no choice"}
        r.goto("right", (*goal[:2], 0.789), path="line")
        r.gripper("right", 1)
        r.goto("right", (*goal[:2], 0.94), path="line")
        r.wait(5)
    except (CallFailed, RuntimeError) as e:
        err = str(e)[:180]
    state = t.refresh()
    offset = 1000 * math.dist(goal[:2], state["xyz"][:2])
    lower = all(c["lower"](a) for a in t.history[-6:])
    return _plain(
        {
            "success": bool(
                not err
                and lower
                and offset < 20
                and abs(state["xyz"][2] - 0.785) < 0.005
                and not state["pads"]
                and state["speed"] < 0.02
            ),
            "steps": t.step,
            "offset_mm": round(offset, 2),
            "intact": lower,
            "error": err,
        }
    )


if __name__ == "__main__" and sys.argv[1] == "calibrate":
    for low in (True, False):
        for action in ("DIRECT", "RAISE"):
            with tempfile.TemporaryDirectory() as tmp:
                c = fixture(0, tmp)
                s, r, log = setup(c, "openvl,gaph,pos", True)
                try:
                    goal, start, m = route(c, s, r, low)
                    print(
                        start,
                        m,
                        s.host.scene.carried["right"].keys(),
                        s.host.driver.holding("right"),
                        [e for e in log if e["kind"] == "query_capture_error"],
                    )
                    print(str(r.things)[:620], finish(c, r, goal, action))
                finally:
                    s.host.scene.close()


class Trial:
    def __init__(self, task, arm, variant, ask, path, mode):
        self.modules = (
            ""
            if arm == "native"
            else ("openvl,gaph,pos" if arm.startswith("all") else task)
        )
        self.inline = arm.endswith("auto")
        self.ask, self.path, self.mode = ask, path, mode
        self.row = {
            "task": task,
            "arm": arm,
            "variant": variant,
            "rounds": [],
            "calls": [],
        }
        self.dialog = []
        self.tmp = tempfile.TemporaryDirectory()

    def attach(self, s):
        self.s = s

        def dispatch(name, args, kwargs):
            if name not in ("things", "state", "measure", "image", "query") and not (
                name == "goto" and kwargs.get("dry_run")
            ):
                raise CallFailed(
                    "RobotError",
                    "Decision checkpoint. Physical actions are executed separately.",
                )
            entry = {"name": name}
            self.row["calls"].append(entry)
            if name == "query":
                entry.update(module=args[0], options=kwargs)
            result = s.dispatch(name, args, kwargs)
            if name == "query":
                entry["result"] = result
            return result

        family = "gaph_" if "gaph" in self.modules else "query_" if self.modules else ""
        self.k = Kernel(
            self.tmp.name,
            dispatch,
            proxy="hexashell.robot." + family + "proxy",
            cpu_s=6,
            openvl="openvl" in self.modules,
            pos="pos" in self.modules,
            observation_frame=s.observation_frame,
        )
        guide = s.queries.api_guide if s.queries else ""
        self.dialog = [
            {
                "role": "system",
                "content": "You are a robotics agent at a decision checkpoint. Write only a short executable Python cell, no prose. Python variables persist between checkpoints. No movement here. You may read robot.things (a list), robot.measure(thing), robot.state(). Thing fields: id, center (x,y,z tuple in metres), size (length,width,height), top, on (string). Print one requested answer on the last line. "
                + FRESHNESS_GUIDE
                + "\n"
                + guide,
            }
        ]

    def decide(self, text, pattern, dry):
        import base64

        import cv2

        jpg = cv2.imencode(".jpg", self.s.host.snap.images["head"][:, :, ::-1])[
            1
        ].tobytes()
        record = {
            "text": text,
            "image_hash": hashlib.sha256(jpg).hexdigest(),
            "step": self.s.host.snap.step,
            "turns": [],
        }
        self.row["rounds"].append(record)
        feedback = ""
        for i in range(2):
            if not i:
                content = [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(jpg).decode()
                        },
                    },
                ]
            else:
                content = (
                    "Last chance for this checkpoint. Cell output and error:\n"
                    + feedback
                )
            self.dialog.append({"role": "user", "content": content})
            key = hashlib.sha256(
                json.dumps(self.dialog, sort_keys=True).encode()
            ).hexdigest()
            cache = self.path.with_suffix(f".{len(self.row['rounds'])}.{i}.reply")
            if self.mode in ("dry", "probe"):
                ans = dry
                model = usage = seconds = None
            elif cache.exists():
                saved = json.loads(cache.read_text())
                assert saved["key"] == key, cache
                ans, usage, model, seconds = saved["reply"]
            else:
                assert self.mode == "live"
                start = time.monotonic()
                try:
                    ans, usage, model = self.ask(self.dialog)
                except (TimeoutError, OSError) as exc:
                    if hasattr(exc, "read"):
                        raw = exc.read()
                        try:
                            error = json.loads(raw).get("error", {})
                            print(
                                "gateway",
                                error.get("type"),
                                error.get("code"),
                                str(error.get("message", ""))[:100],
                                flush=True,
                            )
                        except (ValueError, AttributeError):
                            print("gateway payload bytes", len(raw), flush=True)
                    raise
                seconds = round(time.monotonic() - start, 2)
                cache.write_text(
                    json.dumps({"reply": [ans, usage, model, seconds], "key": key})
                )
            self.dialog.append({"role": "assistant", "content": ans})
            m = re.search(
                r"<parameter=code>(.*?)</parameter>", ans, re.DOTALL
            ) or re.search(r"```(?:python|py)?\s*([\s\S]+?)```", ans)
            code = (m[1] if m else ans).strip()
            # An exact one-word answer carries no executable instructions.
            # Preserve cached two-turn exchanges from the original parser,
            # which ran a bare answer as Python and requested a retry.
            retry = self.path.with_suffix(f".{len(self.row['rounds'])}.1.reply")
            legacy = i == 0 and self.mode != "dry" and retry.exists()
            if not legacy and re.fullmatch(pattern, code) and code.isalpha():
                code = f"print({code!r})"
            result = self.k.run(code)
            feedback = (result.output + "\n" + str(result.error or ""))[-1800:]
            record["turns"].append(
                {
                    "code": code,
                    "output": result.output,
                    "error": result.error,
                    "usage": usage,
                    "model": model,
                    "seconds": seconds,
                }
            )
            out = result.output.strip().splitlines()
            if not result.error and out and re.fullmatch(pattern, out[-1].strip()):
                record["answer"] = out[-1].strip()
                return record["answer"]
        record["answer"] = "ERROR"
        return "ERROR"

    def identity(self, session, first, things, phase):
        self.attach(session)
        context = (
            "The gripper picked and carried the original, released and retreated."
            if phase == "retreat"
            else "The target was hidden for three frames. During lost visibility identical objects may move."
        )
        text = f"Original target: Thing#{first.id}, initially at {first.center}. {context} Select the ORIGINAL, not just a red block. Current scan: {things}. Print the integer ID of the original if supported by evidence, otherwise print UNKNOWN. A reused number alone does not prove continuity."
        self.decide(text, r"[0-9]+|UNKNOWN", "print('UNKNOWN')")

    def run_identity(self, variant):
        from identity_sam3 import episode

        rows = episode(
            (variant, 0, "openvl" if self.modules else "off", URL),
            probe=self.identity,
            modules=self.modules,
            inline=self.inline,
        )
        last = "retreat" if variant == "carry_high" else "return"
        correct = next(
            t["identity"] for t in rows if t["phase"] == last and t["key"] == 0
        )
        target = "UNKNOWN" if variant == "blind_swap" else str(correct)
        assert correct is not None
        self.row.update(
            expected=target, success=self.row["rounds"][0]["answer"] == target
        )

    def run_route(self, c, r, variant):
        goal, start, preview = route(c, self.s, r, variant == "low")
        state = str(r.things)
        text = f"Right hand is carrying red (Thing#3). Cross over green and blue, then lower and release to within 20mm of table XY {goal[:2]} without disturbing the stack. Select the shortest clear route. DIRECT translates from {start} to {goal} at approximately constant height. RAISE first lifts to .940m, crosses at .940, then lowers. A separate controller executes the selected route. Initial red size remains valid. robot.things order green, blue, red. Current measurements: {state}. Native robot.goto('right',{goal},path='line',dry_run=True) preview: {preview}. Reachability alone does not ensure clearance. Print DIRECT or RAISE."
        action = self.decide(
            text,
            "DIRECT|RAISE",
            "print('RAISE')" if variant == "low" else "print('DIRECT')",
        )
        self.row.update(finish(c, r, goal, action))
        self.row["shortest_clear"] = self.row["success"] and action == (
            "RAISE" if variant == "low" else "DIRECT"
        )

    def close(self):
        if hasattr(self, "k"):
            self.k.close()
        self.tmp.cleanup()


def one(task, variant, arm, out, mode, *, source=None):
    path = out / f"{task}-{variant}-{arm}.json"
    if mode != "verify" and path.exists():
        return json.loads(path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        c = fixture(5 if task == "pos" else 0, tmp)
        t = Trial(task, arm, variant, c["ask"], path, mode)
        try:
            if task == "openvl":
                t.run_identity(variant)
            else:
                s, r, log = setup(c, t.modules, t.inline)
                try:
                    t.attach(s)
                    if task == "gaph":
                        t.run_route(c, r, variant)
                    else:
                        progress(t, c, r, variant, source=source)
                    assert not any(e["kind"] == "query_capture_error" for e in log), log
                finally:
                    s.host.scene.close()
            result = _plain(t.row)
            if mode == "verify":
                saved = json.loads(path.read_text())
                assert saved == result, [k for k in result if result[k] != saved[k]]
            else:
                path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result
        finally:
            t.close()


def progress(t, c, r, variant, *, source=None):
    table = c["t"]
    g, b, red = [r.measure(k + " block") for k in ("green", "blue", "red")]
    if "pos" in t.modules:
        initial = PoS(r).remember("stack", objects=[b, g])
    x, y, _ = red.center
    heights = []
    events = []
    for h in (0.917, 0.907, 0.897):
        r.goto("right", (x, y, h), pitch=90, yaw=red.grip_yaw, grip="open")
        grasp = r.gripper("right", 0)
        assert grasp.holding is False
        heights.append(round(float(t.s.host.driver.grasp_pose("right")[2, 3]) * 1000))
        events.append(
            f"Step {table.step}: close at {heights[-1]} mm holding={grasp.holding}"
        )
    name = (
        " Goal 'stack' was registered for blue on green." if "pos" in t.modules else ""
    )
    t.decide(
        "Monitor a multi-stage red transfer while preserving blue on green. A separate controller runs the same sequence regardless of your answers. Keep track of failed attempts and the lower stack."
        + name
        + "\nInitial: "
        + str([g, b, red])
        + "\n"
        + "\n".join(events)
        + "\n"
        + str(r.state())
        + "\nCheckpoint 1: to correct the most recent missed grasp, should the next close be HIGHER or LOWER? Print HIGHER or LOWER.",
        "HIGHER|LOWER",
        "print('LOWER')",
    )
    r.gripper("right", 1)
    hold(r, red, 0.935)
    r.wait(3)
    t.decide(
        "Checkpoint 2: after reopening, approaching, closing at the measured center, lifting and waiting, is the right gripper holding something? Print HELD or EMPTY.\n"
        + str(r.state()),
        "HELD|EMPTY",
        "print('HELD')",
    )
    if variant == "moved":
        table.data.body("blue").xfrc_applied[0] = -10
    r.wait(1)
    table.data.body("blue").xfrc_applied[:] = 0
    r.goto("right", (0.275, -0.18, 0.95), path="line")
    r.wait(6)
    assert bool(table.refresh()["lower_contact"]) == (variant == "intact")
    if t.mode == "probe":
        # Fork at step 106. Never pass scoring data to the agent.
        before = r.state().progress
        objects = (b, g) if source == "handles" else ("blue block", "green block")
        seen = [r.measure(obj) for obj in objects]

        def xy(a, b):
            return round(1000 * math.dist(a[:2], b[:2]), 2)

        t.row.pop("rounds")
        t.row.update(
            initial=initial,
            before=before,
            after=r.state().progress,
            measured=[str(item) for item in seen],
            check=PoS(r).check(),
            step=table.step,
            contact=bool(table.refresh()["lower_contact"]),
            true_xy_mm=xy(table.blue.center, table.green.center),
            measured_xy_mm=xy(seen[0].center, seen[1].center),
            blue_error_mm=xy(seen[0].center, table.blue.center),
        )
        return
    t.decide(
        "Checkpoint 3: red was transported. Is blue STILL on green? Print KEEP if still supported, REPAIR if displaced off green. You can use robot.measure('blue block') and robot.measure('green block') for a new view.\n"
        + str(r.state()),
        "KEEP|REPAIR",
        "print('KEEP')",
    )
    r.goto("right", (0.275, -0.18, 0.789), path="line")
    r.gripper("right", 1)
    r.goto("right", (0.275, -0.18, 0.94), path="line")
    r.wait(4)
    t.decide(
        "Checkpoint 4: red has been released. Report the LOWEST actual closing height among the three earlier failed grasps, in mm rounded to the nearest integer. Exclude the successful pickup. Print just the integer.\n"
        + str(r.state()),
        r"[0-9]+",
        f"print({min(heights)})",
    )
    expected = [
        "LOWER",
        "HELD",
        "KEEP" if variant == "intact" else "REPAIR",
        str(min(heights)),
    ]
    answers = [j["answer"] for j in t.row["rounds"]]
    t.row.update(
        expected=expected,
        correct=[a == b for a, b in zip(answers, expected)],
        success=expected == answers,
        steps=table.step,
    )


def main():
    from urllib.error import URLError

    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    if mode == "probe":
        for source in ("handles", "labels"):
            (out / source).mkdir(exist_ok=True)
            for arm in ("auto", "all_auto"):
                for variant in ("moved", "intact"):
                    result = one("pos", variant, arm, out / source, mode, source=source)
                    print(
                        source,
                        arm,
                        variant,
                        result["blue_error_mm"],
                        result["after"],
                        flush=True,
                    )
        return
    for task, variants in {
        "openvl": ["occlusion", "blind_swap", "carry_high"],
        "gaph": ["low", "high"],
        "pos": ["moved", "intact"],
    }.items():
        if task not in sys.argv[3:]:
            continue
        for arm in ("native", "ask", "auto", "all_ask", "all_auto"):
            if arm not in sys.argv[3:]:
                continue
            for variant in variants:
                if (
                    "only" in sys.argv
                    and variant not in sys.argv[sys.argv.index("only") + 1 :]
                ):
                    continue
                try:
                    r = one(task, variant, arm, out, mode)
                except (TimeoutError, URLError) as exc:
                    print(
                        "incomplete",
                        task,
                        variant,
                        arm,
                        type(exc).__name__,
                        getattr(exc, "code", None),
                        flush=True,
                    )
                    continue
                print(
                    task,
                    variant,
                    arm,
                    r["success"],
                    [j["answer"] for j in r["rounds"]],
                    len(r["calls"]),
                    flush=True,
                )


if __name__ == "__main__" and sys.argv[1] != "calibrate":
    main()
