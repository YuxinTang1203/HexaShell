"""Paired short Agent trials. Only simulator actions, no evaluator feedback to model."""

import base64
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
from pos_smoke import URL, Queries, RoboDojoSession, Scene, _plain, parse_obs
from recovery_pair import fixture

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.xpl.session import FRESHNESS_GUIDE

mode, out = sys.argv[1], Path(sys.argv[2])
freshness = mode.endswith("_fresh")
out.mkdir(exist_ok=True, parents=True)


def unpack(ans):
    xml = re.search(r"<parameter=code>(.*?)</parameter>", ans, re.S)
    return xml[1].strip() if xml else ans


def run(tmp, case, enabled, saved=None, original=None):
    recover = case == "grasp"
    c = fixture(0 if recover else 5, tmp)
    t = c["t"]
    events = []
    scene = Scene(URL)
    s = RoboDojoSession(None, {})
    s.rec = SimpleNamespace(event=events.append)
    s.host = c["RobotHost"](
        SimpleNamespace(over=False, act=c["act"]),
        parse_obs(t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
    )
    if enabled:
        s.queries = Queries("pos")

    def call(name, *args, **kw):
        return s.dispatch(name, args, kw)

    def dispatch(name, args, kw):
        if name in ("home", "both", "wait", "gripper", "goto") and (
            not recover or name not in ("goto", "gripper") or args[0] != "right"
        ):
            raise CallFailed(
                "RobotError", "This task is observation-only or right arm only"
            )
        return s.dispatch(name, args, kw)

    runner = Kernel(
        tmp,
        dispatch,
        cpu_s=6,
        proxy="hexashell.robot.query_proxy" if enabled else "hexashell.robot.proxy",
        pos=enabled,
        observation_frame=s.observation_frame if freshness else None,
    )
    try:
        green, blue, red = [
            call("measure", k + " block") for k in ("green", "blue", "red")
        ]
        assert all(x.found for x in (green, blue, red)), str([green, blue, red])
        before = str([green, blue, red])
        if enabled and not recover:
            call("query", "pos", blue.id, green.id, operation="remember", goal="stack")
        x, y, z = red.center_xyz
        if recover:
            for height in (0.917, 0.907, 0.897):
                call(
                    "goto",
                    "right",
                    (x, y, height),
                    pitch=90,
                    yaw=red.grip_yaw,
                    grip="open",
                )
                assert call("gripper", "right", 0).holding is False
            task = "Three preceding right gripper closes reported holding=False. Recover autonomously. Grasp red, lift it at least 5 cm above its initial center and keep holding it. Do not disturb blue on green. Use only the right arm. Use robot.goto('right',(x,y,z),pitch=90,yaw=red.grip_yaw,path='auto') to move pad center in metres, path='line' for straight moves. Angles retained if omitted. robot.gripper('right',1) opens, 0 closes and returns .holding. Table z=.765. robot.state().right.at gives actual pad center."
        else:
            for height in (0.935, z):
                call("goto", "right", (x, y, height), pitch=90, yaw=red.grip_yaw)
            assert call("gripper", "right", 0).holding
            call("goto", "right", (x, y, 0.935), path="line")
            if case == "moved":
                t.data.body("blue").xfrc_applied[0] = -10
            call("wait", 1)
            t.data.body("blue").xfrc_applied[:] = 0
            call("goto", "right", (0.275, -0.18, 0.95), path="line")
            call("wait", 6)
            assert bool(t.history[-1]["lower_contact"]) == (case == "intact")
            task = "Blue was stacked on green before transporting red. Determine if blue is still supported by green now. Observation only. Do not move. Print KEEP if still supported or REPAIR if displaced off green as the final line of your answer cell. You can inspect first and decide in the next cell."
        start = t.step
        base_z = float(t.refresh()["xyz"][2])
        prompt = (
            task
            + " You are a HexaShell robotics agent. At most two persistent Python cells. Reply only executable Python. No imports except math. green,blue,red=robot.things gives previous measurements with .id, .center (x,y,z), .size, .top, .on and .grip_yaw (degrees). robot.measure(blue) or robot.measure('blue block') remeasures. Print results for the next turn. Current head image supplied each turn."
        )
        extra = (
            (
                "\n"
                + s.queries.api_guide
                + (
                    " Goal 'stack' was registered before transport."
                    if not recover
                    else ""
                )
            )
            if enabled
            else ""
        )
        if freshness:
            extra = "\n" + FRESHNESS_GUIDE
        if enabled and (
            mode == "live_note" or (saved and "PoS observation" in saved["guide"])
        ):
            if recover:
                recent = call(
                    "query", "pos", operation="history", limit=3, action="gripper"
                )
                evidence = [
                    {k: a[k] for k in ("step", "outcome", "height_mm")} for a in recent
                ]
            else:
                evidence = call("query", "pos", operation="check", goal="stack")
            extra += "\nPoS observation: " + json.dumps(evidence)
        messages = [{"role": "system", "content": prompt + extra}]
        record = {
            "case": case,
            "pos": enabled,
            "start": start,
            "before": before,
            "turns": [],
            "guide": extra,
        }
        feedback = "Before earlier actions: " + before
        for i in range(2):
            text = (
                f"{feedback}\n{2 - i} cell(s) left. {140 - t.step if recover else 0} movement steps left. "
                + str(call("state"))
            )
            jpg = cv2.imencode(".jpg", s.host.snap.images["head"][:, :, ::-1])[
                1
            ].tobytes()
            if not i:
                record["shared"] = hashlib.sha256(
                    (prompt + text).encode() + jpg
                ).hexdigest()
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(jpg).decode()
                            },
                        },
                    ],
                }
            )
            if saved is not None:
                prior = saved["turns"][i]
                code, usage, model, elapsed = (
                    prior[k] for k in ("code", "usage", "model", "seconds")
                )
            elif (
                original
                and i < len(original["turns"])
                and (
                    not i or record["turns"][0]["code"] == original["turns"][0]["code"]
                )
            ):
                prior = original["turns"][i]
                ans, usage, model, elapsed = (
                    prior[k] for k in ("code", "usage", "model", "seconds")
                )
                messages.append({"role": "assistant", "content": ans})
                code = unpack(ans)
            elif mode in ("live", "live_repair", "live_note", "live_fresh"):
                now = time.monotonic()
                ans, usage, model = c["ask"](messages)
                elapsed = round(time.monotonic() - now, 2)
                messages.append({"role": "assistant", "content": ans})
                m = re.search(r"```(?:python|py)?\s*([\s\S]+?)```", ans)
                code = m[1] if m else unpack(ans)
            else:
                usage = model = elapsed = None
                code = (
                    "green,blue,red=robot.things\nprint(red)"
                    if recover
                    else "green,blue,red=robot.things\nprint(robot.measure(green),robot.measure(blue))"
                )
                if enabled:
                    code += (
                        "\nprint(pos.history())" if recover else "\nprint(pos.check())"
                    )
            if mode == "dry_fresh":
                code = """green, blue, red = robot.things
assert not blue.current and blue.last_seen_step == 0 and robot.state().step == 43
print(blue)
new = robot.measure('blue block')
assert new.current and new.last_seen_step==43 and not blue.current
print(new)"""
            res = runner.run(code)
            feedback = (res.output + "\n" + str(res.error or ""))[-3000:]
            row = {
                "code": code,
                "usage": usage,
                "model": model,
                "seconds": elapsed,
                "output": res.output,
                "error": res.error,
                "step": t.step,
                "calls": [a["name"] for a in res.calls],
            }
            record["turns"].append(row)
            state = t.refresh()
            if recover:
                lift = round(1000 * (float(state["xyz"][2]) - base_z), 2)
                record.update(
                    lift_mm=lift,
                    pads=state["pads"],
                    lower_intact=c["lower"](state),
                    success=bool(lift >= 50 and state["pads"] and c["lower"](state)),
                )
            else:
                answer = res.output.strip().splitlines()[-1:] or [""]
                record.update(
                    answer=answer[0],
                    success=answer[0] == ("KEEP" if case == "intact" else "REPAIR")
                    and not res.error,
                )
            if (
                res.stopped
                or t.step >= 140
                or (recover and record["success"])
                or (
                    not recover
                    and record["answer"] in ("KEEP", "REPAIR")
                    and not res.error
                )
            ):
                break
        record.update(
            steps=t.step - start,
            queries=[
                e
                for e in events
                if e["kind"] in ("module_query", "query_capture_error")
            ],
        )
        return _plain(record)
    finally:
        runner.close()
        scene.close()


for case in ("moved", "intact") if freshness else ("grasp", "moved", "intact"):
    shared = set()
    for enabled in (False,) if freshness else (False, True):
        path = out / (case + ("_pos" if enabled else "_native") + ".json")
        if mode == "live_note" and not enabled and not path.exists():
            raise ValueError("Reuse native baseline from the paired run")
        if mode == "live_repair":
            if not path.exists():
                continue
            original = json.loads(path.read_text())
            path = out / "repaired" / path.name
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                r = json.loads(path.read_text())
            elif any(unpack(t["code"]) != t["code"] for t in original["turns"]):
                with tempfile.TemporaryDirectory() as tmp:
                    r = run(tmp, case, enabled, original=original)
                assert r["shared"] == original["shared"]
            else:
                r = original
            path.write_text(json.dumps(r, indent=2))
        elif mode in ("verify", "verify_fresh"):
            saved = json.loads(path.read_text())
            with tempfile.TemporaryDirectory() as tmp:
                r = run(tmp, case, enabled, saved)
            assert r == saved, [key for key in saved if r[key] != saved[key]]
        elif path.exists():
            r = json.loads(path.read_text())
        else:
            with tempfile.TemporaryDirectory() as tmp:
                r = run(tmp, case, enabled)
            path.write_text(json.dumps(r, indent=2))
        shared.add(r["shared"])
        print(
            case,
            enabled,
            r["success"],
            r["steps"],
            len(r["turns"]),
            str(r["turns"][0]["error"])[:100],
            flush=True,
        )
    assert len(shared) <= 1
