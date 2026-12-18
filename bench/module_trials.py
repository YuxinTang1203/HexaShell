"""Three matched physical tasks. Never send simulation truth to the model."""

import base64
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
from pos_smoke import URL, Queries, RoboDojoSession, Scene, _plain, parse_obs
from recovery_pair import fixture
from hexashell.kernel.host import Kernel
from hexashell.xpl.session import FRESHNESS_GUIDE

GROUPS = {
    "native": "",
    "openvl": "openvl",
    "gaph": "gaph",
    "pos": "pos",
    "all": "openvl,gaph,pos",
}
TASKS = {
    "easy": (
        0,
        "Lift red at least 50 mm above its initial center and keep holding it.",
    ),
    "medium": (
        2,
        "Move red onto the table at XY (0.275, -0.215) m within 20 mm, release and retreat. Leave it stationary.",
    ),
    "hard": (
        5,
        "Place red on top of blue within 20 mm of its XY center, release and retreat. Leave it stationary.",
    ),
}
GUIDE = """ Keep blue stacked on green. Use the right arm only. 140 control steps, at most two persistent Python cells. Return only executable Python. No imports except math. green,blue,red=robot.things gives the initial observations in that order. Thing.center is an (x,y,z) tuple in m, .size a (length,width,height) tuple, .top a height, .grip_yaw in degrees, .on a string. robot.goto('right',(x,y,z),pitch=90,yaw=red.grip_yaw,path='auto') moves pad center. path='line' is straight. Angles retained if omitted. dry_run=True previews. robot.gripper('right',0) closes (.holding), 1 opens. Initially open. robot.wait(n) holds for n steps. robot.state().right.at reads pad center. Table z=.765. Print results for next cell. Head image is provided each turn. """


def score(c, task, start):
    t = c["t"]
    r = t.refresh()
    lift = 1000 * (r["xyz"][2] - start)

    def placed(x):
        return (
            c["lower"](x)
            and not x["pads"]
            and x["gap"] > 0.065
            and x["speed"] < 0.02
            and x["up"] > 0.94
            and math.dist(x["xyz"][:2], (0.275, -0.215)) <= 0.020
            and abs(x["xyz"][2] - 0.785) < 0.005
        )

    if task == "easy":
        ok = c["lower"](r) and len(r["pads"]) == 2 and lift >= 50
    elif task == "medium":
        ok = len(t.history) >= 5 and all(placed(x) for x in t.history[-5:])
    else:
        ok = c["passed"]()
    return _plain(
        {
            "success": bool(ok),
            "lift_mm": round(lift, 2),
            "lower_intact": c["lower"](r),
            "xyz": r["xyz"],
            "pads": r["pads"],
            "support_contact": r["support_contact"],
            "steps": t.step,
        }
    )


def run(mode, tmp, task, group, saved):
    index, goal = TASKS[task]
    c = fixture(index, tmp)
    t = c["t"]
    t.instruction = goal + " Keep blue stacked on green."
    log = []
    s = RoboDojoSession(None, {})
    s.rec = SimpleNamespace(event=log.append)
    scene = Scene(URL)
    s.host = c["RobotHost"](
        SimpleNamespace(over=False, act=c["act"]),
        parse_obs(t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
        log=log.append,
    )
    modules = GROUPS[group]
    if modules:
        s.queries = Queries(modules)
    proxy = "gaph" if "gaph" in modules else ("query" if modules else "")
    kernel = Kernel(
        tmp,
        s.dispatch,
        cpu_s=6,
        proxy="hexashell.robot." + (proxy + "_" if proxy else "") + "proxy",
        pos="pos" in modules,
        openvl="openvl" in modules,
        observation_frame=s.observation_frame,
    )
    try:
        start = float(t.refresh()["xyz"][2])
        for word in ("green", "blue", "red"):
            s.dispatch("measure", (word + " block",), {})
        obs = s.dispatch("things", (), {})
        prompt = goal + GUIDE + FRESHNESS_GUIDE
        extra = "\n" + s.queries.api_guide if modules else ""
        messages = [{"role": "system", "content": prompt + extra}]
        result = {
            "task": task,
            "group": group,
            "layout": index,
            "initial": c["initial"],
            "prompt": prompt,
            "tools": extra,
            "turns": [],
        }
        feedback = "Initial measurements: " + str(obs)
        for turn in range(2):
            text = (
                feedback
                + f"\n{2 - turn} cell(s) left. {140 - t.step} steps left. "
                + str(s.dispatch("state", (), {}))
            )
            jpg = cv2.imencode(".jpg", s.host.snap.images["head"][:, :, ::-1])[
                1
            ].tobytes()
            if not turn:
                result["shared"] = hashlib.sha256(
                    (prompt + text).encode() + jpg
                ).hexdigest()
                result["initial_text"] = text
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
            if mode == "live":
                then = time.monotonic()
                answer, usage, model = c["ask"](messages)
                elapsed = round(time.monotonic() - then, 2)
                messages.append({"role": "assistant", "content": answer})
                m = re.search(
                    r"<parameter=code>(.*?)</parameter>", answer, re.DOTALL
                ) or re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
                code = (m[1] if m else answer).strip()
            elif mode == "verify":
                prior = saved["turns"][turn]
                code, model, usage, elapsed = [
                    prior[k] for k in ("code", "model", "usage", "seconds")
                ]
            else:
                model = usage = elapsed = None
                code = "green,blue,red=robot.things\nassert red.current\nprint(red)"
                if "openvl" in modules:
                    code += "\nprint(openvl.track(red))"
                if "gaph" in modules:
                    code += "\nprint(gaph.grasp(red,arm='right'))"
                if "pos" in modules:
                    code += "\nprint(pos.remember('stack',objects=[blue,green]))"
            cell = kernel.run(code)
            result["turns"].append(
                {
                    "code": code,
                    "output": cell.output,
                    "error": cell.error,
                    "calls": [v["name"] for v in cell.calls],
                    "model": model,
                    "usage": usage,
                    "seconds": elapsed,
                }
            )
            result.update(score(c, task, start))
            if cell.stopped or t.step >= 140 or result["success"] or mode == "dry":
                break
            feedback = (cell.output + "\n" + (cell.error or ""))[-3000:]
        result["queries"] = [
            e for e in log if e["kind"] in ("module_query", "query_capture_error")
        ]
        return _plain(result)
    finally:
        kernel.close()
        scene.close()


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    assert mode in ("live", "dry", "verify")
    out.mkdir(exist_ok=True, parents=True)
    for task in TASKS:
        shared = set()
        for group in GROUPS:
            p = out / (task + "_" + group + ".json")
            saved = json.loads(p.read_text()) if p.exists() else None
            if saved and mode != "verify":
                r = saved
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    r = run(mode, tmp, task, group, saved)
                if mode == "verify":
                    assert saved == r, [k for k in r if r[k] != saved[k]]
                else:
                    p.write_text(json.dumps(r, indent=2, ensure_ascii=False))
            shared.add((r["initial"], r["shared"]))
            assert len(shared) == 1, (task, group)
            print(
                task,
                group,
                r["success"],
                r["steps"],
                len(r["turns"]),
                [e.get("module", "ERROR") for e in r["queries"]],
                str(r["turns"][-1]["error"])[-85:],
                flush=True,
            )
