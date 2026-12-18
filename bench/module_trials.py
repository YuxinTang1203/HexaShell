"""Matched physical tasks. Use --autonomous for six-cell, free-motion trials."""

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
from urllib.error import HTTPError, URLError

import cv2
from pos_smoke import URL, Queries, RoboDojoSession, Scene, _plain, parse_obs
from recovery_pair import fixture

from hexashell.kernel.host import Kernel
from hexashell.xpl.session import FRESHNESS_GUIDE, NATIVE_EXAMPLES

BIND_GUIDE = (
    "Object variables are not predefined. First assign them from robot.things "
    "using the task's order, e.g. obj = robot.things[0] if the first item is the target."
)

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


# Full control, no scripted motions. Only the scorer sees physical identities.
AUTONOMOUS = {
    "lift_pair": (
        0,
        "Lift the red block initially on the table at least 50 mm and keep holding it. The other red block must stay on green.",
    ),
    "cross": (
        0,
        "Move red across the stack to table XY (0.045,-0.120) m within 20 mm, release and retreat. Leave it stationary.",
    ),
    "relay_pair": (
        2,
        "Move the loose red block to table XY (0.275,-0.215) m within 20 mm. Fully release it, retreat and let it settle for 5 steps. Then pick up that same block again and lift it at least 50 mm above the table's original block center. Finish holding it.",
    ),
    "stack_pair": (
        5,
        "Place the red block initially on the table on top of the other red block within 20 mm of its XY center. Release and retreat. Leave the stack stationary.",
    ),
}


# Separate from the full runs. Each pair starts from a matched release.
REGRASP = {
    f"regrasp_{idx}": (
        idx,
        "The red block was moved and released after the saved measurements. Pick it up again and carry it to XY (0.240,-0.120) within 20 mm. Finish holding it at least 50 mm above its original center.",
    )
    for idx in (0, 1, 2, 5)
}


def stage_release(session, red):
    from specialists import Robot, hold

    r = Robot(session.dispatch)
    hold(r, red, 0.925)
    r.goto("right", (0.275, -0.215, 0.925), path="line")
    r.goto("right", (0.275, -0.215, 0.789), path="line")
    r.gripper("right", 1)
    r.goto("right", (0.275, -0.215, 0.94), path="line")
    r.wait(5)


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
            and math.dist(x["xyz"][:2], destination) <= 0.020
            and abs(x["xyz"][2] - 0.785) < 0.005
        )

    destination = (0.045, -0.120) if task == "cross" else (0.275, -0.215)
    if task in REGRASP:
        ok = (
            c["lower"](r)
            and len(r["pads"]) == 2
            and lift >= 50
            and math.dist(r["xyz"][:2], (0.240, -0.120)) <= 0.020
        )
    elif task in ("easy", "lift_pair"):
        ok = c["lower"](r) and len(r["pads"]) == 2 and lift >= 50
    elif task == "relay_pair":
        staged = any(
            all(placed(x) for x in t.history[i - 5 : i])
            for i in range(5, len(t.history) + 1)
        )
        ok = staged and c["lower"](r) and len(r["pads"]) == 2 and lift >= 50
    elif task in ("medium", "cross"):
        ok = len(t.history) >= 5 and all(placed(x) for x in t.history[-5:])
    else:
        ok = c["passed"]()
    return _plain(
        {
            "success": bool(ok),
            **({"staged": staged} if task == "relay_pair" else {}),
            "lift_mm": round(lift, 2),
            "lower_intact": c["lower"](r),
            "xyz": r["xyz"],
            "pads": r["pads"],
            "support_contact": r["support_contact"],
            "steps": t.step,
        }
    )


def run(mode, tmp, task, group, saved, *, trace=None, connected=False):
    short = task in REGRASP
    full = task in AUTONOMOUS or short
    pair = task in ("lift_pair", "relay_pair", "stack_pair")
    cells = 1 if short else 6 if full else 2
    index, goal = (REGRASP if short else AUTONOMOUS if full else TASKS)[task]
    c = fixture(index, tmp)
    t = c["t"]
    t.instruction = goal + " Keep blue stacked on green."
    if pair:
        t.blue.color = t.red.color
        t.instruction = goal
        c["initial"] = hashlib.sha256(
            t.data.qpos.tobytes()
            + t.data.qvel.tobytes()
            + b"".join(i.tobytes() for i in parse_obs(t.obs(), 1).images.values())
        ).hexdigest()
    log = []
    s = RoboDojoSession(None, {})
    s.inline = connected
    s.rec = SimpleNamespace(event=log.append)
    scene = Scene(URL)
    s.host = c["RobotHost"](
        SimpleNamespace(over=False, act=c["act"]),
        parse_obs(t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
        log=log.append,
    )
    modules = "" if group in ("examples", "bound") else GROUPS[group]
    if modules:
        s.queries = Queries(modules, inline=full)
    proxy = "gaph" if "gaph" in modules else ("query" if modules else "")

    turn = -1  # Initial observation bindings precede any agent action.

    def record(name, args, kwargs):
        # Model-issued calls only. Neither the trace nor scoring data enters the prompt.
        entry = {"turn": turn + 1, "step": t.step, "name": name}
        trace.append(entry)
        if name == "gripper":
            entry["opening"] = args[1]
        if name == "goto":
            entry["preview"] = bool(kwargs.get("dry_run"))
        result = s.dispatch(name, args, kwargs)
        if name == "gripper":
            entry["holding"] = result.holding
        if name == "goto":
            entry.update(path=result.path, route=result.route, notes=result.notes)
        if name in ("gripper", "goto"):
            entry["tcp"] = s.host.driver.grasp_pose("right")[:3, 3].tolist()
        if name == "measure":
            entry.update(
                id=result.id,
                found=result.found,
                center=result.center if result.found else None,
            )
        return result

    kernel = Kernel(
        tmp,
        s.dispatch if trace is None else record,
        cpu_s=6,
        proxy="hexashell.robot." + (proxy + "_" if proxy else "") + "proxy",
        pos="pos" in modules,
        openvl="openvl" in modules,
        observation_frame=s.observation_frame,
    )
    try:
        start = float(t.refresh()["xyz"][2])
        if pair:
            s.dispatch("measure", ("green block",), {})
            masks = s.dispatch("find", ("head", "red block"), {})
            assert len(masks) == 2, len(masks)
            for mask in sorted(masks, key=lambda m: m.centroid):
                s.dispatch("measure", (mask,), {})
        for word in () if pair else ("green", "blue", "red"):
            s.dispatch("measure", (word + " block",), {})
        obs = s.dispatch("things", (), {})
        if connected:
            s.cell_note()  # Initial observations are already provided in full.
            if not pair:
                # The fixture gives these names and order explicitly. Keep the
                # measurement cell in the same namespace as the continuation.
                init = kernel.run("green, blue, red = robot.things")
                assert not init.error, init.error
        if short:
            stage_release(s, obs[2])
            state = t.refresh()
            assert (
                c["lower"](state)
                and not state["pads"]
                and math.dist(state["xyz"][:2], (0.275, -0.215)) < 0.020
            )
            obs = s.dispatch("things", (), {})
        prompt = goal + GUIDE + FRESHNESS_GUIDE
        if full:
            prompt = prompt.replace("two persistent", "six persistent")
            prompt += " You decide how to plan, sense, move and recover. robot.measure(thing) remeasures. robot.find('head','red block') returns masks you can measure."
            if pair:
                prompt = (
                    prompt.replace(
                        "Keep blue stacked on green.",
                        "Keep the original lower pair stacked.",
                    )
                    .replace(
                        "green,blue,red=robot.things gives the initial observations in that order.",
                        "robot.things initially contains green and two red blocks. Use measured centers to distinguish them.",
                    )
                    .replace("red.grip_yaw", "target.grip_yaw")
                )
        if short:
            prompt = prompt.replace(
                "six persistent Python cells", "one Python cell"
            ).replace("Print results for next cell.", "Complete the task in this cell.")
        extra = "\n" + s.queries.api_guide if modules else ""
        if connected:
            extra = ""
        if group == "examples":
            extra = "\n" + NATIVE_EXAMPLES
        if group == "bound":
            extra = "\n" + BIND_GUIDE + "\n" + NATIVE_EXAMPLES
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
        if connected and short:
            s.cell_note()  # The preparation is not an agent action.
        for turn in range(cells):
            text = (
                feedback
                + f"\n{cells - turn} cell(s) left. {140 - t.step} steps left. "
                + str(s.dispatch("state", (), {}))
            )
            jpg = cv2.imencode(".jpg", s.host.snap.images["head"][:, :, ::-1])[
                1
            ].tobytes()
            if not turn:
                result["shared"] = hashlib.sha256(
                    (prompt if full else prompt + text).encode() + jpg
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
                cache = out / f"{task}_{group}_{turn}.reply"
                digest = hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest()
                if cache.exists():
                    prior = json.loads(cache.read_text())
                    assert digest == prior["digest"]
                    answer, usage, model = prior["reply"]
                else:
                    print("request", task, group, turn + 1, flush=True)
                    try:
                        answer, usage, model = c["ask"](messages)
                    except HTTPError as exc:
                        error = exc.read().decode(errors="replace")
                        print(
                            "HTTP",
                            exc.code,
                            re.sub(r"sk-[^ ]+", "[key]", error[:260]),
                            flush=True,
                        )
                        raise
                    cache.write_text(
                        json.dumps({"digest": digest, "reply": [answer, usage, model]})
                    )
                elapsed = round(time.monotonic() - then, 2)
                messages.append({"role": "assistant", "content": answer})
                m = re.search(
                    r"<parameter=code>(.*?)</parameter>", answer, re.DOTALL
                ) or re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
                code = (m[1] if m else answer).strip()
            elif mode == "verify":
                if turn >= len(saved["turns"]):
                    break
                prior = saved["turns"][turn]
                code, model, usage, elapsed = [
                    prior[k] for k in ("code", "model", "usage", "seconds")
                ]
            else:
                model = usage = elapsed = None
                code = "green,blue,red=robot.things\nassert red.current\nprint(red)"
                if short:
                    code = "green,blue,red=robot.things\nassert not red.current\nred=robot.measure(red)\nassert red.current"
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
            note = s.cell_note() if connected else None
            if connected:
                result["turns"][-1]["note"] = note
            outcome = score(c, task, start)
            result.update(outcome)
            if full:
                result["turns"][-1]["outcome"] = outcome
                result["turns"][-1]["frame"] = hashlib.sha256(jpg).hexdigest()
            if cell.stopped or t.step >= 140 or result["success"] or mode == "dry":
                break
            feedback = (cell.output + "\n" + (cell.error or ""))[-3000:]
            if note:
                feedback += "\n" + note
        result["queries"] = [
            e for e in log if e["kind"] in ("module_query", "query_capture_error", "route_error")
        ]
        return _plain(result)
    finally:
        kernel.close()
        scene.close()


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    assert mode in ("live", "dry", "verify")
    connected = "--connected" in sys.argv
    if connected:
        out = out / "connected"
    out.mkdir(exist_ok=True, parents=True)
    short = "--regrasp" in sys.argv
    examples = "--examples" in sys.argv or short
    full = "--autonomous" in sys.argv or examples or connected
    selected = {arg for arg in sys.argv[3:] if not arg.startswith("--")}
    for task in REGRASP if short else AUTONOMOUS if full else TASKS:
        if full and selected and task not in selected:
            continue
        shared = set()
        groups = ("native", "openvl", "gaph") if full else GROUPS
        if examples:
            groups = (
                ("examples", "native")
                if short and REGRASP[task][0] % 2
                else ("native", "examples")
            )
        if examples and "--bound" in sys.argv:
            groups = ("bound",)
        if connected:
            groups = ("native", "openvl", "gaph", "pos", "all")
        for group in groups:
            p = out / (task + "_" + group + ".json")
            saved = json.loads(p.read_text()) if p.exists() else None
            if saved and mode != "verify":
                r = saved
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    try:
                        trace = [] if mode == "verify" and examples else None
                        r = run(
                            mode,
                            tmp,
                            task,
                            group,
                            saved,
                            trace=trace,
                            connected=connected,
                        )
                    except (URLError, TimeoutError) as exc:
                        print("incomplete", task, group, type(exc).__name__, flush=True)
                        continue
                if mode == "verify":
                    assert saved == r, [k for k in r if r[k] != saved[k]]
                    if trace is not None:
                        p.with_suffix(".trace").write_text(
                            json.dumps(_plain(trace), indent=2)
                        )
                else:
                    p.write_text(json.dumps(r, indent=2, ensure_ascii=False))
            shared.add(
                (r["initial"], r["shared"], r["initial_text"] if examples else "")
            )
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
