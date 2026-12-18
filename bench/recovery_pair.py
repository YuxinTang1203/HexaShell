"""Paired CPU recovery study using the existing local synthetic tower fixture.

Run from HexaShell-paired-v1. The pinned fixture supplies the scene, scoring,
native prompt and gateway. No trial runner or stored model code is imported.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import cv2

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.runtime.feedback import Feedback
from hexashell.runtime.records import _plain
from hexashell.runtime.shadow import Shadow

FIXTURE = "8b164657c4a6185410e6f694ea968b6ead8a3a68107ef4a714c05c1637ca5694"
# Fixed, shared initial condition only. Reproduce the archived missed placement.
PREFIX = """
green,blue,red=[robot.measure(c+' block') for c in ('green','blue','red')]
top=max(red.top,blue.top)+.105
def move(pt,path='line'):
    assert robot.goto('right',pt,pitch=90,yaw=red.grip_yaw or 0,roll=0,path=path).ok
move((*red.center[:2],top),'auto')
move(red.center)
assert robot.gripper('right',0).holding
move((*red.center[:2],top))
move((*red.center[:2],top))
move(red.center)
robot.gripper('right',1)
move((*red.center[:2],top))
for ob in (green,blue,red):robot.measure(ob)
"""


def fixture(idx, tmp):
    source = Path("trial.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != FIXTURE:
        raise ValueError("unexpected CPU fixture version")
    text = source.decode()
    setup = text.split("scene=Scene(")[0].replace('stack.OUT=Path("tmp")', "stack.OUT=tmpdir")
    setup = setup.replace("group,idx=sys.argv[1:3]", "group='A'")
    ctx = {"tmpdir": Path(tmp), "idx": idx}
    exec(compile(setup + text[text.index("prompt=") : text.index("def normal(")], "trial.py", "exec"), ctx)  # noqa: S102 - pinned local fixture only
    return ctx


def trial(idx, enabled, tmp, live, *, saved=None, study=None):
    c = fixture(idx, tmp)
    t = c["t"]
    events = []
    scene = c["Scene"]("http://fake", client=c["OutlinesByColour"](t), log=events.append)
    host = c["RobotHost"](
        c["NS"](over=False, act=c["act"]),
        c["parse_obs"](t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
        log=events.append,
    )

    def dispatch(name, args, kw):
        if name in ("home", "both") or (name in ("goto", "gripper") and args[0] != "right"):
            raise CallFailed("RobotError", "right arm only")
        if study is not None:
            return study.dispatch(host, name, args, kw)
        return host.dispatch(name, args, kw)

    shadow = Shadow()
    policy = Feedback(["group"], group_size=3, preview=not enabled)

    def observe(n, result):
        for e in events:
            shadow.event(e)
        events.clear()
        row = shadow.snapshot(n, n, t.step)
        return (
            policy.evaluate(
                row,
                calls=[a["name"] for a in result.calls],
                visible=result.output,
                budget_s=0,
                turns_left=2 - n,
                steps_left=140 - t.step,
            )
            or ""
        )

    runner = Kernel(tmp, dispatch, cpu_s=6)
    try:
        pre = runner.run(PREFIX)
        if pre.error:
            raise RuntimeError(pre.error)
        reference = json.loads(
            Path(f"../HexaShell-native-v2/core_eval/ability/miss-{idx}.json").read_text()
        )
        if (
            c["initial"] != reference["initial"]
            or _plain(t.history) != reference["history"]
            or c["passed"]()
        ):
            raise RuntimeError("missed placement was not reproduced")
        note = observe(0, pre)
    finally:
        runner.close()
    start = t.step
    if study is not None:
        study.start(host)
    # Use a fresh kernel, without variables or helpers from the setup cell.
    turns = []
    prompt = c["prompt"].replace("at most 3 Python cells", "at most 2 Python cells")
    messages = [{"role": "system", "content": prompt}]
    runner = Kernel(tmp, dispatch, cpu_s=6, proxy=getattr(study, "proxy", "hexashell.robot.proxy"))
    feedback = "Continue the task from the current observation."
    try:
        for n in getattr(study, "turns", (1, 2)):
            state = {
                "step": t.step,
                "arms": str(host.dispatch("state", (), {})),
                "measurements": str(host.dispatch("things", (), {})),
            }
            img = cv2.imencode(".jpg", host.snap.images["head"][:, :, ::-1])[1].tobytes()
            common = feedback + "\n" + json.dumps(state)
            if n == 1:
                digest = hashlib.sha256((prompt + common).encode() + img).hexdigest()
            row = {"note": note, "step_before": t.step}
            turns.append(row)
            if not live:
                break
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": common + ("\n" + note if note else "")},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + base64.b64encode(img).decode()
                            },
                        },
                    ],
                }
            )
            if study is not None:
                row["code"] = study.reply(n, messages, c["ask"], row, t.history[start:], digest)
            elif saved is not None:
                row["code"] = saved["turns"][n - 1]["code"]
            else:
                answer, row["usage"], row["model"] = c["ask"](messages)
                messages.append({"role": "assistant", "content": answer})
                match = re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
                row["code"] = match[1] if match else answer
            result = runner.run(row["code"])
            row.update(error=result.error, step=t.step)
            row["grips"] = [e for e in events if e["kind"] == "gripper"]
            if c["passed"]() or t.step >= 140 or result.stopped:
                break
            feedback = (
                "Task not yet verified. Inspect the new view and recover. "
                + result.output[-450:]
                + str(result.error)[-420:]
            )
            note = observe(n, result)
    finally:
        runner.close()
        scene.close()
    history = t.history[start:]
    damage = any(all(not c["lower"](a) for a in history[i : i + 3]) for i in range(len(history) - 2))
    return {
        "layout": idx,
        "enabled": enabled,
        "common": digest,
        "start": start,
        "turns": turns,
        "success": bool(c["passed"]()),
        "damage": damage,
        "steps": t.step - start,
        "history": _plain(history),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        pair = []
        for active in (bool(i % 2), not bool(i % 2)):
            path = args.output / f"{i}-{int(active)}.json"
            if path.exists():
                d = json.loads(path.read_text())
                if d["live"] != args.live:
                    raise ValueError("use separate directories for dry and live runs")
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    d = trial(i, active, tmp, args.live)
                d["live"] = args.live
                with path.open("x") as f:
                    json.dump(d, f)
            pair.append(d["common"])
            print(
                i,
                active,
                bool(d["turns"][0]["note"]),
                d["success"],
                d["damage"],
                d["steps"],
                len(d["turns"]),
                flush=True,
            )
        if pair[0] != pair[1]:
            raise RuntimeError("unequal starting observations")
