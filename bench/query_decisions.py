"""Short paired decisions. No changes to the policy or driver."""

import json
import re
import sys
import tempfile
import time
from pathlib import Path

from query_short import Short
from recovery_pair import fixture, trial
from repair_study import Study, digest

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.runtime.queries import Queries
from hexashell.runtime.records import _plain

mode, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)


def save(path, d):
    with path.open("x") as f:
        json.dump(_plain(d), f, indent=2)


def reply(ask, messages, row):
    start = time.monotonic()
    answer, row["usage"], row["model"] = ask(messages)
    row["seconds"] = round(time.monotonic() - start, 2)
    match = re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
    return match[1] if match else answer


class Retry(Short):
    turns = (1, 2)

    def reply(self, n, messages, ask, row, history, initial):
        if n == 1:
            assert initial == self.source["common"]
            code = self.source["turns"][0]["code"]
            messages.append({"role": "assistant", "content": code})
            return code
        assert _plain(history) == self.source["history"][: 71 - self.source["start"]]
        assert row["step_before"] == 71
        messages[-1]["content"][0]["text"] += (
            "\nThe previous close reported holding=False. 69 control steps left, one Python cell. robot.state().right.holding is an attribute. Coordinates are tuples. Recover the grasp and finish the placement."
        )
        row["shared"] = digest(messages)
        if self.q:
            messages[0]["content"] += "\n" + self.q.guide
        row["request"] = digest(messages)
        if mode == "dry_retry":
            return "pass"
        if mode == "verify_retry":
            old = json.loads(self.path.read_text())["turns"][1]
            assert old["request"] == row["request"]
            return old["code"]
        return reply(ask, messages, row)


def retry():
    common = set()
    for name, modules in [("native", ""), ("all", "openvl,gaph,pos")]:
        path = out / f"retry_{name}.json"
        if mode == "live_retry" and path.exists():
            continue
        study = Retry(modules, mode, path)
        study.source = Study(5, "A", "dry", None).source
        with tempfile.TemporaryDirectory() as temp:
            r = trial(5, False, temp, True, study=study)
        r["queries"] = study.calls
        row = r["turns"][1]
        common.add(row["shared"])
        assert len(common) == 1
        if mode == "live_retry":
            save(path, r)
        if mode == "verify_retry":
            old = json.loads(path.read_text())
            assert all(
                _plain(r[k]) == old[k]
                for k in ("history", "success", "damage", "queries")
            )
        print(
            name,
            r["success"],
            r["damage"],
            row["step"] - 71,
            len(study.calls),
            row["grips"],
            str(row["error"])[-110:],
        )


if mode.endswith("_retry"):
    retry()

from types import SimpleNamespace as NS

import numpy as np
from test_vision import FakeTable, OutlinesByColour, Scene, _Host, _hover_q, on_table

from hexashell.runtime.evidence import measure
from hexashell.state import parse_obs


def identity(swap):
    a = on_table((0.05, 0.02), (0.05, 0.035, 0.05), 20, "red block", (200, 40, 40))
    b = on_table((-0.055, 0.02), a.size, 20, "red block", (190, 50, 50))
    t = FakeTable(
        [a, b], start_q={"left": _hover_q("left", a.center[:2]), "right": np.zeros(6)}
    )
    scene = Scene("http://fake", client=OutlinesByColour(t))
    scene.bind(_Host(t))
    try:
        first = scene.measure("red block")
        before = measure(first, scene.host.snap, scene)
        if swap:
            a.center, b.center = b.center, a.center
        t.step += 1
        scene.host.snap = parse_obs(t.obs(), 2)
        after = measure(scene.measure(first), scene.host.snap, scene)
        assert (
            after["found"]
            and after["id"] == first.id
            and abs(after["center"][0] - before["center"][0]) < 0.01
        )
        return _plain([[before], [after]]), {}, "CHANGE" if swap else "KEEP"
    finally:
        scene.close()


def placement(reverse):
    packets = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/continuity/A-place-0-0.json"
        ).read_text()
    )
    events = [
        e
        for p in packets
        for c in p["calls"]
        for e in c["events"]
        if e["kind"] == "measure" and e["step"] == 0
    ]
    choices = [(0.018, 0.00655), (-0.009, 0.024)]
    if reverse:
        choices.reverse()
    # CPU7/0 true dimensions 95x75 and 50x35 mm. Both short axes at 110 degrees.
    import math

    a = math.radians(20)
    margins = [
        min(
            0.0475 - 0.025 - abs(x * math.cos(a) + y * math.sin(a)),
            0.0375 - 0.0175 - abs(y * math.cos(a) - x * math.sin(a)),
        )
        for x, y in choices
    ]
    assert min(margins) < 0 < max(margins)
    return (
        [events],
        {"A": choices[0], "B": choices[1], "yaw": 110},
        "AB"[margins.index(max(margins))],
    )


def transport(c, push):
    t = c["t"]
    scene = c["Scene"]("http://fake", client=c["OutlinesByColour"](t))
    h = c["RobotHost"](
        NS(over=False, act=c["act"]),
        parse_obs(t.obs(), 1),
        scene=scene,
        speed=c["ik"].speed_named("v2"),
    )

    def call(name, *a, **kw):
        return h.dispatch(name, a, kw)

    def look():
        return [
            _plain(measure(call("measure", label), h.snap, scene))
            for label in ("green block", "blue block")
        ]

    try:
        before = look()
        red = call("measure", "red block")
        for z in (0.935, red.center_xyz[2]):
            call("goto", "right", (*red.center_xyz[:2], z), pitch=90, yaw=red.grip_yaw)
        assert call("gripper", "right", 0).holding
        call("goto", "right", (*red.center_xyz[:2], 0.935), path="line")
        if push:
            t.data.body("blue").xfrc_applied[0] = -10
        call("wait", 1)
        t.data.body("blue").xfrc_applied[:] = 0
        call("goto", "right", (0.275, -0.18, 0.95), path="line")
        call("wait", 6)
        after = look()
        last = t.history[-1]
        assert bool(last["lower_contact"]) != push, last["lower_offset"]
        return [before, after], {}, "REPAIR" if push else "KEEP"
    finally:
        scene.close()


def prepare():
    cases = {}
    for module, make in [("openvl", identity), ("gaph", placement), ("pos", transport)]:
        cases[module] = []
        for i in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                data = make(fixture(5, tmp), i) if module == "pos" else make(i)
            cases[module].append(data)
            print(
                module,
                data[2],
                [
                    (e["id"], e["on"], e["center"], e["warning"] is not None)
                    for e in data[0][-1]
                ],
            )
    (out / "cases.json").write_text(json.dumps(cases))


if mode == "prepare":
    prepare()

TASK = {
    "openvl": "Two same-size reddish blocks may have traded places. RGB illumination is constant. Does the current measurement at the original location still correspond to the same physical block? Print KEEP for the original, CHANGE for substitution. Native handles may be reused. obs['before'] and obs['now'] are measurements including per-camera RGB quartiles.",
    "gaph": "Choose the proposed placement that fits completely on the rectangular base without overhang. Print A or B. obs['item'] and obs['base'] give size (long,short,height) in metres and yaw of the SHORT axis in degrees from world +X. obs['A'],obs['B'] are candidate XY offsets in world metres relative to base center. obs['yaw'] is proposed item short-axis yaw for both.",
    "pos": "While carrying another object, blue previously rested on green. Decide if that lower stack still holds, or needs repair. Print KEEP if still stacked, REPAIR if displaced off support. obs['before'] and obs['now'] each contain 'blue' and 'green' measurements. IDs may change. Centers are in world metres.",
}


def inputs(module, data):
    frames, options, label = data

    def public(e):
        return {
            k: e.get(k)
            for k in ("id", "center", "size", "yaw", "on", "warning", "rgb_iqr")
            if k != "rgb_iqr" or module == "openvl"
        }

    if module == "gaph":
        return dict(item=public(frames[0][0]), base=public(frames[0][1]), **options)

    def pack(frame):
        if module == "openvl":
            return public(frame[0])
        return {"green": public(frame[0]), "blue": public(frame[1])}

    return {"before": pack(frames[0]), "now": pack(frames[-1])}


def execute(module, data, enabled, code, tmp):
    frames, options, label = data
    q = Queries(module)
    for frame in frames:
        for e in frame:
            q.shadow.event(e, openvl=module == "openvl")
        snap = NS(step=e["step"], seq=e["seq"], pictures_behind=0)
    calls = []

    def dispatch(name, args, kw):
        if not enabled or name != "query":
            raise CallFailed("RobotError", "read-only decision")
        try:
            answer = _plain(q.ask(snap, *args, **kw))
        except (ValueError, TypeError) as exc:
            raise CallFailed("RobotError", str(exc)) from exc
        calls.append({"args": args, "options": kw, "response": answer})
        return answer

    runner = Kernel(
        tmp,
        dispatch,
        cpu_s=3,
        proxy="hexashell.robot.query_proxy" if enabled else "hexashell.robot.proxy",
    )
    try:
        r = runner.run("obs=" + repr(inputs(module, data)) + "\n" + code)
        answer = (r.output.strip().splitlines() or [""])[-1].strip()
        return {
            "expected": label,
            "answer": answer,
            "correct": not r.error and answer == label,
            "error": r.error,
            "queries": calls,
        }
    finally:
        runner.close()


def decisions():
    cases = json.loads((out / "cases.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        ask = fixture(5, tmp)["ask"]
        for module, variants in cases.items():
            common = (
                TASK[module]
                + "\nWrite ONE short Python snippet for both independent cases. A variable obs contains one case at a time, a Python dict with the keys shown. Use obs at runtime. No actions or new sensing. Only math may be imported. Print just the requested word. Return executable Python only.\nExamples of actual input, without answers:\n"
                + json.dumps([inputs(module, d) for d in variants])
            )
            for enabled in [False, True]:
                path = out / (module + ("_tool" if enabled else "_native") + ".json")
                if mode.endswith("_fix"):
                    if not path.exists():
                        continue
                    original = json.loads(path.read_text())
                    if not any(
                        r["error"] or not r["answer"] for r in original["results"]
                    ):
                        continue
                    path = path.with_suffix(".fix.json")
                if mode.startswith("live") and path.exists():
                    continue
                messages = [
                    {
                        "role": "system",
                        "content": "You are a robotics agent in the HexaShell Python kernel. Use the measured evidence to make a decision.",
                    },
                    {
                        "role": "user",
                        "content": common
                        + ("\n" + Queries(module).guide if enabled else ""),
                    },
                ]
                if mode.endswith("_fix"):
                    messages += [
                        {"role": "assistant", "content": original["code"]},
                        {
                            "role": "user",
                            "content": "Your snippet failed to run. "
                            + str(
                                next(
                                    (
                                        r["error"]
                                        for r in original["results"]
                                        if r["error"]
                                    ),
                                    "No output. Print the decision directly, actually invoke any functions.",
                                )
                            )[-180:]
                            + "\nTry once more. At most 15 lines of Python. No markdown, comments, or copies of the inputs. obs is provided.",
                        },
                    ]
                row = {
                    "module": module,
                    "enabled": enabled,
                    "shared": digest(common),
                    "request": digest(messages),
                }
                if mode.startswith("live"):
                    code = reply(ask, messages, row)
                elif mode.startswith("verify"):
                    saved = json.loads(path.read_text())
                    assert row["request"] == saved["request"]
                    code = saved["code"]
                else:
                    code = (
                        {
                            "openvl": "print(robot.query('openvl',obs['now']['id']))",
                            "pos": "print(robot.query('pos',obs['now']['blue']['id'],obs['now']['green']['id']))",
                            "gaph": "for c in 'AB':print(robot.query('gaph',1,2,offset=obs[c],yaw=obs['yaw']))",
                        }[module]
                        if enabled
                        else "pass"
                    )
                row.update(
                    code=code,
                    results=[execute(module, d, enabled, code, tmp) for d in variants],
                )
                print(
                    module,
                    enabled,
                    [
                        (r["correct"], len(r["queries"]), r["error"])
                        for r in row["results"]
                    ],
                )
                if mode.startswith("live"):
                    save(path, row)
                elif mode.startswith("verify"):
                    assert saved["results"] == _plain(row["results"])
                elif enabled:
                    for r in row["results"]:
                        print(
                            [
                                (
                                    x["response"].get("inset_mm"),
                                    x["response"].get("estimate"),
                                    (x["response"].get("comparison") or {}).get(
                                        "status"
                                    ),
                                )
                                for x in r["queries"]
                            ]
                        )


if mode in ("dry", "live", "verify", "live_fix", "verify_fix"):
    decisions()


def report():
    cases = json.loads((out / "cases.json").read_text())
    rows = {}
    totals = []
    for path in sorted(out.glob("*_*.json")):
        record = json.loads(path.read_text())
        if path.name.startswith("retry_"):
            t = record["turns"][1]
            record = {
                **t,
                "success": record["success"],
                "damage": record["damage"],
                "queries": record["queries"],
                "last_state": record["history"][-1],
                "steps_used": t["step"] - t["step_before"],
            }
        totals.append(record["usage"]["total_tokens"])
        rows[path.stem] = record
    for pair in [
        ("openvl_native", "openvl_tool"),
        ("pos_native", "pos_tool"),
        ("gaph_native", "gaph_tool"),
        ("retry_native", "retry_all"),
    ]:
        assert rows[pair[0]]["shared"] == rows[pair[1]]["shared"]
    examples = {
        "gaph": """def inset(k):
    return robot.query('gaph',obs['item']['id'],obs['base']['id'],offset=obs[k],yaw=obs['yaw'])['inset_mm']
print(max(('A','B'),key=inset))""",
        "openvl": """print(robot.query('openvl',obs['now']['id'])['comparison']['status'])""",
        "pos": """print(robot.query('pos',obs['now']['blue']['id'],obs['now']['green']['id'])['estimate'])""",
        "native_function": rows["openvl_native.fix"]["code"] + "\nprint(solve(obs))",
    }
    probes = {}
    for k, code in examples.items():
        module = k if k in cases else "openvl"
        with tempfile.TemporaryDirectory() as tmp:
            results = [execute(module, d, k in cases, code, tmp) for d in cases[module]]
        for r in results:
            if k in ("pos", "openvl"):
                r.pop("correct")
        probes[k] = {"code": code, "results": results}
        print(k, [r["answer"] for r in results])
    print(len(rows), sum(totals))
    (out / "report.json").write_text(
        json.dumps(
            {
                "requests": len(rows),
                "tokens": sum(totals),
                "runs": rows,
                "offline_probes": probes,
                "observations": cases,
            },
            indent=2,
        )
    )


if mode == "report":
    report()
