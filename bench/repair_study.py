"""Repeat one archived decision. Only --live can request a new reply."""

import argparse
import hashlib
import json
import random
import re
import tempfile
from pathlib import Path

from recovery_pair import trial

from hexashell.runtime.records import _plain

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "repair-study-v1"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Study:
    active = False

    def __init__(self, case, group, mode, saved):
        self.case, self.group, self.mode, self.saved = case, group, mode, saved
        self.source = json.loads((ROOT / "paired-live" / f"{case}-1.json").read_text())
        self.calls = [[], []]
        self.turn = 0

    def start(self, host):
        self.measured = [
            (o.id, list(o.center_xyz)) for o in host.dispatch("things", (), {})
        ]
        self.active = True

    def dispatch(self, host, name, args, kw):
        if not self.active:
            return host.dispatch(name, args, kw)
        call = {"name": name, "step": host.snap.step}
        self.calls[self.turn].append(call)
        try:
            result = host.dispatch(name, args, kw)
            if name == "goto":
                call.update(target=result.target, dry=result.dry_run)
            if name == "gripper":
                call.update(
                    goal=result.goal,
                    holding=result.holding,
                    at=host.dispatch("state", (), {}).right.at,
                )
            return result
        finally:
            call["cost"] = host.snap.step - call["step"]

    def note(self):
        if self.group == "A":
            return ""
        prior = self.calls[0]
        close = next(c for c in prior if c.get("goal", 1) <= 0.05)
        text = f"Physical: right close returned holding={close['holding']}."
        if self.group in "CD":
            diffs = []
            for key, center in self.measured:
                delta = [round(1000 * (a - b), 1) for a, b in zip(close["at"], center)]
                diffs.append(f"#{key} {delta}")
            text += (
                " At close, pad center minus each last measured center (xyz mm, historical estimates): "
                + ", ".join(diffs)
            )
        if self.group == "D":
            move = next(
                c
                for c in reversed(prior[: prior.index(close)])
                if c["name"] == "goto" and not c["dry"]
            )
            text += (
                f" Last pre-close goto xyz={move['target']} m commands pad center. "
                "robot.state().right.holding is an attribute. robot.things exposes .center in the same frame. "
                f"Previous wait calls cost {sum(c['cost'] for c in prior if c['name'] == 'wait')} steps."
            )
        return text

    def reply(self, n, messages, ask, row, history, initial):
        assert initial == self.source["common"]
        if n == 1:
            code = self.source["turns"][0]["code"]
            assert row["note"] == self.source["turns"][0]["note"]
            messages.append({"role": "assistant", "content": code})
            return code
        self.turn = 1
        assert (
            _plain(history)
            == self.source["history"][
                : self.source["turns"][0]["step"] - self.source["start"]
            ]
        )
        content = messages[-1]["content"][0]
        content["text"] += (
            f"\nRemaining: {140 - row['step_before']} control steps, one Python cell."
        )
        self.base = digest(messages)
        self.extra = self.note()
        if self.extra:
            content["text"] += "\n" + self.extra
        self.request = digest(messages)
        if self.mode == "dry":
            return "pass"
        if self.mode == "verify":
            assert self.request == self.saved["request"]
            return self.saved["turns"][1]["code"]
        answer, row["usage"], row["model"] = ask(messages)
        match = re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
        return match[1] if match else answer


def run(case, group, rep, mode):
    path = OUT / f"{case}-{rep}-{group}.json"
    if mode == "live" and path.exists():
        return json.loads(path.read_text())
    saved = json.loads(path.read_text()) if mode == "verify" else None
    study = Study(case, group, mode, saved)
    with tempfile.TemporaryDirectory() as tmp:
        r = trial(case, True, tmp, True, study=study)
    r.update(
        base=study.base,
        request=study.request,
        extra=study.extra,
        calls=_plain(study.calls),
    )
    if saved:
        for k in ["calls", "history", "success", "damage", "steps", "base", "extra"]:
            assert r[k] == saved[k], (path, k)
    if mode == "live":
        with path.open("x") as f:
            json.dump(r, f)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dry", "live", "verify"])
    mode = p.parse_args().mode
    OUT.mkdir(exist_ok=True)
    rng = random.Random(1218)
    bases = {}
    for rep in range(1 if mode == "dry" else 2):
        for case in (5, 0):
            for group in rng.sample("ABCD", 4):
                r = run(case, group, rep, mode)
                assert r["base"] == bases.setdefault(case, r["base"])
                t = r["turns"][1]
                print(
                    case,
                    rep,
                    group,
                    r["success"],
                    r["damage"],
                    t["step"] - t["step_before"],
                    str(t["error"] or "")[-55:],
                    r["extra"] if mode == "dry" else "",
                    flush=True,
                )
