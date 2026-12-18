"""One model reply per condition from the same archived missed placement."""

import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from query_cpu import GROUPS
from recovery_pair import trial

from hexashell.kernel.host import CallFailed
from hexashell.runtime.queries import Queries
from hexashell.runtime.records import _plain


class Short:
    turns = (1,)

    def __init__(self, modules, mode, path):
        self.q = Queries(modules) if modules else None
        self.proxy = (
            "hexashell.robot.query_proxy" if modules else "hexashell.robot.proxy"
        )
        self.mode, self.path = mode, path
        self.calls = []
        self.active = False

    def dispatch(self, host, name, args, kw):
        if name == "query":
            try:
                answer = _plain(self.q.ask(host.snap, *args, **kw))
            except (TypeError, ValueError) as exc:
                raise CallFailed("RobotError", str(exc)) from exc
            self.calls.append(
                {"step": host.snap.step, "module": args[0], "response": answer}
            )
            return answer
        result = host.dispatch(name, args, kw)
        if self.q and name == "measure":
            self.q.observe(result, host.snap, host.scene)
        return result

    def start(self, host):
        self.active = True

    def reply(self, n, messages, ask, row, history, initial):
        assert self.active and n == 1 and not row["note"]
        remaining = 140 - row["step_before"]
        messages[0]["content"] = messages[0]["content"].replace(
            "140 control steps, at most 2 Python cells, persistent variables.",
            f"{remaining} control steps remaining. One Python cell.",
        )
        row["shared"] = hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode()
        ).hexdigest()
        if self.q:
            messages[0]["content"] += "\n" + self.q.guide
        row["request"] = hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode()
        ).hexdigest()
        if self.mode == "dry":
            return "pass"
        if self.mode == "verify":
            saved = json.loads(self.path.read_text())["turns"][0]
            assert saved["request"] == row["request"]
            return saved["code"]
        start = time.monotonic()
        answer, row["usage"], row["model"] = ask(messages)
        row["request_seconds"] = round(time.monotonic() - start, 3)
        match = re.search(r"```(?:python|py)?\s*([\s\S]+?)```", answer)
        return match[1] if match else answer


def main(mode, out):
    if mode not in ("dry", "live", "verify"):
        raise ValueError(mode)
    out.mkdir(parents=True, exist_ok=True)
    common = set()
    for group, modules in GROUPS.items():
        path = out / (group + ".json")
        if mode == "live" and path.exists():
            raise FileExistsError(path)
        study = Short(modules, mode, path)
        with tempfile.TemporaryDirectory() as tmp:
            result = trial(5, False, tmp, True, study=study)
        row = result["turns"][0]
        common.add(row["shared"])
        assert len(common) == 1
        result.update(group=group, queries=study.calls)
        if mode == "live":
            with path.open("x") as f:
                json.dump(_plain(result), f)
        if mode == "verify":
            saved = json.loads(path.read_text())
            for field in ("steps", "success", "damage", "history", "queries"):
                assert _plain(result[field]) == saved[field], field
        print(
            group,
            row["step_before"],
            result["success"],
            result["damage"],
            result["steps"],
            len(study.calls),
            str(row.get("error"))[-110:],
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
