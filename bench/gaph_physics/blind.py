"""Local model-in-the-loop test. No network. The controller sees the normal card and observations."""

import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from agent import trial, PROFILES
from hexashell.runtime.llm import Reply
import fakes


class Mailbox:
    def __init__(self, path, **kwargs):
        self.path = Path(path)
        self.index = 0

    def settings(self):
        return {"model": "interactive", "source": "local-cell"}

    def ask(self, messages, tools, *, deadline, stop=None, **kwargs):
        self.index += 1
        n = self.index
        text = []
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                break
            content = msg.get("content")
            if isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):
                text.extend(part["text"] for part in content if part["type"] == "text")
        (self.path / f"{n}.txt").write_text("\n".join(reversed(text)))
        tmp = self.path / "tmp"
        tmp.write_text(str(n))
        tmp.replace(self.path / "ready")
        response = self.path / f"{n}.py"
        while not response.exists():
            if time.monotonic() > deadline - 1 or (stop and stop()):
                return Reply("", [fakes.finish_call()], "tool_calls", {})
            time.sleep(0.15)
        code = response.read_text()
        call = fakes.finish_call() if code.strip() == "FINISH" else fakes.python_call(code, f"local_{n}")
        return Reply("", [call], "tool_calls", {})

    def close(self):
        pass


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2] not in PROFILES:
        raise ValueError("unknown profile")
    with patch("hexashell.runtime.script.ScriptGateway", Mailbox):
        data = trial(
            out,
            sys.argv[2],
            local=True,
            opts=dict(xy=(0.272, -0.152), yaw=33.0, size=(0.062, 0.039, 0.048), mass=0.23, friction=0.75),
            bias_m=0.013,
        )
        print(json.dumps(data))
