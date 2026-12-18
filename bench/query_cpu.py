"""Paired CPU7 fixed-action runs with extra read-only queries. No model or network."""

import hashlib
import json
import tempfile
from pathlib import Path

from hexashell.runtime.queries import Queries
from hexashell.runtime.records import _plain

GROUPS = {
    "native": "",
    "openvl": "openvl",
    "gaph": "gaph",
    "pos": "pos",
    "all": "openvl,gaph,pos",
}


def run(output):
    src = Path("native_run.py").read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "e2b97e87bc4ae6f6e0b7dfafa1de7cae23bd2793cf5233593ef09515bf73df68"
    ):
        raise ValueError("CPU7 fixture has changed")
    text = src.decode().split('if __name__ == "__main__":')[0]
    text = text.replace('Path("native").resolve()', "checkout").replace(
        'Path("tmp")', "temp"
    )
    text = text.replace(
        "value = h.dispatch(n, a, kw)",
        """value = h.dispatch(n, a, kw)
        if n=="measure" and query:
            query.observe(value, h.snap, scene)""",
    )
    text = text.replace(
        "        for cell in placement.commands",
        '        check(h,o,b,"before")\n        for cell in placement.commands',
    )
    text = text.replace(
        "    result = obs.report()",
        '    check(h,o,b,"after")\n    result = obs.report()',
    )
    with tempfile.TemporaryDirectory() as folder:
        ctx = {"checkout": Path(__file__).resolve().parents[1], "temp": Path(folder)}
        exec(compile(text, "native_run.py", "exec"), ctx)  # noqa: S102 - hash-pinned local CPU fixture

        def check(host, obj, base, phase):
            if query:
                calls[phase] = {
                    m: query.ask(
                        host.snap,
                        m,
                        *((obj.id,) if m == "openvl" else (obj.id, base.id)),
                    )
                    for m in sorted(query.modules)
                }

        ctx["check"] = check
        for name, config in ctx["placements"]():
            if config["reverse"]:
                continue
            reference = json.loads((Path("raw") / f"A-{name}.json").read_text())
            for mode, flags in GROUPS.items():
                calls = {}
                query = ctx["query"] = Queries(flags) if flags else None
                result = _plain(ctx["run"](name, config, "A"))
                for field in ("calls", "truth_hash", "reads"):
                    if reference[field] != result[field]:
                        raise RuntimeError((name, mode, field))
                output.write(
                    json.dumps(
                        _plain(
                            {
                                "layout": config["index"],
                                "mode": mode,
                                "steps": result["truth"][-1]["step"],
                                "hash": result["truth_hash"],
                                "queries": calls,
                                "contact": result["truth"][-1]["support_contact"],
                            }
                        )
                    )
                    + "\n"
                )
                output.flush()


if __name__ == "__main__":
    import sys

    run(sys.stdout)
