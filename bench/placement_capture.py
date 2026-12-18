"""Recompute CPU7 measurements with native orientation and error estimates.

Run from the CPU7 directory with this checkout first on PYTHONPATH.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from hexashell.runtime.records import _plain


def capture(out):
    source = Path("native_run.py").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "e2b97e87bc4ae6f6e0b7dfafa1de7cae23bd2793cf5233593ef09515bf73df68"
    ):
        raise ValueError("unexpected CPU7 source")
    text = source.decode().split('if __name__ == "__main__":')[0]
    text = text.replace('Path("native").resolve()', "checkout").replace('Path("tmp")', "temp")
    text = text.replace("i=value.id,", "i=value.id, yaw=value.grip_yaw, err=value.err_mm,")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ctx = {"checkout": Path(__file__).resolve().parents[1], "temp": Path(tmp)}
        exec(compile(text, "native_run.py", "exec"), ctx)  # noqa: S102 - pinned local fixture only
        for name, config in ctx["placements"]():
            path = out / f"A-{name}.json"
            if path.exists():
                continue
            old = json.loads((Path("raw") / path.name).read_text())
            d = _plain(ctx["run"](name, config, "A"))
            reads = [{k: v for k, v in m.items() if k not in ("yaw", "err")} for m in d["reads"]]
            if reads != old["reads"] or d["truth_hash"] != old["truth_hash"]:
                raise RuntimeError(name)
            path.write_text(json.dumps(d))
            print(name, flush=True)


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
