"""Submit one Python cell from stdin and print only the public tool feedback."""

from pathlib import Path
import time, sys

p = Path(sys.argv[1])
box = p / "local"
n = int((box / "ready").read_text())
tmp = box / "submit.tmp"
tmp.write_text(sys.stdin.read())
target = box / f"{n}.py"
assert not target.exists()
tmp.replace(target)
for _ in range(450):
    if (p / "physics.json").exists():
        print("Episode complete")
        break
    if (box / "ready").read_text() != str(n):
        print((box / f"{n + 1}.txt").read_text()[:13500])
        break
    time.sleep(0.1)
else:
    raise RuntimeError("no next reply yet")
