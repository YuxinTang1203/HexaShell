"""Launch matched runs and independently verify physics outputs."""

from run import one, HERE
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

LAYOUTS = [
    dict(xy=(0.28, -0.14), size=(0.05, 0.035, 0.05), yaw=20, mass=0.2, friction=0.8),
    dict(xy=(0.25, -0.17), size=(0.06, 0.04, 0.05), yaw=-35, mass=0.25, friction=0.5),
    dict(xy=(0.30, -0.11), size=(0.07, 0.045, 0.055), yaw=55, mass=0.30, friction=1.2),
    dict(xy=(0.23, -0.19), size=(0.065, 0.052, 0.045), yaw=0, mass=0.25, friction=0.8),
]
LAYOUTS.extend(
    [
        dict(xy=(0.265, -0.13), size=(0.056, 0.038, 0.046), yaw=38, mass=0.22, friction=0.65),
        dict(xy=(0.275, -0.16), size=(0.064, 0.048, 0.055), yaw=-19, mass=0.27, friction=0.9),
        dict(xy=(0.24, -0.15), size=(0.076, 0.054, 0.050), yaw=67, mass=0.30, friction=1.1),
        dict(xy=(0.295, -0.165), size=(0.06, 0.034, 0.044), yaw=-57, mass=0.2, friction=0.7),
    ]
)
MODES = ["native", "fast", "fast_agp", "refined"]
BIASES = [0, -12, 12, -24, 24]


def pair(key):
    index, bias = key
    modes = MODES if (index + BIASES.index(bias)) % 2 == 0 else MODES[::-1]
    rows = [dict(one(mode, bias, **LAYOUTS[index]), layout=index) for mode in modes]
    assert len({r["rgb"] for r in rows}) == 1
    assert len({tuple(r["observed"]) for r in rows}) == 1
    for row in rows:
        assert all(stage in ("contact", "pickup", "transfer") for stage, error in row["errors"]), row[
            "errors"
        ]
    print(
        index,
        bias,
        [
            (
                r["mode"],
                int(r["lifted"]),
                int(r["success"]),
                r["final_mm"],
                r["errors"][0][0] if r["errors"] else "-",
            )
            for r in rows
        ],
        flush=True,
    )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(pair, [(i, b) for i in range(len(LAYOUTS)) for b in BIASES]), [])
    controls = [one("fast_agp", 0, friction=mu) for mu in (0, 0.5, 0.8, 1.2)]
    print("controls", [(r["opts"], r["peak_mm"], r["lifted"], r["success"]) for r in controls])
    assert not controls[0]["lifted"]
    for mode in MODES:
        rr = [r for r in rows if r["mode"] == mode]
        print(mode, len(rr), sum(r["lifted"] for r in rr), sum(r["success"] for r in rr))
    files = ["policy.py", "table.py", "run.py", "study.py"]
    result = dict(
        rows=rows, controls=controls, sha256={f: sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    )
    (HERE / "study.json").write_text(json.dumps(result, allow_nan=False) + "\n")
