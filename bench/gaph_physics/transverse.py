"""Same fixtures with the bias rotated by 90 degrees."""

from study import MODES, LAYOUTS, ProcessPoolExecutor, HERE, one, json


def pair(key):
    i, b = key
    rows = [dict(one(m, b, direction_deg=90, **LAYOUTS[i]), layout=i) for m in MODES]
    assert len({r["rgb"] for r in rows}) == len({tuple(r["observed"]) for r in rows}) == 1
    print(i, b, [(r["mode"], r["lifted"], r["success"], r["final_mm"]) for r in rows], flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(pair, [(i, b) for i in range(8) for b in (-12, 12)]), [])
    (HERE / "transverse.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
    for mode in MODES:
        rr = [r for r in rows if r["mode"] == mode]
        print(mode, len(rr), sum(r["lifted"] for r in rr), sum(r["success"] for r in rr))
