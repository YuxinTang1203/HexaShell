"""Run the explicit two-axis alignment option on identical old and new paired inputs."""

from study import LAYOUTS, ProcessPoolExecutor, HERE, one, json


def trial(key):
    i, direction, b = key
    row = dict(one("dual", b, direction_deg=direction, **LAYOUTS[i]), layout=i)
    print(
        i,
        direction,
        b,
        row["lifted"],
        row["success"],
        row["final_mm"],
        row.get("policy", {}).get("details"),
        flush=True,
    )
    return row


if __name__ == "__main__":
    refs = json.loads((HERE / "study.json").read_text())["rows"] + json.loads(
        (HERE / "transverse.json").read_text()
    )
    by_case = {(r["layout"], r.get("direction_deg", 0), r["bias"]): r for r in refs if r["mode"] == "refined"}
    assert len(by_case) == 56
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(trial, list(by_case)))
        for r in rows:
            ref = by_case[r["layout"], r["direction_deg"], r["bias"]]
            assert r["rgb"] == ref["rgb"] and r["observed"] == ref["observed"]
        mixed = list(pool.map(trial, [(i, a, b) for i in range(8) for a, b in [(45, 18), (135, -18)]]))
        for r in mixed:
            ref = one("refined", r["bias"], direction_deg=r["direction_deg"], **LAYOUTS[r["layout"]])
            assert r["rgb"] == ref["rgb"] and r["observed"] == ref["observed"]
            r["single"] = ref
    (HERE / "dual.json").write_text(json.dumps(rows + mixed, allow_nan=False) + "\n")
    for group in [rows, mixed]:
        print(len(group), sum(r["success"] for r in group))
