"""Paired offline perception benchmark. Run with PYTHONPATH=.:tests python -m bench.perception."""

import argparse
import json
import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SCENES = (
    "multi",
    "same_colour",
    "occlusion",
    "new_twin",
    "carry_low",
    "carry_high",
    "blind_swap",
)


def summarize_roles(rows):
    """Compare both task policies on the same scans; never score an abstention as a hit."""
    counts = {}
    originals = {}
    for row in rows:
        probe = row.get("role_probe")
        if not probe:
            continue
        group = (row["profile"], row["scene"], row["seed"])
        phase = row["phase"]
        if phase == "initial":
            originals[group] = probe["initial_key"]
            continue
        values = counts.setdefault(
            phase,
            {
                "scans": 0,
                "original_correct": 0,
                "original_wrong": 0,
                "original_abstain": 0,
                "category_correct": 0,
                "category_wrong": 0,
                "category_abstain": 0,
                "multiple_candidates": 0,
            },
        )
        values["scans"] += 1
        values["multiple_candidates"] += int(probe["candidate_count"] > 1)
        for role, key in (("original", "original"), ("category", "any")):
            physical = probe[key + "_key"]
            if probe[key + "_status"] != "ready":
                outcome = "abstain"
            elif physical is None or (
                role == "original" and physical != originals.get(group)
            ):
                outcome = "wrong"
            else:
                outcome = "correct"
            values[role + "_" + outcome] += 1
    return counts


def summarize(rows):
    visible = [r for r in rows if r["visible"]]
    accepted = [r for r in rows if r["found"]]
    hidden = [r for r in rows if not r["visible"] and not r.get("skipped_probe")]
    transitions = [r for r in visible if r["switch"] is not None]
    recoveries = [r for r in rows if r["recovery"]]
    errors = [r["mm"] for r in visible if r["mm"] is not None]

    def rate(pool, field):
        count = sum(bool(r[field]) for r in pool)
        return {
            "n": count,
            "total": len(pool),
            "rate": count / len(pool) if pool else None,
        }

    return {
        "extra_masks": sum(r.get("extra_masks", 0) for r in rows),
        "skipped_probes": sum(r.get("skipped_probe", 0) for r in rows),
        "switch": rate(transitions, "switch"),
        "wrong": rate(accepted, "wrong"),
        "mixed_view": rate(
            [r for r in accepted if len(r["view_keys"]) >= 2], "mixed_view"
        ),
        "post_initial_wrong": rate(
            [r for r in accepted if r["phase"] != "initial"], "wrong"
        ),
        "recovery": rate(recoveries, "correct"),
        "miss": rate(visible, "missing"),
        "false_visible": rate(hidden, "found"),
        "correct": rate(visible, "correct"),
        "disputed": sum(r["disputed"] for r in rows),
        "unverified": sum(r["unverified"] for r in rows),
        "xyz_mm": {
            "n": len(errors),
            "mean": float(np.mean(errors)) if errors else None,
            "p95": float(np.percentile(errors, 95)) if errors else None,
            "max": max(errors, default=None),
        },
    }


class Score:
    """Truth is used here only. Track switches across misses and never reassign an ID's original owner."""

    def __init__(self):
        self.first, self.last, self.owner, self.rows = {}, {}, {}, []
        self.initial = {}

    def add(
        self, phase, key, center, result, *, recovery=False, status=None, view_keys=None
    ):
        found = bool(result and result.found)
        visible = center is not None
        identity = result.id if found else None
        switch = mm = None
        wrong = correct = False
        if found and visible:
            self.first.setdefault(key, identity)
            if phase == "initial":
                self.initial[key] = identity
            wrong = self.owner.setdefault(identity, key) != key
            if key in self.last:
                switch = self.last[key] != identity
            self.last[key] = identity
            correct = (
                not wrong
                and identity == self.first[key]
                and (not recovery or key in self.initial)
            )
            mm = 1000 * math.dist(result.center_xyz, center)
        elif found:
            wrong = True
        view_keys = view_keys or {}
        mixed = len(set(view_keys.values())) > 1
        self.rows.append(
            {
                "view_keys": view_keys,
                "mixed_view": mixed,
                "phase": phase,
                "key": key,
                "visible": visible,
                "found": found,
                "identity": identity,
                "switch": switch,
                "wrong": wrong,
                "correct": correct,
                "recovery": recovery,
                "missing": not found,
                "mm": mm,
                "disputed": status == "disputed",
                "unverified": status == "unverified",
                "truth": center,
                "measured": result.center_xyz if found else None,
                "warning": result.warning
                if found
                else getattr(result, "why_missing", None),
            }
        )


class Components:
    """Ideal colour segmentation, with separate connected components even for identical paint."""

    def __init__(self, colours):
        self.colours = sorted(set(colours))

    def close(self):
        pass

    def health(self):
        return {"ok": True}

    def segment(self, image, *, points=None, **kwargs):
        from hexashell.vision.sam3_client import Segment

        out = []
        for colour in self.colours:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                cv2.inRange(image, colour, colour)
            )
            for i in range(1, n):
                x, y, w, h, area = map(int, stats[i])
                if area < 30:
                    continue
                if points is not None:
                    u, v = map(round, points[0])
                    if not (x <= u < x + w and y <= v < y + h and labels[v, u] == i):
                        continue
                out.append(
                    Segment(
                        mask=labels == i,
                        score=0.95,
                        box=(x, y, x + w - 1, y + h - 1),
                        area=area,
                    )
                )
        return out


def episode(job, *, probe=None, modules="openvl", inline=False):
    from test_carry import DOWN, _GripTable, _TableHost
    from test_vision import _hover_q, on_table

    from hexashell.xpl.session import RoboDojoSession
    from hexashell.runtime.queries import Queries
    from types import SimpleNamespace
    from hexashell.vision.scene import Scene

    name, seed, profile, *urls = job
    sam3_url = urls[0] if urls else None
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    x, y = np.array([-0.15, -0.15]) + rng.uniform(-0.012, 0.012, 2)
    size = float(rng.uniform(0.034, 0.041))
    paint = [(200, 40, 40), (36, 214, 50), (60, 68, 220)]
    if name != "multi":
        paint[1] = paint[0]
    centres = [(x, y), (x + 0.095, y + 0.055), (x - 0.06, y + 0.10)]
    boxes = [
        on_table(xy, (size,) * 3, 0.0, "block", c) for xy, c in zip(centres, paint)
    ]
    if name != "multi":
        boxes.pop()
    table = _GripTable(
        boxes.copy(), start_q={"left": _hover_q("left", (x, y)), "right": np.zeros(6)}
    )
    if name == "new_twin":
        table.boxes = boxes[:1]
    scene = (
        Scene(sam3_url)
        if sam3_url
        else Scene("http://fake", client=Components([box.color for box in boxes]))
    )
    host = _TableHost(table, scene)
    score = Score()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            visual=profile=="openvl"
            session=RoboDojoSession(None,{})
            session.host=host
            def log(e):
                if e["kind"]=="query_capture_error": raise RuntimeError(e)
            session.rec=SimpleNamespace(event=log)
            if visual:
                session.queries=Queries(modules,inline=inline)
            def call(name,*args,**kw):
                return session.dispatch(name,args,kw)
            def status(result):
                if visual and result and result.id:
                    return call("query","openvl",result.id)["status"]

            def scan(phase, recover=()):
                # Detect everything before scoring. Neither the ID nor estimated
                # xyz participates in matching detections to the renderer.
                query = (
                    ("colored block" if name == "multi" else "red block")
                    if sam3_url
                    else "block"
                )
                masks = sorted(call("find", "head", query), key=lambda m: m.centroid)
                results = [(m, call("measure", m)) for m in masks]
                if probe is not None and phase in ("return", "retreat"):
                    probe(session,initial[0],[t for m,t in results if t.found],phase)
                visible = {
                    i: b
                    for i, b in enumerate(boxes)
                    if any(t is b for t in table.boxes)
                }
                # Independent instance-colour pass, including occlusion order.
                truth_maps = {}
                for cam, camera in table.cameras().items():
                    labels = np.zeros((camera.height, camera.width), np.uint8)
                    for i, b in sorted(
                        visible.items(),
                        key=lambda item: -math.dist(item[1].center, camera.position),
                    ):
                        table._fill(labels, camera, b.corners(), i + 1, hull=True)
                    truth_maps[cam] = labels
                truth = {k: truth_maps["head"] == k + 1 for k in visible}
                matched = {}
                extras = 0
                for m, result in results:
                    overlap = {
                        k: (mask & m.pixels).sum() / (mask | m.pixels).sum()
                        for k, mask in truth.items()
                    }
                    k = max(overlap, key=overlap.get)
                    if overlap[k] < 0.5 or k in matched:
                        if not sam3_url:
                            raise RuntimeError(
                                f"ambiguous scoring mask {job} {overlap}"
                            )
                        extras += 1
                        continue
                    matched[k] = result
                for k, b in visible.items():
                    result = matched.get(k)
                    view_keys = {}
                    if result and result.found:
                        for cam, mask in result.masks.items():
                            labels = truth_maps[cam][mask.pixels]
                            view_keys[cam] = int(np.bincount(labels).argmax()) - 1
                    score.add(
                        phase,
                        k,
                        b.center,
                        result,
                        recovery=k in recover,
                        status=status(result),
                        view_keys=view_keys,
                    )
                score.rows[-1]["extra_masks"] = extras
                # The probe uses public references only. Score against the renderer
                # after choosing, and never pass the truth key to the role API.
                if name != "multi":
                    ids = sorted({t.id for _,t in results if t.found})
                    if phase=="initial" and results and results[0][1].found:
                        original.append(results[0][1].id)
                    chosen=original[0] if original and original[0] in ids else None
                    if visual and chosen:
                        response=call("query","openvl",chosen)
                        score.rows[-1]["review"]=response
                        chosen=response["instance_id"]
                    exact={"status":"ready" if chosen else "unknown","instance_id":chosen}
                    any_id=ids[0] if ids else None
                    if visual and any_id:
                        any_id=call("query","openvl",any_id,original=False)["instance_id"]
                    any_match={"status":"ready" if any_id else "unknown","instance_id":any_id,"candidates":ids}

                    def key_for(identity):
                        return next(
                            (
                                k
                                for k, t in matched.items()
                                if t.found and t.id == identity
                            ),
                            None,
                        )

                    score.rows[-1]["role_probe"] = {
                        "original_status": exact.get("status", "no_initial"),
                        "original_key": key_for(exact.get("instance_id")),
                        "initial_key": key_for(original[0])
                        if phase == "initial" and original
                        else None,
                        "any_status": any_match["status"],
                        "any_key": key_for(any_match["instance_id"]),
                        "candidate_count": len(any_match["candidates"]),
                    }

                return [r for _, r in results]

            original = []
            initial = scan("initial")
            if not sam3_url and (
                len(initial) != len(table.boxes) or any(not t.found for t in initial)
            ):
                raise RuntimeError(f"invalid initial setup {job}: {score.rows}")
            target = initial[0] if initial and initial[0].found else None
            # A missed initial detection cannot supply a remeasurement handle.
            # Keep the episode and count the missing recovery in the denominator.
            can_probe = target is not None and score.initial.get(0) == target.id
            if name in ("multi", "same_colour"):
                for i, dx in enumerate([0.045, -0.045, 0.0]):
                    if not (
                        motion := call("goto", "left", (x + dx, y + 0.01, 0.94), **DOWN)
                    ).ok:
                        raise RuntimeError(f"viewpoint failed {job} {motion}")
                    scan(f"view_{i}")
            elif name in ("occlusion", "blind_swap", "new_twin"):
                # Full loss of target pixels for three consecutive observations.
                table.boxes = boxes[1:] if name != "blind_swap" else []
                for i in range(3):
                    call("wait", 1)
                    result = call("measure", target) if can_probe else None
                    score.add(f"hidden_{i}", 0, None, result, status=status(result))
                    score.rows[-1]["skipped_probe"] = not can_probe
                if name == "blind_swap":
                    boxes[0].center, boxes[1].center = boxes[1].center, boxes[0].center
                table.boxes = boxes.copy()
                call("wait", 1)
                scan("return", range(len(boxes)) if name == "blind_swap" else (0,))
                call("wait", 1)
                scan("followup")
            else:
                # The scripted fixture moves both configurations along the same path.
                z = boxes[0].center[2]

                def move(xyz):
                    if not (motion := call("goto", "left", xyz, **DOWN)).ok:
                        raise RuntimeError(f"fixture motion failed {job} {motion}")

                move((x, y, z + 0.10))
                move((x, y, z))
                if (
                    not call("gripper", "left", 0.0).holding
                    or table.held["left"][0] != 0
                ):
                    raise RuntimeError(f"fixture grip failed {job}")
                move((x, y, z + 0.08))
                move((x - 0.10, y - 0.025, z + 0.08))
                move(
                    (
                        x - 0.10,
                        y - 0.025,
                        z + (0.035 if name == "carry_high" else 0.004),
                    )
                )
                call("gripper", "left", 1.0)
                if table.held["left"] is not None:
                    raise RuntimeError(f"fixture release failed {job}")
                move((x - 0.10, y - 0.025, z + 0.19))
                scan("placed", (0,))
                call("home", "left")
                scan("retreat")
            return [
                dict(scene=name, seed=seed, profile=profile, **row)
                for row in score.rows
            ]
        finally:
            scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sam3-url",
        help="Use SAM3 for all text and point masks instead of synthetic components",
    )
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    jobs = [
        (s, i, p, args.sam3_url)
        for i in range(args.seeds)
        for s in SCENES
        for p in ("off", "openvl")
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for run in pool.map(episode, jobs) for row in run]

    def truth(profile):
        return [
            (r["scene"], r["seed"], r["phase"], r["key"], r["truth"])
            for r in rows
            if r["profile"] == profile
        ]

    if truth("off") != truth("openvl"):
        raise RuntimeError("Different target trajectories between profiles")
    report = {
        p: {
            s: summarize([r for r in rows if r["profile"] == p and r["scene"] == s])
            for s in SCENES
        }
        for p in ("off", "openvl")
    }
    role_report = {
        p:{s: summarize_roles([r for r in rows if r["scene"] == s and r["profile"]==p]) for s in SCENES} for p in ("off","openvl")
    }
    (args.out / "roles.json").write_text(json.dumps(role_report, indent=2) + "\n")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "seeds": args.seeds,
                "segmenter": "sam3" if args.sam3_url else "components",
            }
        )
    )
    (args.out / "rows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(jobs), "episodes", len(rows), "observations", args.out)


if __name__ == "__main__":
    main()
