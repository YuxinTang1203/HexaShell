from types import SimpleNamespace as NS

import numpy as np

from hexashell.robot.results import Thing
from hexashell.runtime.evidence import measure
from hexashell.runtime.shadow import Shadow


def sight(shadow, seq=1, x=0, **fields):
    event = {
        "kind": "measure",
        "id": 1,
        "found": True,
        "seq": seq,
        "step": seq,
        "center": [x, 0, 0],
        "err_mm": 2,
        "rgb_iqr": {"head": [[10] * 3, [20] * 3]},
    }
    shadow.event({**event, **fields})
    return shadow.snapshot(seq, seq, seq)["world"][str(fields.get("id", 1))]


def test_unseen_interval_and_position_history():
    shadow = Shadow()
    initial = sight(shadow)
    shadow.event({"kind": "goto", "dry_run": True})
    assert shadow.snapshot(2, 2, 1)["world"]["1"] == initial
    shadow.event({"kind": "wait"})
    assert shadow.snapshot(3, 3, 2)["world"]["1"]["position"] == "expired"
    for reason, fields in [
        ("missing", {"found": False}),
        ("weak", {"warning": "partial"}),
        ("stale", {"stale": True}),
        ("weak", {"center": None}),
    ]:
        row = sight(shadow, 2, 1, **fields)
        assert row["position"] == reason and row["last_position"] == initial["last_position"]
        assert row["association"] == "unknown"
    moved = sight(shadow, 3, 1)
    assert moved["position"] == "observed" and not moved["same_frame_repeat"]
    assert moved["association"] == "appearance_only"
    assert moved["last_position"]["center"][0] == 1


def test_inconsistent_geometry_quarantined_for_frame():
    shadow = Shadow()
    sight(shadow)
    assert sight(shadow, x=0.003)["same_frame_repeat"]
    uncertain = sight(shadow, x=0.01, err_mm=None)
    assert uncertain["position"] == "unresolved" and not uncertain["same_frame_repeat"]
    assert uncertain["last_position"]["center"][0] == 0.003
    for x in (0.01, 0.01, 0):
        row = sight(shadow, x=x)
        assert row["position"] == "position_conflict" and row["last_position"] is None
        assert row["association"] == "unknown"
    assert sight(shadow, 2, 0.01)["position"] == "observed"


def test_appearance_disagreement_and_distinct_handles():
    shadow = Shadow()
    a, b = [[1] * 3, [2] * 3], [[5] * 3, [6] * 3]
    sight(shadow, rgb_iqr={"head": a, "left": a})
    assert sight(shadow, 2, id=2, rgb_iqr={"head": a})["reference_seq"] == 2
    assert sight(shadow, 3, rgb_iqr={"head": b, "left": a})["appearance"] == "mixed"
    for seq in (4, 5):
        row = sight(shadow, seq, rgb_iqr={"head": b})
        assert row["appearance"] == "changed" and row["reference_seq"] == 1
        assert row["association"] == "unknown"
    assert sight(shadow, 6, rgb_iqr={"right": a})["appearance"] == "unknown"
    assert sight(shadow, 7, rgb_iqr={"head": a})["appearance"] == "compatible"


def test_only_matching_mask_pixels_contribute():
    mask = NS(cam="head", seq=4, frame_id="a", pixels=np.array([[True, False]]))
    obj = Thing(1, "part", True, seq=4, step=3, views=["head"], frame_ids={"head": "a"}, masks={"head": mask})
    snap = NS(seq=4, step=3, pictures_behind=0, images={"head": np.array([[[1, 2, 3], [99, 99, 99]]])})
    assert measure(obj, snap)["rgb_iqr"] == {"head": [[1, 2, 3]] * 2}
    mask.frame_id = "b"
    assert not measure(obj, snap)["rgb_iqr"]
    mask.frame_id = "a"
    snap.pictures_behind = 1
    assert not measure(obj, snap)["rgb_iqr"]
