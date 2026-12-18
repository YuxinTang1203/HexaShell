from types import SimpleNamespace as NS

import numpy as np
import pytest

from hexashell.kernel.host import CallFailed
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


def test_attribute_sources_do_not_promote_weak_geometry():
    shadow = Shadow()
    sight(shadow)
    for inherited, source in ((True, "inherited"), (False, "estimated"), (None, "unknown")):
        row = sight(
            shadow, 2, views=["head"], retained_height=inherited, size=[1, 2, 3], yaw=0, warning="partial"
        )
        assert row["attributes"] == {
            "xy": "conditional",
            "z": "conditional",
            "footprint": "conditional",
            "height": source,
            "yaw": "conditional",
            "rgb": "sampled",
        }
        assert row["association"] == "unknown" and row["last_position"]["seq"] == 1
    row = sight(shadow, 3, views=["head", "left"], size=[1, 2, 3], warning="disagreement")
    assert row["attributes"]["height"] == "weak" and row["attributes"]["yaw"] == "unknown"
    assert row["attributes"]["rgb"] == "sampled"
    assert sight(shadow, 4, stale=True)["attributes"] == {}


def test_grasp_continuity_survives_only_with_unbroken_evidence():
    shadow = Shadow()

    def call(step, *events, candidate=1, preview=False):
        index = shadow.last_index + 1
        hand = {"caught_step": step, "candidate": candidate, "holding": candidate is not None}
        data = {
            "index": index,
            "dry_run": preview,
            "hands": {"left": hand},
            "seq_before": index,
            "seq_after": index + 1,
            "pictures_behind": 0,
            "events": list(events),
        }
        packet = {
            "version": 1,
            "calls": [data],
            "cell": index,
            "turn": index,
            "step": index,
            "remaining_s": 50,
        }
        return shadow.reduce(packet)[0]["grasps"]["left"]

    close = {"kind": "carry", "arm": "left", "held": [1], "pick": 1}
    drop = {"kind": "goto", "arm": "left", "dropped": True}
    release = {"kind": "carry", "arm": "left", "set": [1]}
    initial = call(1, close)
    assert initial["state"] == "linked"
    assert call(1, drop, preview=True) == initial
    assert call(1, {"kind": "grip_shift", "arm": "left", "width_mm": 12})["shifted"]
    assert call(1)["shifted"] and not initial["shifted"]
    assert call(1, drop, release, candidate=None)["state"] == "dropped"
    assert call(1, close)["state"] == "dropped"
    assert call(7, close) == {**initial, "caught_step": 7}
    assert call(7, candidate=None)["state"] == "ambiguous"
    assert call(7)["state"] == "ambiguous"
    assert call(10, close)["state"] == "linked"
    assert call(10, release, candidate=None)["state"] == "ended"
    assert call(12, close)["state"] == "linked"
    assert call(12, {"kind": "home", "arms": ["left", "right"], "dropped": True})["state"] == "ambiguous"


def test_native_shift_then_drop_in_one_cell():
    from test_carry import A_XY, DOWN, _GripTable, _TableHost, _two_red_blocks
    from test_vision import OutlinesByColour, Scene, _hover_q

    from hexashell.runtime.evidence import Observer

    class SlippingTable(_GripTable):
        gap = None

        def apply(self, action):
            super().apply(action)
            if self.gap is not None:
                self.grip["left"] = self.gap

    a, b = _two_red_blocks()
    table = SlippingTable([a, b], start_q={"left": _hover_q("left", A_XY), "right": np.zeros(6)})
    rows, packets = [], []
    observer = Observer(NS(evidence=packets.append, shadow_cell=rows.append))
    scene = Scene("http://fake", client=OutlinesByColour(table), log=observer.event)
    host = _TableHost(table, scene)
    host.driver.log = observer.event
    host.driver.log_shift = True

    def call(name, *args, **kw):
        return observer.dispatch(host, name, args, kw)

    try:
        first = call("measure", "red block")
        x, y, z = a.center
        call("goto", "left", (x, y, z + 0.10), grip=1.0, **DOWN)
        call("goto", "left", (x, y, z), **DOWN)
        call("gripper", "left", 0.0)
        table.gap = 0.14
        call("goto", "left", (x, y, z + 0.04), **DOWN)
        table.gap = 0.0
        with pytest.raises(CallFailed) as error:
            call("goto", "left", (x, y, z + 0.08), **DOWN)
        assert error.value.kind == "Dropped"
        observer.finish(1, 1, table.step, None)
        assert Shadow().reduce(packets[0])[0] == rows[0]
        grip = rows[0]["grasps"]["left"]
        assert grip["handle"] == first.id and grip["shifted"] and grip["state"] == "dropped"
        last = rows[0]["effects"]["actions"][-1]
        assert last["error"] == "Dropped" and last["parts"][0]["dropped"]
        assert last["parts"][0]["position_error_mm"] > 0
        assert not rows[0]["world"][str(first.id)]["attributes"]
    finally:
        scene.close()
