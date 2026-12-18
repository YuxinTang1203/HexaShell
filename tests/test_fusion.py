import json

import pytest

from bench.fusion_audit import packet
from hexashell.runtime.feedback import Feedback
from hexashell.runtime.shadow import Shadow, replay


def fit(tilt):
    return {
        "views": ["head", "right_wrist"],
        "center": [0, 0, 0.8],
        "size": [0.060, 0.04, 0.032] if tilt == 10 else [0.063, 0.044, 0.030],
        "err_mm": 2,
        "round": False,
        "explained": {"head": 1, "right_wrist": 1},
        "framing": {
            "head": {"edges": [], "from_vertical_deg": 35},
            "right_wrist": {"edges": [], "from_vertical_deg": tilt},
        },
    }


def reduce(*packets, enabled=True):
    shadow = Shadow()
    feedback = Feedback(["physical"], modules=["fusion"] if enabled else [])
    rows = [shadow.reduce(p, feedback)[0] for p in packets]
    return rows, feedback.physical.recent()


@pytest.mark.parametrize("reverse", [True, False])
def test_provenance_replay_and_native_parity(tmp_path, reverse):
    packets = [packet(fit(a), i) for i, a in enumerate([50, 10] if reverse else [10, 50], 1)]
    rows, memory = reduce(*packets)
    plain, off = reduce(*packets, enabled=False)
    assert "dimension_candidates" not in off
    assert all(rows[-1][k] == plain[-1][k] for k in ("hands", "last_seen", "effects", "step"))
    candidate = memory["dimension_candidates"]["1"]
    assert candidate["size_m"] == [0.06, 0.04, 0.03] and not candidate["identity_verified"]
    assert candidate["footprint"]["seq"] == (2 if reverse else 1)
    assert candidate["height"]["seq"] == (1 if reverse else 2)
    assert "overhead L/W, oblique H" in rows[-1]["feedback"]["text"]
    (tmp_path / "evidence.jsonl").write_text("".join(json.dumps(p) + "\n" for p in packets))
    assert list(replay(tmp_path)) == rows


@pytest.mark.parametrize(
    "fields",
    [
        {"center": [0.05, 0, 0.8]},
        {"size": [0.1, 0.04, 0.03]},
        {"warning": "hidden"},
        {"rgb_iqr": {"head": [[0] * 3] * 2}},
        {"rgb_iqr": {}},
        {"retained_height": True},
        {"round": True},
        {"framing": {}},
        {"on": "held by right"},
        {"err_mm": None},
        {"id": 2},
        {"found": False},
        {"views": ["head"]},
    ],
)
def test_no_candidate_on_broken_evidence(fields):
    first, second = packet(fit(10), 1), packet(fit(50), 2)
    second["calls"][0]["events"][0].update(fields)
    _, memory = reduce(first, second)
    assert "dimension_candidates" not in memory


def test_interruption_and_same_frame():
    first, second = packet(fit(10), 1), packet(fit(50), 2)
    events = second["calls"][0]["events"]
    for interruption in [
        {"kind": "carry", "arm": "right", "set": [1]},
        {"kind": "goto", "arm": "right", "dropped": True},
    ]:
        events.insert(0, interruption)
        assert "dimension_candidates" not in reduce(first, second)[1]
        events.pop(0)
    events[0]["framing"]["head"]["edges"] = ["top"]
    assert "dimension_candidates" not in reduce(first, second)[1]
    same = packet(fit(50), 1)
    same["calls"][0]["index"] = 2
    assert "dimension_candidates" not in reduce(first, same)[1]


def test_repeat_does_not_confirm_and_motion_expires():
    a, b = packet(fit(10), 1), packet(fit(50), 2)
    repeat = packet(fit(50), 2)
    repeat["calls"][0]["index"] = 3
    rows, memory = reduce(a, b, repeat)
    assert "feedback" not in rows[-1]
    assert memory["dimension_candidates"]["1"]["footprint"]["seq"] == 1
    motion = packet(fit(50), 4)
    motion["calls"][0].update(name="wait", events=[{"kind": "wait"}], step_before=2, seq_before=2)
    assert "dimension_candidates" not in reduce(a, b, repeat, motion)[1]


def test_no_chaining_or_same_view_fusion():
    a, b, c = packet(fit(10), 1), packet(fit(50), 2), packet(fit(50), 3)
    rows, memory = reduce(a, b, c)
    assert "dimension_candidate" in rows[1]["world"]["1"]
    assert "dimension_candidates" not in memory
    assert "dimension_candidates" not in reduce(packet(fit(50), 1), b)[1]


def test_camera_move_and_measure_in_one_cell():
    a, b = packet(fit(10), 1), packet(fit(50), 2)
    b["calls"][0]["index"] = 3
    b["calls"].insert(
        0,
        dict(
            a["calls"][0],
            name="goto",
            index=2,
            step_after=2,
            seq_after=2,
            events=[{"kind": "goto", "arm": "right"}],
        ),
    )
    _, memory = reduce(a, b)
    candidate = memory["dimension_candidates"]["1"]
    assert candidate["footprint"]["raw_size_m"] == fit(10)["size"]
    assert candidate["height"]["raw_size_m"] == fit(50)["size"]
