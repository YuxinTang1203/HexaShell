from hexashell.runtime.feedback import Feedback
from hexashell.runtime.research.gaph import measure
from hexashell.runtime.research.pos import AttemptTracker
from hexashell.runtime.world import Track


def test_config_replays_independently(monkeypatch):
    monkeypatch.setenv("HEXASHELL_RESEARCH_MODULES", "gaph")
    settings = Feedback(["physical"]).settings()
    monkeypatch.setenv("HEXASHELL_RESEARCH_MODULES", "pos")
    assert Feedback(**settings).physical.modules == {"gaph"}
    assert not Feedback(["physical"], modules=[]).physical.modules


def test_attempts_reset_by_arm():
    pos = AttemptTracker()

    def see(arm, held):
        row = {
            "changes": [],
            "step": 0,
            "effects": {
                "actions": [
                    {"index": 1, "parts": [{"arm": arm, "goal": 0, "holding": held}]}
                ]
            },
        }
        return list(pos.observe(row, []))

    assert see("left", False)[0]["failures"] == 1
    assert not see("left", None)
    assert see("right", True)[0]["failures"] == 0
    assert see("left", False)[0]["failures"] == 2
    see("left", True)
    assert see("left", False)[0]["failures"] == 1


def test_drop_dedup_and_attribution():
    p = AttemptTracker()
    row = {
        "changes": [{"event": "drop", "call": 4, "arm": "left"}],
        "step": 3,
        "effects": {
            "actions": [
                {
                    "index": 4,
                    "name": "both",
                    "parts": [
                        {"arm": "left", "dropped": True},
                        {"arm": "right", "reached": True},
                    ],
                }
            ]
        },
    }
    assert [(r["arm"], r["outcome"]) for r in p.observe(row, [])] == [
        ("left", "dropped")
    ]


def test_geometry_is_not_contact():
    a = {"center": [0, 0, 1], "size": [0.04, 0.04, 0.04], "yaw": 0}
    b = dict(a, size=[0.08, 0.08, 0.04])
    assert measure(a, b) == {"inset_mm": 20, "shape_source": "box approximation"}
    assert measure(dict(a, yaw=None), b) == {}
    assert measure(dict(a, center=[0.03, 0, 1]), b)["inset_mm"] < 0


def test_conflict_leaves_anchor_and_expires():
    t = Track()

    def sample(i, rgb):
        return {
            "seq": i,
            "step": i,
            "found": True,
            "center": [0, 0, 1],
            "size": [0.05] * 3,
            "views": ["head", "left"],
            "rgb_iqr": {"head": [rgb, rgb]},
        }

    t.observe(sample(1, [200, 40, 40]), False, openvl=True)
    t.observe(sample(2, [40, 40, 200]), False, openvl=True)
    assert t.report(True)["openvl"]["status"] == "conflict"
    assert "openvl" not in t.report(False)
    t.observe(sample(3, [200, 40, 40]), False, openvl=True)
    assert t.report(True)["openvl"]["baseline_seq"] == 1
