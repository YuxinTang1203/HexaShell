"""Perception contracts shared by action effects and relation estimates."""

from itertools import permutations

from test_effects import measurement, run
from test_world import sight

from hexashell.runtime.physical import estimate
from hexashell.runtime.relations import components
from hexashell.runtime.shadow import Shadow


def test_conflicting_extremes_retract_frame_in_every_order():
    for order in permutations((0, -0.003, 0.003)):
        shadow = Shadow()
        previous = sight(shadow, seq=1, x=0.1)
        for x in order:
            state = sight(shadow, seq=2, x=x)
        assert state["position"] == "position_conflict"
        assert state["last_position"] == previous["last_position"]
        # Even a weak reading belongs to its own frame.
        weak = sight(shadow, seq=3, views=["head"], retained_height=True, size=[0.1] * 3)
        assert weak["position"] == "weak"
        assert weak["last_position"] == previous["last_position"]
        goal = ("at", 1, [0, 0, 0], 0.01)
        row = shadow.snapshot(3, 3, 3)
        assert estimate(row, goal) == "?"
        info = components(row, goal)
        assert info["weak"] and info["sources"]["1"]["height"] == "inherited"


def test_conflicted_first_frame_cannot_seed_appearance():
    shadow = Shadow()
    sight(shadow)
    assert sight(shadow, x=0.1)["reference_seq"] is None
    state = sight(shadow, seq=2, rgb_iqr={"head": [[140] * 3, [145] * 3]})
    assert state["reference_seq"] == 2 and state["appearance"] == "unknown"


def test_different_images_from_same_camera_do_not_form_a_relation():
    shadow = Shadow()
    views = ["head", "left"]
    run(
        shadow,
        measurement(0, views=views, frame_ids={"head": "x"}, on="Thing#2"),
        measurement(0, id=2, views=views, frame_ids={"head": "y"}),
    )
    row = shadow.snapshot(1, 1, 0)
    for goal in [("on", 1, 2), ("near", 1, 2, 0.1)]:
        assert estimate(row, goal) == "?"
        info = components(row, goal)
        assert info["frame_mismatch"] and "xy_mm" not in info


def test_disputed_appearance_cannot_seed_next_displacement():
    shadow = Shadow()

    def view(step, x, shade):
        return measurement(step, x, views=["left", "head"], rgb_iqr={"left": [[shade] * 3] * 2})

    run(shadow, view(0, 0, 20))
    effects = run(shadow, ("wait", 0, 1, []), view(1, 0.10, 200))
    (check,) = effects["comparisons"]
    assert check["status"] == "appearance_conflict" and "center_delta_mm" not in check
    row = shadow.snapshot(1, 1, 1)
    info = components(row, ("at", 1, [0, 0, 0.2], 0.01))
    assert info["appearance_disagrees"] and info["xy_mm"] == 100
    effects = run(shadow, ("wait", 1, 2, []), view(2, 0.01, 20))
    (check,) = effects["comparisons"]
    assert check["before_seq"] == 1 and check["center_delta_mm"] == [10, 0, 0]


def test_duplicate_camera_and_expired_measurement():
    shadow = Shadow()
    run(shadow, measurement(0, views=["head", "head"]))
    assert shadow.snapshot(1, 1, 0)["world"]["1"]["position"] == "weak"
    run(
        shadow,
        measurement(0, views=["head", "left"]),
        ("wait", 0, 1, []),
        measurement(1, id=2, views=["head", "left"]),
    )
    row = shadow.snapshot(2, 2, 1)
    info = components(row, ("near", 1, 2, 0.1))
    assert info["sources"]["1"] == {"position": "expired", "last_seen_step": 0}
    assert info["sources"]["2"]["err_mm"] == 2
    assert "distance_mm" not in info


def test_partial_feedback_identifies_the_weak_endpoint():
    from hexashell.runtime.physical import Physical

    shadow = Shadow()
    run(
        shadow,
        measurement(0, views=["head", "left"]),
        measurement(0, id=2, views=["head"], retained_height=True),
    )
    row = shadow.snapshot(1, 1, 0)
    observer = Physical()
    note = observer.describe(row, "", [["on", 1, 2]])
    assert "#2 weak (1 view), height from history" in note and "#1 weak" not in note
    assert not observer.describe(row, "", [["on", 1, 2]])
