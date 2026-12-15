"""The measured center can only change for the immediately verified grasp."""

import pytest

from hexashell.research.held_pose import HeldPose
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_native_approach import episode, run  # noqa: F401


def test_center_requires_agp(run):  # noqa: F811
    _, _, events, _ = episode(
        run,
        [
            """
o=robot.measure('red block')
try:
    robot.approach(o, arm='right', center_along=True)
except ValueError as exc:
    assert 'AGP' in str(exc)
else:
    raise AssertionError('disabled workspace')
assert robot.state().step == 0
"""
        ],
        "adaptive_no_agp",
    )
    assert not any(e["kind"] == "adaptive_approach" for e in events)


@pytest.mark.parametrize(
    "break_at", [None, "revision", "arm", "measurement", "outside", "miss", "wait", "failure"]
)
def test_center_requires_uninterrupted_matched_approach(break_at):
    h = HeldPose(None, None)
    op = dict(operation_id=1, plan_revision=3, arm="right", instance_id=4, source={"measurement_id": "m"})
    h.expect_center(op, (0.3, 0.1), 0.001)
    record = dict(name="goto", kwargs={"arm": "right"}, stateful=True)
    for step, stage in enumerate(("pregrasp", "contact"), 1):
        op.update(phase=stage, arrival=dict(step=step, stage=stage, status="matched", reached=True))
        if step == 2:
            if break_at == "revision":
                op["plan_revision"] += 1
            if break_at == "arm":
                record["kwargs"]["arm"] = "left"
            if break_at == "measurement":
                op["source"]["measurement_id"] = "new"
            if break_at == "outside":
                op["arrival"]["outside_projected_margin"] = True
            if break_at == "miss":
                op["arrival"]["reached"] = False
            if break_at == "failure":
                record["error"] = "blocked"
        assert h.track_center(op, record, step) is None
    if break_at == "wait":
        h.track_center(op, dict(record, name="wait"), 3)
    close = dict(name="gripper", kwargs={"arm": "right", "grip": "close"}, stateful=True)
    center = h.track_center(op, close, 4)
    assert bool(center) == (break_at is None)
    assert h.track_center(op, close, 5) is None
