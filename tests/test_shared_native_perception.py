"""The research layers read the same RoboDojo Scene as plain robot.measure."""

from types import SimpleNamespace

import fakes
import numpy as np
import pytest
from test_adaptive_geometry import scene_and_table  # noqa: F401
from test_research_episode import run  # noqa: F401
from test_vision import OutlinesByColour, Scene

from hexashell.robot.host import RobotHost
from hexashell.robot.proxy import Robot
from hexashell.state import parse_obs


@pytest.fixture
def reference(scene_and_table):  # noqa: F811
    """Measure identical RGB pixels through the unextended native host."""
    _, table = scene_and_table
    scene = Scene("http://fake", client=OutlinesByColour(table))
    try:
        host = RobotHost(
            SimpleNamespace(over=False), parse_obs(table.obs(), 1), scene=scene
        )
        robot = Robot(host.dispatch)
        first = robot.measure("red block")
        second = robot.measure(first)
        assert first.found and second.found and len(first.views) >= 2
        assert first.id == second.id and first is not second
        assert scene.sam.calls and host.driver.actions == 0
        yield (first, second), len(scene.sam.calls)
    finally:
        scene.close()


_CELL = """
import numpy as np

def check_native(o):
    # Research advice can add notes, but cannot replace the measured values.
    registered = next(m for m in robot.things if m.id == o.id)
    assert registered.guidance is None
    for key in ('center_xyz','size','top','grip_yaw','on','on_z','err_mm','views','seq','step'):
        assert getattr(o,key)==getattr(registered,key)
    for cam, m in o.masks.items():
        assert np.array_equal(m.pixels, registered.masks[cam].pixels)

def check_workspace(o):
    w = robot.agp(o)
    assert w.snapshot_id == (o.id,o.step)
    assert set(w.cameras)=={'cam_'+cam for cam in o.masks}
    for cam, m in o.masks.items():
        assert np.array_equal(w.mask(cam), m.pixels)
        rc = w.project(cam, [o.center])['rc'][0]
        # Native to_pixel rounds XY to tenths, while AGP returns full-precision row/column.
        assert tuple(round(float(v), 1) for v in rc[::-1]) == robot.to_pixel(o.center, cam)
    # Mutating the caller's mask cannot change a registered measurement.
    original = o.masks['head'].pixels.copy()
    o.masks['head'].pixels[:] = False
    assert np.array_equal(robot.agp(o).mask('head'), original)
    o.masks['head'].pixels[:] = original
    assert robot.fast_grasp(o)
    if minimal:
        assert not hasattr(w, 'grip_section')
        assert o.guidance is None
    else:
        q = robot.task_geometry(o)
        assert q['instance_id']==o.id and q['step']==o.step and q['seq']==o.seq
    return w

def expired(w, reason):
    try:
        w.mask('head')
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError("old workspace still usable")

assert hasattr(robot, 'task_geometry') == (with_gaph and not minimal)
assert hasattr(robot, 'agp') == with_gaph
assert hasattr(robot, 'object_memory') == (with_openvl and not minimal)
o = robot.measure("red block")
check_native(o)
if with_gaph:
    w = check_workspace(o)
elif o.guidance is not None:
    assert 'geometry' not in o.guidance
fresh = robot.measure(o)
check_native(fresh)
assert fresh.id==o.id and fresh.seq==o.seq and fresh.step==o.step
if with_gaph:
    expired(w, 'Measurement replaced')
    fresh_w = check_workspace(fresh)
assert robot.state().step==0
robot.wait(1)
if with_gaph:
    expired(fresh_w, 'current view')
"""


@pytest.mark.parametrize(
    "profile,with_openvl,with_gaph",
    [
        ("off", False, False),
        ("minimal_native", True, True),
        ("minimal", True, True),
        ("adaptive_no_openvl", False, True),
        ("adaptive_no_gaph", True, False),
        ("adaptive", True, True),
    ],
)
def test_same_measurements_in_real_worker(
    run,  # noqa: F811
    scene_and_table,  # noqa: F811
    reference,
    monkeypatch,
    profile,
    with_openvl,
    with_gaph,
):
    scene, _ = scene_and_table
    expected, n_segments = reference
    measured = []
    native = scene.measure

    def capture(*args, **kwargs):
        result = native(*args, **kwargs)
        measured.append(result)
        return result

    monkeypatch.setattr(scene, "measure", capture)
    minimal = profile in ("minimal_native", "minimal")
    flags = f"minimal={minimal}\nwith_gaph={with_gaph}\nwith_openvl={with_openvl}\n"
    result, _, events, _ = run(
        [[fakes.python_call(flags + _CELL)], [fakes.finish_call()]],
        profile=profile,
        pos_budget_fraction=0,
    )
    assert result["step"] == 1  # only the explicit wait for the freshness check
    assert len(scene.sam.calls) == n_segments
    assert scene.things()[0] is measured[-1]
    for actual, original in zip(measured, expected, strict=True):
        assert actual.guidance is None
        for key in (
            "id",
            "label",
            "center_xyz",
            "top",
            "size",
            "grip_yaw",
            "on",
            "on_z",
            "views",
            "warning",
            "err_mm",
            "round",
            "step",
            "seq",
        ):
            assert getattr(actual, key) == getattr(original, key), key
        assert actual.masks.keys() == original.masks.keys()
        for cam, mask in actual.masks.items():
            np.testing.assert_array_equal(mask.pixels, original.masks[cam].pixels)
    kinds = {e["kind"] for e in events}
    assert ("gaph_query" in kinds) == (with_gaph and not minimal)
    if minimal:
        assert not any(kind.startswith("adaptive_") for kind in kinds)
        assert not kinds.intersection({"gaph_hint", "gaph_query"})
        assert result["research"]["gaph"] == dict(fast_calls=2, fast_plans=2, agp_opened=4, hints=0)
    assert ("openvl_measurement_linked" in kinds) == with_openvl
    assert not kinds.intersection({"goto", "gripper", "home", "both"})
