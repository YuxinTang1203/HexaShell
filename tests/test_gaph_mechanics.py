"""Two-contact equilibrium under analytical and synthesized loads."""

import json

import numpy as np
import pytest
from test_research_gaph import native  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import Kernel
from hexashell.research.gaph.mechanics import check_balance


def pinch(**changes):
    inputs = {
        "contacts": [[-0.04, 0, 0], [0.04, 0, 0]],
        "normals": [[-2, 0, 0], [3, 0, 0]],
        "friction": 0.5,
        "mass_kg": 1.0,
        "gravity": [0, 0, -10],
        "center_of_mass": [0, 0, 0],
        "max_normal_n": 20.0,
    }
    return check_balance(**{**inputs, **changes})


def test_parallel_pinch_has_known_interval_and_witness():
    q = pinch()
    assert q["status"] == "feasible"
    assert q["axial_force_interval_n"] == pytest.approx([10.0, 20.0])
    assert q["normal_n"] == pytest.approx([15.0, 15.0])
    assert q["tangential_n"] == pytest.approx([5.0, 5.0])
    assert q["friction_margin_n"] == pytest.approx([2.5, 2.5])
    assert not q["at_limit"]
    assert q["torque_residual_nm"] < 1e-12 and q["force_residual_n"] < 1e-12
    json.dumps(q, allow_nan=False)


def test_asymmetric_gravity_split_and_distinct_caps():
    q = pinch(
        center_of_mass=[0.02, 0, 0], friction=[0.25, 0.5], max_normal_n=[16.0, 18.0]
    )
    assert q["axial_force_interval_n"] == pytest.approx([15.0, 16.0])
    assert q["tangential_n"] == pytest.approx([2.5, 7.5])
    assert (
        pinch(center_of_mass=[0.02, 0, 0], max_normal_n=[20.0, 14.99])["status"]
        == "infeasible"
    )


def test_torsion_needs_a_couple_even_with_large_friction():
    q = pinch(center_of_mass=[0, 0.01, 0], friction=100.0)
    assert q["status"] == "infeasible" and q["reason"] == "unopposed_axial_torque"
    assert q["unbalanced_axial_torque_nm"] == pytest.approx(-0.1)
    balanced = pinch(center_of_mass=[0, 0.01, 0], external_torque_nm=[0.1, 0, 0])
    assert balanced["status"] == "feasible"


def test_frictionless_boundary_and_exact_capacity():
    assert pinch(friction=0.0)["status"] == "infeasible"
    q = pinch(max_normal_n=10.0)
    assert q["at_limit"] and q["axial_force_interval_n"] == pytest.approx([10.0, 10.0])
    support = pinch(friction=0.0, normals=[[0, 0, -1], [0, 0, -1]])
    assert support["status"] == "feasible" and support["at_limit"]
    assert support["normal_n"] == pytest.approx([5.0, 5.0])
    assert support["axial_force_interval_n"] == pytest.approx([0.0, 0.0])
    assert pinch(friction=0.0, normals=[[0, 0, 1], [0, 0, 1]])["status"] == "infeasible"


@pytest.mark.parametrize(
    "key",
    ["contacts", "normals", "friction", "mass_kg", "center_of_mass", "max_normal_n"],
)
def test_missing_data_must_not_be_inferred(key):
    q = pinch(**{key: None})
    assert q["status"] == "unknown" and key in q["missing"]
    assert "forces_n" not in q


@pytest.mark.parametrize(
    "changes",
    [
        {"friction": [0.4, None]},
        {"friction": -1},
        {"max_normal_n": np.inf},
        {"contacts": [[0, 0, 0], [0, 0, 0]]},
        {"normals": [[-1, 0, 0], [0, 0, 0]]},
        {"mass_kg": True},
        {"mass_kg": 0},
        {"center_of_mass": [0, 0, np.nan]},
    ],
)
def test_degenerate_or_invalid_inputs_stay_unknown(changes):
    q = pinch(**changes)
    assert q["status"] == "unknown" and "forces_n" not in q
    json.dumps(q, allow_nan=False)


def test_general_skew_contacts_recover_synthesized_wrenches():
    rng = np.random.default_rng(74)
    for _ in range(80):
        points = rng.normal(size=(2, 3)) * 0.1
        center = rng.normal(size=3) * 0.04
        inward = rng.normal(size=(2, 3))
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        tangents = np.cross(inward, rng.normal(size=(2, 3)))
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        load = rng.uniform(1.0, 8.0, size=(2, 1))
        forces = load * (inward + 0.3 * tangents)
        external = -forces.sum(axis=0)
        couple = -np.cross(points - center, forces).sum(axis=0)
        q = pinch(
            contacts=points,
            normals=-inward,
            mass_kg=1.0,
            center_of_mass=center,
            gravity=[0.0, 0.0, 0.0],
            external_force_n=external,
            external_torque_nm=couple,
        )
        assert q["status"] == "feasible"
        actual = np.asarray(q["forces_n"])
        normal = np.sum(actual * inward, axis=1)
        assert (normal >= -1e-9).all() and (normal <= 20.0 + 1e-9).all()
        assert (
            np.linalg.norm(actual - normal[:, None] * inward, axis=1)
            <= 0.5 * normal + 1e-9
        ).all()
        np.testing.assert_allclose(actual.sum(axis=0), -external, atol=1e-9)
        np.testing.assert_allclose(
            np.cross(points - center, actual).sum(axis=0), -couple, atol=1e-9
        )
        json.dumps(q, allow_nan=False)


def test_worker_current_observation_and_no_motion(native, tmp_path):  # noqa: F811
    robot, host, _, _ = native
    kernel = Kernel(tmp_path / "cells", robot._call, research="gaph")
    try:
        kernel.start()
        response = kernel.run("""
o=robot.measure('red block')
w=robot.agp(o)
assert w.check_balance()['status']=='unknown'
q=w.check_balance([[-.04,0,0],[.04,0,0]],[[-1,0,0],[1,0,0]],friction=.5,mass_kg=1.,
                  center_of_mass=[0.,0.,0.],max_normal_n=20.)
assert q['status']=='feasible'
""")
        assert response.error is None, response
        response = kernel.run("again=robot.measure(o)\nw.check_balance()")
        assert "Measurement replaced" in response.error
        assert host.driver.actions == 0
    finally:
        kernel.close()
