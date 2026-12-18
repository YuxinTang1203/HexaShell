"""Checks for the offline conditional placement estimate."""

from math import nan

import pytest

from hexashell.runtime.placement import placement


def measurement(i, step, x, y, z, length, width):
    return {
        "found": True,
        "i": i,
        "step": step,
        "center": [x, y, z],
        "size": [length, width, 0.04],
        "views": ["head", "right_wrist"],
        "yaw": 0,
        "on": "table" if step == 0 or i == 2 else "Thing#2",
    }


A = measurement(1, 0, -0.15, 0, 0.8, 0.06, 0.03)
B = measurement(2, 0, 0, 0, 0.8, 0.12, 0.08)
X = measurement(1, 1, 0, 0, 0.84, 0.06, 0.03)
Y = dict(B, step=1)


def check(x=X, y=Y):
    return placement((A, B), (x, y))


def test_reject_incomplete_and_stale():
    assert check(dict(X, found=False))["fit"] is None
    assert check(dict(X, center=[0, nan, 0.84]))["fit"] is None
    assert check(dict(X, step=2))["reason"] == "stale_pair"
    assert check(dict(X, i=3))["reason"] == "unmatched_handles"
    assert check(dict(Y, i=1))["reason"] == "duplicate_geometry"
    assert check(dict(X, on="held by left"))["fit"] is None
    assert check(y=dict(Y, center=[0.04, 0, 0.8]))["fit"] is None
    assert check(y=dict(Y, yaw=30))["reason"] == "base_may_have_rotated"
    with pytest.raises(ValueError):
        placement((A, B), (X, Y), tolerance_m=-0.01)


def test_horizontal_fit_does_not_prove_vertical_contact():
    assert check()["fit"] is True
    for z in (0.82, 0.86):
        assert check(dict(X, center=[0, 0, z])) == {
            "reason": "surface_conflict",
            "footprint": True,
            "fit": None,
        }
    assert check(y=dict(Y, warning="occluded"))["fit"] is None
    assert check(dict(X, center=[0, 0, 0.8], on="table"))["fit"] is False


def test_yaw_and_margins():
    assert check(dict(X, center=[0.018, 0, 0.84]))["footprint"] is True
    assert check(dict(X, center=[0.018, 0, 0.84], yaw=90))["footprint"] is False
    assert check(dict(X, center=[0.025, 0, 0.84]))["footprint"] is None
    assert check(dict(X, center=[0.025, 0, 0.84], yaw=None))["footprint"] is None
    assert check(dict(X, center=[0.14, 0, 0.84], yaw=None))["footprint"] is False
