"""Static equilibrium of a rigid body with two frictional point contacts.

No actuator or material data are inferred from image geometry. A solution is a
witness to force balance under the supplied model, not evidence of a real hold.
"""

import itertools
import math

import numpy as np

_SCOPE = (
    "Static rigid body, two unilateral Coulomb point contacts without contact torques. "
    "Forces are on the object. A feasible witness does not establish grip stability or actuator commands."
)


def _unknown(reason, **details):
    return {"status": "unknown", "reason": reason, "scope": _SCOPE, **details}


def _numbers(value, shape, *, pair=False):
    values = np.asarray(value)
    if values.dtype.kind not in "iuf":
        raise ValueError("numeric inputs required")
    values = values.astype(float)
    if pair and values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("invalid input dimensions or nonfinite values")
    return values


def _roots(a, b, c):
    """Real roots of a quadratic, including the linear and grazing cases."""
    scale = max(abs(a), abs(b), abs(c))
    if scale == 0:
        return []
    a, b, c = float(a / scale), float(b / scale), float(c / scale)
    if a == 0:
        return [] if b == 0 else [-c / b]
    disc = b * b - 4 * a * c
    if disc < -1e-14:
        return []
    q = -0.5 * (b + math.copysign(math.sqrt(max(0.0, disc)), b))
    return [0.0] if q == 0 else [q / a, c / q]


def _boundaries(base, direction, inward, friction, limit):
    """Roots of both normal load bounds and the exact (non-pyramidal) friction cone."""
    normal = base @ inward
    slope = direction @ inward
    if slope:
        yield -normal / slope
        yield (limit - normal) / slope
    tangent = base - normal * inward
    delta = direction - slope * inward
    # ||t + s dt||² <= mu² (N + s dN)². Test N >= 0 separately.
    yield from _roots(
        delta @ delta - (friction * slope) ** 2,
        2.0 * (tangent @ delta - (friction * normal) * (friction * slope)),
        tangent @ tangent - (friction * normal) ** 2,
    )


def _solve(points, normals, mu, limits, center, required, torque):
    separation = points[1] - points[0]
    span = float(np.linalg.norm(separation))
    norms = np.linalg.norm(normals, axis=1)
    if span < 1e-9 or min(norms) <= 0:
        return _unknown("degenerate_contacts_or_normals")
    inward = -normals / norms[:, None]
    axis = separation / span
    arms = points - center
    # Eliminate f2 = required - f1. Only moments perpendicular to the contact
    # line can be balanced, regardless of the available squeezing force.
    moment = np.cross(arms[1], required) + torque
    torsion = float(moment @ axis)
    response = {
        "scope": _SCOPE,
        "required_force_n": required.tolist(),
        "unbalanced_axial_torque_nm": torsion,
        "axis": axis.tolist(),
    }
    force_tol = 1e-10 * max(1.0, float(np.linalg.norm(required)))
    torque_tol = force_tol * max(span, float(np.linalg.norm(arms, axis=1).max()))
    if abs(torsion) > torque_tol:
        return {**response, "status": "infeasible", "reason": "unopposed_axial_torque"}

    # All equilibrium forces are f1 = first + s*axis and f2 = required - f1.
    first = np.cross(moment, axis) / span
    base = np.stack((first, required - first))
    directions = np.stack((axis, -axis))
    # |s| <= ||f1|| <= limit1 * sqrt(1+mu1²).
    bound = float(limits[0] * np.hypot(1.0, mu[0]))
    roots = {-bound, bound}
    for i in range(2):
        for x in _boundaries(base[i], directions[i], inward[i], mu[i], limits[i]):
            if -bound <= x <= bound:
                roots.add(float(x))
    edges = sorted(roots)
    # Every constraint keeps its sign between consecutive roots. Include all
    # boundaries explicitly to retain zero-friction or exact-capacity solutions.
    trial = np.array(edges + [(a + b) * 0.5 for a, b in itertools.pairwise(edges)])
    forces = base + trial[:, None, None] * directions
    normal = (forces * inward).sum(axis=2)
    tangential = np.linalg.norm(forces - normal[:, :, None] * inward, axis=2)
    friction_margin = mu * normal - tangential
    capacity = limits - normal
    slack = np.minimum(np.minimum(normal, capacity), friction_margin).min(axis=1)
    feasible = np.flatnonzero(slack >= -force_tol)
    if not len(feasible):
        return {
            **response,
            "status": "infeasible",
            "reason": "contact_force_limits_or_friction",
        }
    low, high = float(trial[feasible].min()), float(trial[feasible].max())
    # Prefer an interior point. The objective is diagnostic, not a grasp controller.
    i = max(feasible, key=lambda j: (slack[j], -abs(trial[j] - (low + high) / 2)))
    force_error = float(np.linalg.norm(forces[i].sum(axis=0) - required))
    moment_error = float(np.linalg.norm(np.cross(arms, forces[i]).sum(axis=0) + torque))
    if force_error > force_tol or moment_error > torque_tol:
        return _unknown("numerical_residual")
    return {
        **response,
        "status": "feasible",
        "axial_force_interval_n": [low, high],
        "axial_force_n": float(trial[i]),
        "forces_n": forces[i].tolist(),
        "normal_n": normal[i].tolist(),
        "tangential_n": tangential[i].tolist(),
        "friction_margin_n": friction_margin[i].tolist(),
        "normal_margin_n": capacity[i].tolist(),
        "at_limit": bool(slack[i] <= force_tol),
        "force_residual_n": force_error,
        "torque_residual_nm": moment_error,
    }


def check_balance(
    contacts=None,
    normals=None,
    *,
    friction=None,
    mass_kg=None,
    center_of_mass=None,
    max_normal_n=None,
    gravity=(0.0, 0.0, -9.80665),
    external_force_n=(0.0, 0.0, 0.0),
    external_torque_nm=(0.0, 0.0, 0.0),
):
    """Use two world contacts and outward normals, scalar or per-finger friction and force caps.

    External force is applied at the mass center. Supply the external moment
    about that same center, in world coordinates. Gravity is acceleration in m/s².
    """
    inputs = {
        "contacts": contacts,
        "normals": normals,
        "friction": friction,
        "mass_kg": mass_kg,
        "center_of_mass": center_of_mass,
        "max_normal_n": max_normal_n,
        "gravity": gravity,
        "external_force_n": external_force_n,
        "external_torque_nm": external_torque_nm,
    }
    missing = [name for name, value in inputs.items() if value is None]
    if missing:
        return _unknown("missing_inputs", missing=missing)
    try:
        points = _numbers(contacts, (2, 3))
        normals = _numbers(normals, (2, 3))
        mu = _numbers(friction, (2,), pair=True)
        limits = _numbers(max_normal_n, (2,), pair=True)
        mass = float(_numbers(mass_kg, ()))
        center = _numbers(center_of_mass, (3,))
        if mass <= 0 or min(mu) < 0 or min(limits) < 0:
            return _unknown("invalid_mass_friction_or_force_limit")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            required = -(
                mass * _numbers(gravity, (3,)) + _numbers(external_force_n, (3,))
            )
            torque = _numbers(external_torque_nm, (3,))
            return _solve(points, normals, mu, limits, center, required, torque)
    except (TypeError, ValueError, OverflowError):
        return _unknown("invalid_or_partial_inputs")
    except FloatingPointError:
        return _unknown("numerical_range")
