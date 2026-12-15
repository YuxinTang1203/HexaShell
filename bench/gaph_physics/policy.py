"""Fixed test scripts for native HexaShell workers. Not a policy model.

Use kernel.run(program(mode, task)) or run stages(mode, task).items() in order
in one persistent kernel. The last cell prints exactly one JSON object.
Inspect o, pre, xyz, yaw, details, m1, m2, g, lift, lifted, and on transfer
carry, lower, release, retreat. Judge object motion independently in the host.
"""

MEASURE = """
import json
import math
o = robot.measure('red block')
assert o.found and o.grip_yaw is not None and o.top is not None
details = {}
"""

NATIVE = """
xyz = list(o.center)
yaw = o.grip_yaw
pre = [*xyz[:2], o.top + .09]
"""

FAST = """
plan = robot.fast_grasp(o, arm='right')
assert plan is not None
xyz, yaw = plan['contact']['xyz'], plan['contact']['yaw']
pre = plan['pregrasp']['xyz']
"""

AGP = """
w = robot.agp(o)
before = w.validate_grasp(xyz, (90, yaw, 0), start_xyz=pre)
section = w.grip_section(xyz, yaw)
details = dict(before=before['status'], before_reason=before['reason'],
               section=section['status'], section_reason=section['reason'],
               err_mm=o.err_mm, revised=False)
if section['status'] == 'estimated':
    recentered = section['centered_xyz']
    offset = math.dist(xyz, recentered)
    candidate = [*recentered[:2], pre[2]]
    after = w.validate_grasp(recentered, (90, yaw, 0), start_xyz=candidate)
    details.update(after=after['status'], after_reason=after['reason'], proposed_shift_mm=offset * 1000)
    for key, assessment in [('before', before), ('after', after)]:
        if assessment.get('remaining_margin_m') is not None:
            details[key + '_margin_mm'] = 1000 * assessment['remaining_margin_m']
    if o.err_mm is not None and offset * 1000 > o.err_mm and after['status'] == 'estimated' and (
            before['status'] != 'estimated' or after['remaining_margin_m'] > before['remaining_margin_m']):
        xyz, pre = recentered, candidate
        details['revised'] = True
"""

REFINED = """
w = robot.agp(o)
proposal = w.refine_grasp(xyz, yaw, start_xyz=pre)
details = dict(status=proposal["status"], reason=proposal["reason"], revised=proposal["revised"], shift_m=proposal.get("shift_m"))
if proposal["revised"]:
    xyz, pre = proposal["xyz"], proposal["start_xyz"]
"""

CONTACT = """
m1 = robot.goto('right', pre, pitch=90, yaw=yaw, grip='open')
m2 = robot.goto('right', xyz, pitch=90, yaw=yaw, grip='open', path='line')
report = dict(measured=o.center, pre=pre, xyz=xyz, yaw=yaw, actual=m2.at,
              pre_reached=bool(m1.reached), reached=bool(m2.reached), details=details)
"""

PICKUP = """
g = robot.gripper('right', 'close')
robot.wait(3)
lift = robot.goto('right', by=(0, 0, .10), path='line')
robot.wait(3)
lifted = robot.state().right
report.update(close_holding=g.holding, width_m=g.width_m, lift_at=lifted.at,
              lift_reached=bool(lift.reached), lift_holding=lifted.holding)
"""

TRANSFER = """
target_xy = [.18, -.08]
carry = robot.goto('right', [*target_xy, lifted.at[2]], path='line')
lower = robot.goto('right', [*target_xy, m2.at[2]], path='line')
release = robot.gripper('right', 'open')
robot.wait(3)
retreat = robot.goto('right', by=(0, 0, .10), path='line')
robot.wait(3)
report.update(target_xy=target_xy, carry_at=carry.at, lower_at=lower.at,
              release_width_m=release.width_m, retreat_at=retreat.at,
              carry_reached=bool(carry.reached), lower_reached=bool(lower.reached),
              retreat_reached=bool(retreat.reached))
"""

REPORT = """
print(json.dumps(report, allow_nan=False))
"""


def stages(mode, task):
    """One measurement, shared arm commands and waits. No access to simulator truth."""
    if task not in ("pickup", "transfer") or mode not in ("native", "fast", "fast_agp", "refined", "dual"):
        raise ValueError("expected native/fast/fast_agp/refined/dual and pickup/transfer")
    plan = {
        "native": NATIVE,
        "fast": FAST,
        "fast_agp": FAST + AGP,
        "refined": FAST + REFINED,
        "dual": FAST + REFINED.replace("start_xyz=pre)", "start_xyz=pre,center_along=True)"),
    }[mode]
    parts = {
        "measure": MEASURE,
        "plan": plan,
        "contact": CONTACT,
        "pickup": PICKUP,
    }
    if task == "transfer":
        parts["transfer"] = TRANSFER
    parts["report"] = REPORT
    return parts


def program(mode, task):
    return "\n".join(stages(mode, task).values())
