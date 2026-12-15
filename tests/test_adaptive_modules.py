"""Exercise the real sandbox and public episode interface under every independent omission."""
import json

import fakes
import pytest
from test_research_episode import run  # noqa: F401
from test_vision import scene_and_table  # noqa: F401

from hexashell.research import modules


@pytest.mark.parametrize("disabled", ["pos", "openvl", "gaph", None])
def test_module_cut_preserves_shared_measurement_and_driver(run, disabled):
    mode = "adaptive_no_" + disabled if disabled else "adaptive"
    active = modules(mode)
    assert active == {"adaptive", "pos", "openvl", "gaph"} - {disabled}
    result, asked, events, _ = run([
        [fakes.python_call(f"""
assert hasattr(robot, 'task_geometry') == {'gaph' in active}
assert hasattr(robot, 'agp') == {'gaph' in active}
assert hasattr(robot, 'locate_candidate') == {'openvl' in active}
assert hasattr(robot, 'object_memory') == {'openvl' in active}
o = robot.measure('red block', cams=['head'])
assert o.guidance['current'] and o.guidance['wrist_view']
assert ('geometry' in o.guidance) == {'gaph' in active}
""")],
        [fakes.python_call("""
m = robot.reobserve(o.id)
assert m['move'].ok
o = m['measurement']
assert len(o.views) >= 2 and o.guidance['current']
robot.focus(o)
""")],
        [fakes.python_call("robot.look('head')")],
        [fakes.finish_call()]
    ], profile=mode, paired_request_limit=12)
    assert result["step"] > 0 and result["research"]["http_attempts"] == 4
    assert ("Visual_Grounding_Tool" in asked[0][0]) == ("openvl" in active)
    assert all((m in result["research"]) == (m in active) for m in ("pos", "openvl", "gaph"))
    kinds = {e["kind"] for e in events}
    assert ("adaptive_attempt" in kinds) == ("pos" in active)
    assert ("adaptive_geometry" in kinds) == ("gaph" in active)
    assert ("openvl_measurement_linked" in kinds) == ("openvl" in active)
    assert "adaptive_arrival" in kinds
    if disabled:
        assert not any(k.startswith(disabled + "_") for k in kinds)
    contexts = [e["context"] for e in events if e["kind"] == "research_context"]
    assert len(contexts) == 4
    assert all(c.startswith("POS_CONTEXT") == ("pos" in active) for c in contexts)
    assert all("adaptive" in json.loads(c.splitlines()[1]) for c in contexts)


def test_explicit_constraint_is_target_scoped_and_does_not_parse_task_text(run, scene_and_table):  # noqa: F811
    _, table = scene_and_table
    table.instruction = "Lift the marked object by 8 cm."
    _, _, events, _ = run([
        [fakes.python_call("""
o = robot.measure('red block')
assert o.guidance['geometry']['lift_source'] == 'clearance_probe'
for bad in (-.1, 0, True, float('nan'), float('inf')):
    try:
        robot.focus(o, lift_m=bad)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid constraint')
robot.focus(o, lift_m=.035)
""")],
        [fakes.python_call("robot.focus()")],
        [fakes.python_call("o = robot.measure(o)")],
        [fakes.finish_call()]
    ], profile="adaptive", pos_budget_fraction=0)
    routes = [e for e in events if e["kind"] == "adaptive_route"]
    assert routes[1]["geometry"]["lift_m"] == .035 and routes[1]["geometry"]["lift_source"] == "requested"
    assert "geometry" not in routes[2]
    assert routes[3]["geometry"]["lift_source"] == "clearance_probe"
