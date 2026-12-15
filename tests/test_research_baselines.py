"""Run the same offline task and request budget with each supported comparison arm."""
import fakes
import pytest
from test_research_episode import run  # noqa: F401
from test_vision import scene_and_table  # noqa: F401


@pytest.mark.parametrize("profile", ["off", "minimal_native", "adaptive"])
@pytest.mark.parametrize("limit", [1, 32])
def test_shared_episode_budget(run, scene_and_table, profile, limit):  # noqa: F811
    _, table = scene_and_table
    table.task = "general_pickup"
    result, asked, events, cells = run(
        [[fakes.python_call("""
block = robot.measure('red block')
assert block.found
print(block.center_xyz)
robot.wait(1)
""")], [fakes.finish_call()]],
        profile=profile, max_turns=32, paired_request_limit=limit, budget_s=480, request_timeout_s=90,
    )
    assert result["step"] == 1 and len(cells) == 1
    assert len(asked) == min(limit, 2)
    assert result["end"] == ("request_limit" if limit == 1 else "finish")
    assert ("research" in result) == (profile != "off")
    assert ("adaptive" in result.get("research", {})) == (profile == "adaptive")
    assert any(e["kind"] == "adaptive_route" for e in events) == (profile == "adaptive")
