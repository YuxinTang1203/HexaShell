"""Exercise native cell stops from the motion driver through the PoS evidence log."""

from types import SimpleNamespace

import pytest
from test_vision import scene_and_table  # noqa: F401

from hexashell.research import modules
from hexashell.research.integration import Research
from hexashell.robot.host import MotionFailed, RobotHost
from hexashell.robot.results import Grip, Move
from hexashell.runtime.episode import TOOLS, Settings
from hexashell.state import parse_obs
from hexashell.xpl.session import RoboDojoSession


@pytest.fixture
def stopped(scene_and_table, tmp_path):  # noqa: F811
    scene, table = scene_and_table
    session = RoboDojoSession(SimpleNamespace(over=False), {})
    session.first = parse_obs(table.obs(), 1)
    session.perception = True
    host = session.host = RobotHost(session.bridge, session.first, scene=scene, two_hands=True)
    ep = SimpleNamespace(
        session=session,
        rec=SimpleNamespace(event=lambda _: None, dir=tmp_path),
        s=Settings(research="minimal_native"),
        tokens={},
        gateway=SimpleNamespace(),
        tools=TOOLS,
        turn_pictures=[],
    )
    research = Research(ep, modules(ep.s.research))

    def run(name, args, result, steps, kind):
        def driver_result(*args, **kwargs):
            host.snap.step += steps
            host.driver.actions += steps
            return result

        setattr(host.driver, name, driver_result)
        pos = research.pos
        pos.begin_cell()
        with pytest.raises(MotionFailed) as stopped:
            research.dispatch(name, args, {})
        assert stopped.value.kind == kind
        message = f"{kind}: {stopped.value.text}"
        pos.after_cell("", research.records, error=message)
        (record,) = pos.records
        assert record.error == message
        assert record.summary["steps_used"] == steps
        assert pos.motion_epoch == int(steps > 0)
        outcomes = pos.latest_feedback["action_outcomes"]
        if steps:
            assert outcomes[0]["feedback"] == record.summary
            assert outcomes[0]["error"] == message
        else:
            assert not outcomes
        assert pos.last_failure["detail"] == message
        return pos.last_failure["type"], record.summary

    return run


def move(**kwargs):
    return Move(
        "left",
        reached=False,
        moved=bool(kwargs.get("steps")),
        target=(0, 0, 0.8),
        target_angles=(90, 0, 0),
        at=(0, 0, 0.84),
        angles=(88, 0, 0),
        **kwargs,
    )


def test_refused_close_is_blocked_without_motion(stopped):
    grip = Grip("left", opening=0.9, width_m=0.08, holding=None, goal=0, refused=True, halt="Blocked")
    kind, summary = stopped("gripper", ("left", "close"), grip, 0, "Blocked")
    assert kind == "contact_or_motion_shortfall"
    assert summary["refused"] and summary["opening"] == grip.opening and summary["holding"] is None


def test_unexecuted_move_preserves_alternatives(stopped):
    refused = move(alternatives=["change orientation"])
    kind, summary = stopped("goto", ("left", refused.target), refused, 0, "NotExecuted")
    assert kind == "unreachable_or_path"
    assert summary["alternatives"] == refused.alternatives


def test_partial_move_preserves_actual_pose(stopped):
    partial = move(steps=3, blocked=True, halt="Blocked")
    kind, summary = stopped("goto", ("left", partial.target), partial, 3, "Blocked")
    assert kind == "contact_or_motion_shortfall"
    assert summary["blocked"] and summary["at"] == list(partial.at)
    assert summary["angles"] == list(partial.angles)


def test_drop_keeps_both_arms(stopped):
    left = move(steps=4, dropped=True, halt="Dropped")
    right = Grip("right", opening=0.4, width_m=0.03, holding=True, goal=0, steps=4)
    kind, summary = stopped(
        "both", ({"xyz": left.target}, {"grip": "close"}), {"left": left, "right": right}, 4, "Dropped"
    )
    assert kind == "dropped"
    assert summary["left"]["dropped"] and summary["right"]["holding"] is True


def test_blocked_open_attributes_stop_to_the_grip_that_halted(stopped):
    from hexashell.research.execution import grip_reports, motion_parts

    left = Grip("left", opening=0.25, width_m=0.02, holding=False, goal=1, steps=3, halt="Blocked")
    right = Grip("right", opening=0.4, width_m=0.03, holding=True, goal=0, steps=3)
    kind, summary = stopped(
        "both", ({"grip": "open"}, {"grip": "close"}), {"left": left, "right": right}, 3, "Blocked"
    )
    assert kind == "contact_or_motion_shortfall"
    call = SimpleNamespace(tool="both", stateful=True, kwargs={}, summary=summary, error="Blocked: stopped")
    assert [(arm, failure) for arm, _, failure in motion_parts(call)] == [("left", "blocked"), ("right", None)]
    assert list(grip_reports(call)) == [("right", True, True)]
