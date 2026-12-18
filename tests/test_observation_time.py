from hexashell.kernel.host import CallFailed, Kernel
from hexashell.robot.results import Thing, ThingList


def test_old_measurements_follow_frame_across_cells_and_errors(tmp_path):
    frame = [1, 0, 0]

    def dispatch(name, args, kwargs):
        if name == "measure":
            return Thing(
                1, "blue", True, (0.1, 0.2, 0.3), 0.35, seq=frame[0], step=frame[1]
            )
        if name == "things":
            return ThingList(
                [Thing(1, "blue", True, (0.1, 0.2, 0.3), 0.35, seq=1, step=0)]
            )
        if kwargs.get("dry_run"):
            return None
        frame[:] = [2, 1, 0]
        raise CallFailed("Blocked", "partial motion")

    k = Kernel(tmp_path, dispatch, observation_frame=lambda: tuple(frame))
    try:
        r = k.run("""a=robot.measure('blue')
b=robot.things[0]
assert a.current and b.current and a.last_seen_step==0
robot.goto('right',(.1,.2,.3),dry_run=True)
assert a.current and 'current' in str(a)""")
        assert not r.error, r.error
        r = k.run("""try:
    robot.goto('right',(.1,.2,.3))
except Blocked:
    pass
assert not a.current and not b.current and not robot.things[0].current
assert a.center==(.1,.2,.3) and 'historical' in str(a)
new=robot.measure(a)
assert new.current and new.last_seen_step==1 and not a.current""")
        assert not r.error, r.error
        frame[0] += 1
        r = k.run("c=robot.measure(new); assert not new.current and c.current")
        assert not r.error, r.error
        frame[2] = 1
        r = k.run("d=robot.measure(c); assert not c.current and not d.current")
        assert not r.error, r.error
    finally:
        k.close()


def test_native_examples_use_returned_values(tmp_path):
    from hexashell.robot.results import Grip
    from hexashell.xpl.session import NATIVE_EXAMPLES

    def dispatch(name, args, kwargs):
        if name == "things":
            return ThingList([Thing(1, "red", True, (0.1, 0.2, 0.3), 0.35)])
        if name == "measure":
            assert args[0].id == 1
            return Thing(1, "red", True, (0.2, 0.2, 0.3), 0.35)
        assert name == "gripper" and tuple(args) == ("right", 0)
        return Grip("right", 0, 0, False)

    k = Kernel(tmp_path, dispatch)
    try:
        snippets = [
            line
            for line in NATIVE_EXAMPLES.splitlines()
            if line.startswith(("obj =", "grasp =", "print("))
        ]
        result = k.run(
            "\n".join(
                [
                    "old = obj = robot.things[0]",
                    *snippets,
                    "assert obj.center[0] == .2 and old.center[0] == .1",
                ]
            )
        )
        assert not result.error, result.error
        assert result.output.strip() == "False"
    finally:
        k.close()


def test_native_examples_can_be_compared_without_changing_baseline(monkeypatch):
    from types import SimpleNamespace

    from hexashell.xpl.session import FRESHNESS_GUIDE, NATIVE_EXAMPLES, RoboDojoSession

    monkeypatch.setattr(
        "hexashell.xpl.session.cards.task_card", lambda *a, **kw: ("task", {})
    )
    session = RoboDojoSession(None, {})
    settings = SimpleNamespace(ladder=False, skills=False)
    monkeypatch.delenv("HEXASHELL_NATIVE_EXAMPLES", raising=False)
    original, used = session.card(settings)
    assert original == "task\n" + FRESHNESS_GUIDE + "\n" and not used
    monkeypatch.setenv("HEXASHELL_NATIVE_EXAMPLES", "1")
    augmented, used = session.card(settings)
    assert augmented == original + NATIVE_EXAMPLES + "\n" and used["native_examples"]
