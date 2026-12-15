"""The guard replay uses native, executed arm events and reports uncertainty."""

import json

import pytest
from test_adaptive_replay import _write

from bench.replay_guard import analyze, replay, summarize


def goto(arm="left", **changes):
    return dict(
        {"kind": "goto", "arm": arm, "lag_mm": 35, "held": "up", "steps": 4, "halt": "Blocked"}, **changes
    )


def close(arm="left", **changes):
    return dict({"kind": "gripper", "arm": arm, "goal": 0.0, "holding": True, "steps": 3}, **changes)


def test_same_arm_only_skip_previews_and_refusals_without_replacing_arrival():
    rows = replay(
        [
            goto(),
            goto("right", lag_mm=3),
            goto(lag_mm=0, dry_run=True),
            goto(kind="goto_refused"),
            close(steps=0, refused=12, holding=None),
            close("right"),
            close(),
            goto("right", dropped=True),
            goto(dry_run=True, dropped=True),
            goto(lag_mm=0.5),
            goto(dropped=True),
        ]
    )
    assert [(row["arm"], row["would_flag"], row["goto_line"], row["drop_line"]) for row in rows] == [
        ("right", False, 2, 8),
        ("left", True, 1, 11),
    ]


@pytest.mark.parametrize(
    "change,flag",
    [
        ({"lag_mm": 25}, True),
        ({"lag_mm": 24.9}, False),
        ({"held": "back"}, False),
        ({"contact": True}, False),
        ({"dropped": True}, False),
        ({"lag_mm": None}, None),
    ],
)
def test_threshold_and_exemptions(change, flag):
    (row,) = replay([goto(**change), close()])
    assert row["would_flag"] is flag
    assert row["drop_line"] is None


def test_further_motion_replaces_last_approach_and_home_breaks_follow_up():
    rows = replay(
        [
            goto(),
            goto(lag_mm=1),
            close(),
            close(goal=1.0),
            goto(dropped=True),
            goto(),
            close(),
            {"kind": "home", "arms": ["left"], "steps": 4},
            goto(dropped=True),
            goto(),
            close(holding=None),
            close(holding=False),
        ]
    )
    assert all(row["drop_line"] is None for row in rows)
    counts = summarize(rows)
    assert counts["would_flag"] == {
        "closes": 2,
        "holding": 1,
        "empty": 0,
        "indeterminate": 1,
        "dropped_after_holding": 0,
    }
    assert counts["other"]["closes"] == 1
    assert counts["unknown"]["empty"] == 1


def test_deduplicated_validated_runs_separate_online_and_historical(tmp_path):
    for mode in ("off", "adaptive", "full"):
        folder = _write(tmp_path, mode)
        if mode == "adaptive":
            path = folder / "result.json"
            data = json.loads(path.read_text())
            data["research"]["adaptive"]["guard"] = {"refused_closes": 1}
            path.write_text(json.dumps(data))
        with (folder / "events.jsonl").open("a") as stream:
            for event in (goto(), close(arm="bad" if mode == "full" else "left"), goto(dropped=True)):
                print(json.dumps(event), file=stream)
    result = analyze([tmp_path, tmp_path])
    assert len(result["runs"]) == 2 and len(result["excluded"]) == 1
    assert result["historical"]["would_flag"]["dropped_after_holding"] == 1
    assert result["with_online_guard"]["would_flag"]["closes"] == 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "event,expected",
    [
        (goto(dropped_arms=["right"], halt="Dropped"), [None, 3]),
        (goto(dropped=True, dropped_arms=["left", "right"]), [3, 3]),
        ({"kind": "home", "steps": 2, "dropped": True, "dropped_arms": ["right"]}, [None, 3]),
        ({"kind": "home", "steps": 2, "dropped": True}, [None, None]),
        (goto(dropped=True), [3, None]),
        (goto(dropped_arms=["right"], dry_run=True), [None, None]),
        (goto(dropped_arms=["left"], steps=0), [None, None]),
    ],
)
def test_replays_agree_on_per_arm_losses(tmp_path, event, expected):
    from bench.replay_adaptive import analyze as summarize_runs

    folder = _write(tmp_path, "off")
    events = [close("left"), close("right"), event, event]
    with (folder / "events.jsonl").open("a") as stream:
        for row in events:
            print(json.dumps(row), file=stream)
    assert [r["drop_line"] for r in replay(events)] == expected
    observed = summarize_runs([tmp_path])["by_mode"]["off"]["observed"]
    assert observed["drop_after_hold"]["count"] == expected.count(3)
    assert observed["drop_after_hold"]["total"] == 2
