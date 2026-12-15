import json

import pytest
from test_adaptive_replay import _write

from bench import adaptive_suite as suite


def test_plan_and_launch(tmp_path, monkeypatch):
    rows = suite.plan(["t"], [4, 5], 1, 0, suite.PROFILES, 5, 60)
    assert len(rows) == 18 and rows[8]["profile"] == rows[9]["profile"] == "adaptive"
    with pytest.raises(ValueError):
        suite.plan(["t"], [4, 4], 1, 0, suite.PROFILES, 5, 60)

    def stub(cmd, env, cwd, check):
        assert check and cwd == suite.ROOT
        assert cmd[2:7] == ["t", "1", "4", "0", "1"]
        assert env["HEXASHELL_PAIRED_REQUEST_LIMIT"] == "5"
        _write(tmp_path / "out", env["HEXASHELL_RESEARCH"], name=cmd[-1].removeprefix("out_"))

    monkeypatch.setattr(suite.subprocess, "run", stub)
    suite.run(rows[:9], tmp_path / "out")
    result = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert len(result["runs"]) == 9 and len(result["matched"]) == 36


@pytest.mark.parametrize(("limit", "seconds", "field"), [(100, 60, "max_turns"), (5, 5400, "budget_s")])
def test_run_rejects_wrong_budget_even_if_http_cap_matches(tmp_path, monkeypatch, limit, seconds, field):
    rows = suite.plan(["t"], [4], 1, 0, ["adaptive"], limit, seconds)
    dest = tmp_path / "out"

    def stub(cmd, env, cwd, check):
        _write(dest, "adaptive", name=cmd[-1].removeprefix("out_"), cap=limit)

    monkeypatch.setattr(suite.subprocess, "run", stub)
    with pytest.raises(RuntimeError, match="Configuration mismatch.*" + field):
        suite.run(rows, dest)
    assert not (dest / "summary.json").exists()


def test_matched_ablation_uses_fresh_suite_and_equal_budgets(tmp_path, monkeypatch):
    dest = tmp_path / "fresh"
    _write(tmp_path, "adaptive", passed=False)  # never a control for the new batch
    rows = suite.plan(["t"], [4], 1, 0, suite.ABLATIONS, 5, 60)

    def stub(cmd, env, cwd, check):
        mode = env["HEXASHELL_RESEARCH"]
        assert env["HEXASHELL_PAIRED_REQUEST_LIMIT"] == env["HEXASHELL_MAX_TURNS"] == "5"
        assert env["HEXASHELL_BUDGET_S"] == "60"
        _write(dest, mode, name=cmd[-1].removeprefix("fresh_"),
               passed=mode in ("adaptive", "adaptive_no_gaph"))

    monkeypatch.setattr(suite.subprocess, "run", stub)
    suite.run(rows, dest)
    saved = json.loads((dest / "summary.json").read_text())
    assert saved["ablation"] == suite.analyze([tmp_path])["ablation"]
    complete, = saved["ablation"]["complete"]
    assert complete["n"] == 1 and not saved["ablation"]["incomplete"]
    assert len(saved["matched"]) == 6
    assert complete["adaptive_minus"]["adaptive_no_pos"]["success_rate_delta"] == 1
    assert complete["adaptive_minus"]["adaptive_no_gaph"]["ties"] == 1
    assert complete["adaptive_minus"]["adaptive_no_openvl"]["mean_deltas"]["tokens"] == 0
    assert complete["adaptive_minus"]["adaptive_no_openvl"]["mean_deltas"]["score"] is None
    with pytest.raises(FileExistsError):
        suite.run(rows, dest)
    _write(dest, "adaptive", name="foreign")
    episode = next(dest.glob("001_*/result.json"))
    episode.write_text(episode.read_text() + "\n")
    replayed = suite.analyze([dest])
    assert len(replayed["excluded"]) == 2
    assert not replayed["ablation"]["complete"]


def test_ablation_rejects_changed_model(tmp_path, monkeypatch):
    dest = tmp_path / "out"
    rows = suite.plan(["t"], [4], 1, 0, suite.ABLATIONS, 5, 60)

    def stub(cmd, env, cwd, check):
        mode = env["HEXASHELL_RESEARCH"]
        _write(dest, mode, name=cmd[-1].removeprefix("out_"), max_tokens=100 if mode == "adaptive" else 200)

    monkeypatch.setattr(suite.subprocess, "run", stub)
    with pytest.raises(RuntimeError, match="Recorded configuration changed"):
        suite.run(rows, dest)
    assert len(json.loads((dest / "summary.json").read_text())["runs"]) == 1


def test_default_plan_uses_native_and_minimal_gaph(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["adaptive_suite", "t", "--layouts", "7"])
    suite.main()
    rows = json.loads(capsys.readouterr().out)
    assert [row["profile"] for row in rows] == ["off", "minimal_native"]


@pytest.mark.parametrize("override", [None, "off", "adaptive", "full", "minimal"])
def test_default_research_launcher_retains_explicit_profile(tmp_path, override):
    import os
    import shutil
    import subprocess

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(suite.ROOT / "scripts/run_research.sh", scripts)
    (scripts / "run_one.sh").write_text('echo "$HEXASHELL_RESEARCH"')
    env = os.environ.copy()
    env.pop("HEXASHELL_RESEARCH", None)
    if override:
        env["HEXASHELL_RESEARCH"] = override
    actual = subprocess.check_output(
        ["bash", "scripts/run_research.sh", "t", "0", "7", "0"], env=env, cwd=tmp_path, text=True
    )
    assert actual.strip() == (override or "minimal_native")


def test_programmatic_ablation_default_is_replayable(tmp_path, monkeypatch):
    rows = suite.plan(["t"], [4], 1, 0, suite.ABLATIONS, turns=5, seconds=60)
    dest = tmp_path / "out"

    def stub(cmd, env, **kwargs):
        assert env["HEXASHELL_PAIRED_REQUEST_LIMIT"] == env["HEXASHELL_RESEARCH_MAX_REQUESTS"] == "100"
        assert env["HEXASHELL_MAX_TURNS"] == "5"
        _write(dest, env["HEXASHELL_RESEARCH"], name=cmd[-1].removeprefix("out_"), cap=100)

    monkeypatch.setattr(suite.subprocess, "run", stub)
    suite.run(rows, dest)
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["ablation"]["complete"][0]["n"] == 1
    assert not summary["ablation"]["incomplete"]


@pytest.mark.parametrize("change", [{"limit": 0}, {"turns": 20}, {"seconds": -1}, {"limit": True}])
def test_invalid_saved_budget_rejected_before_launch(tmp_path, monkeypatch, change):
    rows = suite.plan(["t"], [4], 1, 0, suite.ABLATIONS)
    rows[-1].update(change)
    monkeypatch.setattr(suite.subprocess, "run", lambda *a, **kw: pytest.fail("launched invalid suite"))
    with pytest.raises(ValueError):
        suite.run(rows, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("limit", [-1, 0, 1.5, True])
def test_invalid_explicit_request_limit(limit):
    with pytest.raises(ValueError):
        suite.plan(["t"], [4], 1, 0, limit=limit)


def test_default_profiles_are_independent_of_adaptive():
    rows = suite.plan(["t"], [4], 1, 0)
    assert [row["profile"] for row in rows] == ["off", "minimal_native"]
    assert all((row["turns"], row["limit"], row["seconds"]) == (100, 0, 5400) for row in rows)
