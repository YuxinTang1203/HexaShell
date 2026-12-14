import json

import pytest

from bench import adaptive_suite as suite
from test_adaptive_replay import _write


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
