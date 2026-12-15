"""Offline verification of the Qwen wire parameters after shell and deploy overrides."""
import json
import os
import subprocess

import pytest
import yaml

from bench import adaptive_suite
from hexashell.runtime.episode import Settings
from hexashell.runtime.llm import Gateway


def settings(monkeypatch, **options):
    for key in list(os.environ):
        if key.startswith("HEXASHELL_"):
            monkeypatch.delenv(key)
    env = dict(os.environ, HEXASHELL_MODEL="qwen3.8-flash", **options)
    shell = 'set -e; source config/research.example.sh; env -0'
    result = subprocess.check_output(["bash", "-c", shell], cwd=adaptive_suite.ROOT, env=env)
    for item in result.decode().split("\0"):
        if item.startswith("HEXASHELL_"):
            monkeypatch.setenv(*item.split("=", 1))
    config = yaml.safe_load((adaptive_suite.ROOT / "xpolicylab/HexaShell/deploy.yml").read_text())
    return Settings.from_config(config)


def test_history_settings_request(monkeypatch):
    s = settings(monkeypatch)
    assert not (s.qwen_no_thinking or s.paired_request_limit or s.research_max_requests or s.history_reasoning)
    assert (s.max_turns, s.budget_s, s.request_timeout_s, s.nudges) == (100, 5400, 900, 20)
    gateway = Gateway("https://example.invalid", "fake", s.model, reasoning_effort=s.reasoning_effort,
                      max_tokens=s.max_tokens, stream=s.stream)
    try:
        assert gateway.body([], []) == {"model": "qwen3.8-flash", "messages": [], "max_tokens": 8192, "reasoning_effort": "high"}
    finally:
        gateway.close()


def test_smoke_is_explicit(monkeypatch):
    s = settings(monkeypatch, HEXASHELL_QWEN_PROFILE="smoke")
    assert s.qwen_no_thinking and not s.reasoning_effort
    assert (s.max_turns, s.paired_request_limit, s.budget_s, s.max_tokens, s.request_timeout_s) == (32, 32, 480, 2400, 90)
    with pytest.raises(subprocess.CalledProcessError):
        settings(monkeypatch, HEXASHELL_QWEN_PROFILE="unknown")


def test_default_plan_separates_decisions_from_requests(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["suite", "task", "--layouts", "1"])
    adaptive_suite.main()
    rows = json.loads(capsys.readouterr().out)
    assert all((row["turns"], row["limit"], row["seconds"]) == (100, 0, 5400) for row in rows)
    row, = adaptive_suite.plan(["task"], [0], 0, 0, ["off"], 45, 100, turns=32)
    assert (row["turns"], row["limit"]) == (32, 45)


def test_ablation_keeps_shared_cap(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["suite", "task", "--layouts", "1", "--ablation"])
    adaptive_suite.main()
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 4 and all(row["limit"] == 100 for row in rows)


@pytest.mark.parametrize("preset", ["history", "smoke"])
def test_single_and_suite_share_budget_defaults(monkeypatch, preset):
    single = settings(monkeypatch, HEXASHELL_QWEN_PROFILE=preset)
    for key in ("HEXASHELL_MAX_TURNS", "HEXASHELL_BUDGET_S", "HEXASHELL_PAIRED_REQUEST_LIMIT"):
        monkeypatch.delenv(key, raising=False)
    for row in adaptive_suite.plan(["pick"], [19], 1, 0):
        assert (row["turns"], row["seconds"], row["limit"]) == (
            single.max_turns, single.budget_s, single.paired_request_limit
        )
    quartet = adaptive_suite.plan(["pick"], [19], 1, 0, adaptive_suite.ABLATIONS)
    assert {row["limit"] for row in quartet} == {32 if preset == "smoke" else 100}


def test_suite_overrides_are_explicit(monkeypatch):
    monkeypatch.setenv("HEXASHELL_QWEN_PROFILE", "smoke")
    monkeypatch.setenv("HEXASHELL_MAX_TURNS", "9")
    monkeypatch.setenv("HEXASHELL_BUDGET_S", "123")
    monkeypatch.setenv("HEXASHELL_PAIRED_REQUEST_LIMIT", "11")
    args = (["pick"], [19], 1, 0)
    row = adaptive_suite.plan(*args)[0]
    assert (row["turns"], row["seconds"], row["limit"]) == (9, 123, 11)
    row = adaptive_suite.plan(*args, limit=8, seconds=90)[0]
    assert (row["turns"], row["seconds"], row["limit"]) == (8, 90, 8)
    row = adaptive_suite.plan(*args, limit=8, turns=5)[0]
    assert (row["turns"], row["limit"]) == (5, 8)
    monkeypatch.setenv("HEXASHELL_QWEN_PROFILE", "typo")
    with pytest.raises(ValueError, match="preset"):
        adaptive_suite.plan(*args)
