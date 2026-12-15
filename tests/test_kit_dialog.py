"""Exercise the real launch environment with a fake Zenity and no display."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = [
    "--no-wrap",
    "--no-markup",
    "--title",
    "Kit appears to be hanging",
    "--text",
    "Do you want to terminate Kit and send a report?",
    "--icon-name",
    "dialog-error",
    "--question",
    "--ok-label",
    "Yes",
    "--cancel-label",
    "No",
]


def test_only_kit_termination_is_declined(tmp_path):
    fake = tmp_path / "zenity"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit 17\n')
    fake.chmod(0o755)
    setup = ROOT / "scripts/kit-dialog/setup.sh"

    def invoke(args, enabled="1"):
        env = dict(
            os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", HEXASHELL_KIT_AUTO_NO=enabled
        )
        env.pop("HEXASHELL_REAL_ZENITY", None)
        return subprocess.run(
            [
                "bash",
                "-euc",
                'source "$0"; source "$0"; zenity "$@"',
                str(setup),
                *args,
            ],
            check=False,
            env=env,
            text=True,
            capture_output=True,
        )

    declined = invoke(PROMPT)
    assert declined.returncode == 1 and "zenity Kit hang prompt: No" in declined.stderr
    for args in (
        PROMPT[:-1] + ["Yes"],
        PROMPT[:5] + ["Different question"] + PROMPT[6:],
        ["--version"],
    ):
        forwarded = invoke(args)
        assert forwarded.returncode == 17 and forwarded.stdout.splitlines() == args
    assert invoke(PROMPT, "0").returncode == 17
