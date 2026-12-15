"""PolicyHost with RGB observations and independent CPU physics scoring. Offline by default."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import fakes
from test_vision import OutlinesByColour, Scene
from hexashell.xpl.adapter import PolicyHost
from hexashell.xpl.session import RoboDojoSession
from hexashell.runtime.episode import Settings
from table import PhysicsTable

PROFILES = ("off", "adaptive_no_agp", "adaptive")
OFFLINE_PROFILES = (*PROFILES, "adaptive_no_pos", "adaptive_no_openvl", "adaptive_no_gaph")
GOAL = (0.18, -0.08)
TASK = (
    "Use the right arm to pick up the red block, raise it vertically by 10 cm and hold it still briefly. "
    "Then place it upright on the table, centered at world (x=0.18, y=-0.08) m within 1 cm. "
    "Release it and withdraw vertically by 10 cm. Let it settle. Only the right gripper is simulated."
)


class Transfer(PhysicsTable):
    def __init__(self, **opts):
        super().__init__(**opts)
        self.task = "cpu_transfer"
        self.instruction = TASK
        self.step_limit = 200
        self.lift_step = None

    def apply(self, action):
        super().apply(action)
        last = self.history[-3:]
        if len(last) < 3:
            return
        z = self.initial[2]
        if self.lift_step is None and all(h["xyz"][2] - z >= 0.075 and len(h["pads"]) == 2 for h in last):
            self.lift_step = self.step
        self.success = bool(
            self.lift_step
            and all(
                not h["pads"]
                and h["up"] > 0.98
                and abs(h["xyz"][2] - z) < 0.002
                and h["speed"] < 0.01
                and math.dist(h["xyz"][:2], GOAL) < 0.01
                and h["tcp"][2] - z > 0.07
                and h["gap"] > 0.055
                for h in last
            )
        )


def load_lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []


def trial(out, profile, *, live=False, cap=8, opts=None, local=False, bias_m=0.0, program=None):
    if program is not None and (local or live or not program):
        raise ValueError("custom cells require the offline scripted gateway")
    allowed = OFFLINE_PROFILES if program is not None or (local and not live) else PROFILES
    if profile not in allowed or type(cap) is not int or not 1 <= cap <= 12:
        raise ValueError("expected a supported profile and 1..12 requests")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    table = Transfer(**(opts or {}))
    rgb = sha256(b"".join(v["color"].tobytes() for v in table.obs()["vision"].values())).hexdigest()
    script = ""
    if local and live:
        raise ValueError("select only one decision source")
    if bias_m:
        table.instruction += (
            " The initial measured XY center may be biased. Check it from RGB geometry if possible."
        )
    if local:
        script = out / "local"
        script.mkdir()
    elif not live:
        from policy import stages

        script = out / "offline.txt"
        if program is None:
            mode = {"off": "native", "adaptive_no_agp": "fast", "adaptive": "dual"}[profile]
            program = list(stages(mode, "transfer").values())
        script.write_text("\n# %%\n".join(program))
    params = dict(
        research=profile,
        script=str(script),
        motion="v2",
        max_turns=cap,
        paired_request_limit=cap,
        research_max_requests=cap,
        budget_s=480 if local else 240,
        request_timeout_s=60,
        pos_budget_fraction=0,
        max_tokens=2400,
        qwen_no_thinking=True,
        stream=False,
        reasoning_effort="",
    )
    env = {"HEXASHELL_" + k.upper(): str(v) for k, v in params.items()}
    env["HEXASHELL_RESULT_DIR"] = str(out)
    with patch.dict(os.environ, env):
        settings = Settings.from_config({})
        if live and (
            settings.script
            or not settings.model.startswith("qwen")
            or not os.environ.get("HEXASHELL_API_BASE")
            or settings.paired_request_limit != cap
        ):
            raise ValueError("live mode requires the configured Qwen endpoint and matched request cap")

        class TestScene(Scene):
            def measure(self, target, *, cams="auto"):
                item = super().measure(target, cams=cams)
                if (
                    bias_m
                    and not table.step
                    and item.found
                    and item.grip_yaw is not None
                    and not getattr(self, "_biased", None) is item
                ):
                    a = math.radians(item.grip_yaw)
                    x, y, z = item.center
                    item.center_xyz = (x - bias_m * math.sin(a), y + bias_m * math.cos(a), z)
                    self._biased = item
                return item

        def synthetic(session, settings):
            return TestScene("http://fake", client=OutlinesByColour(table), log=session.rec.event)

        with patch.object(RoboDojoSession, "_scene", synthetic):
            host = PolicyHost(dict(poll_s=0.2, wrap_up_s=10))
            fakes.drive(table, host, timeout_s=settings.budget_s + 20)
            host.thread.join(15)
            if host.thread.is_alive():
                raise RuntimeError("host did not stop")
    (result_path,) = out.rglob("result.json")
    result = json.loads(result_path.read_text())
    events = load_lines(result_path.with_name("events.jsonl"))
    cells = load_lines(result_path.with_name("cells.jsonl"))
    kinds = Counter(e["kind"] for e in events)
    assert kinds["request"] <= cap and (live or kinds["request"] == 0)
    calls = Counter(c["name"] for cell in cells for c in cell["calls"])
    summary = dict(
        profile=profile,
        live=live,
        rgb=rgb,
        model=settings.model if live else ("interactive" if local else "script"),
        instruction=table.instruction,
        bias_m=bias_m,
        cap=cap,
        requests=kinds["request"],
        steps=table.step,
        end=result["end"],
        cell_errors=sum(bool(c["error"]) and not c["error"].startswith("EpisodeOver:") for c in cells),
        calls=dict(calls),
        geometry_queries=kinds["gaph_query"],
        sweeps=kinds["gaph_arm_sweep"],
        arrivals=[
            {k: e.get(k) for k in ("candidate", "stage", "pose_match", "delta_mm", "delta_deg")}
            for e in events
            if e["kind"] == "gaph_arrival"
        ],
        lift_step=table.lift_step,
        placed=table.success,
        final_mm=round(1000 * math.dist(table.red.center[:2], GOAL), 3),
    )
    (out / "physics.json").write_text(
        json.dumps(dict(summary=summary, history=table.history), allow_nan=False)
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--live", action="store_true", help="Send model requests using the configured Qwen service"
    )
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--biased", action="store_true", help="Matched off-centre RGB challenge")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    challenge = (
        dict(
            opts=dict(xy=(0.272, -0.152), yaw=33.0, size=(0.062, 0.039, 0.048), mass=0.23, friction=0.75),
            bias_m=0.013,
        )
        if args.biased
        else {}
    )
    rows = []
    for mode in [args.profile] if args.profile else PROFILES:
        row = trial(args.dest / mode, mode, live=args.live, **challenge)
        print(row, flush=True)
        rows.append(row)
        assert row["rgb"] == rows[0]["rgb"]
        (args.dest / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
