"""RoboDojo's side of an episode: XPolicyLab delivers the observations through the :class:`Bridge`.

The robot calls are answered by :class:`hexashell.robot.host.RobotHost`; the task card is
:func:`hexashell.runtime.card.task_card`; the verdict is RoboDojo's, reported by the client.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from ..motion.ik import speed_named
from ..robot.host import RobotHost, describe_verdict
from ..runtime import card as cards
from ..runtime.session import Attach, Session
from ..state import CAMERAS, Snapshot, parse_obs
from .bridge import Bridge

FRESHNESS_GUIDE = ("robot.things lists saved measurements. Each Thing has .last_seen_step and .current "
                   "(same synchronized frame as now). Old coordinates remain readable. "
                   "robot.measure(thing) returns a new measurement. robot.state().step is the current step.")


NATIVE_EXAMPLES = """Remeasure by assigning the returned Thing. The old variable keeps its old coordinates.
obj = robot.measure(obj)
After closing, check whether the gripper is holding something before transporting it.
grasp = robot.gripper("right", 0)
print(grasp.holding)"""


class RoboDojoSession(Session):
    bench = "robodojo"
    proxy = "hexashell.robot.proxy"

    def __init__(self, bridge: Bridge, info: dict[str, Any]):
        super().__init__(info)
        self.bridge = bridge
        self.host: RobotHost | None = None
        self.first: Snapshot | None = None
        self.rec = None
        self.observer = None
        self.queries = None
        self.inline = False
        self.routing = os.getenv("HEXASHELL_GAPH_ROUTING") == "1"
        self._updates = {}

    # -- lifetime ------------------------------------------------------------------------------
    def open(self, settings, rec, attach: Attach) -> None:
        self.rec = rec
        self._updates.clear()
        seq, obs = self.bridge.latest()
        if obs is None:
            raise RuntimeError("no observation to start from")
        first = parse_obs(obs, seq)
        self._log_state(seq, obs, None)
        scene = self._scene(settings)
        if settings.two_hands:
            self.proxy = "hexashell.robot.both_proxy"  # the kernel starts after open()
        if self.observer and self.observer.physical and not self.observer.feedback.preview:
            self.proxy = ("hexashell.robot.physical_both_proxy" if settings.two_hands
                          else "hexashell.robot.physical_proxy")
        # Keep observer experiments isolated and allow an explicit empty native control.
        self.inline = os.getenv("HEXASHELL_INLINE") == "1" and not self.observer
        names = os.getenv("HEXASHELL_QUERIES", "" if self.observer else "openvl,gaph,pos").strip()
        if names:
            if self.observer:
                raise ValueError("Run query-only trials with HEXASHELL_FEEDBACK and HEXASHELL_SHADOW disabled")
            from ..runtime.queries import Queries
            self.queries = Queries(names, inline=self.inline)
            family = "gaph" if "gaph" in self.queries.modules else "query"
            self.proxy = f"hexashell.robot.{family}{'_both' if settings.two_hands else ''}_proxy"
            rec.event({"kind":"query_config","inline":self.queries.inline,"modules":sorted(self.queries.modules)})
        self.host = RobotHost(self.bridge, first, scene=scene, log=self._event if self.observer else rec.event, attach=attach,
                              on_step=self._log_state, speed=speed_named(settings.motion),
                              two_hands=settings.two_hands)
        self.host.driver.log_shift = self.observer is not None
        self.first = first
        self.perception = scene is not None

    def _event(self, record):
        self.rec.event(record)
        if self.observer is not None:
            self.observer.event(record)

    def _scene(self, settings):
        if not settings.sam3_url:
            return None
        try:
            from ..vision.scene import Scene
        except ImportError:
            return None
        try:
            return Scene(settings.sam3_url, log=self._event if self.observer else self.rec.event)
        except Exception as exc:  # noqa: BLE001 - run without perception, and say so
            self.errors.append(f"perception unavailable: {exc}")
            self.rec.event({"kind": "perception_unavailable", "error": str(exc)})
            return None

    def conclude(self, timeout_s: float) -> dict | None:
        verdict = None
        if not self.bridge.over:
            self.bridge.finish()
            verdict = self.bridge.wait_verdict(timeout_s)
        return verdict or self.bridge.verdict

    # -- during the episode ----------------------------------------------------------------------
    @property
    def over(self) -> bool:
        return self.bridge.over

    @property
    def verdict(self) -> dict | None:
        return self.bridge.verdict

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if name == "goto" and self.routing and self.queries and "gaph" in self.queries.modules:
            from functools import partial

            from ..runtime.inline import carry_route
            driver = self.host.driver
            previous = driver.carry_route
            driver.carry_route = partial(carry_route, self.queries, self.host)
            try:
                result = self._dispatch(name, args, kwargs)
            finally:
                driver.carry_route = previous
        else:
            result = self._dispatch(name, args, kwargs)
        if self.inline or (self.queries and self.queries.inline):
            if name == "things":
                result._refreshable = True
            elif name == "measure" and result.id:
                self._updates[("measure", result.id)] = result
            elif name == "gripper":
                if result.goal <= 0.05:
                    self._updates[("gripper", result.arm)] = result
                elif not (self.queries and self.queries.pos):
                    self._updates.pop(("gripper", result.arm), None)
            elif name in ("goto", "both", "home") and not kwargs.get("dry_run"):
                self._updates[("motion", None)] = True
        return result

    def cell_note(self):
        if not self._updates:
            return None
        changes, self._updates = self._updates, {}
        try:
            from ..runtime.inline import cell_evidence
            return cell_evidence(self.host, self.queries, changes)
        except Exception as exc:  # noqa: BLE001 - optional evidence must not abort an episode
            self.rec.event({"kind": "query_capture_error", "error": str(exc)})
            return None

    def _dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.observer is not None and self.observer.active:
            return self.observer.dispatch(self.host, name, args, kwargs)
        if self.queries and name == "query":
            from ..kernel.host import CallFailed
            from ..runtime.records import _plain
            try:
                response = _plain(self.queries.ask(self.host.snap, *args, **kwargs))
            except (ValueError, TypeError) as exc:
                raise CallFailed("RobotError", str(exc)) from exc
            self.rec.event({"kind":"module_query","module":args[0],"ids":args[1:],"options":kwargs,"response":response})
            return response
        if (self.queries and (self.queries.pos or self.queries.identity) and name in ("goto", "both", "gripper", "wait", "home")
                and not kwargs.get("dry_run")):
            before = self.host.snap.step
            result = error = None
            try:
                result = self.host.dispatch(name, args, kwargs)
                return result
            except Exception as exc:
                error = getattr(exc, "kind", type(exc).__name__)
                raise
            finally:
                try:
                    if self.queries.pos:
                        self.queries.pos.record(self.host, name, args, kwargs, before, result, error)
                    if self.queries.identity and self.host.snap.step != before:
                        self.queries.identity.motion(result)
                except Exception as exc:
                    self.rec.event({"kind":"query_capture_error","error":str(exc)})
        if self.queries and name == "measure" and "openvl" in self.queries.modules:
            result = self.queries.measure_native(self.host, args, kwargs, self.rec.event)
        else:
            result = self.host.dispatch(name, args, kwargs)
        if self.queries and name == "measure":
            try:
                self.queries.observe(result,self.host.snap,self.host.scene)
            except Exception as exc:
                self.queries.shadow.current.clear()
                self.rec.event({"kind":"query_capture_error","error":str(exc)})
        if self.queries and self.queries.inline and name in ("measure","state","goto"):
            try:
                from ..runtime.inline import annotate
                annotate(self.queries,self.host,name,result,kwargs)
            except Exception as exc:
                self.rec.event({"kind":"query_capture_error","error":str(exc)})
        return result

    def observation_frame(self):
        snap = self.host.snap
        return snap.seq, snap.step, snap.pictures_behind

    def card(self, settings) -> tuple[str, dict]:
        text, used = cards.task_card(self.first, with_ladder=settings.ladder, with_skill=settings.skills)
        text += "\n" + FRESHNESS_GUIDE + "\n"
        if os.getenv("HEXASHELL_NATIVE_EXAMPLES") == "1":
            text += NATIVE_EXAMPLES + "\n"
            used["native_examples"] = True
        if self.observer and self.observer.physical and not self.observer.feedback.preview:
            from ..runtime.physical import GUIDE
            text += "\n" + GUIDE + "\n"
        if self.queries:
            text += "\n" + self.queries.api_guide + "\n"
        return text, used

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first.images[cam]) for cam in CAMERAS if cam in self.first.images]

    @property
    def step(self) -> int | None:
        return self.host.snap.step

    @property
    def step_limit(self) -> int | None:
        return self.host.snap.step_limit

    @property
    def instruction(self) -> str | None:
        return self.host.snap.instruction if self.host else None

    def frames(self) -> dict[str, np.ndarray]:
        return self.host.snap.images

    def over_text(self) -> str:
        return f"The episode is over: {describe_verdict(self.bridge.verdict)}."

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        return {"task": self.info.get("task_name"), "seed": self.info.get("eval_seed"),
                "layout": self.info.get("layout"), "instruction": self.instruction}

    # -- records ---------------------------------------------------------------------------------
    def _log_state(self, seq: int, obs: dict[str, Any], action: dict | None) -> None:
        state = obs.get("state") or {}
        info = ((obs.get("additional_info") or {}).get("hexashell")) or {}
        record = {"seq": seq, "step": info.get("step")}
        for key, value in state.items():
            if key.endswith(("_arm_joint_state", "_ee_pose", "_ee_joint_state")):
                record[key] = [round(float(v), 5) for v in np.asarray(value, float).reshape(-1)]
        if action is not None:
            record["action"] = {k: [round(float(v), 5) for v in vals] for k, vals in action.items()}
        self.rec.state(record)
