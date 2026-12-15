"""Per-episode adapters for HexaShell's RoboDojo session, model and sandbox."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

from ..kernel.host import CallFailed, Stop
from ..robot.host import MOTIONS
from ..robot.results import Grip, Move, Thing
from ..runtime.episode import _clip
from ..vision.overlay import jpeg
from ..xpl.session import RoboDojoSession
from .execution import ExecutionFeedback
from .maintenance import Maintenance
from .native_action import action_line, approach_note
from .tool_trace import (
    _arguments,
    _parameters,
    _summary,
    current_measurement,
    delivered_images,
    picture_sources,
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _reply_budget(state, turns_left):
    """Bound the executor's remaining replies after any maintenance requests."""
    remaining = min(turns_left, state.get("requests_left_including_this_reply_and_reviews", turns_left))
    budget = {"max_replies_including_this_one": max(0, remaining)}
    data = state["adaptive"]
    decision = data["next"]
    if (remaining <= 0 or decision.get("check") or data.get("execution_checks")
            or (data.get("object") or {}).get("status") == "missing"
            or state.get("release_check") or state.get("execution_feedback")):
        return budget
    reason = decision["reason"]
    if decision["mode"] == "act" and reason in ("native", "ranked_grasp"):
        budget["planning"] = (
            "Reuse current evidence. Keep the latest returned Thing after remeasurement. "
            "In one Python cell you can preview and execute clear steps conditionally. "
            "Check each actual result before the next step. Stop for uncertainty or new visual feedback."
        )
    elif (remaining <= 4 and decision["mode"] == "verify" and data.get("held_pose")
          and reason in ("verify_displacement", "object_displacement", "verify_hold")):
        budget["planning"] = (
            "Check the current view for identity, motion and slip first. If unclear, keep the grip. "
            "If verified, group checked steps in one cell. For placement, release only after "
            "confirming arrival and support. Check release before retreat and verify the result."
        )
    return budget


class Research:
    """One Scene, one driver, one agent. No evaluator data enters these adapters."""

    def __init__(self, ep, selected):
        session, s = ep.session, ep.s
        if not isinstance(session, RoboDojoSession):
            raise ValueError("research extensions currently require a RoboDojo session")
        if selected & {"openvl", "gaph"} and not session.perception:
            raise RuntimeError("OpenVL and GAPH require SAM3. Check HEXASHELL_SAM3_URL and events.jsonl")
        self.ep, self.selected = ep, selected
        self.minimal = "minimal" in selected
        self.log = ep.rec.event
        self.visual = self.gaph = self.pos = None
        self.measured = {}
        self.gaph_stats = Counter(fast_calls=0, fast_plans=0, agp_opened=0, hints=0)
        self.records = []
        self.picture_sources = {}
        self.cell_error = None
        self.guides = []
        host = session.host
        host.raw_look = bool(selected & {"pos", "openvl"})
        initial = dict(session.start_pictures())
        if "gaph" in selected:
            from .gaph import GUIDE, MINIMAL_GUIDE, Gaph, pickup_prompt

            self.gaph = Gaph(host, self.log, minimal=self.minimal, adaptive="adaptive" in selected)
            if not self.minimal and "adaptive" not in selected:
                self.guides.append(GUIDE)
        if "openvl" in selected:
            from .openvl import OpenVL

            self.visual = OpenVL(
                host,
                self.log,
                root=ep.rec.dir / "openvl_visual",
                initial_images=initial,
                review_identity=not self.minimal,
            )
            self.guides.append(
                self.visual.prompt()
                + "\nUse robot.measure(target, cams='auto') or robot.measure(target, cams=['head']). "
                "Camera-first syntax belongs to robot.find(cam, text)."
            )
            ep.tools = [*ep.tools, *self.visual.tools()]
        if "pos" in selected:
            from .pos import Pos

            self.pos = Pos(
                session.instruction or "",
                {k: jpeg(v, s.jpeg_quality) for k, v in initial.items()},
                self.log,
                visual=self.visual is not None,
                adaptive=s.pos_adaptive and not self.minimal,
            )
            ep.tools = self.pos.tools(ep.tools)
            self.guides.append(self.pos.prompt())
            if session.host.snap.pictures_behind:
                for entry in self.pos.evidence.values():
                    if entry["type"] == "image":
                        entry.update(current_eligible=False, timing="lagged initial frame")
                        entry["capture_source"]["current_at_delivery"] = False
        self.adaptive = None
        if self.minimal:
            if "minimal_native" not in selected and session.info.get("task_name") == "general_pickup":
                system = ep.conv.messages[0]
                system["content"] = pickup_prompt(system["content"])
            self.guides.append(MINIMAL_GUIDE)
        if "adaptive" in selected:
            from .adaptive import Adaptive, guide

            if self.pos and not s.pos_adaptive:
                raise ValueError("research=adaptive requires pos_adaptive=true")
            from .continuation import Continuation, continuation_guide

            self.adaptive = Adaptive(self)
            self.continuation = Continuation(self.adaptive)
            self.guides.extend([guide(selected), continuation_guide(selected)])
            if self.gaph:
                from .gaph import TASK_GUIDE
                self.gaph.held_pose = self.adaptive.held_pose
                self.guides.append(TASK_GUIDE)
        self.maintenance = Maintenance(ep, self.pos, minimal=self.minimal)
        self.awaiting_answer = False
        self.execution = ExecutionFeedback() if self.maintenance.adaptive else None
        self.log(dict(kind="research_initialized", modules=sorted(selected), motion=s.motion))

    def before_request(self, messages):
        # Only carry a hint to the next decision. A later cell in this same reply
        # may already have moved, replaced the measurement, or used the tool.
        if self.adaptive:
            self.continuation.before_request(self.ep.conv.messages)
        hints = []
        if self.gaph and not self.adaptive and not self.minimal:
            for thing in list(self.measured.values())[-3:]:
                if self.gaph.is_current(thing):
                    hint = self.gaph.hint(thing)
                    if hint:
                        hints.append(hint)
                        self.log(dict(kind="gaph_hint", instance_id=thing.id, step=thing.step, hint=hint))
            self.gaph_stats["hints"] += len(hints)
            self.measured.clear()
        if not (self.pos or self.adaptive):
            if hints:
                messages.append({"role": "user", "content": "\n".join(hints)})
            return

        self.awaiting_answer = True
        if self.pos:
            state, intervention = self._pos_state(hints)
        else:
            # Adaptive ablation without a progress tracker, reviewer or completion gate.
            intervention = self.continuation.decision([], budget_low=True)
            self._record_route(intervention, self.ep.turns, reviewed=False)
            state = {"adaptive": intervention}

        if self.maintenance.limit:
            state["requests_left_including_this_reply_and_reviews"] = self.maintenance.limit - self.maintenance.attempts
        if self.adaptive:
            state["reply_budget"] = _reply_budget(state, self.ep.s.max_turns - self.ep.turns)
        context = ("POS_CONTEXT\n" if self.pos else "ADAPTIVE_CONTEXT\n") + _json(state)
        if self.pos:
            context += "\n" + self.pos.runtime_context()
        if intervention and (line := action_line(intervention, gaph=self.gaph)):
            context += "\nNEXT ACTION\n" + line
        messages.append({"role": "user", "content": context})
        self.log(dict(kind="research_context", turn=self.ep.turns + 1, context=context))

    def _record_route(self, intervention, sequence, reviewed):
        self.adaptive.routes[intervention["next"]["mode"]] += 1
        self.log(dict(kind="adaptive_route", sequence=sequence, reviewed=reviewed, **intervention))

    def _pos_state(self, hints):
        signal, checks = None, []
        if self.execution:
            signal = self.execution.pending_repeat or self.execution.signal
            if self.execution.releases:
                visible = {part["_picture"] for msg in self.ep.conv.messages
                           if isinstance(msg.get("content"), list) for part in msg["content"]
                           if "_picture" in part}
                checks = self.execution.release_checks(self.pos, visible)
        intervention = None
        if self.adaptive:
            self.measured.clear()
            revision = self.pos.revision
            low = not self.maintenance.available(5) or not self.maintenance._review_room("recovery")
            intervention = self.continuation.decision(checks, low)
        reviewed = self.maintenance.run(
            signal=signal, hints=hints, checks=checks, intervention=intervention,
        )
        if self.adaptive:
            if reviewed:
                self.adaptive.review(revision)
                intervention = self.continuation.decision(checks, low)
                self.pos.bind_review(intervention)
            self.pos.pending_check.observe(self.pos, intervention)
            self._record_route(intervention, self.pos.sequence, reviewed)
        # Replace the current view instead of accumulating full belief snapshots in history.
        state = self.pos.executor_state(intervention=intervention)
        if intervention:
            state["adaptive"] = intervention
        if signal:
            state["execution_feedback"] = signal
            if self.gaph and not self.adaptive and signal.get("outcome") == "empty_grasp":
                state["grip_check"] = (
                    "After a fresh measurement o, check robot.agp(o).grip_section() at the proposed "
                    "contact. A mask slice cannot confirm identity, depth or a secure grasp."
                )
        if checks:
            state["release_check"] = checks
            self.log(dict(kind="release_check", sequence=self.pos.sequence, checks=checks))
        if hints:
            state["grasp_guidance"] = hints
        return state, intervention

    def dispatch(self, name, args, kwargs):
        session = self.ep.session
        if session.over:
            raise Stop(session.over_text())
        if "no_agp" in self.selected and name in ("gaph_agp", "gaph_check"):
            raise CallFailed("RobotError", "AGP is disabled for this comparison")
        if self.gaph and name == "gaph_check":
            value = self.gaph.dispatch(name, args, kwargs)
            if self.adaptive:
                self.adaptive.workspace_used(args[0])
            return value
        hook = None
        before = session.step
        first = len(self.ep.turn_pictures)
        value = None
        record = dict(name=name, kwargs=_arguments(name, args, kwargs), summary={}, error=None)
        try:
            if self.gaph and self.gaph.map and name in MOTIONS:
                geo = self.gaph.map
                geo.begin()
                session.host.driver.trace_step = geo.sample
            if self.adaptive and name in MOTIONS:
                params = _parameters(name, args, kwargs)
                self.adaptive.guard.before(name, params)
                self.continuation.before_motion(name, params)
                if self.adaptive.grasp_review:
                    self.adaptive.grasp_review.before(name, params, self.adaptive.focus, self.adaptive.choice)
                    if name in ("goto", "both"):
                        from .gaph.planning import native_plan_hook
                        hook = native_plan_hook(self.gaph, name, params, self.adaptive.grasp_review.pending)
                        session.host.driver.trace_plan = hook
            if name == "wrist_view_pose" and (self.minimal or self.adaptive):
                if self.minimal:
                    value = self.gaph.dispatch("gaph_view_pose", args, kwargs)
                else:
                    try:
                        value = self.adaptive.wrist_pose(*args)
                    except (TypeError, ValueError) as exc:
                        raise CallFailed("ValueError", str(exc)) from None
                record["summary"] = dict(value)
                return value
            if self.adaptive and name.startswith("adaptive_"):
                try:
                    value = self.continuation.dispatch(name, args, kwargs)
                except (ValueError, TypeError) as exc:
                    raise CallFailed("ValueError", str(exc)) from None
                record["summary"] = {k: value[k] for k in ("instance_id", "version", "status", "current", "operation")
                                     if k in value}
                return value
            if self.gaph and name.startswith("gaph_"):
                value = self.gaph.dispatch(name, args, kwargs)
                if self.adaptive and self.adaptive.grasp_review:
                    if name == "gaph_grasps":
                        self.adaptive.grasp_review.searched(value)
                    elif name == "gaph_query":
                        self.adaptive.grasp_review.remember(value)
                    elif name == "gaph_fast":
                        self.adaptive.grasp_review.fast(record["kwargs"].get("instance_id"), value)
                record["summary"] = self._gaph_summary(name, record["kwargs"].get("instance_id"), value)
                return value
            if self.visual:
                value = self.visual.dispatch(name, args, kwargs)
            else:
                value = session.dispatch(name, args, kwargs)
            if self.gaph and isinstance(value, Thing):
                self.gaph.measured(value)
                if value.found and not self.minimal:
                    self.measured[str(value.id)] = value
                else:
                    self.measured.pop(str(value.id), None)
            if hook and hook.result:
                for move in (value, getattr(value, "left", None), getattr(value, "right", None)):
                    if isinstance(move, Move):
                        move.path_review = hook.result
                        if hook.result["status"] != "estimated":
                            move.notes.append(f'GAPH path review: {hook.result["reason"]}. Inspect move.path_review.')
            record["summary"] = _summary(value, arrival=bool(self.adaptive))
            if isinstance(value, Thing) and (self.pos or self.adaptive):
                record["summary"]["current_at_measurement"] = current_measurement(value, session.host.snap)
                if self.adaptive:
                    value = self._measurement_advice(value, record["summary"]["current_at_measurement"])
            return value
        except CallFailed as exc:
            # A native cell stop can still carry a partial result for either arm.
            if (self.pos or self.adaptive) and getattr(exc, "result", None) is not None:
                record["summary"] = _summary(exc.result, arrival=bool(self.adaptive))
            if hasattr(exc, "execution_check"):
                record["summary"]["execution_check"] = exc.execution_check
            record["error"] = f"{exc.kind}: {exc.text}"[:1000]
            raise
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            if self.gaph and self.gaph.map and name in MOTIONS:
                session.host.driver.trace_step = session.host.driver.trace_plan = None
            self._commit_call(record, value, kwargs, before, first)

    def _gaph_summary(self, name, instance_id, value):
        self.measured.pop(str(instance_id), None)
        if name in ("gaph_scene", "gaph_path", "gaph_grasps"):
            return {k:value[k] for k in ("status","step","reason","revision","instance_id") if k in value}
        if name == "gaph_view_pose":
            return dict(value)
        if name == "gaph_query":
            from .adaptive_guidance import geometry_summary

            self.gaph_stats["task_queries"] += 1
            return geometry_summary(value)
        if name == "gaph_agp":
            self.gaph_stats["agp_opened"] += 1
            return {"snapshot_id": value["snapshot_id"], "cameras": list(value["frames"])}
        if name == "gaph_fast":
            self.gaph_stats["fast_calls"] += 1
            self.gaph_stats["fast_plans"] += int(value is not None)
        return {"suggestion": value, "checked": False}

    def _measurement_advice(self, value, current):
        advice = self.adaptive.measured(value, current)
        self.continuation.measured(value, advice)
        # Keep advisory copies out of Scene and its identity/freshness checks.
        notes = list(value.notes)
        op = advice.get("operation") or {}
        if (advice.get("current") and op.get("waypoint")
                and op.get("plan_source") == "ranked" and op.get("instance_id") == value.id):
            notes.append(approach_note(op, advice.get("geometry")))
        return replace(value, guidance=advice, notes=notes)

    def _commit_call(self, record, value, kwargs, before, first):
        """Record the actual step delta and pictures even when dispatch raised a cell stop."""
        session, name = self.ep.session, record["name"]
        delta = session.step - before if before is not None and session.step is not None else None
        record["stateful"] = (
            bool(delta) if delta is not None else name in MOTIONS and not kwargs.get("dry_run")
        )
        record["summary"]["steps_used"] = delta
        pictures = self.ep.turn_pictures[first:]
        if pictures:
            raw = (
                name == "look" and not session.host.snap.pictures_behind
                and not any(kwargs.get(k) for k in ("grid", "marks", "masks", "tile", "zoom", "crop"))
            )
            cameras = getattr(value, "cams", ()) if self.adaptive and not self.visual else ()
            self.picture_sources.update(picture_sources(pictures, len(self.records), raw=raw, cameras=cameras))
        self.records.append(record)
        if self.adaptive:
            if self.adaptive.grasp_review:
                self.adaptive.grasp_review.after(record, session.step, value)
            self.adaptive.recorded(record, session.step)
            self.continuation.after(record, pictures, self.picture_sources)
            if isinstance(value, Move) and record["stateful"]:
                arrival = self.adaptive.guard.context().get(value.arm) or {}
                leg = arrival.get("plan_check")
                if arrival.get("step") == session.step and leg:
                    value.notes.append(f"Thing#{leg['instance_id']} {leg['stage']} {leg['status']}. {leg['advice']}")
            if isinstance(value, Grip) and record["stateful"]:
                check = self.adaptive._recovery_check(value.arm)
                if check and check["reason"] in ("identity_lost", "target_mismatch", "empty_grasp"):
                    value.notes.append(f"{check['reason']}: inspect robot.check_recovery({value.arm!r}) "
                                       "before continuing. This check does not move the hand.")

        if self.gaph and self.gaph.map and name in MOTIONS:
            held = self.adaptive.held_pose.view() if self.adaptive and self.adaptive.held_pose else {}
            self.gaph.map.advance(record, held, self.adaptive.loaded if self.adaptive else {})

    def answer(self, name, args):
        """Return None to keep the native finish or unknown-tool handling."""
        if self.awaiting_answer:
            self.awaiting_answer = False
            if self.execution:
                self.execution.answered()
            if self.adaptive:
                self.continuation.delivered()
                self.adaptive.delivered()
        if name == "finish":
            if self.pos:
                try:
                    immediate = self.pos.request_finish(args)
                except ValueError as exc:
                    return str(exc)
                if not immediate:
                    if self.pos.adaptive and not self.pos.has_current_image():
                        self.pos.cancel_finish("Show a current raw camera view with robot.look() after motion.")
                    elif not self.maintenance.run(final=True):
                        self.pos.cancel_finish()
                    if not self.pos.approved:
                        return "Completion unconfirmed. Continue from current evidence. " + _json(
                            self.pos.last_completion
                        )
            return None
        if name != "python" and not (self.visual and name in self.visual.native_names):
            return None
        if name == "python" and (not isinstance(args.get("code"), str) or not args["code"].strip()):
            return "python needs nonempty code."
        self.records.clear()
        self.picture_sources.clear()
        self.cell_error = None
        first = len(self.ep.turn_pictures)
        if self.visual:
            self.visual.before_tool(name, args)
        if self.adaptive and name == "Visual_Grounding_Tool":
            self.adaptive.cancel_candidate()
        if self.pos and name == "python":
            self.pos.begin_cell(args.get("step"))
        if name == "python":
            text = self.ep._cell(args["code"])
            output = {"stdout": text, "error": self.cell_error}
        else:
            try:
                output = self.visual.invoke(name, args)
            except (ValueError, TypeError, KeyError, CallFailed) as exc:
                self.cell_error = str(exc)[:1000]
                output = {"error": self.cell_error}
            text = _json(output)
        packet = self.visual.after_tool(output) if self.visual else {}
        if packet:
            extra = {k: v for k, v in packet.items() if k not in output}
            if extra:
                text += "\nOPENVL\n" + _json(extra)
        if self.pos:
            delivered = delivered_images(
                self.ep.turn_pictures[first:], self.picture_sources, self.visual, packet.get("images", [])
            )
            start = len(self.pos.records)
            progress = self.pos.after_cell(
                _clip(text),
                self.records,
                images=delivered,
                error=self.cell_error,
                visual=packet,
                tool_name=name,
            )
            if self.adaptive:
                self.adaptive.after_cell(self.records, self.cell_error)
            if self.execution:
                signal = self.execution.observe(self.pos, self.pos.records[start:], len(delivered), name, args)
                if signal:
                    self.log(dict(kind="execution_pattern", sequence=self.pos.sequence, **signal))
            text = _clip(text) + "\n" + progress
        elif self.adaptive:
            latest = max((i for i, r in enumerate(self.records) if r["stateful"]), default=-1)
            for index, pic in enumerate(self.ep.turn_pictures[first:]):
                source = self.picture_sources.get(pic.number, {})
                if source.get("current_at_delivery") and source["call"] > latest:
                    self.adaptive.raw_view = True
        self.log(
            dict(
                kind="research_tool",
                turn=self.ep.turns,
                name=name,
                error=self.cell_error,
                images=len(self.ep.turn_pictures) - first,
                packet=packet,
            )
        )
        return _clip(text)

    def report(self):
        result = dict(modules=sorted(self.selected), **self.maintenance.report())
        if self.gaph:
            result["gaph"] = dict(self.gaph_stats)
        if self.visual:
            result["openvl"] = self.visual.summary()
        if self.execution:
            result["execution_patterns"] = dict(self.execution.counts)
        if self.pos:
            result["pos"] = dict(
                revision=self.pos.revision,
                sequence=self.pos.sequence,
                motion_epoch=self.pos.motion_epoch,
                status=self.pos.last_status,
                completion=self.pos.last_completion,
            )
        if self.adaptive:
            result["adaptive"] = self.adaptive.report()
            result["adaptive"]["execution_gate"] = self.continuation.gate.report()
        return {"research": result}
