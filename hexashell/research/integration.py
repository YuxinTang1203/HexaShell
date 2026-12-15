"""Per-episode adapters for HexaShell's RoboDojo session, model and sandbox."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

from ..kernel.host import CallFailed, Stop, brief
from ..robot.host import MOTIONS
from ..robot.results import Both, Grip, Move, Thing
from ..runtime.episode import _clip
from ..vision.overlay import jpeg
from ..xpl.session import RoboDojoSession
from .execution import ExecutionFeedback
from .maintenance import Maintenance
from .native_action import action_line, approach_note


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _parameters(name, args, kwargs):
    positional = {
        "goto": ("arm", "xyz"),
        "gripper": ("arm", "opening"),
        "home": ("arm",),
        "both": ("left", "right"),
        "wait": ("n",),
        "gaph_fast": ("instance_id",),
        "gaph_query": ("instance_id",),
        "gaph_view_pose": ("instance_id",),
        "wrist_view_pose": ("instance_id",),
        "adaptive_memory": ("instance_id",),
        "adaptive_status": ("arm",),
        "adaptive_confirm": ("arm",),
        "adaptive_held_pose": ("arm",),
        "adaptive_carry": ("arm",),
        "adaptive_approach": ("instance_id",),
        "adaptive_operation": ("arm",),
        "adaptive_recovery_check": ("arm",),
        "adaptive_focus": ("instance_id",),
        "gaph_agp": ("instance_id",),
        "measure": ("target",),
        "openvl_remeasure": ("instance_id",),
        "openvl_locate_candidate": ("binding_id", "candidate_number"),
        "look": ("cams",),
        "find": ("cam", "text"),
    }
    return {**dict(zip(positional.get(name, ()), args)), **kwargs}


def _arguments(name, args, kwargs):
    data = _parameters(name, args, kwargs)
    return {
        k: v
        if isinstance(v, (int, float, bool))
        or (isinstance(v, str) and len(v) < 200)
        or (isinstance(v, (tuple, list)) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v))
        else brief((v,), {})
        for k, v in data.items()
        if v is not None
    }


def _summary(value, *, arrival=False):
    """Public return fields only. In particular a planned path has no executed steps."""
    if isinstance(value, Both):
        return {arm: _summary(getattr(value, arm), arrival=arrival) for arm in ("left", "right")}
    fields = (
        "arm",
        "reached",
        "blocked",
        "dropped",
        "lag_mm",
        "err_mm",
        "err_deg",
        "at",
        "angles",
        "holding",
        "opening",
        "goal",
        "width_m",
        "refused",
        "dry_run",
        "alternatives",
        "found",
        "id",
        "center_xyz",
        "top",
        "grip_yaw",
        "step",
        "notes",
    )
    if isinstance(value, Thing):
        fields += ("label", "size", "on", "on_z", "warning", "why_missing", "views", "seq")
    if arrival and isinstance(value, Move):
        fields += ("target", "target_angles")
        if getattr(value, "alternative_preview", None):
            fields += ("alternative_preview",)
    if isinstance(value, Move) and value.release_report:
        fields += ("release_report",)
    return {k: getattr(value, k) for k in fields if hasattr(value, k)}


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
        if self.pos:
            self.awaiting_answer = True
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
                self.adaptive.routes[intervention["next"]["mode"]] += 1
                self.log(dict(kind="adaptive_route", sequence=self.pos.sequence, reviewed=reviewed, **intervention))
            # Replace the current view instead of accumulating full belief snapshots in history.
            state = self.pos.executor_state()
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
            if self.maintenance.limit:
                state["requests_left_including_this_reply_and_reviews"] = (
                    self.maintenance.limit - self.maintenance.attempts
                )
            context = "POS_CONTEXT\n" + _json(state) + "\n" + self.pos.runtime_context()
            if intervention and (line := action_line(intervention, gaph=self.gaph)):
                context += "\nNEXT ACTION\n" + line
            messages.append({"role": "user", "content": context})
            self.log(dict(kind="research_context", turn=self.ep.turns + 1, context=context))
        elif self.adaptive:
            # No progress tracker, step schema, state reviewer or completion gate.
            # Preserve the same geometry, visual and driver evidence for the executor.
            self.awaiting_answer = True
            intervention = self.continuation.decision([], budget_low=True)
            self.adaptive.routes[intervention["next"]["mode"]] += 1
            self.log(dict(kind="adaptive_route", sequence=self.ep.turns, reviewed=False, **intervention))
            state = dict(adaptive=intervention)
            if self.maintenance.limit:
                state["requests_left_including_this_reply_and_reviews"] = self.maintenance.limit - self.maintenance.attempts
            context = "ADAPTIVE_CONTEXT\n" + _json(state)
            if intervention and (line := action_line(intervention, gaph=self.gaph)):
                context += "\nNEXT ACTION\n" + line
            messages.append({"role": "user", "content": context})
            self.log(dict(kind="research_context", turn=self.ep.turns + 1, context=context))
        elif hints:
            messages.append({"role": "user", "content": "\n".join(hints)})

    def dispatch(self, name, args, kwargs):
        session = self.ep.session
        if session.over:
            raise Stop(session.over_text())
        if self.gaph and name == "gaph_check":
            value = self.gaph.dispatch(name, args, kwargs)
            if self.adaptive:
                self.adaptive.workspace_used(args[0])
            return value
        before = session.step
        first = len(self.ep.turn_pictures)
        value = None
        record = dict(name=name, kwargs=_arguments(name, args, kwargs), summary={}, error=None)
        try:
            if self.adaptive and name in MOTIONS:
                params = _parameters(name, args, kwargs)
                self.adaptive.guard.before(name, params)
                self.continuation.before_motion(name, params)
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
                self.measured.pop(str(record["kwargs"].get("instance_id")), None)
                if name == "gaph_view_pose":
                    record["summary"] = dict(value)
                    return value
                if name == "gaph_query":
                    from .adaptive import geometry_summary

                    self.gaph_stats["task_queries"] += 1
                    record["summary"] = geometry_summary(value)
                    return value
                if name == "gaph_fast":
                    self.gaph_stats["fast_calls"] += 1
                    self.gaph_stats["fast_plans"] += int(value is not None)
                elif name == "gaph_agp":
                    self.gaph_stats["agp_opened"] += 1
                record["summary"] = (
                    {"snapshot_id": value["snapshot_id"], "cameras": list(value["frames"])}
                    if name == "gaph_agp"
                    else {"suggestion": value, "checked": False}
                )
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
            record["summary"] = _summary(value, arrival=bool(self.adaptive))
            if isinstance(value, Thing) and (self.pos or self.adaptive):
                snap = session.host.snap
                record["summary"]["current_at_measurement"] = bool(
                    value.found and not snap.pictures_behind and value.seq == snap.seq and value.step == snap.step
                    and all(mask.seq == snap.seq for mask in value.masks.values())
                )
                if self.adaptive:
                    advice = self.adaptive.measured(value, record["summary"]["current_at_measurement"])
                    self.continuation.measured(value, advice)
                    # Keep advisory copies out of Scene and its identity/freshness checks.
                    notes = list(value.notes)
                    op = advice.get("operation") or {}
                    if (advice.get("current") and op.get("waypoint")
                            and op.get("plan_source") == "ranked" and op.get("instance_id") == value.id):
                        notes.append(approach_note(op))
                    value = replace(value, guidance=advice, notes=notes)
            return value
        except CallFailed as exc:
            if self.adaptive and getattr(exc, "result", None) is not None:
                record["summary"] = _summary(exc.result, arrival=True)
            if hasattr(exc, "execution_check"):
                record["summary"]["execution_check"] = exc.execution_check
            record["error"] = f"{exc.kind}: {exc.text}"[:1000]
            raise
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            # Actual step deltas distinguish a blocked partial motion from a rejected preview.
            delta = session.step - before if before is not None and session.step is not None else None
            record["stateful"] = (
                bool(delta) if delta is not None else name in MOTIONS and not kwargs.get("dry_run")
            )
            record["summary"]["steps_used"] = delta
            for index, pic in enumerate(self.ep.turn_pictures[first:]):
                raw = (
                    name == "look"
                    and not session.host.snap.pictures_behind
                    and not any(kwargs.get(k) for k in ("grid", "marks", "masks", "tile", "zoom", "crop"))
                )
                source = dict(call=len(self.records), current_at_delivery=raw)
                if self.adaptive and not self.visual and raw and index < len(getattr(value, "cams", ())):
                    source.update(camera=value.cams[index], current_camera_pixels=True)
                self.picture_sources[pic.number] = source
            self.records.append(record)
            if self.adaptive:
                self.adaptive.recorded(record, session.step)
                self.continuation.after(record, self.ep.turn_pictures[first:], self.picture_sources)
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
            delivered = []
            aliases = packet.get("images", [])
            for i, pic in enumerate(self.ep.turn_pictures[first:]):
                source = self.picture_sources.get(pic.number, {}).copy()
                if self.visual and i < len(aliases):
                    alias = aliases[i]
                    ctx = self.visual.frame_context(alias)
                    eligible = source.get("current_at_delivery", True)
                    source.update(ctx, image_id=alias)
                    if not eligible:
                        source["current_at_delivery"] = False
                    if not ctx.get("current_camera_pixels") or ctx.get("pictures_behind", 0):
                        source["current_at_delivery"] = False
                source["picture"] = pic.number
                delivered.append((pic.caption, pic.data, source))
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
