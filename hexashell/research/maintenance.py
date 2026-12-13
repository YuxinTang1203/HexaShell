"""Budgeted PoS inference through the episode's existing model connection.

Adapted from PyRUA-Lean's openai_runtime. The state reviewer never receives
the executor's tools. Only validated belief updates enter the next decision.
"""

from __future__ import annotations

import base64
import json
import math
import re
import time

from ..runtime.llm import GatewayError


def state_report(reply):
    """Read a single structured submission or a plain JSON object, never run it."""
    try:
        if reply.calls:
            if len(reply.calls) != 1:
                return None
            fn = reply.calls[0]["function"]
            if fn["name"] != "submit_harness_state":
                return None
            raw = fn["arguments"]
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                # Some endpoints omit only the final envelope brace.
                head = re.match(r'\s*\{\s*"payload"\s*:\s*', raw)
                if not head:
                    return None
                value, end = json.JSONDecoder().raw_decode(raw, head.end())
                if raw[end:].strip():
                    return None
                data = {"payload": value}
            if not isinstance(data, dict) or set(data) != {"payload"}:
                return None
            data = data["payload"]
            # Some compatible gateways serialize the nested object twice.
            # Never execute a second tool or infer missing fields. The full
            # schema, evidence and Sentinel checks still run on this object.
            if isinstance(data, str):
                data = json.loads(data)
        else:
            data = json.loads(reply.text)
            if isinstance(data, dict) and set(data) == {"payload"}:
                data = data["payload"]
        return data if isinstance(data, dict) else None
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def messages_for(prompt, payload, images):
    named = list(images.items()) if isinstance(images, dict) else list(images)
    content = [
        {
            "type": "text",
            "text": json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
            + "\nAttached image labels in order: "
            + json.dumps([label for label, _ in named]),
        }
    ]
    for _, data in named:
        mime = "png" if data.startswith(b"\x89PNG") else "jpeg"
        url = f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {
            "role": "system",
            "content": prompt + "\nSubmit exactly one submit_harness_state call. "
            "Return the JSON object under payload. This is a review of public evidence. "
            "Keep it concise. Cite eligible_current_evidence for current physical claims. "
            "After motion, mark unsupported old states and relations uncertain. "
            "Keep unresolved obligations and distinguish previews from executed actions.",
        },
        {"role": "user", "content": content},
    ]


class Maintenance:
    def __init__(self, episode, pos):
        self.ep = episode
        self.pos = pos
        self.log = episode.rec.event
        s = episode.s
        self.limit = s.research_max_requests
        self.attempts = self.calls = self.rounds = 0
        self.usage = dict.fromkeys(episode.tokens, 0)
        self.reserve = 0
        self.spent = 0.0
        if not (
            0 <= s.pos_budget_fraction <= 1
            and math.isfinite(s.pos_stage_s)
            and s.pos_stage_s >= 0
            and self.limit >= 0
        ):
            raise ValueError("Invalid PoS budget fraction, stage duration or research request limit")
        self.budget = 0.0 if s.script else s.budget_s * s.pos_budget_fraction
        # Permit an initial pair and a reserved final review even on short episodes.
        self.stage = min(s.request_timeout_s, s.pos_stage_s or min(120.0, self.budget / 6))
        self.stage_limit = s.pos_stage_s or s.request_timeout_s
        if pos and self.budget and (self.stage <= 0 or self.stage * 2 > self.budget):
            raise ValueError("PoS needs room for both a belief and a Sentinel call")
        episode.gateway.before_attempt = self.admit

    def admit(self):
        if self.limit and self.attempts + self.reserve >= self.limit:
            raise GatewayError("Research request limit reached", "request_limit")
        self.attempts += 1

    def available(self, count):
        return not self.limit or self.limit - self.attempts >= count

    def run(self, *, final=False):
        if not self.pos or not self.budget:
            return False
        ep = self.ep
        start = time.monotonic()
        remaining = max(0.0, min(ep.deadline - start, ep.s.budget_s - ep._agent_seconds()))
        plan = self.pos.maintenance_plan(
            spent=self.spent,
            remaining=remaining,
            total=ep.s.budget_s,
            auxiliary=self.budget,
            round_limit=3 * self.stage,
            minimum=2 * self.stage,
        )
        planner = 0 if final else 1
        allowance = min(plan["allowance_s"], self.budget - self.spent, remaining - planner * self.stage)
        due = plan["due"] and allowance >= (2 if final else 2 * self.stage) and self.available(2 + planner)
        self.log(dict(kind="pos_schedule", final=final, admitted=due, **plan))
        if not due:
            return False
        self.until = start + allowance
        self.planner = planner
        try:
            self.pos.before_request(self._ask)
            self.rounds += 1
            return True
        finally:
            self.spent += time.monotonic() - start
            self.log(dict(kind="pos_budget", spent_s=self.spent, calls=self.calls, allowance_s=allowance))

    def _timeout(self, role, remaining):
        # A full belief or repair is usually longer than a review. In auto
        # mode share the admitted round, preserving at least 1/3 for review.
        # The explicit stage cap and the original total allowance still apply.
        if role == "pos_sentinel":
            return min(self.stage_limit, remaining)
        return min(self.stage_limit, remaining * 2 / 3)

    def _ask(self, *, role, prompt, payload, images=()):
        follow = {"pos_belief": 1, "pos_repair": 1, "pos_sentinel": 0}[role]
        ep = self.ep
        now = time.monotonic()
        timeout = self._timeout(role, self.until - now)
        if ep.session.over or timeout <= 1 or not self.available(1 + follow + self.planner):
            self.log(dict(kind="pos_skipped", role=role, reason="stage_budget_or_stop"))
            return None
        tool = {
            "type": "function",
            "function": {
                "name": "submit_harness_state",
                "description": "Submit the requested state JSON.",
                "parameters": {
                    "type": "object",
                    "properties": {"payload": self.pos.response_schema(role)},
                    "required": ["payload"],
                    "additionalProperties": False,
                },
            },
        }
        messages = messages_for(prompt, payload, images)
        self.reserve = follow + self.planner
        self.calls += 1
        try:
            reply = ep.gateway.ask(messages, [tool], deadline=now + timeout, stop=lambda: ep.session.over)
        except GatewayError as exc:
            self.log(dict(kind="pos_gateway_error", role=role, reason=exc.kind, timeout_s=timeout))
            return None
        finally:
            self.reserve = 0
        for key in self.usage:
            self.usage[key] += reply.usage.get(key, 0)
            ep.tokens[key] += reply.usage.get(key, 0)
        data = state_report(reply)
        self.log(
            dict(
                kind="pos_response",
                role=role,
                usage=reply.usage,
                seconds=reply.seconds,
                timeout_s=timeout,
                finish_reason=reply.finish_reason,
                valid_envelope=data is not None,
                report=data,
            )
        )
        return data if data is not None else {"invalid_state_report": "malformed state submission"}

    def report(self):
        return dict(
            http_attempts=self.attempts,
            maintenance_calls=self.calls,
            maintenance_tokens=self.usage,
            maintenance_seconds=round(self.spent, 3),
            maintenance_rounds=self.rounds,
        )
