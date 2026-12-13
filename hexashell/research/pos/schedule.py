# Copyright 2026 PyRUA-Lean Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted for the HexaShell native episode and robot feedback protocol.


class EventSchedule:
    """Paced spending with stale-state borrowing and one final chain reserved.

    A reserve is an admission bound, not a second auxiliary budget. The runtime
    retains the total cap. A pending completion review may share the remaining
    time between its stages without reserving another main-policy request.
    """

    def __init__(self):
        self.attempted = False
        self.last_sequence = -1
        self.last_epoch = -1
        self.last_gap = None
        self.manipulation_started = False
        self.last_elapsed = 0.0
        self.decision_elapsed = 0.0

    def decide(
        self,
        *,
        sequence,
        epoch,
        gap,
        important,
        error,
        finish,
        remaining,
        total,
        spent,
        auxiliary,
        round_limit,
        minimum,
    ):
        elapsed = max(0.0, total - remaining)
        self.decision_elapsed = elapsed
        age = max(0.0, elapsed - self.last_elapsed)
        cells = sequence - self.last_sequence
        late = remaining <= min(1200.0, total * 2 / 9) or finish
        # Protect one complete belief+Sentinel chain, not two static thirds.
        reserve = 0.0 if late else min(minimum, auxiliary / 3)
        hard_available = max(0.0, auxiliary - spent - reserve)
        release_window = max(1.0, total - min(1200.0, total * 2 / 9))
        initial = min(minimum, auxiliary / 3)
        ceiling = (
            auxiliary
            if late
            else min(
                auxiliary - reserve,
                initial + max(0.0, auxiliary - reserve - initial) * min(1.0, elapsed / release_window),
            )
        )
        credit = max(0.0, ceiling - spent)
        stale = self.attempted and (age >= 600.0 or cells >= 8)
        urgent = bool(error or important or gap != self.last_gap)
        # Coalesce adjacent errors; tool feedback remains immediately visible.
        cooled = age >= 180.0 and cells >= 2
        trigger = (
            "completion_request"
            if finish
            else "initial"
            if not self.attempted
            else "stale_state_checkpoint"
            if stale
            else "execution_error"
            if error and cooled
            else "grasp_or_release"
            if important and cooled
            else "subgoal_change"
            if gap != self.last_gap and cooled
            else "motion_checkpoint"
            if epoch != self.last_epoch and cells >= 4 and age >= 300
            else "observation_checkpoint"
            if cells >= 4 and age >= 300
            else None
        )
        debt_needed = max(0.0, minimum - credit)
        borrowing_limit = minimum if stale else minimum / 4
        borrow = bool(
            trigger
            and (
                not self.attempted
                or finish
                or ((stale or urgent and cooled) and spent <= ceiling and debt_needed <= borrowing_limit)
            )
        )
        authorized_credit = max(credit, minimum) if borrow else credit
        allowance = max(
            0.0,
            min(hard_available, round_limit, remaining, max(minimum, min(1.5 * minimum, authorized_credit))),
        )
        due = bool(
            trigger and (allowance > 0 if finish else allowance >= minimum and (credit >= minimum or borrow))
        )
        reason = (
            "event_due"
            if due
            else "coalesced_observation"
            if not trigger
            else "auxiliary_or_final_chain_reserve"
            if hard_available < minimum
            else "paced_spending"
        )
        return {
            "due": due,
            "trigger": trigger,
            "reserve_s": reserve,
            "allowance_s": allowance,
            "phase": "late" if late else "operation" if self.manipulation_started else "initial_observation",
            "reason": reason,
            "age_s": age,
            "cells_since_attempt": cells,
            "spending_ceiling_s": ceiling,
            "borrowing_s": max(0.0, minimum - credit) if due and borrow else 0.0,
            "auxiliary_remaining_s": max(0.0, auxiliary - spent),
        }

    def attempted_at(self, sequence, epoch, gap):
        self.attempted = True
        self.last_sequence = sequence
        self.last_epoch = epoch
        self.last_gap = gap
        self.last_elapsed = self.decision_elapsed


class FreshnessSchedule(EventSchedule):
    def decide(self, **kw):
        normal = super().decide(**kw)
        if (
            not normal["due"]
            and self.attempted
            and normal["trigger"] == "stale_state_checkpoint"
            and normal["reserve_s"] > 0
            and normal["reason"] == "auxiliary_or_final_chain_reserve"
            and normal["auxiliary_remaining_s"] >= kw["minimum"]
            and kw["remaining"] >= kw["minimum"]
        ):
            # Reuse the original final-chain admission calculation. This does
            # not set the harness finish flag or relax its independent audit.
            fallback = super().decide(**{**kw, "finish": True})
            if fallback["due"]:
                fallback.update(
                    trigger="stale_state_reserved_chain", reason="reserved_chain_released_for_stale_state"
                )
                return fallback
        return normal
