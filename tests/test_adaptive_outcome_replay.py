from bench.replay_outcomes import trace


def effect(arm, outcome, identity):
    return dict(kind="object_effect", arm=arm, outcome=outcome, instance_id=identity)


def test_interleaved_loss_and_late_reappearance_never_fill_an_identity_gap():
    r = trace(
        [
            effect("right", "holding", 2),
            effect("left", "holding", 1),
            effect("right", "holding", None),
            effect("right", "release", 2),
            effect("left", "holding", 1),
            effect("left", "dropped", 1),
            effect("right", "holding", 3),
            dict(kind="adaptive_identity_revoked", arm="right"),
            effect("right", "release", 3),
            effect("right", "holding", None),
        ]
    )
    assert r["hold_starts"] == 4 and r["identified_at_start"] == 3
    assert r["repeated_hold_reports"] == 2 and r["same_id_on_repeat"] == 1
    assert r["closed_intervals"] == 2 and r["same_id_through_end"] == 1
    assert r["interrupted"] == r["unpaired_ends"] == r["open_at_end"] == 1


def test_same_frame_votes_and_plan_counts():
    base = dict(
        kind="adaptive_outcome", arm="right", action_step=5, step=8, outcome="holding"
    )
    contact = dict(kind="adaptive_plan_check", stage="contact", status="matched")
    result = trace(
        [
            dict(base, status="consistent", reason="boundary"),
            dict(base, status="inconsistent", reason="conflicting_motion_evidence"),
            dict(contact, follows_pregrasp=True),
            contact,
            dict(contact, status="missed"),
            dict(kind="pos_schedule", admitted=False, evidence_gate="already_reviewed"),
        ]
    )
    assert "holding_consistent" not in result
    assert result["holding_inconsistent"] == result["matched_arrival_pairs"] == 1
    assert result["plan_contact_matched"] == 2
    assert result["plan_contact_missed"] == result["review_already_reviewed"] == 1


def test_continuation_counters_separate_routes_permissions_and_observations():
    decision = dict(kind="adaptive_execution_gate", action="release", reason="identity_lost")
    counts = trace([
        dict(kind="object_observation"),  # Older run with no role
        dict(kind="object_observation", role="reference"),
        dict(kind="adaptive_route", held_pose={"right": dict(status="predicted"),
                                              "left": dict(status="unknown")}),
        dict(kind="adaptive_carry_preview", status="needs_observation"),
        dict(kind="adaptive_release_displacement", status="unverified"),
        dict(decision, event="refused"),
        dict(decision, event="confirmed"),
        dict(decision, event="confirmed", emergency=True),
        dict(decision, event="used", emergency=True),
    ])
    assert counts["role_reference"] == 1 and "role_observation" not in counts
    assert counts["routed_pose_predicted"] == counts["routed_pose_unknown"] == 1
    assert counts["carry_needs_observation"] == counts["displacement_unverified"] == 1
    assert counts["gate_refused"] == counts["refused_release"] == 1
    assert counts["refusal_reason_identity_lost"] == 1
    assert counts["gate_confirmed"] == 2
    assert counts["gate_used"] == counts["gate_emergency"] == 1
