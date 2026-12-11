from app.matching.allocation import select_slots
from app.matching.models import PlatformCandidate, ScoredCandidate


def _scored(
    profile_id: str,
    final_score: float,
    conversion: float,
    exposure: float,
    admin: float,
    *,
    intent: float = 0.8,
    outcome: float = 0.7,
    expertise: float = 0.75,
    quality: float = 0.8,
    semantic_fit: float = 0.0,
    organic_score: float | None = None,
    constraint_violation: float = 0.0,
    retrieval_metadata: dict | None = None,
    grounded_evidence: bool = True,
) -> ScoredCandidate:
    return ScoredCandidate(
        candidate=PlatformCandidate(
            mentorProfileId=profile_id,
            mentorUserId=f"user-{profile_id}",
            name=profile_id,
            title="Relevant topic mentor" if grounded_evidence else "Unrelated mentor",
            expertise=["relevant topic"] if grounded_evidence else ["unrelated field"],
            retrievalMetadata=retrieval_metadata or {},
        ),
        intent_match_score=intent,
        outcome_match_score=outcome,
        persona_match_score=0.6,
        expertise_relevance_score=expertise,
        conversion_probability_score=conversion,
        admin_priority_score=admin,
        exposure_balancing_score=exposure,
        final_score=final_score,
        score_explanation={
            "organicScore": final_score if organic_score is None else organic_score,
            "constraintViolationScore": constraint_violation,
            "queryEvidence": {
                "primary": ["relevant topic"],
                "required": [],
                "supporting": [],
            },
            "moduleScores": {
                "quality_trust_score": quality,
                "expertise_depth_score": 0.7,
                "semantic_fit_score": semantic_fit,
            }
        },
    )


def _low_relevance_preview_candidate() -> ScoredCandidate:
    return ScoredCandidate(
        candidate=PlatformCandidate(
            mentorProfileId="preview",
            mentorUserId="user-preview",
            name="Preview Mentor",
            title="Relevant topic mentor",
            expertise=["relevant topic"],
        ),
        intent_match_score=0.0,
        outcome_match_score=0.0,
        persona_match_score=0.0,
        expertise_relevance_score=0.1,
        conversion_probability_score=0.2,
        admin_priority_score=0.0,
        exposure_balancing_score=0.6,
        final_score=0.08,
        score_explanation={
            "queryEvidence": {
                "primary": ["relevant topic"],
                "required": [],
                "supporting": [],
            }
        },
    )


def test_slot_selection_caps_at_three_and_assigns_slot_types():
    results = select_slots(
        [
            _scored("a", 0.86, 0.7, 0.4, 0.0),
            _scored("b", 0.80, 0.95, 0.3, 0.0),
            _scored("c", 0.78, 0.5, 0.9, 0.4),
            _scored("d", 0.76, 0.4, 0.2, 0.1),
        ]
    )

    selected = [item for item in results if item.selected]
    assert len(selected) == 3
    assert {item.slot_type for item in selected} == {
        "best_overall",
        "business_priority",
        "complementary",
    }
    assert all(item.score_explanation.get("slotReason") for item in selected)


def test_pending_category_preview_uses_lower_selection_floor(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EXPERT_EVIDENCE_GATED_MATCHING_ENABLED", "false")
    standard_results = select_slots([_low_relevance_preview_candidate()])
    preview_results = select_slots(
        [_low_relevance_preview_candidate()],
        selection_mode="pending_category_preview",
    )

    assert [item for item in standard_results if item.selected] == []
    selected = [item for item in preview_results if item.selected]
    assert len(selected) == 1
    assert selected[0].slot_type == "best_overall"
    assert selected[0].score_explanation["selectionMode"] == "pending_category_preview"


def test_open_discovery_uses_retrieval_confidence_when_vector_pool_exists():
    high_quality_zero_retrieval = _scored(
        "quality-only",
        0.92,
        0.8,
        0.6,
        0.0,
        intent=0.05,
        outcome=0.05,
        expertise=0.05,
        quality=0.98,
    )
    vector_relevant = _scored(
        "vector-match",
        0.48,
        0.3,
        0.2,
        0.0,
        intent=0.08,
        outcome=0.04,
        expertise=0.1,
        quality=0.55,
        semantic_fit=0.36,
        retrieval_metadata={"vectorSimilarity": 0.36, "score": 0.36},
    )

    results = select_slots(
        [high_quality_zero_retrieval, vector_relevant],
        selection_mode="open_discovery",
    )

    selected = [item for item in results if item.selected]
    assert [item.candidate.mentorProfileId for item in selected] == ["vector-match"]
    assert selected[0].score_explanation["selectionRequiredRetrievalConfidence"] is True
    assert selected[0].score_explanation["selectionRetrievalConfidenceScore"] == 0.36
    assert all(
        item.candidate.mentorProfileId != "quality-only"
        for item in selected
    )


def test_open_discovery_ranks_vector_relevant_candidates_before_quality_only_candidates():
    results = select_slots(
        [
            _scored(
                "quality-only",
                0.91,
                0.8,
                0.9,
                0.4,
                intent=0.08,
                outcome=0.05,
                expertise=0.07,
                quality=0.99,
            ),
            _scored(
                "strong-vector",
                0.55,
                0.4,
                0.2,
                0.0,
                intent=0.1,
                outcome=0.1,
                expertise=0.12,
                quality=0.58,
                semantic_fit=0.42,
                retrieval_metadata={"vectorSimilarity": 0.42, "score": 0.42},
            ),
            _scored(
                "acceptable-vector",
                0.45,
                0.3,
                0.4,
                0.0,
                intent=0.08,
                outcome=0.05,
                expertise=0.1,
                quality=0.52,
                semantic_fit=0.24,
                retrieval_metadata={"vectorSimilarity": 0.24, "score": 0.24},
            ),
        ],
        selection_mode="open_discovery",
    )

    selected_ids = [item.candidate.mentorProfileId for item in results if item.selected]
    assert selected_ids == ["strong-vector", "acceptable-vector"]
    assert "quality-only" not in selected_ids


def test_open_discovery_falls_back_to_plausibility_when_no_retrieval_signal_exists():
    results = select_slots(
        [
            _scored(
                "plausible-no-vector",
                0.36,
                0.2,
                0.5,
                0.0,
                intent=0.0,
                outcome=0.0,
                expertise=0.12,
                quality=0.5,
            )
        ],
        selection_mode="open_discovery",
    )

    selected = [item for item in results if item.selected]
    assert len(selected) == 1
    assert selected[0].candidate.mentorProfileId == "plausible-no-vector"
    assert selected[0].score_explanation["selectionRequiredRetrievalConfidence"] is False


def test_specific_relevance_does_not_allow_vector_only_candidate_through_relevance_gate():
    vector_only = _scored(
        "vector-only",
        0.82,
        0.8,
        0.7,
        0.0,
        intent=0.0,
        outcome=0.0,
        expertise=0.0,
        quality=0.95,
        semantic_fit=0.58,
        retrieval_metadata={
            "vectorSimilarity": 0.58,
            "score": 0.58,
            "relevanceBand": "vector_adjacent",
        },
        grounded_evidence=False,
    )

    results = select_slots([vector_only], selection_mode="specific_relevance")

    assert [item for item in results if item.selected] == []
    assert results[0].score_explanation["selectionRejectedReason"] == "below_evidence_gate"


def test_specific_relevance_uses_python_scores_instead_of_platform_relevance_bands():
    adjacent = _scored(
        "adjacent",
        0.72,
        0.7,
        0.7,
        0.0,
        intent=0.0,
        outcome=0.0,
        expertise=0.34,
        quality=0.9,
        semantic_fit=0.78,
        retrieval_metadata={
            "score": 0.33,
            "domainScore": 0.78,
            "relevanceBand": "domain_adjacent",
        },
    )

    results = select_slots([adjacent], selection_mode="specific_relevance")

    selected = [item for item in results if item.selected]
    assert [item.candidate.mentorProfileId for item in selected] == ["adjacent"]
    assert selected[0].score_explanation["selectionRelevanceScore"] == 0.34


def test_business_priority_cannot_override_specific_topical_relevance():
    relevant = _scored(
        "relevant",
        0.62,
        0.4,
        0.3,
        0.0,
        intent=0.2,
        outcome=0.2,
        expertise=0.5,
        quality=0.6,
    )
    boosted_off_topic = _scored(
        "boosted-off-topic",
        0.90,
        0.9,
        0.9,
        1.0,
        intent=0.0,
        outcome=0.0,
        expertise=0.05,
        quality=0.99,
        semantic_fit=0.5,
        retrieval_metadata={"vectorSimilarity": 0.5, "score": 0.5},
        grounded_evidence=False,
    )
    second_relevant = _scored(
        "second-relevant",
        0.58,
        0.3,
        0.4,
        0.0,
        intent=0.15,
        outcome=0.1,
        expertise=0.45,
        quality=0.8,
    )

    results = select_slots(
        [relevant, boosted_off_topic, second_relevant],
        selection_mode="specific_relevance",
    )

    selected_ids = [item.candidate.mentorProfileId for item in results if item.selected]
    assert "boosted-off-topic" not in selected_ids
    assert selected_ids == ["relevant", "second-relevant"]


def test_business_priority_can_win_second_slot_but_never_the_organic_first_slot():
    best_organic = _scored(
        "best-organic",
        0.72,
        0.5,
        0.4,
        0.0,
        organic_score=0.76,
    )
    boosted_relevant = _scored(
        "boosted-relevant",
        0.91,
        0.5,
        0.4,
        1.0,
        organic_score=0.61,
    )

    results = select_slots(
        [boosted_relevant, best_organic],
        selection_mode="specific_relevance",
    )

    selected = [item for item in results if item.selected]
    assert [item.candidate.mentorProfileId for item in selected] == [
        "best-organic",
        "boosted-relevant",
    ]
    assert [item.slot_type for item in selected] == ["best_overall", "business_priority"]


def test_explicit_constraint_violation_rejects_an_otherwise_strong_candidate():
    constrained = _scored(
        "constraint-violation",
        0.95,
        0.9,
        0.8,
        1.0,
        semantic_fit=0.9,
        constraint_violation=1.0,
    )

    results = select_slots([constrained], selection_mode="specific_relevance")

    assert [item for item in results if item.selected] == []
    assert (
        results[0].score_explanation["selectionRejectedReason"]
        == "explicit_constraint_violation"
    )
