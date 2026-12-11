from app.matching.allocation import select_slots
from app.matching.models import (
    PlatformCandidate,
    PlatformResourceCandidate,
    ScoredCandidate,
)
from app.matching.resource_scoring import score_resource_candidate, select_resource_slots


def _candidate(
    profile_id: str,
    *,
    name: str,
    expertise: list[str],
    industry: str = "",
    title: str | None = None,
    headline: str | None = None,
    about: str | None = None,
    admin_priority: float = 0.0,
    final_score: float = 0.5,
    relevance_score: float = 0.4,
    semantic_fit: float = 0.4,
    retrieval_metadata: dict | None = None,
    query_terms: list[str] | None = None,
    query_evidence: dict[str, list[str]] | None = None,
) -> ScoredCandidate:
    return ScoredCandidate(
        candidate=PlatformCandidate(
            mentorProfileId=profile_id,
            mentorUserId=f"user-{profile_id}",
            name=name,
            title=title,
            industry=industry,
            headline=headline,
            about=about,
            expertise=expertise,
            retrievalMetadata=retrieval_metadata or {},
        ),
        intent_match_score=relevance_score,
        outcome_match_score=0.0,
        persona_match_score=0.0,
        expertise_relevance_score=relevance_score,
        conversion_probability_score=0.4,
        admin_priority_score=admin_priority,
        exposure_balancing_score=0.7,
        final_score=final_score,
        score_explanation={
            "moduleScores": {
                "relevance_score": relevance_score,
                "semantic_fit_score": semantic_fit,
                "quality_trust_score": 0.8,
                "expertise_depth_score": 0.6,
                "boost_score": admin_priority,
            },
            "queryEvidenceTerms": query_terms or ["data science", "machine learning"],
            **({"queryEvidence": query_evidence} if query_evidence is not None else {}),
        },
    )


def test_evidence_gate_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", raising=False)
    generic_but_high_score = _candidate(
        "generic",
        name="Generic Student Mentor",
        expertise=["learning pathways", "career guidance"],
        industry="Student Mentorship",
        final_score=0.95,
        relevance_score=0.5,
    )

    selected = [
        item.candidate.mentorProfileId
        for item in select_slots([generic_but_high_score], selection_mode="specific_relevance")
        if item.selected
    ]

    assert selected == []


def test_evidence_gate_keeps_exact_data_science_and_rejects_generic_boosted_candidate(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    exact = _candidate(
        "exact-data-science",
        name="Exact Data Science Mentor",
        expertise=["data science", "python", "machine learning"],
        industry="IT & Software",
        final_score=0.62,
        relevance_score=1.0,
        semantic_fit=1.0,
        retrieval_metadata={
            "score": 0.72,
            "relevanceBand": "exact",
            "domainMatches": ["data science"],
        },
    )
    boosted_generic = _candidate(
        "boosted-student-mentor",
        name="Boosted Generic Mentor",
        expertise=["learning pathways", "scholarships", "career guidance"],
        industry="Student Mentorship",
        final_score=0.96,
        relevance_score=0.5,
        semantic_fit=1.0,
        admin_priority=1.0,
        retrieval_metadata={
            "score": 0.55,
            "relevanceBand": "exact",
            "domainMatches": ["mentor"],
        },
    )

    results = select_slots(
        [boosted_generic, exact],
        selection_mode="specific_relevance",
    )

    selected = [item.candidate.mentorProfileId for item in results if item.selected]
    rejected = {
        item.candidate.mentorProfileId: item.score_explanation
        for item in results
        if not item.selected
    }
    assert selected == ["exact-data-science"]
    assert rejected["boosted-student-mentor"]["selectionRejectedReason"] == "below_evidence_gate"
    assert rejected["boosted-student-mentor"]["evidenceGate"]["eligible"] is False
    assert rejected["boosted-student-mentor"]["evidenceGate"]["matchedTerms"] == []


def test_evidence_gate_allows_boost_only_after_candidate_is_relevant(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    best = _candidate(
        "best",
        name="Best Data Science Mentor",
        expertise=["data science"],
        final_score=0.7,
        relevance_score=1.0,
        semantic_fit=1.0,
    )
    boosted_relevant = _candidate(
        "boosted-relevant",
        name="Boosted ML Mentor",
        expertise=["machine learning", "python projects"],
        final_score=0.55,
        relevance_score=0.8,
        semantic_fit=0.8,
        admin_priority=0.9,
    )
    high_quality_generic = _candidate(
        "generic",
        name="High Quality Generic Mentor",
        expertise=["learning pathways", "career guidance"],
        final_score=0.95,
        relevance_score=0.5,
        semantic_fit=0.9,
        admin_priority=1.0,
    )

    results = select_slots(
        [high_quality_generic, best, boosted_relevant],
        selection_mode="specific_relevance",
    )

    selected = [item.candidate.mentorProfileId for item in results if item.selected]
    assert selected == ["best", "boosted-relevant"]
    assert "generic" not in selected


def test_expert_gate_rejects_missing_verified_requirement_despite_topic_adjacency(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    adjacent = _candidate(
        "adjacent-admissions-expert",
        name="Admissions Expert",
        expertise=["UK higher education applications", "graduate counseling"],
        final_score=0.54,
        relevance_score=0.5,
        semantic_fit=0.68,
        retrieval_metadata={"vectorSimilarity": 0.686},
        query_evidence={
            "primary": ["graduate admissions mentoring", "UK higher education applications"],
            "required": ["mentor can advise on UK master's admissions"],
            "supporting": ["near-term application timelines"],
        },
    )

    results = select_slots([adjacent], selection_mode="specific_relevance")

    result = results[0]
    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["level"] == "none"
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "required_evidence_missing"
    )
    assert result.score_explanation["evidenceGate"]["missingRequiredTerms"] == [
        "mentor can advise on uk master s admissions"
    ]


def test_expert_gate_still_rejects_generic_semantic_candidate_below_adjacent_threshold(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    generic = _candidate(
        "generic-adjacent-expert",
        name="Generic Mentor",
        expertise=["career guidance", "learning pathways"],
        final_score=0.9,
        relevance_score=0.5,
        semantic_fit=0.59,
        retrieval_metadata={"vectorSimilarity": 0.59},
        query_evidence={
            "primary": ["graduate admissions mentoring", "UK higher education applications"],
            "required": ["mentor can advise on UK master's admissions"],
            "supporting": ["near-term application timelines"],
        },
    )

    results = select_slots([generic], selection_mode="specific_relevance")

    result = results[0]
    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "required_evidence_missing"
    )


def test_specific_relevance_keeps_vector_only_expert_as_diagnostic(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    adjacent = _candidate(
        "semantic-adjacent-expert",
        name="Adjacent Expert",
        expertise=["education planning", "career guidance"],
        final_score=0.47,
        relevance_score=0.25,
        semantic_fit=0.65,
        retrieval_metadata={"vectorSimilarity": 0.65},
        query_evidence={
            "primary": ["graduate admissions mentoring"],
            "required": [],
            "supporting": ["near-term application timelines"],
        },
    )

    results = select_slots([adjacent], selection_mode="specific_relevance")

    result = results[0]
    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["level"] == "weak_adjacent"
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "vector_only_not_display_eligible"
    )


def test_specific_relevance_accepts_semantic_evidence_grounded_in_profile_field(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    grounded = _candidate(
        "grounded-semantic-expert",
        name="Grounded Expert",
        expertise=["career progression strategy"],
        final_score=0.58,
        relevance_score=0.25,
        semantic_fit=0.74,
        retrieval_metadata={
            "vectorSimilarity": 0.74,
            "groundedSemanticEvidence": {
                "entityId": "grounded-semantic-expert:expertise",
                "sourceColumn": "expertise",
                "similarity": 0.74,
                "vectorRank": 1,
            },
        },
        query_evidence={
            "primary": ["advancement readiness coaching"],
            "required": [],
            "supporting": [],
        },
    )

    result = select_slots([grounded], selection_mode="specific_relevance")[0]

    assert result.selected is True
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "grounded_semantic_profile_evidence"
    )
    assert result.score_explanation["evidenceGate"]["directEvidenceScore"] == 0.0
    assert result.score_explanation["evidenceGate"]["groundedSemanticScore"] == 0.74


def test_specific_relevance_does_not_display_low_confidence_grounded_semantics(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    candidate = _candidate(
        "low-confidence-grounded-expert",
        name="Unrelated Expert",
        expertise=["career guidance"],
        final_score=0.9,
        relevance_score=0.25,
        semantic_fit=0.68,
        retrieval_metadata={
            "vectorSimilarity": 0.68,
            "groundedSemanticEvidence": {
                "entityId": "low-confidence-grounded-expert:expertise",
                "sourceColumn": "expertise",
                "similarity": 0.68,
                "vectorRank": 1,
            },
        },
        query_evidence={
            "primary": ["specialist performance coaching"],
            "required": [],
            "supporting": [],
        },
    )

    result = select_slots([candidate], selection_mode="specific_relevance")[0]

    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "vector_only_not_display_eligible"
    )


def test_open_discovery_does_not_display_vector_only_expert(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    adjacent = _candidate(
        "semantic-adjacent-expert",
        name="Adjacent Expert",
        expertise=["education planning", "career guidance"],
        final_score=0.47,
        relevance_score=0.25,
        semantic_fit=0.65,
        retrieval_metadata={"vectorSimilarity": 0.65},
        query_evidence={
            "primary": ["graduate admissions mentoring"],
            "required": [],
            "supporting": ["near-term application timelines"],
        },
    )

    result = select_slots([adjacent], selection_mode="open_discovery")[0]

    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "vector_only_not_display_eligible"
    )


def test_supporting_preference_cannot_make_an_expert_eligible(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    preference_only = _candidate(
        "preference-only-expert",
        name="Preference Only Expert",
        expertise=["interview preparation"],
        final_score=0.95,
        relevance_score=0.8,
        semantic_fit=0.59,
        retrieval_metadata={"vectorSimilarity": 0.59},
        query_evidence={
            "primary": ["graduate education guidance"],
            "required": [],
            "supporting": ["interview preparation"],
        },
    )

    result = select_slots(
        [preference_only],
        selection_mode="specific_relevance",
    )[0]

    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["directEvidenceScore"] == 0.0
    assert result.score_explanation["evidenceGate"]["supportingMatches"]


def test_open_discovery_orders_adjacent_experts_by_semantic_fit(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    closer = _candidate(
        "closer-semantic-expert",
        name="Closer Semantic Expert",
        expertise=["education planning"],
        final_score=0.40,
        relevance_score=0.20,
        semantic_fit=0.71,
        retrieval_metadata={
            "vectorSimilarity": 0.76,
            "groundedSemanticEvidence": {
                "entityId": "closer-semantic-expert:expertise",
                "sourceColumn": "expertise",
                "similarity": 0.76,
                "vectorRank": 1,
            },
        },
        query_evidence={
            "primary": ["graduate education guidance"],
            "required": [],
            "supporting": [],
        },
    )
    higher_quality_but_farther = _candidate(
        "farther-semantic-expert",
        name="Farther Semantic Expert",
        expertise=["education planning"],
        final_score=0.95,
        relevance_score=0.90,
        semantic_fit=0.62,
        retrieval_metadata={
            "vectorSimilarity": 0.73,
            "groundedSemanticEvidence": {
                "entityId": "farther-semantic-expert:expertise",
                "sourceColumn": "expertise",
                "similarity": 0.73,
                "vectorRank": 2,
            },
        },
        query_evidence={
            "primary": ["graduate education guidance"],
            "required": [],
            "supporting": [],
        },
    )

    results = select_slots(
        [higher_quality_but_farther, closer],
        selection_mode="open_discovery",
        max_selected_count=1,
    )

    assert [
        item.candidate.mentorProfileId for item in results if item.selected
    ] == ["closer-semantic-expert"]


def _resource(
    resource_id: str,
    *,
    title: str,
    description: str,
    tags: list[str],
    outcomes: list[str] | None = None,
    vector_similarity: float = 0.0,
) -> PlatformResourceCandidate:
    return PlatformResourceCandidate(
        resourceId=resource_id,
        resourceType="course",
        title=title,
        description=description,
        href=f"/courses/{resource_id}",
        visibility="public",
        category=tags[0] if tags else None,
        tags=tags,
        learningOutcomes=outcomes or tags,
        intentTags=tags,
        outcomeTags=outcomes or tags,
        enrollmentCount=50,
        retrievalMetadata={"vectorSimilarity": vector_similarity},
    )


def test_resource_evidence_gate_rejects_generic_learning_resource(monkeypatch):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    topical = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["machine learning resources"]},
        _resource(
            "data-science-resource",
            title="Data Science Project Guide",
            description="A substantial guide to data science projects and machine learning practice.",
            tags=["data science", "machine learning"],
        ),
    )
    generic = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["machine learning resources"]},
        _resource(
            "student-mentorship-resource",
            title="Student Mentorship Starter Path",
            description="A general guide to planning education and finding direction.",
            tags=["student mentorship", "learning pathways"],
        ),
    )

    slotted = select_resource_slots([generic, topical])

    selected = [item.candidate.resourceId for item in slotted if item.selected]
    assert selected == ["data-science-resource"]
    generic_result = next(
        item for item in slotted if item.candidate.resourceId == "student-mentorship-resource"
    )
    assert generic_result.score_explanation["evidenceGate"]["eligible"] is False


def test_resource_evidence_gate_rejects_semantic_resource_with_incomplete_constraints(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    adjacent = score_resource_candidate(
        {
            "resource_focus": ["graduate program options"],
            "must_have": ["graduate level", "specific city"],
        },
        _resource(
            "adjacent-admissions-resource",
            title="University Admissions Starter Path",
            description="A practical guide to comparing programs and preparing applications.",
            tags=["university admissions", "program selection"],
            vector_similarity=0.80,
        ),
    )

    slotted = select_resource_slots([adjacent])

    result = slotted[0]
    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["level"] == "none"
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "required_evidence_missing"
    )
    assert result.score_explanation["evidenceGate"]["missingRequiredTerms"] == [
        "graduate level",
        "specific city",
    ]


def test_resource_evidence_gate_rejects_low_confidence_vector_only_resource(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    weak = score_resource_candidate(
        {"resource_focus": ["graduate program options"]},
        _resource(
            "weak-admissions-resource",
            title="University Admissions Starter Path",
            description="A practical guide to comparing programs and preparing applications.",
            tags=["university admissions", "program selection"],
            vector_similarity=0.6034,
        ),
    )

    slotted = select_resource_slots([weak])

    result = slotted[0]
    assert result.selected is False
    assert result.score_explanation["evidenceGate"]["reason"] == (
        "no_direct_or_high_confidence_semantic_evidence"
    )


def test_resource_evidence_gate_allows_semantic_adjacent_resource_without_constraints(
    monkeypatch,
):
    monkeypatch.setenv("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED", "true")
    adjacent = score_resource_candidate(
        {"resource_focus": ["graduate program options"]},
        _resource(
            "adjacent-resource-without-constraints",
            title="University Admissions Starter Path",
            description="A practical guide to comparing programs and preparing applications.",
            tags=["university admissions", "program selection"],
            vector_similarity=0.74,
        ),
    )

    slotted = select_resource_slots([adjacent])

    result = slotted[0]
    assert result.selected is True
    assert result.score_explanation["evidenceGate"]["level"] == "weak_adjacent"
    assert (
        result.score_explanation["evidenceGate"]["reason"]
        == "semantic_adjacent_resource"
    )
    assert result.score_explanation["evidenceGate"]["missingRequiredTerms"] == []
