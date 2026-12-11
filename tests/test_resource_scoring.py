from app.matching.models import PlatformResourceCandidate, ScoredResourceCandidate
from app.matching.resource_scoring import select_resource_slots
from app.matching.resource_scoring import score_resource_candidate


def _scored_resource(
    *,
    resource_id: str,
    resource_type: str,
    final_score: float,
) -> ScoredResourceCandidate:
    return ScoredResourceCandidate(
        candidate=PlatformResourceCandidate(
            resourceId=resource_id,
            resourceType=resource_type,
            title=f"{resource_type} resource",
            href=f"/resources/{resource_id}",
            visibility="public",
        ),
        intent_match_score=0.5,
        outcome_match_score=0.5,
        context_relevance_score=0.5,
        quality_score=0.5,
        accessibility_score=1.0,
        final_score=final_score,
        score_explanation={
            "metadataQuality": {
                "score": 0.9,
                "hasUsableTitle": True,
                "hasSupportingContext": True,
                "hasHref": True,
            },
            "hasUserContext": False,
            "queryEvidence": {
                "primary": [f"{resource_type} resource"],
                "required": [],
                "supporting": [],
            },
        },
    )


def _resource_candidate(
    *,
    resource_id: str,
    title: str,
    description: str | None,
    tags: list[str] | None = None,
    learning_outcomes: list[str] | None = None,
    retrieval_metadata: dict | None = None,
) -> PlatformResourceCandidate:
    return PlatformResourceCandidate(
        resourceId=resource_id,
        resourceType="url",
        title=title,
        description=description,
        href=f"/resources/{resource_id}",
        visibility="public",
        tags=tags or [],
        learningOutcomes=learning_outcomes or [],
        intentTags=tags or [],
        outcomeTags=learning_outcomes or [],
        retrievalMetadata=retrieval_metadata or {},
    )


def test_resource_allocation_does_not_select_excluded_resource_types():
    course = _scored_resource(
        resource_id="course-resource",
        resource_type="course",
        final_score=0.99,
    )
    url = _scored_resource(
        resource_id="url-resource",
        resource_type="url",
        final_score=0.6,
    )

    slotted = select_resource_slots(
        [course, url],
        excluded_resource_types=["course"],
    )

    selected = [candidate for candidate in slotted if candidate.selected]
    assert [candidate.candidate.resourceType for candidate in selected] == ["url"]
    assert all(
        candidate.candidate.resourceType != "course"
        for candidate in selected
    )


def test_resource_vector_similarity_participates_in_context_relevance():
    scored = score_resource_candidate(
        {"intents": ["career transition"]},
        PlatformResourceCandidate(
            resourceId="vector-resource",
            resourceType="url",
            title="Helpful resource",
            href="/resources/vector-resource",
            visibility="public",
            retrievalMetadata={
                "retrievalSource": "vector",
                "vectorSimilarity": 0.88,
            },
        ),
    )

    assert scored.context_relevance_score == 0.88
    assert scored.score_explanation["retrieval"]["vectorSimilarity"] == 0.88


def test_resource_allocation_filters_low_information_public_resources():
    useful = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["learning path"]},
        _resource_candidate(
            resource_id="useful-resource",
            title="Data Science Learning Path",
            description="A practical guide for choosing projects and learning sequence.",
            tags=["data science", "learning path"],
            learning_outcomes=["Choose a project sequence", "Plan weekly practice"],
        ),
    )
    low_information = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["learning path"]},
        _resource_candidate(
            resource_id="low-information-resource",
            title="xsd",
            description=None,
            retrieval_metadata={"vectorSimilarity": 0.9},
        ),
    )

    slotted = select_resource_slots([low_information, useful])

    selected_ids = [candidate.candidate.resourceId for candidate in slotted if candidate.selected]
    assert selected_ids == ["useful-resource"]
    assert useful.score_explanation["metadataQuality"]["score"] >= 0.45
    assert low_information.score_explanation["metadataQuality"]["score"] < 0.45


def test_resource_allocation_rejects_off_topic_vector_only_resources_for_specific_context():
    off_topic = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["data science resources"]},
        _resource_candidate(
            resource_id="off-topic-finance",
            title="Funding Finance Starter Path",
            description="A practical guide to fundraising and vendor operations.",
            tags=["funding", "finance"],
            learning_outcomes=["Plan fundraising operations"],
            retrieval_metadata={"vectorSimilarity": 0.38},
        ),
    )
    topical = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["data science resources"]},
        _resource_candidate(
            resource_id="topical-resource",
            title="Data Science Project Guide",
            description="A practical guide to data science projects and analytics practice.",
            tags=["data science", "analytics"],
            learning_outcomes=["Plan a data science project"],
        ),
    )

    slotted = select_resource_slots([off_topic, topical])

    selected_ids = [candidate.candidate.resourceId for candidate in slotted if candidate.selected]
    assert selected_ids == ["topical-resource"]
    assert off_topic.score_explanation["lexicalContextRelevanceScore"] == 0
    assert off_topic.score_explanation["vectorSimilarity"] == 0.38


def test_resource_allocation_allows_high_confidence_vector_only_resources():
    vector_match = score_resource_candidate(
        {"industries": ["data science"], "resource_focus": ["data science resources"]},
        _resource_candidate(
            resource_id="high-confidence-vector-resource",
            title="Applied Analytics Workbook",
            description="A substantial public workbook with exercises and project planning.",
            tags=["workbook", "practice"],
            learning_outcomes=["Build a structured practice plan"],
            retrieval_metadata={"vectorSimilarity": 0.72},
        ),
    )

    slotted = select_resource_slots([vector_match])

    selected_ids = [candidate.candidate.resourceId for candidate in slotted if candidate.selected]
    assert selected_ids == ["high-confidence-vector-resource"]
