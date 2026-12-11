import re

from app.matching.config import MatchingConfig, get_matching_config
from app.matching.evidence import annotate_resource_evidence_pool
from app.matching.models import PlatformResourceCandidate, ScoredResourceCandidate
from app.matching.scoring import _matching_values, _overlap_score, _primary_values

RESOURCE_ALGORITHM_VERSION = "infinity-resource-v3"


def _resource_context(candidate: PlatformResourceCandidate) -> list[str]:
    return [
        candidate.title,
        candidate.description or "",
        candidate.category or "",
        candidate.difficulty or "",
        candidate.providerName or "",
        *candidate.tags,
        *candidate.learningOutcomes,
        *candidate.intentTags,
        *candidate.outcomeTags,
    ]


def _meaningful_tokens(value: str | None) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if len(token) >= 3
    ]


def _resource_metadata_quality(candidate: PlatformResourceCandidate) -> tuple[float, dict]:
    title_tokens = _meaningful_tokens(candidate.title)
    description_tokens = _meaningful_tokens(candidate.description)
    tag_tokens = _meaningful_tokens(" ".join(candidate.tags))
    outcome_tokens = _meaningful_tokens(" ".join(candidate.learningOutcomes))
    category_tokens = _meaningful_tokens(candidate.category)

    has_usable_title = len(title_tokens) >= 2 or any(len(token) >= 8 for token in title_tokens)
    has_supporting_context = (
        len(description_tokens) >= 5
        or len(tag_tokens) >= 2
        or len(outcome_tokens) >= 3
        or len(category_tokens) >= 2
    )
    has_href = bool(str(candidate.href or "").strip())

    score = 0.0
    if has_usable_title:
        score += 0.40
    if has_supporting_context:
        score += 0.40
    if candidate.visibility == "public":
        score += 0.10
    if has_href:
        score += 0.10

    return min(1.0, score), {
        "score": round(min(1.0, score), 4),
        "hasUsableTitle": has_usable_title,
        "hasSupportingContext": has_supporting_context,
        "hasHref": has_href,
        "titleTokenCount": len(title_tokens),
        "descriptionTokenCount": len(description_tokens),
        "tagTokenCount": len(tag_tokens),
        "learningOutcomeTokenCount": len(outcome_tokens),
    }


def score_resource_candidate(
    signal_snapshot: dict,
    candidate: PlatformResourceCandidate,
    *,
    config: MatchingConfig | None = None,
) -> ScoredResourceCandidate:
    config = config or get_matching_config()
    intents = _primary_values(signal_snapshot, "intents")
    outcomes = _primary_values(signal_snapshot, "outcomes")
    industries = _primary_values(signal_snapshot, "industries")
    geography = _primary_values(signal_snapshot, "geography")
    constraints = _primary_values(signal_snapshot, "constraints")
    canonical_domains = _primary_values(signal_snapshot, "canonical_domains")
    resource_focus = _primary_values(signal_snapshot, "resource_focus")
    goal_clarification = _primary_values(signal_snapshot, "goal_clarification")
    expertise_keywords = _primary_values(signal_snapshot, "expertise_keywords")
    must_have = _primary_values(signal_snapshot, "must_have")
    nice_to_have = _primary_values(signal_snapshot, "nice_to_have")
    user_context = [
        *intents,
        *outcomes,
        *industries,
        *geography,
        *constraints,
        *canonical_domains,
        *resource_focus,
        *goal_clarification,
        *expertise_keywords,
    ]
    resource_context = _resource_context(candidate)
    has_user_context = bool(user_context)

    intent_match_score = max(
        _overlap_score(intents, candidate.intentTags),
        _overlap_score(intents, resource_context),
    )
    outcome_match_score = max(
        _overlap_score(outcomes, candidate.outcomeTags),
        _overlap_score(outcomes, resource_context),
    )
    lexical_context_relevance_score = max(
        _overlap_score(user_context, resource_context),
        intent_match_score,
        outcome_match_score,
    )
    context_relevance_score = lexical_context_relevance_score
    vector_similarity = candidate.retrievalMetadata.get("vectorSimilarity")
    fused_similarity = candidate.retrievalMetadata.get("fusedScore")
    normalized_vector_similarity = 0.0
    if isinstance(vector_similarity, (int, float)):
        normalized_vector_similarity = max(0.0, min(1.0, float(vector_similarity)))
        context_relevance_score = max(
            context_relevance_score,
            normalized_vector_similarity,
        )
    normalized_fused_similarity = (
        max(0.0, min(1.0, float(fused_similarity)))
        if isinstance(fused_similarity, (int, float))
        else 0.0
    )
    quality_score = min(
        1.0,
        (min(candidate.avgRating, 5.0) / 5.0) * 0.45
        + min(candidate.reviewCount, 25) / 25 * 0.20
        + min(candidate.enrollmentCount, 100) / 100 * 0.25
        + (0.10 if candidate.learningOutcomes else 0.0),
    )
    metadata_quality_score, metadata_quality = _resource_metadata_quality(candidate)
    quality_score = round(max(quality_score, metadata_quality_score * 0.85), 4)
    accessibility_score = 1.0 if candidate.visibility == "public" else 0.0
    recommendation_metrics = candidate.metadata.get("recommendationMetrics")
    impressions = (
        int(recommendation_metrics.get("recentImpressions7d", 0))
        if isinstance(recommendation_metrics, dict)
        else 0
    )
    exposure_fairness_score = max(0.0, 1.0 - min(impressions / 18, 1.0))
    price_fit_score = 1.0 if not candidate.price else 0.65
    module_scores = {
        "relevance_score": max(intent_match_score, outcome_match_score, lexical_context_relevance_score),
        "semantic_fit_score": normalized_vector_similarity,
        "expertise_depth_score": metadata_quality_score,
        "persona_fit_score": 0.0,
        "quality_trust_score": quality_score,
        "availability_score": accessibility_score,
        "price_fit_score": price_fit_score,
        "conversion_score": quality_score,
        "boost_score": 0.0,
        "exposure_fairness_score": exposure_fairness_score,
    }
    weights = config.weights.as_dict()
    weight_total = sum(weight for key, weight in weights.items() if key != "boost_score")
    final_score = (
        sum(module_scores[key] * weights[key] for key in weights if key != "boost_score")
        / weight_total
        if weight_total > 0
        else 0.0
    )

    matched_intents = _matching_values(intents, [*candidate.intentTags, *resource_context])
    matched_outcomes = _matching_values(outcomes, [*candidate.outcomeTags, *resource_context])
    matched_context = _matching_values(user_context, resource_context)

    return ScoredResourceCandidate(
        candidate=candidate,
        intent_match_score=round(intent_match_score, 4),
        outcome_match_score=round(outcome_match_score, 4),
        context_relevance_score=round(context_relevance_score, 4),
        quality_score=round(quality_score, 4),
        accessibility_score=round(accessibility_score, 4),
        final_score=round(final_score, 4),
        score_explanation={
            "matched_intents": matched_intents,
            "matched_outcomes": matched_outcomes,
            "matched_context": matched_context[:5],
            "queryEvidenceTerms": [
                *industries,
                *canonical_domains,
                *expertise_keywords,
                *resource_focus,
                *goal_clarification,
                *intents,
                *outcomes,
            ],
            "queryEvidence": {
                "primary": [
                    *canonical_domains,
                    *industries,
                    *expertise_keywords,
                    *resource_focus,
                ],
                "required": must_have,
                "supporting": [
                    *goal_clarification,
                    *intents,
                    *outcomes,
                    *geography,
                    *nice_to_have,
                    *constraints,
                ],
            },
            "qualitySignals": {
                "avgRating": candidate.avgRating,
                "reviewCount": candidate.reviewCount,
                "enrollmentCount": candidate.enrollmentCount,
            },
            "metadataQuality": metadata_quality,
            "hasUserContext": has_user_context,
            "lexicalContextRelevanceScore": round(lexical_context_relevance_score, 4),
            "vectorSimilarity": round(normalized_vector_similarity, 4),
            "retrievalRankScore": round(normalized_fused_similarity, 4),
            "algorithmVersion": config.algorithm_version,
            "moduleScores": {key: round(value, 4) for key, value in module_scores.items()},
            "weights": weights,
            "organicScore": round(final_score, 4),
            "retrieval": candidate.retrievalMetadata,
        },
    )


def _resource_type_allowed(
    resource_type: str,
    *,
    allowed_resource_types: list[str] | None,
    excluded_resource_types: list[str] | None,
) -> bool:
    normalized = str(resource_type or "").strip()
    allowed = {
        str(item).strip()
        for item in (allowed_resource_types or [])
        if str(item).strip()
    }
    excluded = {
        str(item).strip()
        for item in (excluded_resource_types or [])
        if str(item).strip()
    }
    if normalized in excluded:
        return False
    return not allowed or normalized in allowed


def select_resource_slots(
    scored_candidates: list[ScoredResourceCandidate],
    *,
    allowed_resource_types: list[str] | None = None,
    excluded_resource_types: list[str] | None = None,
    config: MatchingConfig | None = None,
) -> list[ScoredResourceCandidate]:
    config = config or get_matching_config()
    thresholds = config.thresholds
    if config.evidence_gated_matching_enabled:
        scored_candidates = annotate_resource_evidence_pool(scored_candidates, config=config)

    def eligible(candidate: ScoredResourceCandidate) -> bool:
        evidence_gate = candidate.score_explanation.get("evidenceGate")
        if config.evidence_gated_matching_enabled and isinstance(evidence_gate, dict):
            if not evidence_gate.get("eligible"):
                return False

        metadata_quality = candidate.score_explanation.get("metadataQuality")
        metadata_score = (
            float(metadata_quality.get("score"))
            if isinstance(metadata_quality, dict)
            and isinstance(metadata_quality.get("score"), (int, float))
            else 0.0
        )
        has_user_context = bool(candidate.score_explanation.get("hasUserContext"))
        lexical_context_score = candidate.score_explanation.get(
            "lexicalContextRelevanceScore"
        )
        lexical_score = (
            float(lexical_context_score)
            if isinstance(lexical_context_score, (int, float))
            else 0.0
        )
        vector_similarity = candidate.score_explanation.get("vectorSimilarity")
        vector_score = (
            float(vector_similarity)
            if isinstance(vector_similarity, (int, float))
            else 0.0
        )
        passes_relevance = (
            not has_user_context
            or lexical_score >= thresholds.minimum_resource_relevance
            or vector_score >= thresholds.minimum_resource_vector_only_relevance
        )
        return (
            candidate.candidate.visibility == "public"
            and bool(candidate.candidate.href)
            and bool(metadata_quality.get("hasUsableTitle"))
            and bool(metadata_quality.get("hasSupportingContext"))
            and metadata_score >= thresholds.minimum_resource_metadata_quality
            and passes_relevance
            and _resource_type_allowed(
                candidate.candidate.resourceType,
                allowed_resource_types=allowed_resource_types,
                excluded_resource_types=excluded_resource_types,
            )
        )

    def sort_key(candidate: ScoredResourceCandidate) -> tuple[float, ...]:
        gate = candidate.score_explanation.get("evidenceGate")
        level = gate.get("level") if isinstance(gate, dict) else None
        evidence_rank = {
            "exact": 3.0,
            "strong_adjacent": 2.0,
            "weak_adjacent": 1.0,
            "not_required": 1.0,
        }.get(str(level), 0.0)
        direct_score = (
            float(gate.get("directEvidenceScore"))
            if isinstance(gate, dict)
            and isinstance(gate.get("directEvidenceScore"), (int, float))
            else 0.0
        )
        return evidence_rank, direct_score, candidate.final_score

    sorted_candidates = sorted(scored_candidates, key=sort_key, reverse=True)
    public_candidates = [
        candidate
        for candidate in sorted_candidates
        if eligible(candidate)
    ]

    selected_count = config.result_limit
    selected_ids = {
        candidate.candidate.resourceId
        for candidate in public_candidates[:selected_count]
    }
    if not config.evidence_gated_matching_enabled:
        return [
            candidate.model_copy(
                update={
                    "selected": candidate.candidate.resourceId in selected_ids,
                    "slot_type": (
                        config.slots[index] if index < selected_count else None
                    ),
                }
            )
            for index, candidate in enumerate(public_candidates)
        ]

    selected_slot_by_id = {
        candidate.candidate.resourceId: (
            config.slots[index]
        )
        for index, candidate in enumerate(public_candidates[:selected_count])
    }
    return [
        candidate.model_copy(
            update={
                "selected": candidate.candidate.resourceId in selected_ids,
                "slot_type": selected_slot_by_id.get(candidate.candidate.resourceId),
                "score_explanation": {
                    **candidate.score_explanation,
                    "selectionRejectedReason": None
                    if candidate.candidate.resourceId in selected_ids
                    else (
                        "below_evidence_gate"
                        if config.evidence_gated_matching_enabled
                        and isinstance(
                            candidate.score_explanation.get("evidenceGate"),
                            dict,
                        )
                        and not candidate.score_explanation["evidenceGate"].get("eligible")
                        else "not_allocated"
                    ),
                },
            }
        )
        for candidate in sorted_candidates
    ]
