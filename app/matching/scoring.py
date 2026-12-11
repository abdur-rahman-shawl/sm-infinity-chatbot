import re

from app.matching.config import (
    MATCHING_ALGORITHM_VERSION,
    MatchingConfig,
    MatchingPriors,
    get_matching_config,
)
from app.matching.evidence import concept_match_strength
from app.matching.models import PlatformCandidate, ScoredCandidate


def _normalize(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def _tokenize(values: list[str]) -> set[str]:
    tokens: set[str] = set()
    for value in values:
        normalized = _normalize(value)
        if normalized:
            tokens.add(normalized)
            tokens.update(part for part in normalized.split() if len(part) > 2)
    return tokens


def _overlap_score(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0
    left_tokens = _tokenize(left)
    right_tokens = _tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens.intersection(right_tokens))
    denominator = max(len(left_tokens), len(right_tokens))
    return min(1.0, intersection / denominator if denominator else 0.0)


def _best_pair_overlap_score(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0
    return max(
        (_overlap_score([left_value], [right_value]) for left_value in left for right_value in right),
        default=0.0,
    )


def _matching_values(left: list[str], right: list[str]) -> list[str]:
    if not left or not right:
        return []
    right_tokens = _tokenize(right)
    matches: list[str] = []
    for value in left:
        normalized = _normalize(value)
        if not normalized:
            continue
        value_tokens = {normalized, *[part for part in normalized.split() if len(part) > 2]}
        if value_tokens.intersection(right_tokens):
            matches.append(value)
    return matches


def _primary_values(signal_snapshot: dict, key: str) -> list[str]:
    value = signal_snapshot.get(key)
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def score_intent_match(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    user_intents = _primary_values(signal_snapshot, "intents")
    return max(
        _overlap_score(user_intents, candidate.intentTags),
        _overlap_score(user_intents, candidate.expertise),
    )


def score_outcome_match(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    user_outcomes = _primary_values(signal_snapshot, "outcomes")
    return _overlap_score(user_outcomes, candidate.outcomeTags)


def score_persona_match(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    user_stage = _primary_values(signal_snapshot, "stage")
    return _overlap_score(user_stage, candidate.personaFitTags)


def score_expertise_relevance(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    canonical_domain_context = _primary_values(signal_snapshot, "canonical_domains")
    user_context = [
        *_primary_values(signal_snapshot, "intents"),
        *_primary_values(signal_snapshot, "outcomes"),
        *_primary_values(signal_snapshot, "industries"),
        *_primary_values(signal_snapshot, "geography"),
        *canonical_domain_context,
        *_primary_values(signal_snapshot, "mentor_category"),
        *_primary_values(signal_snapshot, "expertise_keywords"),
        *_primary_values(signal_snapshot, "must_have"),
    ]
    candidate_context = [
        *candidate.expertise,
        *candidate.industryTags,
        candidate.industry or "",
        candidate.title or "",
        candidate.headline or "",
        candidate.about or "",
    ]
    return max(
        _overlap_score(user_context, candidate_context),
        _overlap_score(_primary_values(signal_snapshot, "industries"), candidate.industryTags),
        _best_pair_overlap_score(_primary_values(signal_snapshot, "industries"), candidate_context),
        _overlap_score(canonical_domain_context, candidate_context),
        _best_pair_overlap_score(canonical_domain_context, candidate_context),
    )


def _posterior_signal(
    *,
    successes: float,
    observations: int,
    prior_mean: float,
    prior_strength: float,
) -> dict[str, float | int]:
    observations = max(0, observations)
    bounded_successes = max(0.0, min(float(observations), successes))
    observed_mean = bounded_successes / observations if observations else prior_mean
    posterior_mean = (
        prior_mean * prior_strength + bounded_successes
    ) / (prior_strength + observations)
    return {
        "posteriorMean": round(posterior_mean, 4),
        "observedMean": round(observed_mean, 4),
        "observationCount": observations,
        "priorMean": prior_mean,
        "priorStrength": prior_strength,
        "confidence": round(observations / (observations + prior_strength), 4),
    }


def _behavioral_evidence(
    candidate: PlatformCandidate,
    priors: MatchingPriors,
) -> dict[str, dict[str, float | int]]:
    review_count = candidate.metrics.reviewCount
    session_count = (
        candidate.metrics.completedSessions + candidate.metrics.cancelledSessions
    )
    impression_count = candidate.metrics.recentImpressions7d
    return {
        "reviewScore": _posterior_signal(
            successes=min(candidate.metrics.avgReviewScore / 5.0, 1.0) * review_count,
            observations=review_count,
            prior_mean=priors.review_score_mean,
            prior_strength=priors.review_score_strength,
        ),
        "sessionCompletion": _posterior_signal(
            successes=candidate.metrics.completedSessions,
            observations=session_count,
            prior_mean=priors.session_completion_mean,
            prior_strength=priors.session_completion_strength,
        ),
        "engagementRate": _posterior_signal(
            successes=candidate.metrics.recentClicks7d,
            observations=impression_count,
            prior_mean=priors.engagement_rate_mean,
            prior_strength=priors.engagement_rate_strength,
        ),
    }


def score_conversion_probability(
    candidate: PlatformCandidate,
    priors: MatchingPriors | None = None,
) -> float:
    evidence = _behavioral_evidence(candidate, priors or MatchingPriors())
    return min(
        1.0,
        float(evidence["reviewScore"]["posteriorMean"]) * 0.4
        + float(evidence["sessionCompletion"]["posteriorMean"]) * 0.4
        + float(evidence["engagementRate"]["posteriorMean"]) * 0.2,
    )


def _retrieval_float(candidate: PlatformCandidate, key: str) -> float:
    value = candidate.retrievalMetadata.get(key)
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return 0.0


def score_semantic_fit(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    vector_similarity = _retrieval_float(candidate, "vectorSimilarity")
    lexical_score = _retrieval_float(candidate, "lexicalScore")
    return max(vector_similarity, lexical_score)


def score_constraint_violation(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    avoid_terms = _primary_values(signal_snapshot, "avoid")
    candidate_context = [
        *candidate.expertise,
        *candidate.intentTags,
        *candidate.outcomeTags,
        *candidate.industryTags,
        candidate.industry or "",
        candidate.title or "",
        candidate.headline or "",
        candidate.about or "",
        candidate.location or "",
    ]
    candidate_text = " | ".join(candidate_context)
    return max(
        (concept_match_strength(term, candidate_text) for term in avoid_terms),
        default=0.0,
    )


def score_expertise_depth(candidate: PlatformCandidate) -> float:
    expertise_depth = min(len(candidate.expertise), 8) / 8 * 0.35
    experience_depth = min(candidate.experienceYears or 0, 12) / 12 * 0.30
    authority_depth = min(
        1.0,
        min(candidate.metrics.approvedContentCount, 8) / 8 * 0.6
        + min(candidate.metrics.courseCount, 4) / 4 * 0.4,
    ) * 0.15
    expert_badge_depth = 0.08 if candidate.isExpert else 0.0
    headline_depth = 0.08 if candidate.headline else 0.0
    about_depth = 0.07 if candidate.about else 0.0
    return min(
        1.0,
        expertise_depth
        + experience_depth
        + authority_depth
        + expert_badge_depth
        + headline_depth
        + about_depth,
    )


def score_profile_completeness(candidate: PlatformCandidate) -> float:
    return min(
        1.0,
        (0.12 if candidate.title else 0.0)
        + (0.12 if candidate.industry else 0.0)
        + min(len(candidate.expertise), 6) / 6 * 0.24
        + (0.14 if candidate.headline else 0.0)
        + (0.18 if candidate.about else 0.0)
        + (0.10 if candidate.experienceYears else 0.0)
        + (0.10 if candidate.image else 0.0),
    )


def score_quality_trust(
    candidate: PlatformCandidate,
    priors: MatchingPriors | None = None,
) -> float:
    evidence = _behavioral_evidence(candidate, priors or MatchingPriors())
    return min(
        1.0,
        float(evidence["reviewScore"]["posteriorMean"]) * 0.4
        + float(evidence["sessionCompletion"]["posteriorMean"]) * 0.3
        + score_profile_completeness(candidate) * 0.3,
    )


def score_availability_fit(candidate: PlatformCandidate) -> float:
    eligibility = candidate.eligibility
    platform_availability = (
        (0.25 if eligibility.get("hasActiveMentorSubscription") else 0.0)
        + (0.25 if eligibility.get("hasAiVisibility") else 0.0)
        + (0.25 if eligibility.get("hasFreeSessionAvailability") else 0.0)
        + (0.25 if eligibility.get("hasPaidSessionAvailability") else 0.0)
    )
    recent_completion_signal = min(candidate.metrics.recentCompletions90d, 8) / 8 * 0.25
    low_cancellation_signal = 1.0 - min(candidate.metrics.cancelledSessions, 6) / 6
    return max(
        0.25,
        min(
            1.0,
            platform_availability * 0.50
            + recent_completion_signal
            + low_cancellation_signal * 0.20,
        ),
    )


def _numbers_from_text(value: str) -> list[float]:
    return [float(match) for match in re.findall(r"\d+(?:\.\d+)?", value)]


def score_price_fit(signal_snapshot: dict, candidate: PlatformCandidate) -> float:
    budget_values = [
        *_primary_values(signal_snapshot, "budget"),
        *_primary_values(signal_snapshot, "constraints"),
    ]
    budget_text = " ".join(budget_values).lower()
    if not budget_text:
        return 0.65

    hourly_rate = candidate.hourlyRate
    if any(term in budget_text for term in ["free", "zero", "no budget"]):
        return 1.0 if not hourly_rate or hourly_rate <= 0 else 0.25

    numbers = _numbers_from_text(budget_text)
    if not numbers or hourly_rate is None:
        return 0.55

    budget = max(numbers)
    if hourly_rate <= budget:
        return 1.0
    if hourly_rate <= budget * 1.25:
        return 0.65
    if hourly_rate <= budget * 1.75:
        return 0.35
    return 0.10


def score_admin_priority(candidate: PlatformCandidate, relevance_floor: float) -> float:
    eligible = [
        campaign
        for campaign in candidate.activeCampaigns
        if "business_priority" in campaign.allowedSlotTypes
        and relevance_floor >= campaign.relevanceFloor
    ]
    if not eligible:
        return 0.0
    return min(1.0, max(campaign.placementPriority for campaign in eligible) / 10_000)


def score_exposure_balancing(candidate: PlatformCandidate) -> float:
    impressions = candidate.metrics.recentImpressions7d
    clicks = candidate.metrics.recentClicks7d
    bookings = candidate.metrics.recentBookings30d
    fatigue_penalty = min(impressions / 18, 1.0) * 0.55
    click_relief = min(clicks / 6, 1.0) * 0.10
    booking_relief = min(bookings / 4, 1.0) * 0.10
    underexposed_bonus = 0.35 if impressions <= 2 else 0.0
    raw_score = 0.6 + underexposed_bonus + click_relief + booking_relief - fatigue_penalty
    return max(0.0, min(1.0, raw_score))


def score_candidate(
    signal_snapshot: dict,
    candidate: PlatformCandidate,
    *,
    config: MatchingConfig | None = None,
) -> ScoredCandidate:
    config = config or get_matching_config()
    intents = _primary_values(signal_snapshot, "intents")
    outcomes = _primary_values(signal_snapshot, "outcomes")
    stage_values = _primary_values(signal_snapshot, "stage")
    industry_values = _primary_values(signal_snapshot, "industries")
    canonical_domain_values = _primary_values(signal_snapshot, "canonical_domains")
    mentor_category_values = _primary_values(signal_snapshot, "mentor_category")
    expertise_keyword_values = _primary_values(signal_snapshot, "expertise_keywords")
    must_have_values = _primary_values(signal_snapshot, "must_have")
    nice_to_have_values = _primary_values(signal_snapshot, "nice_to_have")

    intent_match_score = score_intent_match(signal_snapshot, candidate)
    outcome_match_score = score_outcome_match(signal_snapshot, candidate)
    persona_match_score = score_persona_match(signal_snapshot, candidate)
    expertise_relevance_score = score_expertise_relevance(signal_snapshot, candidate)
    behavioral_evidence = _behavioral_evidence(candidate, config.priors)
    conversion_probability_score = score_conversion_probability(candidate, config.priors)
    exposure_balancing_score = score_exposure_balancing(candidate)
    semantic_fit_score = score_semantic_fit(signal_snapshot, candidate)
    relevance_floor = max(
        intent_match_score,
        outcome_match_score,
        expertise_relevance_score,
        semantic_fit_score,
    )
    admin_priority_score = score_admin_priority(candidate, relevance_floor)
    constraint_violation_score = score_constraint_violation(signal_snapshot, candidate)
    relevance_score = max(intent_match_score, outcome_match_score, expertise_relevance_score)
    expertise_depth_score = score_expertise_depth(candidate)
    quality_trust_score = score_quality_trust(candidate, config.priors)
    availability_score = score_availability_fit(candidate)
    price_fit_score = score_price_fit(signal_snapshot, candidate)
    preference_fit_score = _best_pair_overlap_score(
        nice_to_have_values,
        [
            *candidate.expertise,
            *candidate.industryTags,
            candidate.industry or "",
            candidate.title or "",
            candidate.headline or "",
            candidate.about or "",
        ],
    )

    matched_intents = _matching_values(intents, [*candidate.intentTags, *candidate.expertise])
    matched_outcomes = _matching_values(outcomes, candidate.outcomeTags)
    matched_personas = _matching_values(stage_values, candidate.personaFitTags)
    matched_industries = _matching_values(
        [
            *industry_values,
            *canonical_domain_values,
            *mentor_category_values,
            *expertise_keyword_values,
        ],
        [
            *candidate.industryTags,
            *candidate.expertise,
            candidate.industry or "",
            candidate.title or "",
            candidate.headline or "",
            candidate.about or "",
        ],
    )

    module_scores = {
        "relevance_score": relevance_score,
        "semantic_fit_score": semantic_fit_score,
        "expertise_depth_score": expertise_depth_score,
        "persona_fit_score": persona_match_score,
        "quality_trust_score": quality_trust_score,
        "availability_score": availability_score,
        "price_fit_score": price_fit_score,
        "conversion_score": conversion_probability_score,
        "boost_score": admin_priority_score,
        "exposure_fairness_score": exposure_balancing_score,
    }
    weights = config.weights.as_dict()
    organic_weight = sum(weight for key, weight in weights.items() if key != "boost_score")
    organic_score = (
        sum(
            module_scores[key] * weight
            for key, weight in weights.items()
            if key != "boost_score"
        )
        / organic_weight
        if organic_weight > 0
        else 0.0
    )
    final_score = organic_score

    return ScoredCandidate(
        candidate=candidate,
        intent_match_score=round(intent_match_score, 4),
        outcome_match_score=round(outcome_match_score, 4),
        persona_match_score=round(persona_match_score, 4),
        expertise_relevance_score=round(expertise_relevance_score, 4),
        conversion_probability_score=round(conversion_probability_score, 4),
        admin_priority_score=round(admin_priority_score, 4),
        exposure_balancing_score=round(exposure_balancing_score, 4),
        final_score=round(final_score, 4),
        organic_score=round(organic_score, 4),
        placement_priority=round(admin_priority_score, 4),
        score_explanation={
            "algorithmVersion": config.algorithm_version or MATCHING_ALGORITHM_VERSION,
            "policyVersionId": config.policy_version_id,
            "policyHash": config.policy_hash,
            "taxonomyVersionId": config.taxonomy_version_id,
            "moduleScores": {
                key: round(value, 4)
                for key, value in module_scores.items()
            },
            "weights": weights,
            "priors": config.priors.as_dict(),
            "behavioralEvidence": behavioral_evidence,
            "organicScore": round(organic_score, 4),
            "commercialEligibility": [
                {
                    "campaignId": campaign.id,
                    "campaignType": campaign.campaignType,
                    "allowedSlotTypes": campaign.allowedSlotTypes,
                    "placementPriority": campaign.placementPriority,
                    "relevanceFloor": campaign.relevanceFloor,
                    "relevancePassed": relevance_floor >= campaign.relevanceFloor,
                    "hasOffer": campaign.offerPolicy is not None,
                }
                for campaign in candidate.activeCampaigns
            ],
            "preferenceFitScore": round(preference_fit_score, 4),
            "constraintViolationScore": round(constraint_violation_score, 4),
            "relevanceGate": {
                "score": round(relevance_floor, 4),
                "minimumSpecificRelevance": config.thresholds.minimum_specific_relevance,
                "minimumBusinessSlotRelevance": config.thresholds.minimum_business_slot_relevance,
            },
            "matched_intents": matched_intents,
            "matched_outcomes": matched_outcomes,
            "matched_personas": matched_personas,
            "matched_industries": matched_industries,
            "retrieval": candidate.retrievalMetadata,
            "queryEvidenceTerms": [
                *canonical_domain_values,
                *industry_values,
                *expertise_keyword_values,
                *mentor_category_values,
                *must_have_values,
                *nice_to_have_values,
            ],
            "queryEvidence": {
                "primary": [
                    *canonical_domain_values,
                    *industry_values,
                    *mentor_category_values,
                ],
                "required": must_have_values,
                "supporting": [
                    *expertise_keyword_values,
                    *nice_to_have_values,
                    *intents,
                    *outcomes,
                ],
            },
            "matched_canonical_domains": _matching_values(
                canonical_domain_values,
                [
                    *candidate.industryTags,
                    *candidate.expertise,
                    candidate.industry or "",
                    candidate.title or "",
                    candidate.headline or "",
                    candidate.about or "",
                ],
            ),
            "topIntent": matched_intents[0].replace("_", " ") if matched_intents else "",
            "topOutcome": matched_outcomes[0].replace("_", " ") if matched_outcomes else "",
            "topPersona": matched_personas[0].replace("_", " ") if matched_personas else "",
        },
    )
