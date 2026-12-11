from math import floor

from app.matching.config import MatchingConfig, get_matching_config
from app.matching.evidence import annotate_expert_evidence_pool
from app.matching.models import ScoredCandidate


def _relevance_score(candidate: ScoredCandidate) -> float:
    return max(
        candidate.intent_match_score,
        candidate.outcome_match_score,
        candidate.expertise_relevance_score,
    )


def _module_score(candidate: ScoredCandidate, key: str) -> float:
    module_scores = candidate.score_explanation.get("moduleScores")
    if isinstance(module_scores, dict):
        value = module_scores.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _retrieval_float(candidate: ScoredCandidate, key: str) -> float:
    value = candidate.candidate.retrievalMetadata.get(key)
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return 0.0


def _semantic_fit_score(candidate: ScoredCandidate) -> float:
    return max(
        _module_score(candidate, "semantic_fit_score"),
        _retrieval_float(candidate, "vectorSimilarity"),
        _retrieval_float(candidate, "lexicalScore"),
    )


def _organic_score(candidate: ScoredCandidate) -> float:
    value = candidate.score_explanation.get("organicScore")
    return float(value) if isinstance(value, (int, float)) else candidate.final_score


def _constraint_violation_score(candidate: ScoredCandidate) -> float:
    value = candidate.score_explanation.get("constraintViolationScore")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _evidence_gate(candidate: ScoredCandidate) -> dict[str, object]:
    gate = candidate.score_explanation.get("evidenceGate")
    return gate if isinstance(gate, dict) else {}


def _evidence_rank(candidate: ScoredCandidate) -> float:
    return {
        "exact": 3.0,
        "strong_adjacent": 2.0,
        "weak_adjacent": 1.0,
        "not_required": 1.0,
    }.get(str(_evidence_gate(candidate).get("level")), 0.0)


def _direct_evidence_score(candidate: ScoredCandidate) -> float:
    value = _evidence_gate(candidate).get("directEvidenceScore")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _preference_fit_score(candidate: ScoredCandidate) -> float:
    value = candidate.score_explanation.get("preferenceFitScore")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _selection_gate_summary(
    candidate: ScoredCandidate,
    selection_mode: str,
    *,
    require_retrieval_confidence: bool,
) -> dict[str, object]:
    return {
        "selectionMode": selection_mode,
        "selectionRelevanceScore": round(_relevance_score(candidate), 4),
        "selectionSemanticFitScore": round(_semantic_fit_score(candidate), 4),
        "selectionPlausibilityScore": round(_plausibility_score(candidate), 4),
        "selectionRetrievalConfidenceScore": round(
            _retrieval_confidence_score(candidate),
            4,
        ),
        "selectionRequiredRetrievalConfidence": require_retrieval_confidence,
        "selectionOrganicScore": round(_organic_score(candidate), 4),
        "constraintViolationScore": round(_constraint_violation_score(candidate), 4),
    }


def _plausibility_score(candidate: ScoredCandidate) -> float:
    return max(_relevance_score(candidate), _semantic_fit_score(candidate))


def _retrieval_confidence_score(candidate: ScoredCandidate) -> float:
    return max(
        _retrieval_float(candidate, "vectorSimilarity"),
        _retrieval_float(candidate, "lexicalScore"),
    )


def _has_retrieval_confidence_pool(
    scored_candidates: list[ScoredCandidate],
    config: MatchingConfig,
) -> bool:
    threshold = config.thresholds.minimum_open_discovery_retrieval_confidence
    return any(
        _retrieval_confidence_score(candidate) >= threshold
        for candidate in scored_candidates
    )


def _applicable_evidence_gate(
    candidate: ScoredCandidate,
    selection_mode: str,
    config: MatchingConfig,
) -> dict[str, object] | None:
    gate = candidate.score_explanation.get("evidenceGate")
    if not config.expert_evidence_gated_matching_enabled or not isinstance(gate, dict):
        return None
    if gate.get("level") == "not_required" and selection_mode not in {
        "open_discovery",
        "quality_first",
        "pending_category_preview",
    }:
        return None
    return gate


def _is_relevant(
    candidate: ScoredCandidate,
    selection_mode: str,
    *,
    require_retrieval_confidence: bool = False,
    config: MatchingConfig,
) -> bool:
    if _constraint_violation_score(candidate) > config.thresholds.maximum_constraint_violation:
        return False
    if (
        selection_mode == "open_discovery"
        and require_retrieval_confidence
        and _retrieval_confidence_score(candidate)
        < config.thresholds.minimum_open_discovery_retrieval_confidence
    ):
        return False
    evidence_gate = _applicable_evidence_gate(candidate, selection_mode, config)
    if evidence_gate is not None:
        return bool(evidence_gate.get("eligible"))

    thresholds = config.thresholds
    relevance_score = _relevance_score(candidate)
    plausibility_score = _plausibility_score(candidate)
    retrieval_confidence = _retrieval_confidence_score(candidate)
    if selection_mode == "open_discovery":
        if require_retrieval_confidence:
            return retrieval_confidence >= thresholds.minimum_open_discovery_retrieval_confidence
        return plausibility_score >= thresholds.minimum_open_discovery_relevance
    if selection_mode == "quality_first":
        return plausibility_score >= thresholds.minimum_open_discovery_relevance
    if selection_mode == "pending_category_preview":
        return (
            plausibility_score >= thresholds.minimum_preview_relevance
            or candidate.final_score >= thresholds.minimum_preview_final_score
        )
    return (
        relevance_score >= thresholds.minimum_specific_relevance
        or _semantic_fit_score(candidate) >= thresholds.minimum_evidence_vector_similarity
    )


def _selection_rejection_reason(
    candidate: ScoredCandidate,
    selection_mode: str,
    *,
    require_retrieval_confidence: bool,
    config: MatchingConfig,
) -> str:
    if _constraint_violation_score(candidate) > config.thresholds.maximum_constraint_violation:
        return "explicit_constraint_violation"
    if (
        selection_mode == "open_discovery"
        and require_retrieval_confidence
        and _retrieval_confidence_score(candidate)
        < config.thresholds.minimum_open_discovery_retrieval_confidence
    ):
        return "below_retrieval_confidence"
    evidence_gate = _applicable_evidence_gate(candidate, selection_mode, config)
    if evidence_gate is not None and not evidence_gate.get("eligible"):
        return "below_evidence_gate"
    if not _is_relevant(
        candidate,
        selection_mode,
        require_retrieval_confidence=require_retrieval_confidence,
        config=config,
    ):
        return "below_relevance_gate"
    return "not_allocated"


def _campaigns_for_slot(
    candidate: ScoredCandidate,
    slot_type: str,
    config: MatchingConfig,
    campaign_placements: dict[str, int],
) -> list:
    relevance = _plausibility_score(candidate)
    floor_for_slot = (
        config.thresholds.minimum_business_slot_relevance
        if slot_type == "business_priority"
        else 0.0
    )
    return sorted(
        [
            campaign
            for campaign in candidate.candidate.activeCampaigns
            if campaign.campaignType != "offer_only"
            and slot_type in campaign.allowedSlotTypes
            and relevance >= max(campaign.relevanceFloor, floor_for_slot)
            and (
                (campaign_placements.get(campaign.id, 0) + 1) / config.result_limit
            ) <= campaign.maximumSlotShare + 0.001
        ],
        key=lambda campaign: (campaign.placementPriority, campaign.id),
        reverse=True,
    )


def _sort_key(candidate: ScoredCandidate, selection_mode: str) -> tuple[float, ...]:
    if selection_mode == "open_discovery":
        if _evidence_gate(candidate).get("level") == "not_required":
            return (
                _module_score(candidate, "quality_trust_score"),
                _organic_score(candidate),
                _module_score(candidate, "expertise_depth_score"),
                candidate.exposure_balancing_score,
            )
        return (
            _evidence_rank(candidate),
            _direct_evidence_score(candidate),
            _retrieval_confidence_score(candidate),
            _plausibility_score(candidate),
            _organic_score(candidate),
            _module_score(candidate, "quality_trust_score"),
            _module_score(candidate, "expertise_depth_score"),
            candidate.exposure_balancing_score,
        )
    if selection_mode == "quality_first":
        return (
            _evidence_rank(candidate),
            _direct_evidence_score(candidate),
            _plausibility_score(candidate),
            _module_score(candidate, "quality_trust_score"),
            _module_score(candidate, "expertise_depth_score"),
            _organic_score(candidate),
            candidate.exposure_balancing_score,
        )
    return (
        _evidence_rank(candidate),
        _direct_evidence_score(candidate),
        _semantic_fit_score(candidate),
        _plausibility_score(candidate),
        _preference_fit_score(candidate),
        _organic_score(candidate),
        _module_score(candidate, "quality_trust_score"),
    )


def _with_selection(
    candidate: ScoredCandidate,
    *,
    slot_type: str,
    slot_reason: str,
    campaign=None,
    sponsored: bool = False,
) -> ScoredCandidate:
    return candidate.model_copy(
        update={
            "selected": True,
            "slot_type": slot_type,
            "selected_campaign": campaign,
            "sponsored": sponsored,
            "placement_priority": (
                min(1.0, campaign.placementPriority / 10_000)
                if campaign is not None and sponsored
                else 0.0
            ),
            "assignment_probability": 1.0,
            "score_explanation": {
                **candidate.score_explanation,
                "slotReason": slot_reason,
                "campaignDecision": (
                    {
                        "campaignId": campaign.id,
                        "campaignType": campaign.campaignType,
                        "placementPriority": campaign.placementPriority,
                        "sponsored": sponsored,
                        "disclosureLabel": campaign.disclosureLabel,
                        "hasOffer": campaign.offerPolicy is not None,
                        "assignmentProbability": 1.0,
                    }
                    if campaign is not None
                    else None
                ),
            },
        }
    )


def _industry_signature(candidate: ScoredCandidate) -> set[str]:
    values = [
        candidate.candidate.industry or "",
        *candidate.candidate.industryTags,
        *candidate.candidate.expertise,
    ]
    return {value.strip().lower() for value in values if value.strip()}


def _diversity_score(candidate: ScoredCandidate, selected: list[ScoredCandidate]) -> float:
    if not selected:
        return 0.0
    candidate_signature = _industry_signature(candidate)
    if not candidate_signature:
        return 0.0
    max_overlap = 0.0
    for selected_candidate in selected:
        selected_signature = _industry_signature(selected_candidate)
        if not selected_signature:
            continue
        overlap = len(candidate_signature.intersection(selected_signature)) / max(
            len(candidate_signature.union(selected_signature)),
            1,
        )
        max_overlap = max(max_overlap, overlap)
    return 1.0 - max_overlap


def select_slots(
    scored_candidates: list[ScoredCandidate],
    *,
    selection_mode: str = "standard",
    max_selected_count: int | None = None,
    config: MatchingConfig | None = None,
) -> list[ScoredCandidate]:
    config = config or get_matching_config()
    selected_limit = config.result_limit if max_selected_count is None else max_selected_count
    selected_limit = max(1, min(config.result_limit, selected_limit))
    if config.expert_evidence_gated_matching_enabled:
        scored_candidates = annotate_expert_evidence_pool(
            scored_candidates,
            selection_mode=selection_mode,
            config=config,
        )
    require_retrieval_confidence = (
        selection_mode == "open_discovery"
        and _has_retrieval_confidence_pool(scored_candidates, config)
    )
    organically_sorted = sorted(
        scored_candidates,
        key=lambda item: _sort_key(item, selection_mode),
        reverse=True,
    )
    relevant = [
        candidate
        for candidate in organically_sorted
        if _is_relevant(
            candidate,
            selection_mode,
            require_retrieval_confidence=require_retrieval_confidence,
            config=config,
        )
    ]

    if not relevant:
        return [
            candidate.model_copy(
                update={
                    "selected": False,
                    "slot_type": None,
                    "score_explanation": {
                        **candidate.score_explanation,
                        **_selection_gate_summary(
                            candidate,
                            selection_mode,
                            require_retrieval_confidence=require_retrieval_confidence,
                        ),
                        "selectionRejectedReason": _selection_rejection_reason(
                            candidate,
                            selection_mode,
                            require_retrieval_confidence=require_retrieval_confidence,
                            config=config,
                        ),
                    },
                }
            )
            for candidate in organically_sorted
        ]

    selected: list[ScoredCandidate] = []
    remaining = list(relevant)
    promoted_count = 0
    campaign_placements: dict[str, int] = {}
    promoted_share_limit = floor(config.result_limit * config.maximum_promoted_share + 1e-9)
    promoted_limit = min(config.maximum_promoted_slots, promoted_share_limit)

    for requested_slot in config.slots[:selected_limit]:
        if not remaining:
            break
        chosen: ScoredCandidate
        actual_slot = requested_slot
        campaign = None
        sponsored = False

        if requested_slot == "business_priority" and promoted_count < promoted_limit:
            commercial = [
                (candidate, candidate_campaign)
                for candidate in remaining
                for candidate_campaign in _campaigns_for_slot(
                    candidate,
                    "business_priority",
                    config,
                    campaign_placements,
                )[:1]
            ]
            if commercial:
                chosen, campaign = max(
                    commercial,
                    key=lambda item: (
                        item[1].placementPriority,
                        _evidence_rank(item[0]),
                        _direct_evidence_score(item[0]),
                        _organic_score(item[0]),
                    ),
                )
                promoted_count += 1
                campaign_placements[campaign.id] = (
                    campaign_placements.get(campaign.id, 0) + 1
                )
                sponsored = True
            else:
                chosen = remaining[0]
                actual_slot = "organic_next"
        elif requested_slot == "complementary":
            chosen = max(
                remaining,
                key=lambda item: (
                    _evidence_rank(item),
                    _direct_evidence_score(item),
                    _retrieval_confidence_score(item),
                    _preference_fit_score(item),
                    _diversity_score(item, selected),
                    _organic_score(item),
                ),
            )
        elif requested_slot == "discovery" and promoted_count < promoted_limit:
            discovery = [
                (candidate, candidate_campaign)
                for candidate in remaining
                for candidate_campaign in _campaigns_for_slot(
                    candidate,
                    "discovery",
                    config,
                    campaign_placements,
                )[:1]
            ]
            if discovery:
                chosen, campaign = max(
                    discovery,
                    key=lambda item: (
                        item[1].placementPriority,
                        item[0].exposure_balancing_score,
                        _organic_score(item[0]),
                    ),
                )
                sponsored = True
                promoted_count += 1
                campaign_placements[campaign.id] = (
                    campaign_placements.get(campaign.id, 0) + 1
                )
            else:
                chosen = max(
                    remaining,
                    key=lambda item: (item.exposure_balancing_score, _organic_score(item)),
                )
        elif requested_slot == "discovery":
            chosen = max(
                remaining,
                key=lambda item: (item.exposure_balancing_score, _organic_score(item)),
            )
        else:
            chosen = remaining[0]

        selected.append(
            _with_selection(
                chosen,
                slot_type=actual_slot,
                slot_reason=(
                    "Eligible campaign placement within configured relevance and exposure caps."
                    if sponsored
                    else "Highest remaining organic candidate for this configured slot."
                ),
                campaign=campaign,
                sponsored=sponsored,
            )
        )
        remaining = [
            item
            for item in remaining
            if item.candidate.mentorProfileId != chosen.candidate.mentorProfileId
        ]

    selected_ids = {candidate.candidate.mentorProfileId for candidate in selected}
    selected = [
        candidate.model_copy(
            update={
                "score_explanation": {
                    **candidate.score_explanation,
                    **_selection_gate_summary(
                        candidate,
                        selection_mode,
                        require_retrieval_confidence=require_retrieval_confidence,
                    ),
                    "selectedSlotType": candidate.slot_type,
                    "selectionRejectedReason": None,
                }
            }
        )
        for candidate in selected
    ]
    unselected = [
        candidate.model_copy(
            update={
                "selected": False,
                "slot_type": None,
                "score_explanation": {
                    **candidate.score_explanation,
                    **_selection_gate_summary(
                        candidate,
                        selection_mode,
                        require_retrieval_confidence=require_retrieval_confidence,
                    ),
                    "selectedSlotType": None,
                    "slotReason": None,
                    "selectionRejectedReason": _selection_rejection_reason(
                        candidate,
                        selection_mode,
                        require_retrieval_confidence=require_retrieval_confidence,
                        config=config,
                    ),
                },
            }
        )
        for candidate in organically_sorted
        if candidate.candidate.mentorProfileId not in selected_ids
    ]
    return [*selected, *unselected]
