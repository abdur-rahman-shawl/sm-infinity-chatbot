from dataclasses import replace

import pytest

from app.matching.allocation import select_slots
from app.matching.config import (
    MatchingConfig,
    matching_config_from_policy_snapshot,
)
from app.matching.models import (
    CandidateMetrics,
    PlatformCampaign,
    PlatformCandidate,
    PlatformOfferPolicy,
    ScoredCandidate,
)
from app.matching.scoring import score_candidate


def policy_snapshot(*, boost_score: float = 0.0) -> dict:
    config = MatchingConfig()
    weights = {**config.weights.as_dict(), "boost_score": boost_score}
    return {
        "id": "e0b5dcf8-5b34-46f9-9a34-e800442ba7ed",
        "hash": "a" * 64,
        "taxonomyVersionId": None,
        "payload": {
            "schemaVersion": 1,
            "algorithmVersion": "infinity-matchmaking-v9",
            "scope": {
                "surface": "ai_chat",
                "candidateType": "mentor",
                "market": "default",
            },
            "scoring": {
                "weights": weights,
                "thresholds": config.thresholds.__dict__,
                "priors": config.priors.as_dict(),
                "evidenceGated": False,
            },
            "allocation": {
                "resultLimit": 3,
                "slots": ["organic_best", "business_priority", "complementary"],
                "maximumPromotedSlots": 1,
                "maximumPromotedShare": 0.34,
                "maximumDiscoverySlots": 1,
            },
        },
    }


def scored_candidate(
    profile_id: str,
    organic_score: float,
    *,
    campaign: PlatformCampaign | None = None,
    admin_priority: float = 0.0,
) -> ScoredCandidate:
    return ScoredCandidate(
        candidate=PlatformCandidate(
            mentorProfileId=profile_id,
            mentorUserId=f"user-{profile_id}",
            name=profile_id,
            industry="technology",
            expertise=["software engineering"],
            activeCampaigns=[campaign] if campaign else [],
            retrievalMetadata={"vectorSimilarity": organic_score},
        ),
        intent_match_score=organic_score,
        outcome_match_score=organic_score,
        persona_match_score=0.5,
        expertise_relevance_score=organic_score,
        conversion_probability_score=0.5,
        admin_priority_score=admin_priority,
        exposure_balancing_score=0.5,
        final_score=organic_score,
        organic_score=organic_score,
        score_explanation={
            "organicScore": organic_score,
            "constraintViolationScore": 0.0,
            "preferenceFitScore": 0.5,
            "moduleScores": {
                "semantic_fit_score": organic_score,
                "quality_trust_score": organic_score,
                "expertise_depth_score": organic_score,
            },
        },
    )


def test_policy_snapshot_is_strict_and_rejects_commercial_scoring_weight() -> None:
    config = matching_config_from_policy_snapshot(
        policy_snapshot(),
        expected_candidate_type="mentor",
    )
    assert config.policy_hash == "a" * 64
    assert config.slots[0] == "organic_best"

    with pytest.raises(ValueError, match="commercial boost weight"):
        matching_config_from_policy_snapshot(
            policy_snapshot(boost_score=0.1),
            expected_candidate_type="mentor",
        )

    unsupported = policy_snapshot()
    unsupported["payload"]["algorithmVersion"] = "future-matching-algorithm"
    with pytest.raises(ValueError, match="unsupported matching algorithm"):
        matching_config_from_policy_snapshot(
            unsupported,
            expected_candidate_type="mentor",
        )


def test_cold_start_uses_policy_priors_without_outscoring_strong_evidence() -> None:
    config = matching_config_from_policy_snapshot(
        policy_snapshot(),
        expected_candidate_type="mentor",
    )
    new_mentor = PlatformCandidate(
        mentorProfileId="new-mentor",
        mentorUserId="new-user",
        name="New mentor",
        expertise=["software engineering"],
        title="Software mentor",
        about="Helps engineers grow into senior roles.",
    )
    established_mentor = new_mentor.model_copy(
        update={
            "mentorProfileId": "established-mentor",
            "mentorUserId": "established-user",
            "metrics": CandidateMetrics(
                completedSessions=20,
                avgReviewScore=5,
                reviewCount=20,
                recentImpressions7d=20,
                recentClicks7d=8,
            ),
        }
    )

    new_score = score_candidate({}, new_mentor, config=config)
    established_score = score_candidate({}, established_mentor, config=config)

    assert new_score.conversion_probability_score > 0
    assert (
        new_score.score_explanation["behavioralEvidence"]["reviewScore"]["confidence"]
        == 0
    )
    assert (
        established_score.score_explanation["moduleScores"]["quality_trust_score"]
        > new_score.score_explanation["moduleScores"]["quality_trust_score"]
    )

def test_campaign_can_occupy_only_its_bounded_business_slot() -> None:
    campaign = PlatformCampaign(
        id="campaign-one",
        name="Sponsored mentor",
        campaignType="paid_boost",
        allowedSlotTypes=["business_priority"],
        relevanceFloor=0.35,
        placementPriority=500,
        maximumSlotShare=0.34,
        disclosureLabel="Sponsored",
        startsAt="2026-08-21T00:00:00Z",
        expiresAt="2026-09-21T00:00:00Z",
    )
    config = replace(
        matching_config_from_policy_snapshot(
            policy_snapshot(),
            expected_candidate_type="mentor",
        ),
        expert_evidence_gated_matching_enabled=False,
    )
    results = select_slots(
        [
            scored_candidate("best-organic", 0.9),
            scored_candidate("sponsored", 0.7, campaign=campaign, admin_priority=1.0),
            scored_candidate("third", 0.6),
        ],
        selection_mode="quality_first",
        config=config,
    )

    selected = [candidate for candidate in results if candidate.selected]
    assert selected[0].candidate.mentorProfileId == "best-organic"
    assert selected[0].slot_type == "organic_best"
    assert selected[0].sponsored is False
    assert selected[1].candidate.mentorProfileId == "sponsored"
    assert selected[1].slot_type == "business_priority"
    assert selected[1].sponsored is True


def test_offer_only_campaign_never_changes_slot_placement() -> None:
    campaign = PlatformCampaign(
        id="offer-only",
        name="Offer without placement",
        campaignType="offer_only",
        allowedSlotTypes=["business_priority"],
        relevanceFloor=0.35,
        placementPriority=10_000,
        maximumSlotShare=0.34,
        fundingSource="platform",
        offerPolicy=PlatformOfferPolicy(
            discountType="percentage",
            discountValue=1_000,
            validityMinutes=60,
        ),
        startsAt="2026-08-21T00:00:00Z",
        expiresAt="2026-09-21T00:00:00Z",
    )
    config = replace(
        matching_config_from_policy_snapshot(
            policy_snapshot(),
            expected_candidate_type="mentor",
        ),
        expert_evidence_gated_matching_enabled=False,
    )
    results = select_slots(
        [
            scored_candidate("best-organic", 0.9),
            scored_candidate("offer-candidate", 0.7, campaign=campaign),
        ],
        selection_mode="quality_first",
        config=config,
    )

    selected = [candidate for candidate in results if candidate.selected]
    assert selected[1].candidate.mentorProfileId == "offer-candidate"
    assert selected[1].slot_type == "organic_next"
    assert selected[1].selected_campaign is None
    assert selected[1].sponsored is False


def test_campaign_driven_discovery_cannot_bypass_promoted_share_cap() -> None:
    business_campaign = PlatformCampaign(
        id="business-campaign",
        name="Business placement",
        campaignType="paid_boost",
        allowedSlotTypes=["business_priority"],
        relevanceFloor=0.35,
        placementPriority=500,
        maximumSlotShare=0.34,
        disclosureLabel="Sponsored",
        startsAt="2026-08-21T00:00:00Z",
        expiresAt="2026-09-21T00:00:00Z",
    )
    discovery_campaign = PlatformCampaign(
        id="discovery-campaign",
        name="Discovery placement",
        campaignType="discovery",
        allowedSlotTypes=["discovery"],
        relevanceFloor=0.35,
        placementPriority=1_000,
        maximumSlotShare=0.34,
        disclosureLabel="Sponsored",
        startsAt="2026-08-21T00:00:00Z",
        expiresAt="2026-09-21T00:00:00Z",
    )
    config = replace(
        matching_config_from_policy_snapshot(
            policy_snapshot(),
            expected_candidate_type="mentor",
        ),
        slots=("organic_best", "business_priority", "discovery"),
        expert_evidence_gated_matching_enabled=False,
    )
    results = select_slots(
        [
            scored_candidate("best-organic", 0.9),
            scored_candidate("business", 0.8, campaign=business_campaign),
            scored_candidate("discovery", 0.7, campaign=discovery_campaign),
        ],
        selection_mode="quality_first",
        config=config,
    )

    selected = [candidate for candidate in results if candidate.selected]
    assert sum(candidate.sponsored for candidate in selected) == 1
    assert selected[1].candidate.mentorProfileId == "business"
    assert selected[2].candidate.mentorProfileId == "discovery"
    assert selected[2].sponsored is False


def test_single_campaign_cannot_exceed_its_result_share_across_slot_types() -> None:
    campaign = PlatformCampaign(
        id="multi-slot-campaign",
        name="Bounded placement",
        campaignType="paid_boost",
        allowedSlotTypes=["business_priority", "discovery"],
        relevanceFloor=0.35,
        placementPriority=1_000,
        maximumSlotShare=0.34,
        disclosureLabel="Sponsored",
        startsAt="2026-08-21T00:00:00Z",
        expiresAt="2026-09-21T00:00:00Z",
    )
    config = replace(
        matching_config_from_policy_snapshot(
            policy_snapshot(),
            expected_candidate_type="mentor",
        ),
        slots=("organic_best", "business_priority", "discovery"),
        maximum_promoted_slots=2,
        maximum_promoted_share=0.67,
        expert_evidence_gated_matching_enabled=False,
    )
    results = select_slots(
        [
            scored_candidate("best-organic", 0.9),
            scored_candidate("campaign-one", 0.8, campaign=campaign),
            scored_candidate("campaign-two", 0.7, campaign=campaign),
        ],
        selection_mode="quality_first",
        config=config,
    )

    selected = [candidate for candidate in results if candidate.selected]
    assert sum(candidate.sponsored for candidate in selected) == 1
    assert selected[1].sponsored is True
    assert selected[2].sponsored is False


def test_commercial_priority_does_not_break_open_discovery_organic_order() -> None:
    config = replace(
        matching_config_from_policy_snapshot(
            policy_snapshot(),
            expected_candidate_type="mentor",
        ),
        slots=("organic_best", "organic_next", "complementary"),
        maximum_promoted_slots=0,
        maximum_promoted_share=0,
        expert_evidence_gated_matching_enabled=False,
    )
    results = select_slots(
        [
            scored_candidate("strong", 0.8),
            scored_candidate("commercial-tie-break", 0.4, admin_priority=1.0),
        ],
        selection_mode="open_discovery",
        config=config,
    )
    selected = [candidate for candidate in results if candidate.selected]
    assert selected[0].candidate.mentorProfileId == "strong"
