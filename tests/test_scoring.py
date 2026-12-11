from app.matching.models import CandidateMetrics, PlatformCandidate
from app.matching.scoring import score_candidate


def test_scoring_preserves_required_formula_shape():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-1",
        mentorUserId="user-1",
        name="Mentor",
        expertise=["career growth", "leadership"],
        intentTags=["career_growth"],
        outcomeTags=["clarity", "promotion"],
        personaFitTags=["mid_career_professional"],
        industryTags=["technology"],
        qualityScore=0.8,
        conversionScore=0.7,
        metrics=CandidateMetrics(
            completedSessions=8,
            avgReviewScore=4.6,
            reviewCount=12,
            recentBookings30d=3,
            recentCompletions90d=6,
        ),
    )
    signal_snapshot = {
        "intents": ["career_growth"],
        "outcomes": ["clarity", "promotion"],
        "stage": "mid_career_professional",
        "industries": ["technology"],
        "constraints": ["uncertainty"],
    }

    scored = score_candidate(signal_snapshot, candidate)

    assert 0 <= scored.intent_match_score <= 1
    assert 0 <= scored.outcome_match_score <= 1
    assert 0 <= scored.persona_match_score <= 1
    assert 0 <= scored.expertise_relevance_score <= 1
    assert 0 <= scored.conversion_probability_score <= 1
    assert 0 <= scored.admin_priority_score <= 1
    assert 0 <= scored.exposure_balancing_score <= 1
    assert scored.final_score > 0.55
    assert scored.score_explanation["matched_intents"] == ["career_growth"]
    assert scored.score_explanation["matched_outcomes"] == ["clarity", "promotion"]
    assert "reasonSummary" not in scored.score_explanation


def test_nice_to_have_is_diagnostic_and_does_not_raise_weighted_relevance():
    candidate = PlatformCandidate(
        mentorProfileId="preference-mentor",
        mentorUserId="preference-user",
        name="Preference Mentor",
        expertise=["interview preparation"],
        retrievalMetadata={"vectorSimilarity": 0.65},
    )

    without_preference = score_candidate(
        {"canonical_domains": ["graduate education"]},
        candidate,
    )
    with_preference = score_candidate(
        {
            "canonical_domains": ["graduate education"],
            "nice_to_have": ["interview preparation"],
        },
        candidate,
    )

    assert with_preference.final_score == without_preference.final_score
    assert without_preference.score_explanation["preferenceFitScore"] == 0.0
    assert with_preference.score_explanation["preferenceFitScore"] > 0.0


def test_irrelevant_candidate_does_not_get_admin_rescue():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-2",
        mentorUserId="user-2",
        name="Irrelevant Mentor",
        expertise=["manufacturing"],
        intentTags=["manufacturing"],
        outcomeTags=["business_growth"],
        personaFitTags=["enterprise_leader"],
        industryTags=["industrial"],
        activeBoostRules=[
            {
                "id": "rule-1",
                "mentorProfileId": "mentor-2",
                "ruleType": "featured",
                "categoryScope": {"intents": ["career_growth"]},
                "priorityMultiplier": 2.0,
                "inclusionPercentageCap": 20,
                "maxImpressions": None,
                "startsAt": "2026-01-01T00:00:00Z",
                "expiresAt": "2027-01-01T00:00:00Z",
                "status": "active",
                "reason": "campaign",
            }
        ],
    )
    signal_snapshot = {
        "intents": ["career_growth"],
        "outcomes": ["clarity"],
        "stage": "mid_career_professional",
    }

    scored = score_candidate(signal_snapshot, candidate)

    assert scored.intent_match_score == 0
    assert scored.expertise_relevance_score == 0
    assert scored.admin_priority_score == 0


def test_admin_boost_respects_caps_and_impression_limits():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-3",
        mentorUserId="user-3",
        name="Capped Mentor",
        expertise=["career growth", "leadership"],
        intentTags=["career_growth"],
        outcomeTags=["clarity"],
        metrics=CandidateMetrics(
            recentImpressions7d=8,
        ),
        activeBoostRules=[
            {
                "id": "rule-2",
                "mentorProfileId": "mentor-3",
                "ruleType": "featured",
                "categoryScope": {"intents": ["career_growth"]},
                "priorityMultiplier": 2.0,
                "inclusionPercentageCap": 25,
                "maxImpressions": 10,
                "startsAt": "2026-01-01T00:00:00Z",
                "expiresAt": "2027-01-01T00:00:00Z",
                "status": "active",
                "reason": "campaign",
            }
        ],
    )

    scored = score_candidate(
        {
            "intents": ["career_growth"],
            "outcomes": ["clarity"],
            "stage": "mid_career_professional",
        },
        candidate,
    )

    assert 0 < scored.admin_priority_score < 0.3


def test_canonical_domain_signals_match_candidate_industry_without_raw_overlap():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-4",
        mentorUserId="user-4",
        name="Technical Mentor",
        expertise=["software architecture", "engineering leadership"],
        intentTags=["expert_guidance"],
        outcomeTags=["clarity"],
        industryTags=["technology"],
        industry="technology",
        qualityScore=0.8,
        conversionScore=0.5,
    )

    scored = score_candidate(
        {
            "mentor_category": ["computer"],
            "canonical_domains": ["technology"],
            "industries": ["technology", "software engineering", "computer science"],
            "expertise_keywords": [
                "software",
                "programming",
                "computer science",
            ],
        },
        candidate,
    )

    assert scored.expertise_relevance_score >= 0.3
    assert "technology" in scored.score_explanation["matched_industries"]
    assert scored.score_explanation["matched_canonical_domains"] == ["technology"]


def test_vector_similarity_participates_in_semantic_fit():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-5",
        mentorUserId="user-5",
        name="Vector Matched Mentor",
        expertise=["analytics"],
        retrievalMetadata={
            "vectorSimilarity": 0.83,
            "lexicalScore": 0.31,
        },
    )

    scored = score_candidate({"intents": ["data science"]}, candidate)

    assert scored.score_explanation["moduleScores"]["semantic_fit_score"] == 0.83
    assert scored.expertise_relevance_score == 0
    assert scored.score_explanation["retrieval"]["vectorSimilarity"] == 0.83


def test_scoped_boost_fails_closed_when_the_request_is_outside_its_scope():
    candidate = PlatformCandidate(
        mentorProfileId="mentor-scoped",
        mentorUserId="user-scoped",
        name="Scoped Mentor",
        expertise=["data engineering"],
        intentTags=["technical_growth"],
        activeBoostRules=[
            {
                "id": "rule-scoped",
                "mentorProfileId": "mentor-scoped",
                "ruleType": "featured",
                "categoryScope": {"intents": ["career_growth"]},
                "priorityMultiplier": 2.0,
                "inclusionPercentageCap": 100,
                "maxImpressions": None,
                "startsAt": "2026-01-01T00:00:00Z",
                "expiresAt": "2027-01-01T00:00:00Z",
                "status": "active",
                "reason": "scoped campaign",
            }
        ],
    )

    scored = score_candidate(
        {
            "intents": ["technical_growth"],
            "canonical_domains": ["data engineering"],
        },
        candidate,
    )

    assert scored.expertise_relevance_score > 0
    assert scored.admin_priority_score == 0


def test_boost_is_traced_but_excluded_from_the_organic_score():
    base = PlatformCandidate(
        mentorProfileId="mentor-organic",
        mentorUserId="user-organic",
        name="Organic Mentor",
        expertise=["leadership"],
        intentTags=["leadership"],
    )
    boosted = PlatformCandidate.model_validate(
        {
            **base.model_dump(mode="json"),
            "activeBoostRules": [
                {
                    "id": "rule-organic",
                    "mentorProfileId": "mentor-organic",
                    "ruleType": "featured",
                    "categoryScope": {},
                    "priorityMultiplier": 2.0,
                    "inclusionPercentageCap": 100,
                    "maxImpressions": None,
                    "startsAt": "2026-01-01T00:00:00Z",
                    "expiresAt": "2027-01-01T00:00:00Z",
                    "status": "active",
                    "reason": "campaign",
                }
            ],
        }
    )

    unboosted_score = score_candidate({"intents": ["leadership"]}, base)
    boosted_score = score_candidate({"intents": ["leadership"]}, boosted)

    assert boosted_score.admin_priority_score > 0
    assert boosted_score.final_score > unboosted_score.final_score
    assert (
        boosted_score.score_explanation["organicScore"]
        == unboosted_score.score_explanation["organicScore"]
    )


def test_matching_weights_can_be_overridden_by_env(monkeypatch):
    candidate = PlatformCandidate(
        mentorProfileId="mentor-6",
        mentorUserId="user-6",
        name="Configurable Mentor",
        expertise=["data science"],
        industryTags=["data science"],
        retrievalMetadata={"score": 0.7},
    )
    monkeypatch.setenv(
        "INFINITY_AI_MATCHING_WEIGHTS_JSON",
        '{"relevance_score":1,"semantic_fit_score":0,"expertise_depth_score":0,'
        '"persona_fit_score":0,"quality_trust_score":0,"availability_score":0,'
        '"price_fit_score":0,"conversion_score":0,"boost_score":0,'
        '"exposure_fairness_score":0}',
    )

    scored = score_candidate({"industries": ["data science"]}, candidate)

    assert scored.final_score == scored.score_explanation["moduleScores"]["relevance_score"]
    assert scored.score_explanation["weights"]["relevance_score"] == 1
