from typing import Any

from pydantic import BaseModel, Field


class PlatformBoostRule(BaseModel):
    id: str
    mentorProfileId: str
    ruleType: str
    categoryScope: dict[str, Any] = Field(default_factory=dict)
    priorityMultiplier: float
    inclusionPercentageCap: int
    maxImpressions: int | None = None
    startsAt: str
    expiresAt: str
    status: str
    reason: str


class PlatformOfferPolicy(BaseModel):
    discountType: str
    discountValue: int
    currency: str | None = None
    minimumFinalHourlyRateMinor: int = 0
    maximumDiscountMinor: int | None = None
    mentorDiscountShareBps: int = 0
    validityMinutes: int
    maxRedemptions: int = 1
    sessionTypes: list[str] = Field(default_factory=lambda: ["PAID"])


class PlatformCampaign(BaseModel):
    id: str
    name: str
    campaignType: str
    allowedSlotTypes: list[str] = Field(default_factory=list)
    relevanceFloor: float
    placementPriority: int = 0
    maximumSlotShare: float
    globalOfferCap: int | None = None
    perUserOfferCap: int | None = None
    globalRedemptionCap: int | None = None
    discountBudgetMinor: int | None = None
    issuedOffers: int = 0
    redeemedOffers: int = 0
    committedDiscountMinor: int = 0
    disclosureLabel: str | None = None
    fundingSource: str | None = None
    offerPolicy: PlatformOfferPolicy | None = None
    startsAt: str
    expiresAt: str


class PlatformRecommendationOffer(BaseModel):
    id: str
    listHourlyRateMinor: int
    discountMinor: int
    finalHourlyRateMinor: int
    currency: str
    expiresAt: str
    label: str
    fundingSource: str


class CandidateMetrics(BaseModel):
    completedSessions: int = 0
    cancelledSessions: int = 0
    avgReviewScore: float = 0.0
    reviewCount: int = 0
    recentImpressions7d: int = 0
    recentClicks7d: int = 0
    recentBookings30d: int = 0
    recentCompletions90d: int = 0
    approvedContentCount: int = 0
    courseCount: int = 0
    lastShownAt: str | None = None


class PlatformCandidate(BaseModel):
    mentorProfileId: str
    mentorUserId: str
    name: str
    title: str | None = None
    company: str | None = None
    industry: str | None = None
    headline: str | None = None
    about: str | None = None
    isExpert: bool = False
    image: str | None = None
    location: str | None = None
    hourlyRate: float | None = None
    currency: str | None = None
    experienceYears: int | None = None
    expertise: list[str] = Field(default_factory=list)
    intentTags: list[str] = Field(default_factory=list)
    outcomeTags: list[str] = Field(default_factory=list)
    industryTags: list[str] = Field(default_factory=list)
    personaFitTags: list[str] = Field(default_factory=list)
    allocationSnapshot: dict[str, Any] = Field(default_factory=dict)
    metadataQualityStatus: str = "derived_v1"
    eligibility: dict[str, Any] = Field(default_factory=dict)
    retrievalMetadata: dict[str, Any] = Field(default_factory=dict)
    metrics: CandidateMetrics = Field(default_factory=CandidateMetrics)
    activeBoostRules: list[PlatformBoostRule] = Field(default_factory=list)
    activeCampaigns: list[PlatformCampaign] = Field(default_factory=list)


class ScoredCandidate(BaseModel):
    candidate: PlatformCandidate
    intent_match_score: float
    outcome_match_score: float
    persona_match_score: float
    expertise_relevance_score: float
    conversion_probability_score: float
    admin_priority_score: float
    exposure_balancing_score: float
    final_score: float
    organic_score: float = 0.0
    placement_priority: float = 0.0
    selected_campaign: PlatformCampaign | None = None
    sponsored: bool = False
    assignment_probability: float = 1.0
    offer: PlatformRecommendationOffer | None = None
    selected: bool = False
    slot_type: str | None = None
    score_explanation: dict[str, Any] = Field(default_factory=dict)


class PlatformResourceCandidate(BaseModel):
    resourceId: str
    resourceType: str
    title: str
    description: str | None = None
    href: str
    source: str = "courses"
    visibility: str = "public"
    providerName: str | None = None
    category: str | None = None
    difficulty: str | None = None
    durationMinutes: int | None = None
    price: float | None = None
    currency: str | None = None
    image: str | None = None
    tags: list[str] = Field(default_factory=list)
    learningOutcomes: list[str] = Field(default_factory=list)
    intentTags: list[str] = Field(default_factory=list)
    outcomeTags: list[str] = Field(default_factory=list)
    avgRating: float = 0.0
    reviewCount: int = 0
    enrollmentCount: int = 0
    retrievalMetadata: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredResourceCandidate(BaseModel):
    candidate: PlatformResourceCandidate
    intent_match_score: float
    outcome_match_score: float
    context_relevance_score: float
    quality_score: float
    accessibility_score: float
    final_score: float
    selected: bool = False
    slot_type: str | None = None
    score_explanation: dict[str, Any] = Field(default_factory=dict)
