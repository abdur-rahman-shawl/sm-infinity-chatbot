from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any


MATCHING_ALGORITHM_VERSION = "infinity-matchmaking-v10"
SUPPORTED_MATCHING_ALGORITHM_VERSIONS = {
    "infinity-matchmaking-v9",
    MATCHING_ALGORITHM_VERSION,
}


@dataclass(frozen=True)
class MatchingThresholds:
    minimum_specific_relevance: float = 0.30
    minimum_preview_relevance: float = 0.08
    minimum_preview_final_score: float = 0.04
    minimum_business_slot_relevance: float = 0.35
    minimum_open_discovery_relevance: float = 0.08
    minimum_open_discovery_retrieval_confidence: float = 0.18
    minimum_resource_relevance: float = 0.18
    minimum_resource_vector_only_relevance: float = 0.60
    minimum_expert_vector_only_relevance: float = 0.60
    minimum_resource_metadata_quality: float = 0.45
    minimum_evidence_vector_similarity: float = 0.72
    maximum_evidence_term_prevalence: float = 0.65
    minimum_evidence_prevalence_pool_size: float = 8.0
    maximum_constraint_violation: float = 0.0


@dataclass(frozen=True)
class MatchingWeights:
    relevance_score: float = 0.28
    semantic_fit_score: float = 0.14
    expertise_depth_score: float = 0.12
    persona_fit_score: float = 0.08
    quality_trust_score: float = 0.13
    availability_score: float = 0.06
    price_fit_score: float = 0.04
    conversion_score: float = 0.07
    boost_score: float = 0.0
    exposure_fairness_score: float = 0.08

    def as_dict(self) -> dict[str, float]:
        return {
            "relevance_score": self.relevance_score,
            "semantic_fit_score": self.semantic_fit_score,
            "expertise_depth_score": self.expertise_depth_score,
            "persona_fit_score": self.persona_fit_score,
            "quality_trust_score": self.quality_trust_score,
            "availability_score": self.availability_score,
            "price_fit_score": self.price_fit_score,
            "conversion_score": self.conversion_score,
            "boost_score": self.boost_score,
            "exposure_fairness_score": self.exposure_fairness_score,
        }


@dataclass(frozen=True)
class MatchingPriors:
    review_score_mean: float = 0.50
    review_score_strength: float = 5.0
    session_completion_mean: float = 0.50
    session_completion_strength: float = 5.0
    engagement_rate_mean: float = 0.05
    engagement_rate_strength: float = 20.0

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class MatchingConfig:
    algorithm_version: str = MATCHING_ALGORITHM_VERSION
    policy_version_id: str | None = None
    policy_hash: str | None = None
    taxonomy_version_id: str | None = None
    weights: MatchingWeights = field(default_factory=MatchingWeights)
    thresholds: MatchingThresholds = field(default_factory=MatchingThresholds)
    priors: MatchingPriors = field(default_factory=MatchingPriors)
    result_limit: int = 3
    slots: tuple[str, ...] = ("organic_best", "business_priority", "complementary")
    maximum_promoted_slots: int = 1
    maximum_promoted_share: float = 0.34
    maximum_discovery_slots: int = 1
    evidence_gated_matching_enabled: bool = True
    expert_evidence_gated_matching_enabled: bool = True


DEFAULT_MATCHING_CONFIG = MatchingConfig()


def _validated_float_map(raw: str | None, allowed_keys: set[str], label: str) -> dict[str, float]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")

    values: dict[str, float] = {}
    for key, value in parsed.items():
        if key not in allowed_keys:
            raise ValueError(f"{label} includes unsupported key: {key}")
        if not isinstance(value, (int, float)):
            raise ValueError(f"{label}.{key} must be numeric")
        values[key] = float(value)
    return values


def load_matching_config_from_env(env: dict[str, str] | None = None) -> MatchingConfig:
    source: dict[str, Any] = dict(os.environ if env is None else env)
    weight_overrides = _validated_float_map(
        source.get("INFINITY_AI_MATCHING_WEIGHTS_JSON"),
        set(MatchingWeights().as_dict().keys()),
        "INFINITY_AI_MATCHING_WEIGHTS_JSON",
    )
    threshold_overrides = _validated_float_map(
        source.get("INFINITY_AI_MATCHING_THRESHOLDS_JSON"),
        set(MatchingThresholds().__dict__.keys()),
        "INFINITY_AI_MATCHING_THRESHOLDS_JSON",
    )
    prior_overrides = _validated_float_map(
        source.get("INFINITY_AI_MATCHING_PRIORS_JSON"),
        set(MatchingPriors().as_dict()),
        "INFINITY_AI_MATCHING_PRIORS_JSON",
    )

    weights = MatchingWeights(**{**MatchingWeights().__dict__, **weight_overrides})
    thresholds = MatchingThresholds(**{**MatchingThresholds().__dict__, **threshold_overrides})
    priors = MatchingPriors(**{**MatchingPriors().__dict__, **prior_overrides})
    return MatchingConfig(
        algorithm_version=source.get("INFINITY_AI_MATCHING_ALGORITHM_VERSION")
        or MATCHING_ALGORITHM_VERSION,
        weights=weights,
        thresholds=thresholds,
        priors=priors,
        evidence_gated_matching_enabled=(
            DEFAULT_MATCHING_CONFIG.evidence_gated_matching_enabled
            if source.get("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED") is None
            else _bool(source.get("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED"))
        ),
        expert_evidence_gated_matching_enabled=(
            _bool(source.get("INFINITY_AI_EXPERT_EVIDENCE_GATED_MATCHING_ENABLED"))
            if source.get("INFINITY_AI_EXPERT_EVIDENCE_GATED_MATCHING_ENABLED") is not None
            else (
                _bool(source.get("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED"))
                if source.get("INFINITY_AI_EVIDENCE_GATED_MATCHING_ENABLED") is not None
                else DEFAULT_MATCHING_CONFIG.expert_evidence_gated_matching_enabled
            )
        ),
    )


def get_matching_config() -> MatchingConfig:
    return load_matching_config_from_env()


def matching_config_from_policy_snapshot(
    snapshot: dict[str, Any],
    *,
    expected_candidate_type: str,
) -> MatchingConfig:
    if not isinstance(snapshot, dict):
        raise ValueError("matching policy snapshot is required")
    payload = snapshot.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("matching policy payload is required")
    scope = payload.get("scope")
    scoring = payload.get("scoring")
    allocation = payload.get("allocation")
    if not isinstance(scope, dict) or not isinstance(scoring, dict) or not isinstance(allocation, dict):
        raise ValueError("matching policy scope, scoring, and allocation are required")
    if (
        payload.get("schemaVersion") != 1
        or scope.get("surface") != "ai_chat"
        or scope.get("candidateType") != expected_candidate_type
        or not str(scope.get("market") or "").strip()
    ):
        raise ValueError("matching policy scope does not match this retrieval request")

    policy_id = str(snapshot.get("id") or "").strip()
    policy_hash = str(snapshot.get("hash") or "").strip()
    algorithm_version = str(payload.get("algorithmVersion") or "").strip()
    if not policy_id or not re.fullmatch(r"[a-f0-9]{64}", policy_hash):
        raise ValueError("matching policy identity is incomplete")
    if algorithm_version not in SUPPORTED_MATCHING_ALGORITHM_VERSIONS:
        raise ValueError(f"unsupported matching algorithm: {algorithm_version}")

    raw_weights = scoring.get("weights")
    raw_thresholds = scoring.get("thresholds")
    raw_priors = scoring.get("priors")
    raw_slots = allocation.get("slots")
    if (
        not isinstance(raw_weights, dict)
        or not isinstance(raw_thresholds, dict)
        or not isinstance(raw_priors, dict)
    ):
        raise ValueError("matching policy scoring configuration is incomplete")
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("matching policy allocation slots are required")

    weight_keys = set(MatchingWeights().as_dict())
    threshold_keys = set(MatchingThresholds().__dict__)
    if set(raw_weights) != weight_keys or set(raw_thresholds) != threshold_keys:
        raise ValueError("matching policy scoring keys do not match the runtime contract")
    weights = MatchingWeights(**{key: float(raw_weights[key]) for key in weight_keys})
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in weights.as_dict().values()):
        raise ValueError("matching policy weights must be finite values between zero and one")
    if weights.boost_score != 0:
        raise ValueError("commercial boost weight must be zero in organic scoring")
    if sum(value for key, value in weights.as_dict().items() if key != "boost_score") <= 0:
        raise ValueError("matching policy requires positive organic scoring weight")
    thresholds = MatchingThresholds(
        **{key: float(raw_thresholds[key]) for key in threshold_keys}
    )
    for key, value in thresholds.__dict__.items():
        upper_bound = 10_000 if key == "minimum_evidence_prevalence_pool_size" else 1
        lower_bound = 1 if key == "minimum_evidence_prevalence_pool_size" else 0
        if not math.isfinite(value) or value < lower_bound or value > upper_bound:
            raise ValueError(f"matching policy threshold {key} is outside its valid range")
    prior_keys = set(MatchingPriors().as_dict())
    if set(raw_priors) != prior_keys:
        raise ValueError("matching policy prior keys do not match the runtime contract")
    priors = MatchingPriors(**{key: float(raw_priors[key]) for key in prior_keys})
    for key, value in priors.as_dict().items():
        if not math.isfinite(value):
            raise ValueError(f"matching policy prior {key} must be finite")
        if key.endswith("_mean") and not 0 <= value <= 1:
            raise ValueError(f"matching policy prior {key} must be between zero and one")
        if key.endswith("_strength") and not 0 < value <= 10_000:
            raise ValueError(f"matching policy prior {key} must be positive")
    result_limit = int(allocation.get("resultLimit") or 0)
    slots = tuple(str(slot) for slot in raw_slots)
    if result_limit < 1 or result_limit > 5 or len(slots) != result_limit:
        raise ValueError("matching policy allocation shape is invalid")
    if slots[0] != "organic_best":
        raise ValueError("matching policy must place the best organic match first")
    allowed_slots = {
        "organic_best",
        "organic_next",
        "business_priority",
        "complementary",
        "discovery",
    }
    if any(slot not in allowed_slots for slot in slots):
        raise ValueError("matching policy includes an unsupported allocation slot")
    maximum_promoted_slots = int(allocation.get("maximumPromotedSlots") or 0)
    maximum_promoted_share = float(allocation.get("maximumPromotedShare") or 0)
    maximum_discovery_slots = int(allocation.get("maximumDiscoverySlots") or 0)
    business_slot_count = slots.count("business_priority")
    discovery_slot_count = slots.count("discovery")
    if (
        maximum_promoted_slots < 0
        or maximum_promoted_slots > 2
        or not math.isfinite(maximum_promoted_share)
        or maximum_promoted_share < 0
        or maximum_promoted_share > 0.5
        or business_slot_count > maximum_promoted_slots
        or business_slot_count / result_limit > maximum_promoted_share
        or maximum_discovery_slots < 0
        or maximum_discovery_slots > 2
        or discovery_slot_count > maximum_discovery_slots
    ):
        raise ValueError("matching policy allocation caps are invalid")

    return MatchingConfig(
        algorithm_version=algorithm_version,
        policy_version_id=policy_id,
        policy_hash=policy_hash,
        taxonomy_version_id=(
            str(snapshot["taxonomyVersionId"])
            if snapshot.get("taxonomyVersionId")
            else None
        ),
        weights=weights,
        thresholds=thresholds,
        priors=priors,
        result_limit=result_limit,
        slots=slots,
        maximum_promoted_slots=maximum_promoted_slots,
        maximum_promoted_share=maximum_promoted_share,
        maximum_discovery_slots=maximum_discovery_slots,
        evidence_gated_matching_enabled=bool(scoring.get("evidenceGated")),
        expert_evidence_gated_matching_enabled=bool(scoring.get("evidenceGated")),
    )


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}
