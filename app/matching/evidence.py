import re
from typing import Any, Literal

from app.matching.config import MatchingConfig, get_matching_config
from app.matching.models import ScoredCandidate, ScoredResourceCandidate


EvidenceLevel = Literal[
    "not_required",
    "exact",
    "strong_adjacent",
    "weak_adjacent",
    "none",
]


def _normalize(value: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9+#.\s-]+", " ", str(value or "").lower().replace("_", " ")),
    ).strip()


def _tokens(value: Any) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9+#.]+", _normalize(value))
        if len(token) >= 3
    }


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _unique_terms(values: list[Any]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize(value)
        if not normalized or normalized in seen or not _tokens(normalized):
            continue
        seen.add(normalized)
        terms.append(normalized)
    return terms


def _query_evidence(explanation: dict[str, Any]) -> dict[str, list[str]]:
    structured = explanation.get("queryEvidence")
    if isinstance(structured, dict):
        primary = _unique_terms(_list(structured.get("primary")))
        required = _unique_terms(_list(structured.get("required")))
        supporting = _unique_terms(_list(structured.get("supporting")))
    else:
        primary = _unique_terms(_list(explanation.get("queryEvidenceTerms")))
        required = []
        supporting = []
    return {
        "primary": primary,
        "required": required,
        "supporting": supporting,
    }


def _retrieval_float(metadata: dict[str, Any], key: str) -> float:
    value = metadata.get(key)
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return 0.0


def _grounded_semantic_evidence(metadata: dict[str, Any]) -> dict[str, Any]:
    value = metadata.get("groundedSemanticEvidence")
    if not isinstance(value, dict):
        return {}
    similarity = value.get("similarity")
    source_column = value.get("sourceColumn")
    if not isinstance(similarity, (int, float)) or not isinstance(source_column, str):
        return {}
    return {
        "entityId": value.get("entityId"),
        "sourceColumn": source_column,
        "sourceType": value.get("sourceType"),
        "verificationStatus": value.get("verificationStatus"),
        "similarity": max(0.0, min(1.0, float(similarity))),
        "vectorRank": value.get("vectorRank"),
    }


def concept_match_strength(term: str, text: str) -> float:
    normalized_term = _normalize(term)
    normalized_text = _normalize(text)
    if not normalized_term or not normalized_text:
        return 0.0
    return 1.0 if f" {normalized_term} " in f" {normalized_text} " else 0.0


def _direct_matches(
    terms: list[str],
    fields: list[str],
    *,
    term_prevalence: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    text = " | ".join(_normalize(field) for field in fields if _normalize(field))
    matches: list[dict[str, Any]] = []
    for term in terms:
        strength = concept_match_strength(term, text)
        if strength <= 0:
            continue
        matches.append(
            {
                "term": term,
                "strength": round(strength, 4),
                "tokenCount": len(_tokens(term)),
                "poolPrevalence": round(
                    float((term_prevalence or {}).get(term, 0.0)),
                    4,
                ),
            }
        )
    return matches


def _expert_fields(candidate: ScoredCandidate) -> list[str]:
    profile = candidate.candidate
    return [
        profile.industry or "",
        profile.title or "",
        profile.headline or "",
        profile.about or "",
        *profile.expertise,
        *profile.industryTags,
        *profile.intentTags,
        *profile.outcomeTags,
    ]


def _resource_fields(candidate: ScoredResourceCandidate) -> list[str]:
    resource = candidate.candidate
    return [
        resource.title,
        resource.description or "",
        resource.category or "",
        resource.providerName or "",
        *resource.tags,
        *resource.learningOutcomes,
        *resource.intentTags,
        *resource.outcomeTags,
    ]


def _verdict(
    *,
    evidence: dict[str, list[str]],
    fields: list[str],
    retrieval_metadata: dict[str, Any],
    selection_mode: str,
    candidate_kind: str,
    term_prevalence: dict[str, float] | None = None,
    prevalence_enabled: bool = False,
    config: MatchingConfig | None = None,
) -> dict[str, Any]:
    config = config or get_matching_config()
    all_primary_matches = _direct_matches(
        evidence["primary"],
        fields,
        term_prevalence=term_prevalence,
    )
    all_required_matches = _direct_matches(
        evidence["required"],
        fields,
        term_prevalence=term_prevalence,
    )
    all_supporting_matches = _direct_matches(
        evidence["supporting"],
        fields,
        term_prevalence=term_prevalence,
    )

    def discriminative(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not prevalence_enabled:
            return matches
        return [
            match
            for match in matches
            if float(match["poolPrevalence"])
            <= config.thresholds.maximum_evidence_term_prevalence
        ]

    primary_matches = discriminative(all_primary_matches)
    required_matches = discriminative(all_required_matches)
    supporting_matches = discriminative(all_supporting_matches)
    matched_required_terms = {str(match["term"]) for match in required_matches}
    missing_required_terms = [
        term for term in evidence["required"] if term not in matched_required_terms
    ]
    vector_similarity = _retrieval_float(retrieval_metadata, "vectorSimilarity")
    grounded_semantic_evidence = _grounded_semantic_evidence(retrieval_metadata)
    grounded_semantic_score = float(
        grounded_semantic_evidence.get("similarity", 0.0)
    )
    retrieval_confidence = max(
        vector_similarity,
        _retrieval_float(retrieval_metadata, "score"),
        _retrieval_float(retrieval_metadata, "lexicalScore"),
        _retrieval_float(retrieval_metadata, "semanticOverlapScore"),
        _retrieval_float(retrieval_metadata, "domainScore"),
        grounded_semantic_score,
    )
    resource_semantic_adjacent = (
        candidate_kind == "resource"
        and vector_similarity
        >= config.thresholds.minimum_evidence_vector_similarity
    )
    strongest_primary = max(
        (float(match["strength"]) for match in primary_matches),
        default=0.0,
    )
    has_grounded_semantic_evidence = (
        candidate_kind == "expert"
        and grounded_semantic_score
        >= config.thresholds.minimum_evidence_vector_similarity
    )
    has_grounded_expert_evidence = bool(
        primary_matches or required_matches or has_grounded_semantic_evidence
    )
    has_specific_primary = any(
        int(match["tokenCount"]) >= 2 and float(match["strength"]) >= 0.9
        for match in primary_matches
    )
    expert_semantic_adjacent = candidate_kind == "expert" and (
        has_specific_primary
        or vector_similarity
        >= config.thresholds.minimum_expert_vector_only_relevance
    )

    if missing_required_terms:
        level = "none"
        eligible = False
        reason = "required_evidence_missing"
    elif not evidence["primary"] and selection_mode == "open_discovery":
        level: EvidenceLevel = "not_required"
        eligible = True
        reason = "open_discovery_without_specific_topic"
    else:
        if has_specific_primary:
            level = "exact"
        elif strongest_primary > 0 or required_matches:
            level = "strong_adjacent"
        elif resource_semantic_adjacent:
            level = "weak_adjacent"
        elif has_grounded_semantic_evidence:
            level = "strong_adjacent"
        elif expert_semantic_adjacent:
            level = "weak_adjacent"
        elif vector_similarity >= config.thresholds.minimum_evidence_vector_similarity:
            level = "strong_adjacent"
        else:
            level = "none"

        eligible = (
            (
                level in {"exact", "strong_adjacent"}
                and (
                    candidate_kind != "expert" or has_grounded_expert_evidence
                )
            )
            or (candidate_kind == "resource" and level == "weak_adjacent")
        )
        reason = (
            "semantic_adjacent_resource"
            if eligible and resource_semantic_adjacent and level == "weak_adjacent"
            else "semantic_adjacent_expert"
            if eligible and expert_semantic_adjacent and level == "weak_adjacent"
            else "grounded_semantic_profile_evidence"
            if eligible and has_grounded_semantic_evidence
            else "vector_only_not_display_eligible"
            if candidate_kind == "expert"
            and not has_grounded_expert_evidence
            and level in {"strong_adjacent", "weak_adjacent"}
            else "grounded_profile_evidence"
            if eligible
            else "no_direct_or_high_confidence_semantic_evidence"
        )

    all_matches = [*primary_matches, *required_matches, *supporting_matches]
    all_direct_matches = [
        *all_primary_matches,
        *all_required_matches,
        *all_supporting_matches,
    ]
    non_discriminative_matches = [
        match for match in all_direct_matches if match not in all_matches
    ]
    return {
        "enabled": True,
        "eligible": eligible,
        "level": level,
        "reason": reason,
        "candidateKind": candidate_kind,
        "queryEvidence": evidence,
        "matchedTerms": [match["term"] for match in all_matches[:12]],
        "primaryMatches": primary_matches[:8],
        "requiredMatches": required_matches[:8],
        "supportingMatches": supporting_matches[:8],
        "missingRequiredTerms": missing_required_terms[:8],
        "nonDiscriminativeMatches": non_discriminative_matches[:8],
        "prevalenceFilteringEnabled": prevalence_enabled,
        "directEvidenceScore": round(
            max(
                (
                    float(match["strength"])
                    for match in [*primary_matches, *required_matches]
                ),
                default=0.0,
            ),
            4,
        ),
        "vectorSimilarity": round(vector_similarity, 4),
        "groundedSemanticEvidence": grounded_semantic_evidence or None,
        "groundedSemanticScore": round(grounded_semantic_score, 4),
        "retrievalConfidence": round(retrieval_confidence, 4),
    }


def expert_evidence_verdict(
    candidate: ScoredCandidate,
    *,
    selection_mode: str,
    term_prevalence: dict[str, float] | None = None,
    prevalence_enabled: bool = False,
    config: MatchingConfig | None = None,
) -> dict[str, Any]:
    return _verdict(
        evidence=_query_evidence(candidate.score_explanation),
        fields=_expert_fields(candidate),
        retrieval_metadata=candidate.candidate.retrievalMetadata,
        selection_mode=selection_mode,
        candidate_kind="expert",
        term_prevalence=term_prevalence,
        prevalence_enabled=prevalence_enabled,
        config=config,
    )


def resource_evidence_verdict(
    candidate: ScoredResourceCandidate,
    *,
    selection_mode: str = "specific_relevance",
    term_prevalence: dict[str, float] | None = None,
    prevalence_enabled: bool = False,
    config: MatchingConfig | None = None,
) -> dict[str, Any]:
    return _verdict(
        evidence=_query_evidence(candidate.score_explanation),
        fields=_resource_fields(candidate),
        retrieval_metadata=candidate.candidate.retrievalMetadata,
        selection_mode=selection_mode,
        candidate_kind="resource",
        term_prevalence=term_prevalence,
        prevalence_enabled=prevalence_enabled,
        config=config,
    )


def annotate_expert_evidence(
    candidate: ScoredCandidate,
    *,
    selection_mode: str,
    config: MatchingConfig | None = None,
) -> ScoredCandidate:
    return candidate.model_copy(
        update={
            "score_explanation": {
                **candidate.score_explanation,
                "evidenceGate": expert_evidence_verdict(
                    candidate,
                    selection_mode=selection_mode,
                    config=config,
                ),
            }
        }
    )


def annotate_resource_evidence(
    candidate: ScoredResourceCandidate,
    *,
    config: MatchingConfig | None = None,
) -> ScoredResourceCandidate:
    return candidate.model_copy(
        update={
            "score_explanation": {
                **candidate.score_explanation,
                "evidenceGate": resource_evidence_verdict(candidate, config=config),
            }
        }
    )


def _pool_term_prevalence(
    evidence: dict[str, list[str]],
    fields_by_candidate: list[list[str]],
    config: MatchingConfig | None = None,
) -> tuple[dict[str, float], bool]:
    terms = _unique_terms(
        [*evidence["primary"], *evidence["required"], *evidence["supporting"]]
    )
    config = config or get_matching_config()
    enabled = len(fields_by_candidate) >= int(
        config.thresholds.minimum_evidence_prevalence_pool_size
    )
    if not enabled or not terms:
        return {}, False
    counts = {term: 0 for term in terms}
    for fields in fields_by_candidate:
        matched = {
            str(match["term"])
            for match in _direct_matches(terms, fields)
        }
        for term in matched:
            counts[term] += 1
    pool_size = len(fields_by_candidate)
    return {
        term: count / pool_size
        for term, count in counts.items()
    }, True


def annotate_expert_evidence_pool(
    candidates: list[ScoredCandidate],
    *,
    selection_mode: str,
    config: MatchingConfig | None = None,
) -> list[ScoredCandidate]:
    if not candidates:
        return []
    evidence = _query_evidence(candidates[0].score_explanation)
    prevalence, enabled = _pool_term_prevalence(
        evidence,
        [_expert_fields(candidate) for candidate in candidates],
        config=config,
    )
    return [
        candidate.model_copy(
            update={
                "score_explanation": {
                    **candidate.score_explanation,
                    "evidenceGate": expert_evidence_verdict(
                        candidate,
                        selection_mode=selection_mode,
                        term_prevalence=prevalence,
                        prevalence_enabled=enabled,
                        config=config,
                    ),
                }
            }
        )
        for candidate in candidates
    ]


def annotate_resource_evidence_pool(
    candidates: list[ScoredResourceCandidate],
    *,
    config: MatchingConfig | None = None,
) -> list[ScoredResourceCandidate]:
    if not candidates:
        return []
    evidence = _query_evidence(candidates[0].score_explanation)
    prevalence, enabled = _pool_term_prevalence(
        evidence,
        [_resource_fields(candidate) for candidate in candidates],
        config=config,
    )
    return [
        candidate.model_copy(
            update={
                "score_explanation": {
                    **candidate.score_explanation,
                    "evidenceGate": resource_evidence_verdict(
                        candidate,
                        term_prevalence=prevalence,
                        prevalence_enabled=enabled,
                        config=config,
                    ),
                }
            }
        )
        for candidate in candidates
    ]
