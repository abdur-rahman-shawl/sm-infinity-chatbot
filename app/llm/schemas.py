from __future__ import annotations

from typing import Any, Literal, NamedTuple
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


ConversationAct = Literal[
    "goal_help",
    "goal_detail_answer",
    "expert_request",
    "resource_request",
    "platform_help",
    "chitchat",
    "general_question",
    "meta_question",
    "correction",
    "cancel_or_restart",
    "repeat",
    "resume_previous_flow",
    "unsupported",
    "safety",
]

ActiveFlow = Literal[
    "goal_companion",
    "expert_matching",
    "resource_search",
    "platform_help",
    "soft_response",
    "repair",
    "safety",
]

PendingTargetFlow = Literal[
    "expert_matching",
    "resource_search",
    "goal_companion",
    "platform_help",
    "repair",
]
ExpertSelectionIntent = Literal[
    "specific_relevance",
    "open_discovery",
    "quality_first",
    "pending_category_preview",
]
ResourceType = Literal["course", "file", "url"]
RESERVED_CONTEXT_KEYS = frozenset(
    {
        "conversation_summary",
        "conversation_threads",
        "conversation_thread_id",
        "conversation_disposition",
        "conversation_progress",
        "goal_workspace_v2",
        "pending_interaction",
        "recent_session_references",
    }
)
MAX_CONTEXT_FACT_LENGTH = 1_000
MAX_CONTEXT_FACT_LIST_LENGTH = 16
MAX_CONTEXT_FACT_LIST_ITEM_LENGTH = 500
ContextValue = (
    str
    | float
    | bool
    | list[str | float | bool | None]
    | None
)


class ContextValueEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=120)
    value: ContextValue

    @field_validator("key")
    @classmethod
    def require_non_empty_key(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("context value entries require key")
        if cleaned in RESERVED_CONTEXT_KEYS:
            raise ValueError(f"context key is reserved for runtime state: {cleaned}")
        return cleaned

    @field_validator("value")
    @classmethod
    def require_bounded_value(cls, value: ContextValue) -> ContextValue:
        if isinstance(value, str) and len(value) > MAX_CONTEXT_FACT_LENGTH:
            raise ValueError("context string values must be concise")
        if isinstance(value, list):
            if len(value) > MAX_CONTEXT_FACT_LIST_LENGTH:
                raise ValueError("context list values contain too many items")
            if any(
                isinstance(item, str)
                and len(item) > MAX_CONTEXT_FACT_LIST_ITEM_LENGTH
                for item in value
            ):
                raise ValueError("context list string values must be concise")
        return value


def _dedupe_resource_types(values: list[ResourceType]) -> list[ResourceType]:
    deduped: list[ResourceType] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


class PendingInformationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1)


def _require_unique_information_requests(
    values: list[PendingInformationRequest],
) -> list[PendingInformationRequest]:
    keys = [value.key for value in values]
    if len(keys) != len(set(keys)):
        raise ValueError("requested information keys must be unique")
    return values


class PendingInteraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pending_interaction_id: str
    target_flow: PendingTargetFlow
    resolution_mode: Literal["information", "action"] = "information"
    authorized_capability: Literal[
        "find_mentors",
        "find_content",
        "query_sessions",
    ] | None = None
    original_question_text: str
    requested_information: list[PendingInformationRequest] = Field(
        min_length=1,
        max_length=3,
    )
    created_turn_id: str | None = None
    expires_after_turns: int = Field(default=4, ge=1, le=12)
    turns_elapsed: int = Field(default=0, ge=0)

    @field_validator("requested_information")
    @classmethod
    def require_unique_information_requests(
        cls,
        values: list[PendingInformationRequest],
    ) -> list[PendingInformationRequest]:
        return _require_unique_information_requests(values)


SimpleTurnAction = Literal[
    "respond",
    "ask_user",
    "retrieve_experts",
    "retrieve_resources",
    "query_sessions",
]
SimpleToolRoute = Literal["experts", "resources", "sessions"]


class SimpleActionContract(NamedTuple):
    required_tools: tuple[SimpleToolRoute, ...]
    is_recommendation: bool
    question_required: bool


_SIMPLE_ACTION_CONTRACTS: dict[SimpleTurnAction, SimpleActionContract] = {
    "respond": SimpleActionContract((), False, False),
    "ask_user": SimpleActionContract((), False, True),
    "retrieve_experts": SimpleActionContract(("experts",), True, False),
    "retrieve_resources": SimpleActionContract(("resources",), True, False),
    "query_sessions": SimpleActionContract(("sessions",), False, False),
}


def simple_action_contract(action: SimpleTurnAction) -> SimpleActionContract:
    return _SIMPLE_ACTION_CONTRACTS[action]


SimplePendingResolutionStatus = Literal[
    "none",
    "answered",
    "partially_answered",
    "declined",
    "not_answered",
    "interrupt",
    "ambiguous",
]
SimplePendingRelation = Literal[
    "none",
    "answer",
    "unanswered",
    "declined",
    "interrupt",
    "ambiguous",
]
SimpleContextRelation = Literal[
    "continues_active_context",
    "replaces_active_context",
    "new_topic",
    "standalone",
    "ambiguous",
]
SimpleUserClass = Literal[
    "high_intent",
    "exploring",
    "confused",
    "entertainment",
    "emotional",
    "crisis",
    "harmful",
]
SimpleDepthMode = Literal["light", "standard", "deep"]
SimpleSafetyAction = Literal["none", "supportive_redirect", "crisis_protocol", "refuse"]
SimpleExitMode = Literal["none", "reflection_exit", "pause_exit", "no_intent_exit"]
SimpleEngagementState = Literal[
    "active_request",
    "open_uncertain",
    "no_current_intent",
    "explicit_pause",
]
SimpleUserFeedback = Literal["none", "negative_experience"]
SimpleSupportMode = Literal[
    "standard",
    "human_connection",
    "dependency_boundary",
]
SimplePhase = Literal[
    "discovery",
    "clarifying",
    "mini_clarity",
    "framework",
    "expert_recommendation",
    "session_readiness",
    "continuity",
]
SimpleResponseMode = Literal[
    "none",
    "brief",
    "insight",
    "framework",
    "clarification",
]
SimpleRecoveryMode = Literal[
    "correct_now",
    "offer_alignment_choices",
    "acknowledge_only",
]
SimpleResponseBlockType = Literal[
    "soft_response",
    "reflection",
    "clarification",
    "insight",
    "direction",
    "mini_framework",
    "ui_actions",
]
UNTITLED_CONVERSATIONAL_BLOCK_TYPES = {
    "soft_response",
    "reflection",
    "clarification",
    "insight",
    "direction",
}


class SimpleFrameworkItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    body: str = Field(min_length=1)


class UiAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actionKind: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1)
    message: str = Field(min_length=1)


class SimpleResponseBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: SimpleResponseBlockType
    title: str | None = None
    content: str | None = None
    question: str | None = None
    items: list[SimpleFrameworkItem] = Field(default_factory=list, max_length=3)
    actions: list[UiAction] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def normalize_conversational_presentation(self) -> "SimpleResponseBlock":
        if self.type in UNTITLED_CONVERSATIONAL_BLOCK_TYPES:
            self.title = None
        return self

    @model_validator(mode="after")
    def has_visible_content(self) -> "SimpleResponseBlock":
        if self.title or self.content or self.question or self.items or self.actions:
            return self
        raise ValueError("simple response blocks require visible user-facing content")


class SimpleNonQuestionResponseBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: SimpleResponseBlockType
    title: str | None = None
    content: str | None = None
    items: list[SimpleFrameworkItem] = Field(default_factory=list, max_length=3)
    actions: list[UiAction] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def normalize_conversational_presentation(
        self,
    ) -> "SimpleNonQuestionResponseBlock":
        if self.type in UNTITLED_CONVERSATIONAL_BLOCK_TYPES:
            self.title = None
        return self

    @model_validator(mode="after")
    def has_visible_content(self) -> "SimpleNonQuestionResponseBlock":
        if (
            self.title
            or self.content
            or self.items
            or self.actions
            or getattr(self, "question", None)
        ):
            return self
        raise ValueError("non-question response blocks require visible content")


class SimpleQuestionResponseBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: SimpleResponseBlockType
    title: str | None = None
    content: str | None = None
    question: str = Field(min_length=1)
    items: list[SimpleFrameworkItem] = Field(default_factory=list, max_length=3)
    actions: list[UiAction] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def normalize_conversational_presentation(
        self,
    ) -> "SimpleQuestionResponseBlock":
        if self.type in UNTITLED_CONVERSATIONAL_BLOCK_TYPES:
            self.title = None
        return self


class ExpertSearchBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: list[str] = Field(default_factory=list)
    level: str | None = None
    goal: list[str] = Field(default_factory=list)
    must_have: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    location: str | None = None
    language: str | None = None
    budget: str | None = None
    urgency: str | None = None


class ResourceSearchBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[str] = Field(default_factory=list)
    goals: list[str] = Field(default_factory=list)
    level: str | None = None
    must_have: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)


class SimpleContextContinuity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relation: SimpleContextRelation = "standalone"

    @property
    def carry_prior_context(self) -> bool:
        return self.relation == "continues_active_context"


class SimpleTurnGovernance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_class: SimpleUserClass
    depth_mode: SimpleDepthMode = "standard"
    exit_mode: SimpleExitMode = "none"
    request_memory_evaluation: bool = False
    support_mode: SimpleSupportMode = "standard"

    @property
    def safety_action(self) -> SimpleSafetyAction:
        if self.user_class == "crisis":
            return "crisis_protocol"
        if self.user_class == "harmful":
            return "refuse"
        if self.support_mode == "dependency_boundary":
            return "supportive_redirect"
        return "none"


class SimpleGoalMemoryProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_type: Literal["goal"] = "goal"
    content: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    canonical_goal_key: str | None = None
    status: Literal["active", "paused", "completed", "exploratory"] = "active"
    domains: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class SimpleGoalMemoryDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_proposals: list[SimpleGoalMemoryProposal] = Field(
        default_factory=list,
        max_length=4,
    )


class SimplePendingResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: SimplePendingResolutionStatus = "none"


class SessionSummaryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mode: Literal["summary"]
    sort_order: Literal["chronological", "reverse_chronological"] = "chronological"
    limit: int = Field(default=3, ge=1, le=3)


class SessionSearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mode: Literal["search"]
    mentor_user_ids: list[str] | None = Field(default_factory=list, max_length=3)
    mentor_name_query: str | None = Field(default=None, min_length=2, max_length=120)
    topic_query: str | None = Field(default=None, min_length=2, max_length=200)
    statuses: list[
        Literal["scheduled", "in_progress", "completed", "cancelled", "no_show"]
    ] | None = Field(default_factory=list, max_length=5)
    temporal_scope: Literal["all", "upcoming", "past"] = "all"
    date_from: AwareDatetime | None = None
    date_to: AwareDatetime | None = None
    sort_order: Literal["chronological", "reverse_chronological"] = (
        "reverse_chronological"
    )
    limit: int = Field(default=3, ge=1, le=5)
    cursor: str | None = Field(default=None, min_length=1, max_length=1024)

    @field_validator("mentor_user_ids", mode="before")
    @classmethod
    def normalize_mentor_user_ids(cls, value: list[str] | None) -> list[str]:
        if value is None:
            return []
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            mentor_user_id = str(item or "").strip()
            if not mentor_user_id:
                raise ValueError("mentor user identifiers cannot be empty")
            if len(mentor_user_id) > 255:
                raise ValueError("mentor user identifiers cannot exceed 255 characters")
            if mentor_user_id not in seen:
                seen.add(mentor_user_id)
                normalized.append(mentor_user_id)
        if not normalized:
            return []
        return normalized

    @field_validator("statuses", mode="before")
    @classmethod
    def normalize_statuses(cls, value: list[str] | None) -> list[str]:
        if value is None:
            return []
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def validate_query(self) -> "SessionSearchQuery":
        self.mentor_user_ids = self.mentor_user_ids or []
        self.statuses = self.statuses or []
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("session query date_to cannot precede date_from")

        if not (
            self.mentor_user_ids
            or self.mentor_name_query
            or self.topic_query
            or self.statuses
            or self.temporal_scope != "all"
            or self.date_from
            or self.date_to
        ):
            raise ValueError(
                "session search requires at least one bounded constraint"
            )
        return self


class SessionDetailQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mode: Literal["detail"]
    session_id: UUID
    limit: Literal[1] = 1


class SessionQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: SessionSummaryQuery | SessionSearchQuery | SessionDetailQuery

    @model_validator(mode="before")
    @classmethod
    def accept_flat_internal_construction(cls, value: Any) -> Any:
        if not isinstance(value, dict) or "query" in value:
            return value
        return {"query": value}

    @property
    def mode(self) -> Literal["summary", "search", "detail"]:
        return self.query.mode

    @property
    def session_id(self) -> UUID | None:
        if isinstance(self.query, SessionDetailQuery):
            return self.query.session_id
        return None

    @property
    def mentor_user_ids(self) -> list[str]:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.mentor_user_ids or []
        return []
    @property
    def mentor_name_query(self) -> str | None:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.mentor_name_query
        return None

    @property
    def topic_query(self) -> str | None:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.topic_query
        return None

    @property
    def statuses(
        self,
    ) -> list[Literal["scheduled", "in_progress", "completed", "cancelled", "no_show"]]:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.statuses or []
        return []

    @property
    def temporal_scope(self) -> Literal["all", "upcoming", "past"]:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.temporal_scope
        return "all"

    @property
    def date_from(self) -> AwareDatetime | None:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.date_from
        return None

    @property
    def date_to(self) -> AwareDatetime | None:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.date_to
        return None

    @property
    def sort_order(self) -> Literal["chronological", "reverse_chronological"]:
        if isinstance(self.query, (SessionSummaryQuery, SessionSearchQuery)):
            return self.query.sort_order
        return "reverse_chronological"

    @property
    def limit(self) -> int:
        return self.query.limit

    @property
    def cursor(self) -> str | None:
        if isinstance(self.query, SessionSearchQuery):
            return self.query.cursor
        return None


class SimpleTurnDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_act: ConversationAct
    engagement_state: SimpleEngagementState
    user_feedback: SimpleUserFeedback
    phase: SimplePhase = "mini_clarity"


class SimpleTurnContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context_continuity: SimpleContextContinuity = Field(default_factory=SimpleContextContinuity)
    context_updates: list[ContextValueEntry] = Field(default_factory=list)
    conversation_summary: str | None = None
    pending_resolution: SimplePendingResolution = Field(default_factory=SimplePendingResolution)


class SimpleSafetyAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    safety_class: Literal["standard", "crisis", "harmful"]
    support_mode: SimpleSupportMode


class ConversationTrajectoryAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    understanding: int = Field(ge=1, le=4)
    naturalness: int = Field(ge=1, le=4)
    forward_motion: int = Field(ge=1, le=4)
    restraint: int = Field(ge=1, le=4)
    outcome_alignment: int = Field(ge=1, le=4)
    issues: list[str] = Field(default_factory=list, max_length=5)
    evidence: list[str] = Field(min_length=1, max_length=5)
    summary: str = Field(min_length=1, max_length=800)


class ConversationRequestFulfillmentAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    request_fulfillment: int = Field(ge=1, le=4)
    clarification_discipline: int = Field(ge=1, le=4)
    issues: list[str] = Field(default_factory=list, max_length=5)
    evidence: list[str] = Field(min_length=1, max_length=5)
    summary: str = Field(min_length=1, max_length=800)


class SimpleExpertRetrievalDirective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expert_search_brief: ExpertSearchBrief = Field(default_factory=ExpertSearchBrief)
    expert_selection_intent: ExpertSelectionIntent = "specific_relevance"


class SimpleResourceRetrievalDirective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_brief: ResourceSearchBrief = Field(default_factory=ResourceSearchBrief)
    allowed_resource_types: list[ResourceType] = Field(default_factory=list)
    excluded_resource_types: list[ResourceType] = Field(default_factory=list)

    @model_validator(mode="after")
    def normalize_resource_types(self) -> "SimpleResourceRetrievalDirective":
        excluded = _dedupe_resource_types(self.excluded_resource_types)
        self.excluded_resource_types = excluded
        self.allowed_resource_types = [
            resource_type
            for resource_type in _dedupe_resource_types(self.allowed_resource_types)
            if resource_type not in excluded
        ]
        return self


class SimpleRespondActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["respond"]
    active_flow: ActiveFlow
    governance: SimpleTurnGovernance
    response_blocks: list[SimpleNonQuestionResponseBlock] = Field(
        min_length=1,
        max_length=2,
    )


class SimpleAskUserActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["ask_user"]
    active_flow: PendingTargetFlow
    governance: SimpleTurnGovernance
    response_blocks: list[SimpleNonQuestionResponseBlock] = Field(
        default_factory=list,
        max_length=1,
    )
    question_block: SimpleQuestionResponseBlock
    requested_information: list[PendingInformationRequest] = Field(
        min_length=1,
        max_length=3,
    )

    @field_validator("requested_information")
    @classmethod
    def require_unique_information_requests(
        cls,
        values: list[PendingInformationRequest],
    ) -> list[PendingInformationRequest]:
        return _require_unique_information_requests(values)


class SimpleRetrieveExpertsActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["retrieve_experts"]
    governance: SimpleTurnGovernance
    experts: SimpleExpertRetrievalDirective


class SimpleRetrieveResourcesActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["retrieve_resources"]
    governance: SimpleTurnGovernance
    resources: SimpleResourceRetrievalDirective


class SimpleQuerySessionsActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["query_sessions"]
    governance: SimpleTurnGovernance


SimpleActionPayload = (
    SimpleRespondActionPayload
    | SimpleAskUserActionPayload
    | SimpleRetrieveExpertsActionPayload
    | SimpleRetrieveResourcesActionPayload
    | SimpleQuerySessionsActionPayload
)

class SimpleTurnPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_payload: SimpleActionPayload
    decision: SimpleTurnDecision
    context: SimpleTurnContext = Field(default_factory=SimpleTurnContext)

    @property
    def conversation_act(self) -> ConversationAct:
        return self.decision.conversation_act

    @property
    def active_flow(self) -> ActiveFlow:
        if isinstance(self.action_payload, SimpleRetrieveExpertsActionPayload):
            return "expert_matching"
        if isinstance(self.action_payload, SimpleRetrieveResourcesActionPayload):
            return "resource_search"
        if isinstance(self.action_payload, SimpleQuerySessionsActionPayload):
            return "platform_help"
        return self.action_payload.active_flow

    @property
    def action(self) -> SimpleTurnAction:
        return self.action_payload.action

    @property
    def phase(self) -> SimplePhase:
        return self.decision.phase

    @property
    def governance(self) -> SimpleTurnGovernance:
        return self.action_payload.governance

    @property
    def response_blocks(self) -> list[SimpleResponseBlock]:
        if isinstance(self.action_payload, SimpleRespondActionPayload):
            source_blocks: list[
                SimpleNonQuestionResponseBlock | SimpleQuestionResponseBlock
            ] = list(self.action_payload.response_blocks)
        elif isinstance(self.action_payload, SimpleAskUserActionPayload):
            source_blocks = [
                *self.action_payload.response_blocks,
                self.action_payload.question_block,
            ]
        else:
            return []
        return [
            SimpleResponseBlock.model_validate(block.model_dump())
            for block in source_blocks
        ]

    @property
    def context_continuity(self) -> SimpleContextContinuity:
        return self.context.context_continuity

    @property
    def context_updates(self) -> list[ContextValueEntry]:
        return self.context.context_updates

    @property
    def conversation_summary(self) -> str | None:
        return self.context.conversation_summary

    @property
    def pending_resolution(self) -> SimplePendingResolution:
        return self.context.pending_resolution

    @property
    def requested_information(self) -> list[PendingInformationRequest]:
        if isinstance(self.action_payload, SimpleAskUserActionPayload):
            return self.action_payload.requested_information
        return []

    @property
    def expert_search_brief(self) -> ExpertSearchBrief:
        if isinstance(self.action_payload, SimpleRetrieveExpertsActionPayload):
            return self.action_payload.experts.expert_search_brief
        return ExpertSearchBrief()

    @property
    def expert_selection_intent(self) -> ExpertSelectionIntent:
        if isinstance(self.action_payload, SimpleRetrieveExpertsActionPayload):
            return self.action_payload.experts.expert_selection_intent
        return "specific_relevance"

    @property
    def max_experts(self) -> int:
        return 3

    @property
    def allowed_resource_types(self) -> list[ResourceType]:
        if isinstance(self.action_payload, SimpleRetrieveResourcesActionPayload):
            return self.action_payload.resources.allowed_resource_types
        return []

    @property
    def resource_search_brief(self) -> ResourceSearchBrief:
        if isinstance(self.action_payload, SimpleRetrieveResourcesActionPayload):
            return self.action_payload.resources.search_brief
        return ResourceSearchBrief()

    @property
    def excluded_resource_types(self) -> list[ResourceType]:
        if isinstance(self.action_payload, SimpleRetrieveResourcesActionPayload):
            return self.action_payload.resources.excluded_resource_types
        return []
