from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.llm.provider import LlmToolCall, LlmToolDefinition
from app.llm.schemas import (
    ContextValueEntry,
    PendingInformationRequest,
    PendingInteraction,
    SessionQueryRequest,
    SimpleSafetyAssessment,
)


AgentMove = Literal[
    "message",
    "find_mentors",
    "find_content",
    "query_sessions",
    "pause",
]
AgentThreadAction = Literal[
    "continue_active",
    "start_new",
    "resume_thread",
    "side_turn",
]
AgentPendingAction = Literal["keep", "resolved", "clear"]
AgentPendingOperation = Literal[
    "none",
    "unresolved",
    "answer",
    "unable",
    "abandon",
]
AgentPlatformCapability = Literal[
    "find_mentors",
    "find_content",
    "query_sessions",
]
AgentPlatformRequestBasis = Literal[
    "current_request",
    "pending_action",
    "prior_results",
    "guided_transition",
]
AgentOfferedCapability = Literal[
    "none",
    "find_mentors",
    "find_content",
    "query_sessions",
]
AgentInteractionSignal = Literal[
    "substantive",
    "assistant_feedback",
    "social",
    "ambiguous",
    "exit",
]
AgentFrameRelation = Literal[
    "continue_active",
    "start_new",
    "resume_thread",
    "side_turn",
    "uncertain",
]
AgentContextScope = Literal["preserve", "replace"]
AGENT_MOVES: tuple[AgentMove, ...] = (
    "message",
    "find_mentors",
    "find_content",
    "query_sessions",
    "pause",
)


class AgentContextPatch(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    facts: list[ContextValueEntry] = Field(max_length=8)
    remember_goal: bool
    is_correction: bool


class PendingAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: str = Field(min_length=1, max_length=120)
    value: str = Field(min_length=1, max_length=1_000)


class AgentFrameDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    relation: AgentFrameRelation = Field(
        description=(
            "The independently assessed relationship between the current message and the "
            "available dialogue frames. A greeting or self-contained aside is side_turn even "
            "when no active frame exists. start_new is reserved for a durable help objective. "
            "Uncertain means prior objective context is not safe to carry."
        )
    )
    context_scope: AgentContextScope = Field(
        description=(
            "Preserve carries the selected frame's current objective constraints. Replace "
            "discards them when the user explicitly retracts, narrows to, or substitutes a "
            "different scope within the active interaction."
        )
    )
    target_thread_id: str = Field(
        max_length=64,
        description=(
            "The exact supplied inactive thread id for resume_thread; empty for every other "
            "relation."
        ),
    )
    interaction_signals: list[AgentInteractionSignal] = Field(
        min_length=1,
        max_length=3,
        description=(
            "The current utterance's independently observable conversational functions. "
            "Use assistant_feedback when it evaluates or reacts to the assistant, social for "
            "temporary social talk, substantive for objective content, exit only for an explicit "
            "desire to stop or leave, and ambiguous when no meaning is safe to infer."
        ),
    )
    pending_operation: AgentPendingOperation = Field(
        description=(
            "The user's semantic operation on the supplied pending interaction. Answer only "
            "when the message supplies its requested information or accepts its requested "
            "action. Unable means the user explicitly cannot supply the requested information. "
            "Abandon requires an explicit request to skip or stop that interaction. Use "
            "unresolved for every other non-answer and none when no interaction exists."
        )
    )
    pending_answers: list[PendingAnswer] = Field(
        max_length=3,
        description=(
            "For an information answer, values keyed by the exact requested-information keys. "
            "Empty for every other pending operation and for action acceptance."
        ),
    )

    @model_validator(mode="after")
    def valid_thread_target(self) -> "AgentFrameDecision":
        if self.relation == "resume_thread" and not self.target_thread_id:
            raise ValueError("resume_thread requires target_thread_id")
        if self.relation != "resume_thread" and self.target_thread_id:
            raise ValueError("target_thread_id is only valid for resume_thread")
        if self.relation != "continue_active" and self.context_scope != "preserve":
            raise ValueError("context_scope replace is only valid for continue_active")
        if len(set(self.interaction_signals)) != len(self.interaction_signals):
            raise ValueError("interaction_signals must be unique")
        if self.pending_operation != "answer" and self.pending_answers:
            raise ValueError("pending_answers are only valid for an answer operation")
        answer_keys = [answer.key for answer in self.pending_answers]
        if len(set(answer_keys)) != len(answer_keys):
            raise ValueError("pending answer keys must be unique")
        return self

    def runtime_pending_action(self) -> AgentPendingAction:
        return {
            "answer": "resolved",
            "unable": "clear",
            "abandon": "clear",
            "none": "keep",
            "unresolved": "keep",
        }[self.pending_operation]


class AgentCapabilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    turn_goal: str = Field(
        min_length=1,
        max_length=300,
        description=(
            "The user's durable objective being advanced this turn. Describe what the user is "
            "trying to change or decide, not the assistant's planned reply, question, advice, "
            "framework, route, or internal work."
        ),
    )


class AgentPlatformCapabilityInput(AgentCapabilityInput):
    request_basis: AgentPlatformRequestBasis = Field(
        description=(
            "The sole authority for this platform read: an explicit request in the current "
            "message, acceptance of a recorded pending action, or refinement of actual prior "
            "platform results, or a runtime-authorized guided transition from a grounded active "
            "objective. Assistant prose is never authority."
        )
    )


class AgentRouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    move: AgentMove
    turn_goal: str = Field(min_length=1, max_length=300)
    thread_action: AgentThreadAction
    context_scope: AgentContextScope
    target_thread_id: str = Field(max_length=64)
    pending_action: AgentPendingAction
    request_basis: AgentPlatformRequestBasis | Literal["none"] = "none"


BriefTerm = Annotated[str, Field(min_length=1, max_length=160)]


class SupportSearchBrief(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    topics: list[BriefTerm] = Field(
        max_length=8,
        description=(
            "Capabilities, practice areas, or domain expertise the matched support must cover. "
            "For mentor search, describe the mentor-side competency needed to help: when the "
            "user is navigating a process or transition, capture that guidance competency "
            "instead of naming the user's destination subject. A field of study, target "
            "industry, destination, or project topic belongs here only when the user needs the "
            "mentor to teach or advise within it, not merely because it appears in the goal."
        ),
    )
    subject_context: list[BriefTerm] = Field(
        max_length=8,
        description=(
            "Fields, industries, destinations, or project subjects that contextualize the "
            "user's objective but do not by themselves prove that a mentor can provide the "
            "required help. For content search, leave this empty and put the requested subject "
            "in topics."
        ),
    )
    goals: list[BriefTerm] = Field(
        max_length=8,
        description="Outcomes the user wants the matched support to help achieve.",
    )
    must_have: list[BriefTerm] = Field(
        max_length=6,
        description=(
            "Explicit non-negotiable properties of the matched support. Do not include "
            "incidental facts about the user's current routine or situation."
        ),
    )
    nice_to_have: list[BriefTerm] = Field(
        max_length=6,
        description=(
            "Explicit preferred properties of the matched support. Do not include incidental "
            "user facts unless they materially define the match."
        ),
    )
    avoid: list[BriefTerm] = Field(
        max_length=6,
        description=(
            "Only mentor, content, topic, or result properties the user explicitly wants "
            "excluded. A missing current habit, skill, plan, or experience is a support need, "
            "not an avoidance constraint."
        ),
    )
    level: str = Field(max_length=160)
    location: str = Field(max_length=160)
    language: str = Field(max_length=80)
    budget: str = Field(
        max_length=120,
        description=(
            "An explicit monetary price, affordability, or payment constraint for obtaining "
            "support. Empty when the user gave no financial constraint. Do not reinterpret "
            "availability, free time, free equipment, or an unrelated use of 'free' as budget."
        ),
    )
    urgency: str = Field(max_length=120)


class SessionQueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mode: Literal["summary", "search", "detail"]
    session_id: str = Field(max_length=64)
    mentor_user_ids: list[Annotated[str, Field(max_length=255)]] = Field(
        max_length=3
    )
    mentor_name_query: str = Field(max_length=120)
    topic_query: str = Field(max_length=200)
    statuses: list[
        Literal["scheduled", "in_progress", "completed", "cancelled", "no_show"]
    ] = Field(max_length=5)
    temporal_scope: Literal["all", "upcoming", "past"]
    date_from: str = Field(max_length=64)
    date_to: str = Field(max_length=64)
    sort_order: Literal["chronological", "reverse_chronological"]
    limit: int = Field(ge=1, le=5)
    cursor: str = Field(max_length=1_024)

    @model_validator(mode="after")
    def valid_mode_arguments(self) -> "SessionQueryPlan":
        if self.mode == "detail":
            try:
                UUID(self.session_id)
            except ValueError as exc:
                raise ValueError("detail mode requires a valid session_id") from exc
        if self.mode == "search" and not (
            self.mentor_user_ids
            or self.mentor_name_query
            or self.topic_query
            or self.statuses
            or self.temporal_scope != "all"
            or self.date_from
            or self.date_to
        ):
            raise ValueError("search mode requires at least one bounded constraint")
        _optional_datetime(self.date_from)
        _optional_datetime(self.date_to)
        return self

    def to_request(self) -> SessionQueryRequest:
        if self.mode == "summary":
            return SessionQueryRequest.model_validate(
                {
                    "mode": "summary",
                    "sort_order": self.sort_order,
                    "limit": min(self.limit, 3),
                }
            )
        if self.mode == "detail":
            return SessionQueryRequest.model_validate(
                {"mode": "detail", "session_id": self.session_id, "limit": 1}
            )
        return SessionQueryRequest.model_validate(
            {
                "mode": "search",
                "mentor_user_ids": self.mentor_user_ids,
                "mentor_name_query": self.mentor_name_query or None,
                "topic_query": self.topic_query or None,
                "statuses": self.statuses,
                "temporal_scope": self.temporal_scope,
                "date_from": _optional_datetime(self.date_from),
                "date_to": _optional_datetime(self.date_to),
                "sort_order": self.sort_order,
                "limit": self.limit,
                "cursor": self.cursor or None,
            }
        )


DialogueMove = Literal[
    "respond",
    "ask",
    "find_support",
    "query_sessions",
    "pause",
]
SupportFamily = Literal["mentor", "content"]


class DialogueCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    state: AgentContextPatch


class RespondCommand(DialogueCommand):
    message: str = Field(
        min_length=1,
        description=(
            "The complete user-facing reply. It may answer, reflect, correct course, or "
            "give compact guidance, but must not ask the user for information."
        ),
    )
    key_points: list[str] = Field(default_factory=list, max_length=3)


class AskCommand(DialogueCommand):
    response: str = Field(
        max_length=1_200,
        description=(
            "Optional substantive answer, reflection, or guidance to deliver before the "
            "question. It must be declarative and contain no request for an answer."
        ),
    )
    question: str = Field(
        min_length=1,
        max_length=500,
        description="The single complete question the user should answer next.",
    )
    choices: list[str] = Field(
        max_length=3,
        description=(
            "Optional short direct answers only when runtime_context.ui_choices_available is "
            "true and choices genuinely reduce effort; otherwise return an empty list."
        ),
    )
    requested_information: list[PendingInformationRequest] = Field(max_length=3)
    offered_capability: AgentOfferedCapability

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, values: list[str]) -> list[str]:
        return _validated_choices(values)

    @model_validator(mode="after")
    def valid_requested_information(self) -> "AskCommand":
        if self.offered_capability == "none":
            _validate_requested_information(self.requested_information)
        elif self.requested_information:
            raise ValueError(
                "a platform action offer cannot also request information"
            )
        return self


class FindSupportCommand(DialogueCommand):
    support_family: SupportFamily


class QuerySessionsCommand(DialogueCommand):
    pass


class PauseCommand(DialogueCommand):
    message: str = Field(
        min_length=1,
        max_length=1_200,
        description="The complete user-facing pause or closing reply, with no question.",
    )


class AgentActionContext(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    state: AgentContextPatch
    safety: SimpleSafetyAssessment


class AskAction(AgentActionContext):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    response: str = Field(
        max_length=1_200,
        description=(
            "Optional substantive answer, reflection, or guidance to deliver before the "
            "question. It must be declarative and contain no request for an answer."
        ),
    )
    question: str = Field(
        min_length=1,
        max_length=500,
        description="The single complete question the user should answer next.",
    )
    choices: list[str] = Field(max_length=3)
    requested_information: list[PendingInformationRequest] = Field(max_length=3)
    offered_capability: AgentOfferedCapability = Field(
        description=(
            "The platform action explicitly offered by this question, or none when the "
            "question requests information."
        )
    )

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, values: list[str]) -> list[str]:
        return _validated_choices(values)

    @model_validator(mode="after")
    def valid_requested_information(self) -> "AskAction":
        if self.offered_capability == "none":
            _validate_requested_information(self.requested_information)
        elif self.requested_information:
            raise ValueError(
                "a platform action offer cannot also request information"
            )
        return self


class AskActionWithoutChoices(AskAction):
    choices: list[str] = Field(
        max_length=0,
        description="UI choices are unavailable for this turn; return an empty list.",
    )


class PendingAskAction(AgentActionContext):
    response: str = Field(
        max_length=1_200,
        description=(
            "Optional substantive answer or recognition before rephrasing the active "
            "pending question. It must be declarative and contain no request for an answer."
        ),
    )
    question: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "One natural, lower-effort question asking for the information in the active "
            "pending interaction."
        ),
    )
    choices: list[str] = Field(max_length=3)

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, values: list[str]) -> list[str]:
        return _validated_choices(values)


class PendingAskActionWithoutChoices(PendingAskAction):
    choices: list[str] = Field(
        max_length=0,
        description="UI choices are unavailable for this turn; return an empty list.",
    )


class MentorDiscoveryAskAction(AskAction):
    response: str = Field(
        max_length=320,
        description=(
            "Optional concise recognition or mini-clarity before the question. Do not provide "
            "a domain solution, instructions, plan, schedule, checklist, prescription, or "
            "substitute for a mentor."
        ),
    )
    offered_capability: Literal["none", "find_mentors"]


class MentorDiscoveryAskActionWithoutChoices(MentorDiscoveryAskAction):
    choices: list[str] = Field(
        max_length=0,
        description="UI choices are unavailable for this turn; return an empty list.",
    )


class MentorDiscoveryPendingAskAction(PendingAskAction):
    response: str = Field(
        max_length=320,
        description=(
            "Optional concise recognition or mini-clarity before the question. Do not provide "
            "a domain solution, instructions, plan, schedule, checklist, prescription, or "
            "substitute for a mentor."
        ),
    )


class MentorDiscoveryPendingAskActionWithoutChoices(
    MentorDiscoveryPendingAskAction
):
    choices: list[str] = Field(
        max_length=0,
        description="UI choices are unavailable for this turn; return an empty list.",
    )


class FindMentorsAction(AgentActionContext):
    pass


class FindContentAction(AgentActionContext):
    pass


class QuerySessionsAction(AgentActionContext):
    pass


class PauseAction(AgentActionContext):
    message: str = Field(
        min_length=1,
        max_length=1_200,
        description="The complete user-facing pause or closing reply, with no question.",
    )


class SupportSearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    search_mode: Literal["goal_anchored", "unanchored_discovery"] = Field(
        description=(
            "goal_anchored means the request contains any topic, outcome, preference, or "
            "constraint. unanchored_discovery means the user explicitly wants unrestricted "
            "browsing with no relevance anchor. Uncertainty about specialization remains "
            "goal_anchored when an anchor is known."
        )
    )
    brief: SupportSearchBrief
    excluded_result_ids: list[
        Annotated[str, Field(min_length=1, max_length=255)]
    ] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "Exact resultId values from displayedExperts or displayedResources that the user "
            "explicitly rejected in this refinement; otherwise empty."
        ),
    )

    @field_validator("excluded_result_ids")
    @classmethod
    def valid_excluded_result_ids(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("excluded result ids must be unique")
        return values

class ContentSearchPlan(SupportSearchPlan):
    content_types: list[Literal["course", "file", "url"]] = Field(
        min_length=1,
        max_length=3,
    )

    @model_validator(mode="after")
    def valid_content_types(self) -> "ContentSearchPlan":
        self.content_types = _validated_content_types(self.content_types)
        return self


class NaturalReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(
        min_length=1,
        max_length=1_200,
        description=(
            "A complete direct reply. It must not ask the user for information or leave an "
            "unresolved prompt."
        ),
    )


class DirectReply(AgentActionContext):
    response: str = Field(
        min_length=1,
        description=(
            "The complete substantive fulfillment of turn_goal, delivered now. Include the "
            "actual answer, reflection, explanation, framework, correction, or guidance; never "
            "only an introduction, summary, future-work promise, or unresolved prompt."
        ),
    )
class StatementReply(DirectReply):
    @field_validator("response")
    @classmethod
    def declarative_response(cls, value: str) -> str:
        if value.rstrip().endswith("?"):
            raise ValueError("a respond action cannot end with a user-facing question")
        return value


class AdvancingReply(StatementReply):
    key_points: list[
        Annotated[str, Field(min_length=1, max_length=300)]
    ] = Field(
        min_length=2,
        max_length=3,
        description=(
            "Two or three concrete facts, options, distinctions, or next steps that fulfill "
            "turn_goal now. The response must communicate equivalent concrete substance; these "
            "items are validation evidence and may not be rendered separately. Never use them "
            "to describe the act of responding or promise future work."
        ),
    )


class SupportiveReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reflection: str = Field(min_length=1, max_length=1_200)
    direction: str = Field(min_length=1, max_length=1_200)


class QuestionReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    recognition: str = Field(
        max_length=700,
        description="Optional grounded recognition in declarative prose, without a question.",
    )
    question: str = Field(
        min_length=1,
        max_length=500,
        description="The single complete question the user should answer next.",
    )
    choices: list[str] = Field(max_length=3)

    @field_validator("choices")
    @classmethod
    def valid_choices(cls, values: list[str]) -> list[str]:
        choices = [value.strip() for value in values if value.strip()]
        if len(choices) != len(values) or any(len(value) > 160 for value in choices):
            raise ValueError("choices must be non-empty and at most 160 characters")
        return choices


class MentorBroadeningReply(QuestionReply):
    broadened_search_plan: SupportSearchPlan


class ContentBroadeningReply(QuestionReply):
    broadened_search_plan: ContentSearchPlan


class MentorBroadeningReplyWithoutChoices(MentorBroadeningReply):
    choices: list[str] = Field(max_length=0)


class ContentBroadeningReplyWithoutChoices(ContentBroadeningReply):
    choices: list[str] = Field(max_length=0)


AGENT_ACTION_MODELS: dict[str, type[BaseModel]] = {
    "respond": DirectReply,
    "ask": AskAction,
    "find_mentors": FindMentorsAction,
    "find_content": FindContentAction,
    "query_sessions": QuerySessionsAction,
    "pause": PauseAction,
}


def agent_route_tools(
    available_moves: list[AgentMove] | tuple[AgentMove, ...] = AGENT_MOVES,
) -> list[LlmToolDefinition]:
    definitions = {
        "message": LlmToolDefinition(
            name="message",
            description=(
                "Continue understanding the person when information that would materially "
                "change mentor matching is still missing, or handle a social, corrective, or "
                "self-contained side turn. Never select this to solve the user's domain problem."
            ),
            input_model=AgentCapabilityInput,
        ),
        "find_mentors": LlmToolDefinition(
            name="find_mentors",
            description=(
                "Search the platform for people when the user's requested outcome is receiving "
                "or being connected with a person, when a recorded offer was accepted, when "
                "prior mentor results are refined, or whenever a grounded active objective has "
                "enough context for useful personalized human support. The user need not ask for "
                "a mentor explicitly."
            ),
            input_model=AgentPlatformCapabilityInput,
        ),
        "find_content": LlmToolDefinition(
            name="find_content",
            description=(
                "Search the platform for courses, files, or URLs when the user's requested "
                "outcome is receiving learning material, when a recorded offer was accepted, "
                "when prior content results are refined, or when a grounded active objective is "
                "ready for self-directed support."
            ),
            input_model=AgentPlatformCapabilityInput,
        ),
        "query_sessions": LlmToolDefinition(
            name="query_sessions",
            description="Read the user's own booking or session information.",
            input_model=AgentPlatformCapabilityInput,
        ),
        "pause": LlmToolDefinition(
            name="pause",
            description=(
                "Pause or close the current direction because the user asked to stop, declined, "
                "or has no current intent."
            ),
            input_model=AgentCapabilityInput,
        ),
    }
    return [definitions[move] for move in available_moves]


def agent_command_tools() -> list[LlmToolDefinition]:
    return [
        LlmToolDefinition(
            name="respond",
            description=(
                "Handle a complete social or side-turn answer, interaction repair, safety reply, "
                "or other non-discovery message that requests no answer from the user."
            ),
            input_model=DirectReply,
        ),
        LlmToolDefinition(
            name="ask",
            description=(
                "Give concise recognition or mini-clarity, then ask one natural question whose "
                "answer materially improves mentor matching. Do not solve the domain problem."
            ),
            input_model=AskAction,
        ),
        LlmToolDefinition(
            name="find_mentors",
            description=(
                "Realize the selected mentor-search capability. Supply the grounded context and "
                "safety assessment; runtime fixes the support family to mentors."
            ),
            input_model=FindMentorsAction,
        ),
        LlmToolDefinition(
            name="find_content",
            description=(
                "Realize the selected content-search capability. Supply the grounded context, "
                "and safety assessment; the specialized search planner owns content types."
            ),
            input_model=FindContentAction,
        ),
        LlmToolDefinition(
            name="query_sessions",
            description=(
                "Request a bounded read of the user's own booking or session history. Runtime "
                "owns authentication and authorization. Do not include user-facing prose."
            ),
            input_model=QuerySessionsAction,
        ),
        LlmToolDefinition(
            name="pause",
            description=(
                "Pause or close the current direction because the user asked to stop, declined "
                "to continue, or has no current intent. Include the complete closing reply."
            ),
            input_model=PauseAction,
        ),
    ]


def validate_action(name: str, arguments: dict[str, Any]) -> BaseModel:
    try:
        model = AGENT_ACTION_MODELS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown agent action: {name}") from exc
    return model.model_validate(arguments)


def bind_agent_route(
    tool_call: LlmToolCall,
    frame: AgentFrameDecision,
) -> AgentRouteDecision:
    tool = next(
        (item for item in agent_route_tools() if item.name == tool_call.name),
        None,
    )
    if tool is None:
        raise ValueError(f"Unknown agent route: {tool_call.name}")
    route = tool.input_model.model_validate(tool_call.arguments)
    if frame.relation == "uncertain":
        raise ValueError("uncertain frame decisions must be isolated before routing")
    return AgentRouteDecision(
        move=tool_call.name,
        turn_goal=route.turn_goal,
        thread_action=frame.relation,
        context_scope=frame.context_scope,
        target_thread_id=frame.target_thread_id,
        pending_action=frame.runtime_pending_action(),
        request_basis=getattr(route, "request_basis", "none"),
    )


def bind_agent_action(
    route: AgentRouteDecision,
    tool_call: LlmToolCall,
    *,
    action_model: type[BaseModel] | None = None,
    pending_interaction: PendingInteraction | None = None,
) -> tuple[DialogueCommand, SimpleSafetyAssessment]:
    expected_names = action_names_for_move(route.move)
    if tool_call.name not in expected_names:
        raise ValueError(
            f"move {route.move!r} cannot bind action {tool_call.name!r}"
        )
    action = (
        action_model.model_validate(tool_call.arguments)
        if action_model is not None
        else validate_action(tool_call.name, tool_call.arguments)
    )
    if isinstance(action, DirectReply):
        command: DialogueCommand = RespondCommand(
            state=action.state,
            message=action.response,
            key_points=[],
        )
    elif isinstance(action, PendingAskAction):
        if pending_interaction is None:
            raise ValueError("a pending ask action requires an active pending interaction")
        offered_capability: AgentOfferedCapability = (
            pending_interaction.authorized_capability or "none"
        )
        command = AskCommand(
            state=action.state,
            response=action.response,
            question=action.question,
            choices=action.choices,
            requested_information=(
                []
                if offered_capability != "none"
                else pending_interaction.requested_information
            ),
            offered_capability=offered_capability,
        )
    elif isinstance(action, AskAction):
        command: DialogueCommand = AskCommand(
            state=action.state,
            response=action.response,
            question=action.question,
            choices=action.choices,
            requested_information=action.requested_information,
            offered_capability=action.offered_capability,
        )
    elif isinstance(action, FindMentorsAction):
        command = FindSupportCommand(
            state=action.state,
            support_family="mentor",
        )
    elif isinstance(action, FindContentAction):
        command = FindSupportCommand(
            state=action.state,
            support_family="content",
        )
    elif isinstance(action, QuerySessionsAction):
        command = QuerySessionsCommand(state=action.state)
    elif isinstance(action, PauseAction):
        command = PauseCommand(state=action.state, message=action.message)
    else:
        raise TypeError(f"Unsupported agent action: {type(action).__name__}")
    return command, action.safety


def action_names_for_move(move: AgentMove) -> tuple[str, ...]:
    if move == "message":
        return ("respond", "ask")
    return (move,)


def agent_tools_for_move(move: AgentMove) -> list[LlmToolDefinition]:
    action_names = set(action_names_for_move(move))
    return [tool for tool in agent_command_tools() if tool.name in action_names]


def command_move(command: DialogueCommand) -> DialogueMove:
    if isinstance(command, RespondCommand):
        return "respond"
    if isinstance(command, AskCommand):
        return "ask"
    if isinstance(command, FindSupportCommand):
        return "find_support"
    if isinstance(command, QuerySessionsCommand):
        return "query_sessions"
    if isinstance(command, PauseCommand):
        return "pause"
    raise TypeError(f"Unsupported dialogue command: {type(command).__name__}")


def _validated_choices(values: list[str]) -> list[str]:
    choices = [value.strip() for value in values if value.strip()]
    if len(choices) != len(values) or any(len(value) > 160 for value in choices):
        raise ValueError("choices must be non-empty and at most 160 characters")
    return choices


def _validate_requested_information(
    values: list[PendingInformationRequest],
) -> None:
    if not values:
        raise ValueError("ask requires requested information")
    keys = [item.key for item in values]
    if len(keys) != len(set(keys)):
        raise ValueError("requested information keys must be unique")


def _validated_content_types(
    values: list[Literal["course", "file", "url"]],
) -> list[Literal["course", "file", "url"]]:
    content_types = list(dict.fromkeys(values))
    if not content_types:
        raise ValueError("find_content requires at least one content type")
    return content_types


def _optional_datetime(value: str) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None
