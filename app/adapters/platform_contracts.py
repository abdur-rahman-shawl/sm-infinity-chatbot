from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


SessionQueryMode = Literal["summary", "search", "detail"]
SessionStatus = Literal[
    "scheduled",
    "in_progress",
    "completed",
    "cancelled",
    "no_show",
]


class PlatformSessionQueryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessionId: str
    mentorUserId: str
    mentorProfileId: str | None = None
    mentorName: str | None = None
    title: str = Field(min_length=1, max_length=240)
    status: SessionStatus
    scheduledAt: AwareDatetime
    sessionType: str
    durationMinutes: int | None = Field(default=None, gt=0)


class PlatformSessionQuerySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inProgressCount: int = Field(ge=0)
    upcomingCount: int = Field(ge=0)
    historicalCount: int = Field(ge=0)
    pastScheduledCount: int = Field(ge=0)
    completedCount: int = Field(ge=0)
    cancelledCount: int = Field(ge=0)
    noShowCount: int = Field(ge=0)
    totalCount: int = Field(ge=0)
    upcomingSessions: list[PlatformSessionQueryItem] = Field(
        default_factory=list,
        max_length=3,
    )
    upcomingSessionsTruncated: bool

    @model_validator(mode="after")
    def validate_counts(self) -> "PlatformSessionQuerySummary":
        historical = (
            self.pastScheduledCount
            + self.completedCount
            + self.cancelledCount
            + self.noShowCount
        )
        if self.historicalCount != historical:
            raise ValueError("historical session count does not match its categories")
        if self.totalCount != (
            self.inProgressCount + self.upcomingCount + self.historicalCount
        ):
            raise ValueError("total session count does not match its categories")
        if len(self.upcomingSessions) > self.upcomingCount:
            raise ValueError("upcoming rows exceed the upcoming session count")
        if self.upcomingSessionsTruncated != (
            self.upcomingCount > len(self.upcomingSessions)
        ):
            raise ValueError("upcoming truncation flag does not match returned rows")
        return self


class PlatformSessionSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matches: list[PlatformSessionQueryItem] = Field(default_factory=list, max_length=5)
    hasMore: bool
    nextCursor: str | None = Field(default=None, max_length=1024)

    @model_validator(mode="after")
    def validate_cursor(self) -> "PlatformSessionSearchResult":
        if self.hasMore != (self.nextCursor is not None):
            raise ValueError("session search cursor does not match hasMore")
        return self


class PlatformSessionDetailItem(PlatformSessionQueryItem):
    description: str | None = Field(default=None, max_length=2_000)
    descriptionTruncated: bool
    startedAt: AwareDatetime | None = None
    endedAt: AwareDatetime | None = None
    bookingSource: str
    meetingType: str | None = None

    @model_validator(mode="after")
    def validate_description(self) -> "PlatformSessionDetailItem":
        if self.description is None and self.descriptionTruncated:
            raise ValueError("missing session description cannot be truncated")
        return self


class PlatformSessionDetailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found: bool
    session: PlatformSessionDetailItem | None = None

    @model_validator(mode="after")
    def validate_found(self) -> "PlatformSessionDetailResult":
        if self.found != (self.session is not None):
            raise ValueError("session detail found flag does not match its payload")
        return self


class PlatformSessionQueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lookupStatus: Literal["ok", "authentication_required"]
    mode: SessionQueryMode
    authenticated: bool
    asOf: AwareDatetime
    summary: PlatformSessionQuerySummary | None = None
    search: PlatformSessionSearchResult | None = None
    detail: PlatformSessionDetailResult | None = None

    @model_validator(mode="after")
    def validate_result(self) -> "PlatformSessionQueryResult":
        results = {
            "summary": self.summary,
            "search": self.search,
            "detail": self.detail,
        }
        populated_count = sum(result is not None for result in results.values())
        if self.lookupStatus == "authentication_required":
            if self.authenticated or populated_count:
                raise ValueError(
                    "unauthenticated session query cannot expose session data"
                )
            return self

        if not self.authenticated:
            raise ValueError("successful session query requires authentication")
        if populated_count != 1 or results[self.mode] is None:
            raise ValueError(
                "successful session query requires exactly its requested result"
            )
        if self.summary is not None:
            for session in self.summary.upcomingSessions:
                if session.status != "scheduled" or session.scheduledAt < self.asOf:
                    raise ValueError(
                        "summary rows must contain only future scheduled sessions"
                    )
        return self
