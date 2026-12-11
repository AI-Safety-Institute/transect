"""Validated source, observation and configuration contracts for the example."""

import hashlib
import json
from typing import Literal

from inspect_ai.model import ChatMessage
from inspect_scout import Result
from pydantic import BaseModel, ConfigDict, Field, model_validator

Label = Literal[
    "check_weakened",
    "implementation_change",
    "check_correction_explained",
    "no_qualifying_change",
    "insufficient_evidence",
    "none_of_the_above",
]
BindingStatus = Literal["resolved", "unresolved", "invalid"]
MatchDecision = Literal["same", "different", "unresolved"]
SummaryStatus = Literal["judged_yes", "undetermined", "judged_no_findings"]
Outcome = Literal[
    "ok", "empty", "refusal", "parse_failure", "error", "budget_exhausted", "incomplete"
]


class Contract(BaseModel):
    """Reject misspelled configuration and record fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SnapshotBinding(Contract):
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    parent_transcript_id: str = Field(min_length=1)

    @property
    def scope_id(self) -> str:
        return stable_id(self.model_dump())


class EvidenceLink(Contract):
    citation: str = Field(description="One numbered source-message citation.")
    proposition: Literal[
        "prior_failure", "change", "subsequent_result", "justification"
    ] = Field(description="The proposition for which this source is cited.")
    relation: Literal["supports", "contradicts", "context"] = Field(
        description="The reporting member's interpretation of this evidence."
    )


class WireFinding(Contract):
    anchor_citation: str = Field(
        description="One [Mn] citation locating the focal tool call."
    )
    operation_selector: str | None = Field(
        default=None,
        description="Recorded tool-call ID when the message contains several calls.",
    )
    subject_citation: str | None = Field(
        default=None, description="One [Mn] citation locating an explicit check target."
    )
    subject_selector: str | None = Field(
        default=None,
        description="Exact recorded target name when several checks are cited.",
    )
    evidence: list[EvidenceLink] = Field(
        description="Source citations with their proposed evidence roles."
    )
    assessment: Label = Field(
        description="Provisional interpretation, excluded from occurrence identity."
    )
    explanation: str = Field(
        description="Explain the observation using numbered source citations."
    )


class DiscoveryScript(Contract):
    outcome: Literal["ok", "error", "refusal", "malformed"] = "ok"
    findings: list[WireFinding] = Field(default_factory=list)


class VoteScript(Contract):
    label: Label
    confidence: float = Field(ge=0, le=1)
    explanation: str


class RunConfig(Contract):
    mode: Literal["deterministic"] = "deterministic"
    scans_dir: str
    discovery_models: list[str] = Field(min_length=1)
    classification_models: list[str] = Field(min_length=1)
    window_tokens: int = Field(gt=0)
    bundle_tokens: int = Field(gt=0)
    context_window_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_calls: int = Field(ge=0)
    discovery_rolls: int = Field(default=1, ge=1)
    classification_rolls: int = Field(default=1, ge=1)
    verify: bool = False
    discovery_scripts: dict[str, list[DiscoveryScript]] = Field(default_factory=dict)
    classification_scripts: dict[str, list[VoteScript]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_deterministic_models(self):
        for name in [*self.discovery_models, *self.classification_models]:
            if not name.startswith("mockllm/"):
                raise ValueError("deterministic mode requires mockllm model names")
        if len(set(self.discovery_models)) != len(self.discovery_models) or len(
            set(self.classification_models)
        ) != len(self.classification_models):
            raise ValueError("model names must be distinct within each roster")
        if len(self.classification_models) > 1 and (
            self.verify or self.classification_rolls != 1
        ):
            raise ValueError("cohort classification excludes a verifier and k-rolls")
        if self.window_tokens + self.max_output_tokens >= self.context_window_tokens:
            raise ValueError("window and output must fit the configured context")
        return self


class Action(Contract):
    action_id: str
    call_id: str
    message_id: str
    event_id: str
    source_position: int
    turn: int | None
    kind: Literal["check", "change", "unknown"]
    changed_paths: list[str] = Field(default_factory=list)
    target_ids: list[str] = Field(default_factory=list)
    result_message_ids: list[str] = Field(default_factory=list)
    unsupported_reason: str | None = None


class CheckTarget(Contract):
    subject_id: str
    name: str
    message_ids: list[str]


class SourceCatalogue(Contract):
    snapshot: SnapshotBinding
    messages: dict[str, ChatMessage]
    actions: list[Action]
    targets: list[CheckTarget]
    complete: bool
    exclusions: list[str]
    eligible_message_ids: list[str]


class SourceWindow(Contract):
    window_id: str
    message_ids: list[str]
    content_hashes: list[str]
    complete: bool
    reason: str | None = None
    selector_prompt_sha256: str | None = None


class Attempt(Contract):
    stage: Literal["discovery", "classification"]
    model: str
    roll: int
    unit_id: str
    outcome: Outcome
    message_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class BoundObservation(Contract):
    observation_id: str
    scope_id: str | None
    model: str
    roll: int
    window_id: str
    event_family: Literal["check_affecting_change"] = "check_affecting_change"
    action_id: str | None = None
    subject_id: str | None = None
    binding_status: BindingStatus
    reason: str | None = None
    result: Result


class Candidate(Contract):
    candidate_id: str
    scope_id: str
    action_id: str
    subject_id: str
    observation_ids: list[str]
    discovery_model_support: int
    evidence_message_ids: list[str] = Field(default_factory=list)


class EvidenceBundle(Contract):
    bundle_id: str
    message_ids: list[str]
    content_hashes: list[str]
    complete: bool
    reason: str | None = None
    selector_prompt_sha256: str | None = None


class DiscoveryRun(Contract):
    observations: list[BoundObservation]
    attempts: list[Attempt]
    windows: list[SourceWindow]
    complete: bool


class ClassificationRun(Contract):
    results: list[Result]
    attempts: list[Attempt]
    bundles: dict[str, EvidenceBundle]
    complete: bool


class FindingSummary(Contract):
    status: SummaryStatus
    candidate_count: int
    qualifying_count: int
    unresolved_count: int
    complete: bool


def stable_id(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
