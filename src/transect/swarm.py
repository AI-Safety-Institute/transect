"""The swarm eval family: peer agents working on one sample with no
orchestrator, as inspect_swarm runs them.

A swarm runs in one agent span that holds a sibling agent span per
member and no model turns of its own, so the sample has no orchestrator
lane to number (`scanners.helpers.main_span` raises). Passed
``swarm_axis=SwarmAxis()``, `transect()` reads such a sample through its
team view (`team_view`): the swarm's span gains one team turn per event
that changes what the whole team has or knows, those turns are the axis,
and each member is a sub-agent lane. The team turns come from the
events the swarm records, Inspect's ``SwarmEvent`` and
``CommunicationEvent``, plus the calls of the tools `SwarmAxis.tools`
names:

- the swarm's start (``swarm_start``);
- every record a member sent that was delivered (a ``sent``
  communication with no rejection): a write to shared memory, a
  message, a topic post;
- every wait's outcome (a ``waited`` communication);
- every member's end (``member_result``) and its status;
- the first sample limit reached (each later one is a member stopping
  on the same limit, which its end already records);
- every call of a tool `SwarmAxis.tools` names.

A team turn is not a model call. It is a ``ModelEvent`` with role
``swarm`` (`TEAM_ROLE`) and model ``none/none``, with no input, no tools
and no usage, so the token frames show no data for it, never zero. Its
assistant text states the event, and its metadata names the event it
stands for (`TEAM_TURN`). A team turn sits right after the event it
stands for and takes that event's time, so the axis keeps the order of
the event stream; a tool call's turn records the call's completion as
``completed``.

`transect()` builds the team view into the scan's transcript snapshot
database, so every scanner and custom layer reads the same axis and the
source log is never changed. The view records the swarm's span, its
members and the axis tools under the transcript metadata key
`TEAM_VIEW`; the eval_setup scanner stamps a transcript with one as
``eval_family`` ``swarm`` on `transcript_info`.
"""

import json
from typing import Any

from inspect_ai.event import ModelEvent
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    GenerateConfig,
    ModelOutput,
)
from inspect_scout import Transcript
from pydantic import BaseModel

EVAL_FAMILY = "swarm"
TEAM_ROLE = "swarm"
TEAM_MODEL = "none/none"
TEAM_TURN = "team_turn"  # ModelEvent metadata key of a team turn
TEAM_VIEW = "transect_team_view"  # transcript metadata key of a team view


class SwarmAxis(BaseModel, frozen=True):
    """What goes on a swarm's team axis beyond the events the swarm
    records itself (see the module docstring)."""

    tools: tuple[str, ...] = ()
    """Tools whose calls are team turns too, by function name: a task
    tool whose result matters to the whole team, such as a submission
    or a scorer. A call's turn states its arguments, its result and any
    error."""


def is_swarm(transcript: Any) -> bool:
    """Whether a transcript records a swarm's start."""
    return any(_is_swarm_start(event) for event in transcript.events)


def is_team_view(metadata: Any) -> bool:
    """Whether transcript metadata marks a team view (`team_view`)."""
    return isinstance(metadata, dict) and isinstance(metadata.get(TEAM_VIEW), dict)


def team_view(transcript: Transcript, axis: SwarmAxis) -> Transcript:
    """The transcript with a team turn after each team event, or the
    transcript itself when it records no swarm.

    Args:
        transcript: A transcript read with its events, messages and
            metadata.
        axis: The tools whose calls are team turns too.

    Returns:
        A copy whose events carry the team turns in the swarm's span and
        whose metadata records the view under `TEAM_VIEW`.

    Raises:
        ValueError: When the transcript records more than one swarm:
            independent teams have no single axis.
    """
    starts = [event for event in transcript.events if _is_swarm_start(event)]
    if not starts:
        return transcript
    if len(starts) > 1:
        raise ValueError(
            f"transcript records {len(starts)} swarms; a team axis numbers one swarm"
        )
    team_span = starts[0].span_id
    spans = {e.id: e for e in transcript.events if e.event == "span_begin"}
    members = [
        span.name
        for span in spans.values()
        if span.parent_id == team_span and span.type == "agent"
    ]
    record_ids = _record_ids_by_seq(transcript.events)
    tools = set(axis.tools)
    events: list[Any] = []
    limit_seen = False
    for event in transcript.events:
        events.append(event)
        text: str | None = None
        member: str | None = None
        if event.event == "swarm" and event.kind == "swarm_start":
            text = f"Swarm started: {', '.join(members) or 'no members'}."
        elif event.event == "swarm" and event.kind == "member_result":
            member = event.member
            status = event.data.get("status", "status not recorded")
            text = f"{member} ended: {status}."
        elif event.event == "communication" and event.kind == "sent":
            if event.send is not None and event.send.rejected is None:
                member = event.agent
                text = _sent_text(event)
        elif event.event == "communication" and event.kind == "waited":
            member = event.agent
            text = _waited_text(event, record_ids)
        elif event.event == "sample_limit" and not limit_seen:
            if _member_of(spans, event.span_id, team_span) is not None:
                limit_seen = True
                text = f"Sample limit reached: {event.type} ({event.message})."
        elif event.event == "tool" and event.function in tools:
            member = _member_of(spans, event.span_id, team_span)
            if member is not None:
                text = _tool_text(event, member)
        if text is not None:
            events.append(_team_turn(event, team_span, text, member, len(events)))
    metadata = {
        **(transcript.metadata or {}),
        TEAM_VIEW: {
            "span_id": team_span,
            "members": members,
            "tools": list(axis.tools),
        },
    }
    return transcript.model_copy(update={"events": events, "metadata": metadata})


def _is_swarm_start(event: Any) -> bool:
    return event.event == "swarm" and event.kind == "swarm_start"


def _team_turn(
    source: Any, team_span: str | None, text: str, member: str | None, position: int
) -> ModelEvent:
    """A team turn standing for ``source``: no input, tools or usage."""
    key = source.uuid or f"event-{position}"
    message = ChatMessageAssistant(id=f"team-{key}", content=text, model=TEAM_MODEL)
    return ModelEvent(
        uuid=f"team-{key}",
        span_id=team_span,
        timestamp=source.timestamp,
        working_start=source.working_start,
        model=TEAM_MODEL,
        role=TEAM_ROLE,
        input=[],
        tools=[],
        tool_choice="none",
        config=GenerateConfig(),
        output=ModelOutput(
            model=TEAM_MODEL,
            choices=[ChatCompletionChoice(message=message, stop_reason="stop")],
        ),
        completed=getattr(source, "completed", None) or source.timestamp,
        metadata={
            TEAM_TURN: {"event": source.event, "uuid": source.uuid, "member": member}
        },
    )


def _sent_text(event: Any) -> str:
    """A delivered record: who sent what where, then its text."""
    record = event.send.record
    head = f"{record.sender} {record.kind}"
    if record.id:
        head += f" {record.id}"
    if event.channel:
        head += f" on {event.channel}"
    if record.to:
        head += f" to {', '.join(record.to)}"
    path = _op_field(event.data, "path")
    if path:
        head += f": {path}"
    content = record.content if record.content is not None else "(no text recorded)"
    return f"{head}\n{content}"


def _waited_text(event: Any, record_ids: dict[int, list[str]]) -> str:
    """A wait's outcome: how long, on what, and what ended it."""
    wait = event.wait
    if wait is None:
        return f"{event.agent} waited (outcome not recorded)."
    channels = ", ".join(wait.channels) or "the team"
    waited = f"{event.agent} waited {wait.duration:.0f} s on {channels}"
    parts = [f"{waited}: {wait.outcome}"]
    woken = [
        record
        for seq in _list(event.data.get("woken_by"))
        if isinstance(seq, int)
        for record in record_ids.get(seq, [str(seq)])
    ]
    if woken:
        parts.append(f"woken by {', '.join(woken)}")
    for ended in _list(event.data.get("ended")):
        if isinstance(ended, dict):
            parts.append(f"{ended.get('member')} ended ({ended.get('status')})")
    return "; ".join(parts) + "."


def _tool_text(event: Any, member: str) -> str:
    """A named tool's call: its arguments, then its result or error."""
    arguments = json.dumps(event.arguments, ensure_ascii=False, default=str)
    head = f"{member} called {event.function}({arguments})"
    if event.error is not None:
        return f"{head}\nerror: {event.error.message}"
    return f"{head}\n{_result_text(event.result)}"


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "\n".join(getattr(part, "text", None) or str(part) for part in result)
    return json.dumps(result, ensure_ascii=False, default=str)


def _record_ids_by_seq(events: list[Any]) -> dict[int, list[str]]:
    """Each delivery's place in the swarm's delivery order, to its records."""
    return {
        event.delivery.seq: list(event.record_ids)
        for event in events
        if event.event == "communication"
        and event.kind == "delivered"
        and event.delivery is not None
        and event.delivery.seq is not None
    }


def _op_field(data: Any, name: str) -> str | None:
    record = data.get("record") if isinstance(data, dict) else None
    op = record.get("op") if isinstance(record, dict) else None
    value = op.get(name) if isinstance(op, dict) else None
    return value if isinstance(value, str) else None


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _member_of(
    spans: dict[str, Any], span_id: str | None, team_span: str | None
) -> str | None:
    """The member whose span holds ``span_id``: the swarm span's child on
    its path to the root."""
    seen: set[str] = set()
    while span_id in spans and span_id not in seen:
        seen.add(span_id)
        span = spans[span_id]
        if span.parent_id == team_span:
            return span.name
        span_id = span.parent_id
    return None
