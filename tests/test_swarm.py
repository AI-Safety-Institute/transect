"""The swarm eval family: a team axis for peer agents with no orchestrator."""

from datetime import datetime, timedelta

import pytest
from helpers import agent_span, model_turn, run_item, tool_event
from inspect_ai.event import (
    CommunicationDelivery,
    CommunicationEvent,
    CommunicationRecord,
    CommunicationRejection,
    CommunicationSend,
    CommunicationWait,
    SampleLimitEvent,
    SwarmEvent,
)
from inspect_ai.log import EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ChatMessageUser
from inspect_scout import Transcript

from transect import Spec, SwarmAxis
from transect.api import _run
from transect.scanners.base import human_intervention, token_timeline
from transect.scanners.helpers import Lanes, main_span, orchestrator_turns
from transect.swarm import TEAM_ROLE, TEAM_VIEW, is_swarm, team_view

T0 = datetime(2026, 1, 1, 10, 0, 0)

BRIEF = ChatMessageUser(id="brief-1", content="You are agent-1 of 2.", source="input")


def sent(span, member, record_id, content, rejected=False):
    """A record a member sent on the shared memory channel."""
    return CommunicationEvent(
        kind="sent",
        source="inspect_swarm",
        agent=member,
        channel="shared_memory",
        record_ids=[record_id],
        send=CommunicationSend(
            record=CommunicationRecord(
                id=record_id, kind="create", sender=member, content=content
            ),
            rejected=(
                CommunicationRejection(control="admit", reason="view it first")
                if rejected
                else None
            ),
        ),
        data={"record": {"op": {"command": "create", "path": "/shared/notes.md"}}},
        span_id=span,
    )


def delivered(span, member, record_id, seq):
    return CommunicationEvent(
        kind="delivered",
        source="inspect_swarm",
        agent=member,
        channel="shared_memory",
        record_ids=[record_id],
        delivery=CommunicationDelivery(recipients=["agent-2"], seq=seq),
        span_id=span,
    )


def waited(span, member):
    """A wait that a delivery and a member's end cut short."""
    return CommunicationEvent(
        kind="waited",
        source="inspect_swarm",
        agent=member,
        wait=CommunicationWait(
            id="x-1", channels=["shared_memory"], outcome="news", duration=3.0
        ),
        data={"woken_by": [1], "ended": [{"member": "agent-1", "status": "submitted"}]},
        span_id=span,
    )


def limit(span):
    return SampleLimitEvent(
        type="token", message="Token limit exceeded", limit=100.0, span_id=span
    )


def ended(span, member, status):
    return SwarmEvent(
        kind="member_result", member=member, data={"status": status}, span_id=span
    )


def swarm_shape(starts=1):
    """Two members under a swarm span: one writes to the board (one record
    delivered, one rejected) and submits; the other waits and then meets the
    sample limit twice."""
    events = [
        *agent_span(
            "S",
            "team",
            inner=[
                *[
                    SwarmEvent(kind="swarm_start", data={}, span_id="S")
                    for _ in range(starts)
                ],
                *agent_span(
                    "A1",
                    "agent-1",
                    inner=[
                        model_turn("a1 reads", input=[BRIEF]),
                        sent("A1", "agent-1", "w-1", "result found"),
                        delivered("A1", "agent-1", "w-1", seq=1),
                        sent("A1", "agent-1", "w-2", "overwrite", rejected=True),
                        tool_event(
                            "g1", function="submit", span_id="A1", result="accepted"
                        ),
                        tool_event("b1", function="bash", span_id="A1", result="ok"),
                        model_turn("a1 done"),
                        ended("A1", "agent-1", "submitted"),
                    ],
                    parent_id="S",
                ),
                *agent_span(
                    "A2",
                    "agent-2",
                    inner=[
                        model_turn("a2 waits"),
                        waited("A2", "agent-2"),
                        limit("A2"),
                        limit("A2"),
                        ended("A2", "agent-2", "errored"),
                    ],
                    parent_id="S",
                ),
            ],
        )
    ]
    for second, event in enumerate(events):
        event.timestamp = T0 + timedelta(seconds=second)
        event.working_start = float(second)
    return events


def transcript(events, messages=()):
    return Transcript(
        transcript_id="t1",
        source_type="eval_log",
        events=events,
        messages=list(messages),
        metadata={},
    )


def team_texts(view):
    return [event.output.message.text for _, event, _ in orchestrator_turns(view)]


def test_a_run_without_a_swarm_is_left_as_recorded():
    """A transcript with no swarm start is returned as it is."""
    plain = transcript(agent_span("R", "react", inner=[model_turn("lead")]))
    assert not is_swarm(plain)
    assert team_view(plain, SwarmAxis()) is plain


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        (
            (),
            [
                "Swarm started: agent-1, agent-2.",
                "agent-1 create w-1 on shared_memory: /shared/notes.md\nresult found",
                "agent-1 ended: submitted.",
                "agent-2 waited 3 s on shared_memory: news; woken by w-1; "
                "agent-1 ended (submitted).",
                "Sample limit reached: token (Token limit exceeded).",
                "agent-2 ended: errored.",
            ],
        ),
        (
            ("submit",),
            [
                "Swarm started: agent-1, agent-2.",
                "agent-1 create w-1 on shared_memory: /shared/notes.md\nresult found",
                "agent-1 called submit({})\naccepted",
                "agent-1 ended: submitted.",
                "agent-2 waited 3 s on shared_memory: news; woken by w-1; "
                "agent-1 ended (submitted).",
                "Sample limit reached: token (Token limit exceeded).",
                "agent-2 ended: errored.",
            ],
        ),
    ],
)
def test_team_events_are_the_axis(tools, expected):
    """The axis is the swarm's start, its delivered records, waits, member
    ends and first limit, plus the named tools' calls; a rejected record,
    a later limit and other tools stay off it."""
    view = team_view(transcript(swarm_shape()), SwarmAxis(tools=tools))
    assert main_span(view).name == "team"
    assert team_texts(view) == expected
    assert view.metadata[TEAM_VIEW] == {
        "span_id": "S",
        "members": ["agent-1", "agent-2"],
        "tools": list(tools),
    }


def test_members_are_sub_agent_lanes_off_the_axis():
    """Each member is a sub-agent lane whose own turns carry no axis turn."""
    view = team_view(transcript(swarm_shape()), SwarmAxis())
    lanes = Lanes(view)
    assert [begin.name for begin in lanes.begins] == ["agent-1", "agent-2"]
    assert {lanes.lane_kind(begin.id) for begin in lanes.begins} == {"subagent"}
    rows = run_item(token_timeline(), view).value["timeline"]
    member_rows = [row for row in rows if row["agent_lane"] is not None]
    assert [row["agent_lane"] for row in member_rows] == [
        "agent-1",
        "agent-1",
        "agent-2",
    ]
    assert all(row["turn"] is None for row in member_rows)


def test_team_turns_record_no_usage():
    """A team turn is no model call: its token fields are None, never 0."""
    view = team_view(transcript(swarm_shape()), SwarmAxis())
    rows = run_item(token_timeline(), view).value["timeline"]
    team = [row for row in rows if row["turn"] is not None]
    assert [row["turn"] for row in team] == list(range(6))
    assert {row["role"] for row in team} == {TEAM_ROLE}
    assert all(
        row["total_tokens"] is None and row["output_tokens"] is None for row in team
    )


def test_two_swarms_in_one_sample_raise():
    """Independent teams have no single axis, so the view refuses them."""
    with pytest.raises(ValueError, match="2 swarms"):
        team_view(transcript(swarm_shape(starts=2)), SwarmAxis())


@pytest.mark.parametrize(
    ("steering_seen", "expected"),
    [(False, []), (True, ["steer now"])],
)
def test_a_lane_brief_is_no_intervention(steering_seen, expected):
    """A message only a lane's first call saw is that lane's brief; a human
    message an orchestrator call saw is still reported."""
    task = ChatMessageUser(id="task", content="Solve the task.", source="input")
    steering = ChatMessageUser(id="steer", content="steer now", source="input")
    lead = [model_turn("lead 0")]
    if steering_seen:
        lead.append(model_turn("lead 1", input=[task, steering]))
    events = agent_span(
        "R",
        "react",
        inner=[
            *lead,
            *agent_span(
                "A", "member", inner=[model_turn("a0", input=[BRIEF])], parent_id="R"
            ),
        ],
    )
    messages = [task, BRIEF, *([steering] if steering_seen else [])]
    found = run_item(human_intervention(), transcript(events, messages)).value
    assert [i["content"] for i in found["interventions"]] == expected


@pytest.mark.parametrize("axis", [None, SwarmAxis(tools=("submit",))])
def test_transect_reads_a_swarm_through_its_team_view(tmp_path, axis):
    """Without swarm_axis a swarm has no orchestrator lane and its scanners
    error; with it the swarm scans cleanly and is stamped as a swarm."""
    log = tmp_path / "swarm.eval"
    write_eval_log(_swarm_log(), str(log))
    results = _run(str(log), Spec(), scans_dir=str(tmp_path / "scans"), swarm_axis=axis)
    timeline = next(
        s for s in results.scan_status.scanners if s.scanner == "token_timeline"
    )
    if axis is None:
        assert timeline.errors == 1
        assert results.token_timeline.empty
        return
    assert not results.scan_status.has_failures
    assert results.transcript_info.eval_family.tolist() == ["swarm"]
    assert results.token_timeline.turn.dropna().astype(int).tolist() == list(range(7))
    assert results.interventions.empty


def _swarm_log() -> EvalLog:
    """The swarm shape as a one-sample eval log."""
    events = swarm_shape()
    task = ChatMessageUser(id="task", content="Solve the task.", source="input")
    sample = EvalSample(
        id="swarm-sample",
        epoch=1,
        input="Solve the task.",
        target="",
        messages=[task, BRIEF],
        events=events,
        uuid="swarm-sample-uuid",
    )
    spec = EvalSpec.model_validate(
        dict(
            created=T0.isoformat(),
            task="swarm-fixture",
            task_id="swarm-task",
            eval_id="swarm-eval",
            run_id="swarm-run",
            model="mockllm/model",
            dataset=dict(name="synthetic swarm", samples=1, sample_ids=[sample.id]),
            config=dict(epochs=1),
        )
    )
    return EvalLog(eval=spec, status="success", samples=[sample])
