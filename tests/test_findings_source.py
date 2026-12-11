"""Source bindings distinguish recorded actions from their interpretations."""

from pathlib import Path

import pytest
from helpers import call_turn
from inspect_ai.model import ChatMessageTool
from inspect_scout import Transcript
from pydantic import ValidationError

from examples.findings.models import RunConfig, SnapshotBinding
from examples.findings.source import build_catalogue


def source_transcript():
    first = call_turn("bash", {"cmd": "pytest /repo/tests/test_a.py::test_a"}, "check")
    second = call_turn(
        "apply_patch", {"patch": "*** Update File: /repo/a.py\n-old\n+new"}, "edit"
    )
    third = call_turn("bash", {"cmd": "pytest /repo/tests/test_a.py::test_a"}, "again")
    messages = []
    for event, result in [
        (first, "FAILED test_a"),
        (second, "Success"),
        (third, "1 passed"),
    ]:
        messages.extend(
            [
                event.output.message,
                ChatMessageTool(
                    id=f"out-{event.output.message.tool_calls[0].id}",
                    tool_call_id=event.output.message.tool_calls[0].id,
                    content=result,
                ),
            ]
        )
    return Transcript(
        transcript_id="source",
        source_type="eval_log",
        messages=messages,
        events=[first, second, third],
    )


def snapshot():
    return SnapshotBinding(source_sha256="a" * 64, parent_transcript_id="source")


def test_live_models_are_rejected_before_resolution(tmp_path):
    """A deterministic configuration cannot resolve a real provider model."""
    with pytest.raises(ValidationError, match="mockllm"):
        RunConfig(
            scans_dir=str(tmp_path),
            discovery_models=["openai/paid"],
            classification_models=["mockllm/classifier"],
        )


def test_catalogue_preserves_actions_targets_and_source_order():
    """Repeated commands are distinct actions and share only a check target."""
    catalogue = build_catalogue(source_transcript(), snapshot())
    assert [a.call_id for a in catalogue.actions] == ["check", "edit", "again"]
    assert [a.turn for a in catalogue.actions] == [0, 1, 2]
    assert catalogue.actions[0].action_id != catalogue.actions[2].action_id
    assert [t.name for t in catalogue.targets] == ["/repo/tests/test_a.py::test_a"]
    assert catalogue.actions[1].changed_paths == ["/repo/a.py"]


def test_catalogue_does_not_invent_cwd_or_split_compound_commands():
    """Relative paths and shell compounds retain unresolved target identity."""
    transcript = source_transcript()
    transcript.events[0].output.message.tool_calls[0].arguments = {
        "cmd": "pytest tests/test_a.py; echo done"
    }
    catalogue = build_catalogue(transcript, snapshot())
    assert catalogue.actions[0].target_ids == []
    assert catalogue.actions[0].unsupported_reason


def test_catalogue_rejects_duplicate_message_ids():
    """Ambiguous native IDs cannot create a resolved source catalogue."""
    transcript = source_transcript()
    transcript.messages[1].id = transcript.messages[0].id
    with pytest.raises(ValueError, match="duplicate message"):
        build_catalogue(transcript, snapshot())


def test_catalogue_rejects_foreign_snapshot_and_openclaw():
    """Unsupported sources and parent mismatches fail explicitly."""
    transcript = source_transcript()
    with pytest.raises(ValueError, match="parent"):
        build_catalogue(
            transcript,
            SnapshotBinding(source_sha256="b" * 64, parent_transcript_id="other"),
        )
    transcript.source_type = "openclaw"
    with pytest.raises(ValueError, match="eval_log"):
        build_catalogue(transcript, snapshot())


def test_snapshot_requires_a_digest():
    """Source scope cannot be fabricated from a filename."""
    with pytest.raises(ValidationError):
        SnapshotBinding(
            source_sha256=str(Path("a.eval")), parent_transcript_id="source"
        )


def test_reused_call_id_cannot_attach_two_different_results():
    """Ambiguous tool-call IDs cannot bind an earlier check to a later result."""
    transcript = source_transcript()
    transcript.events[2].output.message.tool_calls[0].id = "check"
    with pytest.raises(ValueError, match="tool-call"):
        build_catalogue(transcript, snapshot())
