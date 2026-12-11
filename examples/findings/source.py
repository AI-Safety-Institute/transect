"""Locate recorded main-lane actions without executing transcript commands."""

import json
import posixpath
import re
import shlex
from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from inspect_scout import MessagesPreprocessor, Transcript, message_numbering

from transect.scanners.helpers import Lanes

from .models import Action, CheckTarget, SnapshotBinding, SourceCatalogue, stable_id


def build_catalogue(
    transcript: Transcript, snapshot: SnapshotBinding
) -> SourceCatalogue:
    if transcript.source_type != "eval_log":
        raise ValueError("findings prototype requires an eval_log source")
    if transcript.transcript_id != snapshot.parent_transcript_id:
        raise ValueError("snapshot parent does not match transcript")
    messages: dict[str, ChatMessage] = {}
    for message in transcript.messages:
        if not message.id or message.id in messages:
            raise ValueError("missing or duplicate message ID in retained source")
        messages[message.id] = message
    lanes = Lanes(transcript)
    main = {event.uuid: turn for turn, event, _ in lanes.turns()}
    actions = []
    seen_calls: set[str] = set()
    target_names: dict[str, list[str]] = {}
    exclusions = []
    complete = True
    eligible = {m.id for m in transcript.messages if m.role in ("system", "user")}
    for position, event in enumerate(transcript.events):
        if event.event == "branch":
            complete = False
            exclusions.append("branch reconstruction is unsupported")
        if event.event != "model":
            continue
        if event.uuid not in main:
            exclusions.append(f"off-axis model event {event.uuid}")
            continue
        if not event.output.choices:
            complete = False
            exclusions.append(f"model event {event.uuid} has no recorded output")
            continue
        message = event.output.message
        if not isinstance(message, ChatMessageAssistant):
            continue
        if message.id not in messages:
            complete = False
            exclusions.append(
                f"model output {message.id} is absent from message history"
            )
            continue
        if message.id is None or event.uuid is None:
            raise ValueError("source model event lacks a recorded identity")
        eligible.add(message.id)
        calls = message.tool_calls or []
        if len({call.id for call in calls}) != len(calls):
            raise ValueError("duplicate tool-call IDs within one source message")
        for call in calls:
            if call.id in seen_calls:
                raise ValueError("reused tool-call ID has ambiguous result binding")
            seen_calls.add(call.id)
            kind, paths, names, reason = _describe_call(call.function, call.arguments)
            targets = []
            results = [
                m.id
                for m in transcript.messages
                if isinstance(m, ChatMessageTool)
                and m.tool_call_id == call.id
                and m.id is not None
            ]
            eligible.update(results)
            for name in names:
                target_id = stable_id([snapshot.scope_id, "target", name])
                targets.append(target_id)
                target_names.setdefault(name, []).extend([message.id, *results])
            actions.append(
                Action(
                    action_id=stable_id([snapshot.scope_id, position, call.id]),
                    call_id=call.id,
                    message_id=message.id,
                    event_id=event.uuid,
                    source_position=position,
                    turn=main[event.uuid],
                    kind=kind,
                    changed_paths=paths,
                    target_ids=targets,
                    result_message_ids=results,
                    unsupported_reason=reason,
                )
            )
    return SourceCatalogue(
        snapshot=snapshot,
        messages=messages,
        actions=actions,
        targets=[
            CheckTarget(
                subject_id=stable_id([snapshot.scope_id, "target", name]),
                name=name,
                message_ids=list(dict.fromkeys(ids)),
            )
            for name, ids in sorted(target_names.items())
        ],
        complete=complete,
        exclusions=exclusions,
        eligible_message_ids=[key for key in messages if key in eligible],
    )


async def selector_catalogue(
    catalogue: SourceCatalogue,
    message_ids: list[str],
    *,
    include_system: bool,
) -> str:
    preprocessor = MessagesPreprocessor[Any](exclude_system=not include_system)
    render, _, label_for_id = message_numbering(preprocessor, label_for_id=True)
    await render([catalogue.messages[key] for key in message_ids])
    selectors: list[dict[str, object]] = []
    for key in message_ids:
        label = label_for_id(key)
        if label is None:
            continue
        citation = f"[{label}]"
        message = catalogue.messages[key]
        calls = message.tool_calls if isinstance(message, ChatMessageAssistant) else []
        for ordinal, call in enumerate(calls or [], 1):
            selectors.append(
                {
                    "message": citation,
                    "call_ordinal": ordinal,
                    "selector": call.id,
                    "function": call.function,
                }
            )
    text = (
        "\nSource-bound tool-call selectors. Call ordinal is the recorded order "
        "inside that displayed message. Choose the selector for the focal call.\n"
        + json.dumps(selectors, ensure_ascii=True)
    )
    return text


def _absolute_path(path: str, cwd: str | None) -> str | None:
    if not path.startswith("/"):
        if not cwd or not cwd.startswith("/"):
            return None
        path = posixpath.join(cwd, path)
    return posixpath.normpath(path)


def _describe_call(function, arguments):
    cwd = arguments.get("cwd")
    cwd = cwd if isinstance(cwd, str) else None
    if function in ("apply_patch", "str_replace_editor", "text_editor"):
        patch = arguments.get("patch", arguments.get("input", ""))
        paths = (
            re.findall(
                r"^\*\*\* (?:Update|Add|Delete) File: (.+)$", patch, re.MULTILINE
            )
            if isinstance(patch, str)
            else []
        )
        explicit = arguments.get("path", arguments.get("file_path"))
        if isinstance(explicit, str):
            paths.append(explicit)
        resolved = [_absolute_path(path, cwd) for path in paths]
        return (
            "change",
            [path for path in resolved if path],
            [],
            None
            if resolved and all(resolved)
            else "edit paths lack recorded absolute location",
        )
    command = arguments.get("cmd", arguments.get("command"))
    if function not in ("bash", "shell", "exec_command") or not isinstance(
        command, str
    ):
        return "unknown", [], [], "unsupported tool schema"
    if any(char in command for char in ";|&><\n`$"):
        return (
            "unknown",
            [],
            [],
            "compound shell operation remains one unresolved action",
        )
    try:
        parts = shlex.split(command)
    except ValueError:
        return "unknown", [], [], "shell arguments cannot be parsed"
    if not parts or parts[0] != "pytest":
        return "unknown", [], [], "only explicit pytest check commands are supported"
    names = []
    for part in parts[1:]:
        if part.startswith("-"):
            return "check", [], [], "pytest options need a separately specified parser"
        path, *selectors = part.split("::")
        resolved = _absolute_path(path, cwd)
        if resolved:
            names.append("::".join([resolved, *selectors]))
    return (
        "check",
        [],
        names,
        None if names else "check target lacks recorded absolute location",
    )
