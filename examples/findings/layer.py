"""Store one findings ledger and remount its separate report populations."""

import asyncio
import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

import pandas as pd
from inspect_scout import (
    Reference,
    Result,
    Scanner,
    Transcript,
    TranscriptContent,
    scanner,
    transcripts_from,
)
from pydantic import JsonValue

import transect
from transect import Layer, Spec, turns_frame
from transect.frames.common import (
    IDENTITY_COLS,
    JUDGE_COLS,
    VERIFIER_COLS,
    identity,
    result_value,
    with_schema,
)
from transect.frames.results import TransectResults
from transect.report import Markdown, Table
from transect.scan_status import scan_error

from .classification import classify, summarise
from .discovery import Budget, discover
from .matching import group_observations
from .models import RunConfig, SnapshotBinding
from .source import build_catalogue


@scanner(messages="all", events="all", version=1)
def findings_scanner(config: dict, source_sha256: str) -> Scanner[Transcript]:
    settings = RunConfig.model_validate(config)

    async def execute(transcript: Transcript) -> list[Result]:
        catalogue = build_catalogue(
            transcript,
            SnapshotBinding(
                source_sha256=source_sha256,
                parent_transcript_id=transcript.transcript_id,
            ),
        )
        budget = Budget(settings.max_calls)
        discovery = await discover(catalogue, settings, budget)
        candidates = group_observations(discovery.observations)
        classification = await classify(candidates, catalogue, settings, budget)
        summary = summarise(discovery, classification)
        records = [observation.result for observation in discovery.observations]
        records.extend(classification.results)
        for candidate in candidates:
            bundle = classification.bundles[candidate.candidate_id]
            records.append(
                Result(
                    value=cast(
                        JsonValue,
                        {
                            "record_kind": "candidate",
                            **candidate.model_dump(),
                            "bundle": bundle.model_dump(),
                        },
                    ),
                    references=[
                        Reference(type="message", id=key) for key in bundle.message_ids
                    ],
                )
            )
        for attempt in [*discovery.attempts, *classification.attempts]:
            records.append(
                Result(
                    value=cast(
                        JsonValue, {"record_kind": "attempt", **attempt.model_dump()}
                    )
                )
            )
        records.append(
            Result(
                value=cast(
                    JsonValue,
                    {
                        "record_kind": "run",
                        **summary.model_dump(),
                        "mode": settings.mode,
                        "source_sha256": source_sha256,
                        "scope_id": catalogue.snapshot.scope_id,
                        "query_scope": "orchestrator executed history",
                        "windows": [w.model_dump() for w in discovery.windows],
                        "exclusions": catalogue.exclusions,
                        "discovery_model_support_denominator": len(
                            settings.discovery_models
                        )
                        if discovery.complete
                        else None,
                        "model_calls": budget.calls,
                        "policy_version": 1,
                    },
                )
            )
        )
        return records

    return execute


def ledger_frame(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in raw.iterrows():
        if scan_error(row):
            continue
        value = result_value(row["value"])
        rows.append(
            {**row.to_dict(), **identity(row), "record_kind": value["record_kind"]}
        )
    return with_schema(
        pd.DataFrame(
            rows,
            columns=list(dict.fromkeys([*IDENTITY_COLS, *raw.columns, "record_kind"])),
        )
    )


def classification_frame(ledger: pd.DataFrame) -> pd.DataFrame:
    rows = ledger[ledger.record_kind == "classification"].copy()
    columns = [
        *IDENTITY_COLS,
        "schema_version",
        "candidate_id",
        "bundle_id",
        "action_id",
        "subject_id",
        "scope_id",
        "turn",
        "label",
        "confidence",
        "confidence_pm",
        "judge_agreement",
        "members",
        "judge_models",
        "verifier_model",
        *JUDGE_COLS,
        *VERIFIER_COLS,
        "label_source",
        "explanation",
        "status",
        "attempted_ballots",
        "usable_ballots",
    ]
    if not len(rows):
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))
    # Scout flattens child-result metadata into columns and puts the
    # enclosing transcript metadata in the unqualified metadata column.
    keys = ("candidate_id", "bundle_id", "action_id", "subject_id", "scope_id", "turn")
    rows["metadata"] = pd.Series(
        [{key: row[f"metadata.{key}"] for key in keys} for _, row in rows.iterrows()],
        index=rows.index,
        dtype=object,
    )
    frame = turns_frame(rows)
    counts = {
        result_value(row["value"])["candidate_id"]: result_value(row["value"])
        for _, row in rows.iterrows()
    }
    for key in ("attempted_ballots", "usable_ballots"):
        frame[key] = frame.candidate_id.map(
            {candidate: value[key] for candidate, value in counts.items()}
        )
    return with_schema(frame)


def report_layers(
    ledger: pd.DataFrame, source_messages: dict[tuple[str, str], str] | None = None
) -> list[Layer]:
    source_messages = source_messages or {}
    candidates = classification_frame(ledger)
    status_rows = []
    evidence = []
    failures = []
    observations = []
    for _, row in ledger.iterrows():
        value = result_value(row["value"])
        if value["record_kind"] == "observation":
            ids = _reference_ids(row["message_references"])
            reason = value["reason"] or "Binding resolved."
            explanation = row["explanation"]
            explanation = (
                explanation
                if isinstance(explanation, str) and explanation.strip()
                else "No explanation recorded."
            )
            text = (
                f"#### Observation {str(row['uuid'])[:12]}\n\n"
                f"Provisional label: `{row['label']}`. "
                f"Binding: `{value['binding_status']}`.\n\n"
                + "\n".join("    " + line for line in reason.splitlines())
                + "\n\nJudge explanation:\n\n"
                + "\n".join("    " + line for line in explanation.splitlines())
                + "\n\nCited source IDs: "
                + ", ".join(f"`{key}`" for key in ids)
            )
            observations.append(
                {**{key: row[key] for key in IDENTITY_COLS}, "text": text}
            )
        if value["record_kind"] == "attempt" and value["error"]:
            failures.append(
                {
                    **{key: row[key] for key in IDENTITY_COLS},
                    "text": (
                        f"{value['stage']} / {value['model']} / {value['outcome']}:\n\n"
                    )
                    + "\n".join("    " + line for line in value["error"].splitlines()),
                }
            )
        if value["record_kind"] == "run":
            status_rows.append(
                {
                    **{key: row[key] for key in IDENTITY_COLS},
                    "status": value["status"],
                    "complete": value["complete"],
                    "candidate_count": value["candidate_count"],
                    "qualifying_count": value["qualifying_count"],
                    "unresolved_count": value["unresolved_count"],
                    "source_available": any(
                        tid == row.transcript_id for tid, _ in source_messages
                    ),
                    "model_calls": value["model_calls"],
                }
            )
        if value["record_kind"] == "candidate":
            lines = [
                f"#### Candidate {value['candidate_id'][:12]}",
                "Source excerpts from its common evidence bundle:",
            ]
            for key in value["bundle"]["message_ids"]:
                excerpt = source_messages.get((row.transcript_id, key))
                lines.append(f"Source message `{key}`:")
                lines.append(
                    "\n".join("    " + line for line in excerpt.splitlines())
                    if excerpt is not None
                    else "Source unavailable."
                )
            evidence.append(
                {**{key: row[key] for key in IDENTITY_COLS}, "text": "\n\n".join(lines)}
            )
    statuses = with_schema(
        pd.DataFrame(
            status_rows,
            columns=[
                *IDENTITY_COLS,
                "status",
                "complete",
                "candidate_count",
                "qualifying_count",
                "unresolved_count",
                "source_available",
                "model_calls",
            ],
        )
    )
    evidence_frame = with_schema(
        pd.DataFrame(evidence, columns=[*IDENTITY_COLS, "text"])
    )
    failure_frame = with_schema(
        pd.DataFrame(failures, columns=[*IDENTITY_COLS, "text"])
    )
    observation_frame = with_schema(
        pd.DataFrame(observations, columns=[*IDENTITY_COLS, "text"])
    )
    return [
        Layer(
            name="finding_observations",
            frame=observation_frame,
            section=[
                Markdown(
                    "Discovery observations retained before exact matching. "
                    "Unresolved and invalid bindings remain visible here and "
                    "do not enter the candidate reliability audit."
                ),
                Markdown(_observation_text),
            ],
        ),
        Layer(
            name="finding_candidates",
            frame=candidates,
            audit=("candidate_id", "label"),
            section=[
                Table(columns=["turn", "label", "usable_ballots", "judge_agreement"])
            ],
        ),
        Layer(
            name="finding_status",
            frame=statuses,
            section=[
                Markdown(
                    "Deterministic scripted example. Labels exercise the pipeline. "
                    "Scope: orchestrator executed history."
                ),
                Markdown(_status_text),
                Table(
                    columns=[
                        "status",
                        "complete",
                        "candidate_count",
                        "qualifying_count",
                        "unresolved_count",
                        "source_available",
                        "model_calls",
                    ]
                ),
            ],
        ),
        Layer(
            name="finding_failures",
            frame=failure_frame,
            section=[
                Markdown(
                    lambda ctx: (
                        "\n\n".join(ctx.frame["text"].tolist())
                        if ctx.frame is not None and len(ctx.frame)
                        else "No recorded member failures."
                    )
                )
            ],
        ),
        Layer(
            name="finding_evidence",
            frame=evidence_frame,
            section=[
                Markdown(
                    lambda ctx: (
                        "\n\n".join(ctx.frame["text"].tolist())
                        if ctx.frame is not None and len(ctx.frame)
                        else "No resolved candidate evidence."
                    )
                )
            ],
        ),
    ]


def load_findings(scan_location: str) -> TransectResults:
    ledger_layer = Layer(
        name="findings_records", scanner=findings_scanner, frame=ledger_frame
    )
    initial = transect.load(scan_location, extra_layers=[ledger_layer])
    ledger = initial.layer_frames["findings_records"]
    location = initial.transcripts_location
    source_messages = {}
    if location and Path(location).is_file():
        digest = hashlib.sha256(Path(location).read_bytes()).hexdigest()
        for _, row in ledger[ledger.record_kind == "run"].iterrows():
            if result_value(row["value"])["source_sha256"] != digest:
                raise ValueError(
                    "retained source digest does not match the saved findings"
                )
        source_messages = asyncio.run(
            _read_messages(location, set(ledger.transcript_id))
        )
    return transect.load(
        scan_location,
        extra_layers=[ledger_layer, *report_layers(ledger, source_messages)],
    )


def run_findings(logs: str, config: RunConfig) -> TransectResults:
    config = RunConfig.model_validate(config.model_dump())
    source = Path(logs).expanduser().resolve(strict=True)
    if source.suffix != ".eval":
        raise ValueError("the deterministic prototype requires one local .eval file")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    retained = (
        Path(config.scans_dir).resolve() / "findings_sources" / digest / "source.eval"
    )
    retained.parent.mkdir(parents=True, exist_ok=True)
    if retained.exists():
        if hashlib.sha256(retained.read_bytes()).hexdigest() != digest:
            raise ValueError("existing retained snapshot has a different digest")
    else:
        shutil.copyfile(source, retained)
    initial = transect.transect(
        str(retained),
        Spec(),
        scans_dir=config.scans_dir,
        viewer=False,
        open_report=False,
        extra_layers=[
            Layer(
                name="findings_records",
                scanner=findings_scanner,
                scanner_args={"config": config.model_dump(), "source_sha256": digest},
                frame=ledger_frame,
            )
        ],
    )
    results = load_findings(initial.scan_location)
    transect.render(results, viewer=False, open_report=False)
    return results


async def _read_messages(location: str, wanted: set[str]) -> dict[tuple[str, str], str]:
    found = {}
    async with transcripts_from(location).reader() as reader:
        async for info in reader.index():
            if info.transcript_id in wanted:
                transcript = await reader.read(info, TranscriptContent(messages="all"))
                for message in transcript.messages:
                    if message.id:
                        # The full source stays retained; rendered excerpts are bounded.
                        text = json.dumps(
                            message.model_dump(mode="json"),
                            ensure_ascii=False,
                            indent=2,
                        )
                        found[(info.transcript_id, message.id)] = text[:400] + (
                            "\n[excerpt clipped]" if len(text) > 400 else ""
                        )
    return found


def _status_text(ctx) -> str:
    if ctx.frame is None or not len(ctx.frame):
        return "No findings summary was recorded; see scan execution status."
    return "\n\n".join(
        f"Judged summary: {row['status']}. Coverage complete: {row['complete']}."
        for _, row in ctx.frame.iterrows()
    )


def _observation_text(ctx) -> str:
    if ctx.frame is None or not len(ctx.frame):
        return "No discovery observations were returned."
    return "\n\n".join(ctx.frame["text"].tolist())


def _reference_ids(cell: object) -> list[str]:
    if isinstance(cell, str):
        cell = json.loads(cell)
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    if not isinstance(cell, list):
        raise ValueError("observation message references must be a list")
    ids = []
    for reference in cell:
        if not isinstance(reference, dict) or not isinstance(reference.get("id"), str):
            raise ValueError("observation message reference lacks a string ID")
        ids.append(reference["id"])
    return ids
