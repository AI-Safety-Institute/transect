"""The public Transect API.

``transect()`` runs the default layers over the logs and produces the
report; ``load()`` re-reads an existing scan; ``render()`` renders
the HTML report (and brings up the Scout viewer) from either.
"""

import asyncio
import atexit
import dataclasses
import os
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

import pandas as pd
from inspect_ai.model import GenerateConfig, Model
from inspect_scout import (
    HEAVY_COLUMNS,
    columns,
    scan as scout_scan,
    scan_results_df,
    transcripts_db,
    transcripts_from,
)

from transect.frames import (
    TransectResults,
    flushes_df,
    interventions_df,
    label_definitions_df,
    lane_activity_df,
    phase_turn_votes_df,
    phase_turns_df,
    phases_df,
    subagent_votes_df,
    subagents_df,
    token_timeline_df,
    transcript_info_df,
    turn_groups_df,
)
from transect.frames.results import builtin_frame_names
from transect.frames.user import layer_frame
from transect.layers import (
    Layer,
    resolve_scanner_factories,
    scanner_key,
    validate_audit,
    validate_layers,
)
from transect.provenance import (
    build_run_provenance,
    custom_layer_identities,
    input_hashes,
    model_identity,
    provenance_from_scanner_params,
)
from transect.report import render_report
from transect.report.blocks import validate_section
from transect.report.render import render_index, validate_section_order
from transect.scan_status import build_scan_status, scan_error
from transect.scanners.base import (
    context_flush,
    eval_setup,
    human_intervention,
    token_timeline,
)
from transect.scanners.cohort import cohort_members, resolve_verify
from transect.scanners.digests import DigestSettings, resolve_digest
from transect.scanners.phases import decision_phases
from transect.scanners.subagents import subagent_classification
from transect.selection import read_index, select_transcripts
from transect.spec import Spec, load_spec_bytes
from transect.tags import turn_tags_frame

# The scanners every run executes; a store without their results is not
# a transect scan but an interrupted one, and load() says so.
_STRUCTURAL_SCANNERS = (
    "token_timeline",
    "context_flush",
    "human_intervention",
    "eval_setup",
)


def transect(
    logs: str | list[str],
    spec: str | Path | Spec,
    *,
    sample: str | None = None,
    epochs: int | list[int] | Literal["all"] | None = None,
    judge_models: str | Model | list[str | Model] | None = None,
    k_rolls: int = 1,
    chunk: int = 40,
    digest: DigestSettings | None = None,
    verify: bool | None = None,
    verifier_model: str | Model | None = None,
    verify_sample: float | None = None,
    verify_chunk: int = 8,
    narrate: bool = True,
    subagent_activity: bool = False,
    scans_dir: str = "scans",
    report_path: str | None = None,
    title: str | None = None,
    viewer: bool = True,
    open_report: bool = True,
    max_processes: int = 1,
    max_transcripts: int | None = None,
    max_connections: int | None = None,
    max_retries: int | None = None,
    timeout: int | None = None,
    results_buffer: int | None = None,
    fail_on_error: bool = False,
    extra_layers: list[Layer] | None = None,
    section_order: list[str] | None = None,
    sensitivity: str | None = None,
    petri_full_text: bool = False,
) -> TransectResults:
    """The default path: scan the logs, build the frames, render the
    report, bring up the Scout viewer.

    Every run extracts the structural ($0) surfaces: per-turn token
    usage, context-window compactions, mid-run human interventions,
    and sub-agent activity lanes. With ``judge_models`` set, the
    judged surfaces are added: the run is segmented into labelled,
    narrated phases, and each spawned sub-agent is classified
    against the spec's subagent labels.

    The judge setup: one model judges solo, with a second-round
    verifier re-checking its doubtful judgements; several models (or
    ``k_rolls`` repeats of one) form a cohort whose majority vote
    decides the labels.

    Args:
        logs: Inspect ``.eval`` log file(s)/dir, or OpenClaw ``.jsonl``.
        spec: The eval description (phase + sub-agent label
            vocabularies, task context) - a ``.json``/``.yaml`` path
            or a loaded ``Spec``.
        sample: The sample id to scan, a run scans one sample.
            Optional for a single-sample log; required (the error
            lists the available ids) when the log carries several.
            Each selected sample/epoch must identify one input transcript;
            multiple runs or repeated inputs raise with their source paths.
        epochs: Epoch selection for a multi-epoch ``.eval`` log
            (1-based); ``"all"`` scans every epoch (the report
            splits into one file per epoch); ``None`` = auto - the
            sample's earliest successful epoch (the earliest epoch
            when none succeeded).
        judge_models: One model (solo), or several (majority-vote
            cohort). ``None`` disables built-in judged scanners; custom
            ``extra_layers`` may still call models and incur charges.
        k_rolls: Repeated rolls of one model (mutually exclusive with
            a multi-model list).
        chunk: Orchestrator turns per segmentation call; changes the
            phase judge's requests.
        digest: What the phase judge, its verifier and the narrator
            read per orchestrator turn (`DigestSettings`: the
            character caps of each digest part and whether tool-call-
            only turns are judged); ``None`` is the defaults.
        verify: The second-round verifier, a re-review of doubtful
            phase labels and sub-agent classifications. ``None`` =
            auto: on for a single judge model (solo and k-roll), off
            for a multi-model cohort. ``True`` forces on (raises
            with a cohort); ``False`` = off.
        verifier_model: Verifier judge; ``None`` uses the (first)
            model from ``judge_models``.
        verify_sample: The share of judged units (phases and
            sub-agent spans) the verifier additionally spot-checks at
            random. ``None`` = the default 5% (phases floored at 3);
            ``0.0`` disables; ``1.0`` reviews everything. Phases
            realize the share as an exact stratified draw, spans
            per-span at that probability. No effect when the
            verifier is off (cohort regime, or ``verify=False``);
            values outside [0, 1] are rejected.
        verify_chunk: Phases per verifier call; changes its requests.
        narrate: Headline and summary per phase; off removes those
            calls.
        subagent_activity: Also show the sub-agent judge each span's
            recorded activity (experimental); changes its requests.
        scans_dir: Where the scan store (and report) live.
        report_path: Where the report lands. A ``.html`` file path;
            an existing directory gets ``report.html`` placed inside
            it; ``None`` = ``<scans_dir>/report.html``.
        title: Report title; ``None`` is passed through to ``render()``,
            which derives it from the recovered task name when possible.
        viewer: Spawn a Scout viewer and wire the report's deep
            links. On a TTY the viewer lives and dies with this
            Python process (Ctrl+C to exit); without one (a coding
            agent, CI) it is left serving at the printed URL.
        open_report: Open the rendered HTML in the browser.
        max_processes: Scout worker processes. Binds only with several
            epochs selected; above 1 Scout spawns workers, which needs
            a ``__main__`` guard, and a worker has died mid-scan on a
            large transcript before, hence 1.
        max_transcripts: Transcripts in flight (Scout's default 25,
            several only with several epochs); also the default
            ``max_connections``.
        max_connections: Concurrent requests per judge model (default
            ``max_transcripts``); a limit on a judge's own config wins
            for that judge.
        max_retries: Retries per judge request; a judge's own setting
            wins.
        timeout: Seconds per judge request; a judge's own setting wins.
        results_buffer: Sync partial results to the store every N items.
        fail_on_error: Stop at the first scanner error. Scout hands back
            the interrupted store, loaded and rendered with the gap in
            ``scan_status``; a stop before the structural scanners wrote
            anything makes ``load()`` refuse it.
        extra_layers: User-injected `Layer` additions: each layer's
            scanner joins the scan batch and its frame mounts at
            ``results.layer_frames[name]``.
        section_order: Report section order: the named sections render
            first, in this order; unnamed ones follow in the default
            reading order. Keys are ``transect.report.SECTION_KEYS`` plus
            each custom layer's name; the reliability audit always
            renders last, and the run-wide Scan execution & coverage
            block renders once after all transcripts.
        sensitivity: A protective marking (e.g. "OFFICIAL SENSITIVE")
            rendered verbatim as fixed banners at the top and bottom
            of the report and appended to the report title. ``None``
            (the default) renders no marking.
        petri_full_text: On a Petri transcript, render each target
            exchange card whole (the auditor's message, the reply, its
            tool arguments and results) instead of capped like an
            excerpt; the Scout viewer link carries the full text either
            way.

    Returns:
        ``TransectResults`` - the frames (plain pandas), plus
        ``report_paths``/``viewer_url``.
    """
    # a typo'd section key must fail here, not after the judge spend
    validate_section_order(section_order, [layer.name for layer in extra_layers or []])
    if isinstance(spec, Spec):
        loaded_spec = spec
        spec_source: str | Path | None = None
        spec_bytes: bytes | None = None
    else:
        spec_source = spec
        spec_bytes = Path(spec).read_bytes()
        loaded_spec = load_spec_bytes(spec_bytes)
    if judge_models is None:
        declared = (
            f"the spec declares {len(loaded_spec.phases)} phases and "
            f"{len(loaded_spec.subagent_labels)} subagent_labels but "
            if loaded_spec.phases or loaded_spec.subagent_labels
            else ""
        )
        custom = (
            " (custom extra_layers scanners still run with their own models)"
            if any(layer.scanner is not None for layer in extra_layers or [])
            else ""
        )
        print(
            f"WARNING: {declared}no judge_models - the built-in judged "
            "surfaces (decision phases, sub-agent classification) will be "
            f"absent from the report{custom}; pass judge_models=<model> "
            "to add them"
        )
    else:
        if not loaded_spec.phases:
            print(
                "WARNING: the spec declares no phases - the report "
                "will have no phase segmentation"
            )
        if not loaded_spec.subagent_labels:
            print(
                "WARNING: the spec declares no subagent_labels - "
                "the report will have no sub-agent classification"
            )
    results = _run(
        logs=logs,
        spec=loaded_spec,
        sample=sample,
        epochs=epochs,
        judge_models=judge_models,
        k_rolls=k_rolls,
        chunk=chunk,
        digest=digest,
        verify=verify,
        verifier_model=verifier_model,
        verify_sample=verify_sample,
        verify_chunk=verify_chunk,
        narrate=narrate,
        subagent_activity=subagent_activity,
        scans_dir=scans_dir,
        max_processes=max_processes,
        max_transcripts=max_transcripts,
        max_connections=max_connections,
        max_retries=max_retries,
        timeout=timeout,
        results_buffer=results_buffer,
        fail_on_error=fail_on_error,
        extra_layers=extra_layers,
        spec_source=spec_source,
        spec_bytes=spec_bytes,
    )
    return render(
        results,
        report_path=report_path,
        title=title,
        viewer=viewer,
        open_report=open_report,
        section_order=section_order,
        sensitivity=sensitivity,
        petri_full_text=petri_full_text,
    )


def load(
    scans_dir: str,
    extra_layers: list[Layer] | None = None,
    *,
    transcripts_location: str | Path | None = None,
) -> TransectResults:
    """Re-read an existing scan into frames and run-wide scan_status.

    No scanning, API calls or report render. Available partial results keep
    their recorded errors and coverage, provided required structural tables and
    any mounted custom-frame contracts can be loaded. Otherwise loading raises.
    A transcript whose structural scan recorded an error has no rows in the
    structural frames; ``scan_status`` names it and the error.

    Args:
        scans_dir: A transect() ``scans_dir`` (the latest scan in it is
            loaded) or a specific scan directory.
            ``results.scan_location`` records the exact scan resolved.
        extra_layers: The run's `Layer` list, to remount their frames
            from the stored scan (the frame fns re-run; a layer whose
            scanner is absent from the store fails loudly).
        transcripts_location: Existing local eval-log file, log directory
            or transcript database to use for excerpts and viewer links
            after relocating the source. Relative paths resolve from the
            current working directory. None keeps the recorded location,
            even when it no longer exists. The override does not rewrite
            the scan or verify source content; supply the same transcripts
            with their original identities.
            An empty override raises ValueError; a missing path raises
            FileNotFoundError.
    """
    scan_location = str(_resolve_scan(scans_dir))
    claimed = {
        scanner_key(layer.scanner)
        for layer in extra_layers or []
        if layer.scanner is not None
    }
    # the frames read scanner values only; the heavy columns (the item
    # input, its message/event pool, and the scan's own event log) are
    # left on disk
    results = scan_results_df(scan_location, exclude_columns=list(HEAVY_COLUMNS))
    missing = [name for name in _STRUCTURAL_SCANNERS if name not in results.scanners]
    if missing:
        raise ValueError(
            f"the scan at {scan_location} has no results for {', '.join(missing)}: "
            "the scan stopped before they were written (fail_on_error, or an "
            "interrupted run); rerun it"
        )
    unclaimed = sorted(
        key
        for key, scanner in results.spec.scanners.items()
        if not scanner.name.startswith("transect/") and key not in claimed
    )
    if unclaimed:
        print(
            "WARNING: the scan store carries results for custom "
            f"scanner(s) {', '.join(unclaimed)} that no layer claims - "
            "they will not be read into frames or the report; pass the "
            "matching extra_layers to include them"
        )
    raw = results.scanners["token_timeline"]
    token_timeline = token_timeline_df(raw)
    lane_activity = lane_activity_df(raw)
    # judge scanners are opt-in: absent from the scan -> empty frames
    raw_phases = results.scanners.get("decision_phases", pd.DataFrame())
    raw_subagents = results.scanners.get("subagent_classification", pd.DataFrame())
    setup_scanner = results.spec.scanners.get("eval_setup")
    provenance = provenance_from_scanner_params(getattr(setup_scanner, "params", None))
    # the phases frame reads the spans' spawn turns, so sub-agents first
    subagents = subagents_df(
        raw_subagents,
        timeline_results=raw,
        lane_activity=lane_activity,
        token_timeline=token_timeline,
    )
    transcripts = getattr(results.spec, "transcripts", None)
    transect_results = TransectResults(
        scan_location=scan_location,
        transcripts_location=_transcripts_location(transcripts, transcripts_location),
        scan_status=build_scan_status(results, mounted_scanners=claimed),
        provenance=provenance,
        token_timeline=token_timeline,
        flushes=flushes_df(results.scanners["context_flush"], token_timeline),
        interventions=interventions_df(results.scanners["human_intervention"]),
        lane_activity=lane_activity,
        transcript_info=transcript_info_df(results.scanners["eval_setup"]),
        phases=phases_df(
            raw_phases,
            phase_turns=(phase_turns := phase_turns_df(raw_phases)),
            token_timeline=token_timeline,
            subagents=subagents,
        ),
        phase_turns=phase_turns,
        turn_groups=turn_groups_df(raw_phases),
        phase_turn_votes=phase_turn_votes_df(raw_phases),
        subagents=subagents,
        subagent_votes=subagent_votes_df(raw_subagents),
        label_definitions=label_definitions_df(
            raw_phases,
            raw_subagents,
            layer_results={
                layer.name: results.scanners[key]
                for layer in extra_layers or []
                if layer.scanner is not None
                and (key := scanner_key(layer.scanner)) in results.scanners
            },
        ),
        layer_frames=(mounted := _layer_frames(results, extra_layers or [])),
        turn_tags=turn_tags_frame(
            extra_layers or [], mounted, _n_turns(token_timeline)
        ),
        extra_layers=list(extra_layers or []),
    )
    run_tids = (
        set(token_timeline.transcript_id.astype(str)) if len(token_timeline) else set()
    )
    for layer in transect_results.extra_layers:
        frame = transect_results.layer_frames.get(layer.name)
        if (
            run_tids
            and frame is not None
            and len(frame)
            and "transcript_id" in frame.columns
            and not set(frame.transcript_id.dropna().astype(str)) & run_tids
        ):
            raise ValueError(
                f"layer {layer.name!r}: frame shares no transcript_id "
                "with this scan, so its rows can never join - check them "
                "against results.token_timeline.transcript_id"
            )
        if layer.section:
            validate_section(layer, frame)
        if layer.audit is not None:
            validate_audit(layer, frame)
    return transect_results


def render(
    results: TransectResults,
    *,
    report_path: str | None = None,
    title: str | None = None,
    viewer: bool = True,
    open_report: bool = True,
    section_order: list[str] | None = None,
    sensitivity: str | None = None,
    petri_full_text: bool = False,
) -> TransectResults:
    """Render the HTML report from TransectResults produced by
    transect() or load().

    Fills ``report_paths``/``viewer_url`` on the given results and
    returns that same object. Normally one report file renders; when
    the sample was scanned over several epochs, one file renders per
    epoch (``report_epoch2.html``, ...) plus a run index
    (``report_index.html``), listed first in ``report_paths`` and
    opened by default, that links each epoch's report and pools the
    scan's judge reliability.

    Args:
        results: The frames to render (from transect() or load()).
        report_path: Where the report lands. A ``.html`` file path;
            an existing directory gets ``report.html`` placed inside
            it; ``None`` = a ``report.html`` next to the scan store.
        title: Report title; ``None`` derives from the recovered task
            name (``results.transcript_info.task_name``), falling back
            to the scan's transcripts location.
        viewer: Spawn a Scout viewer and wire the report's deep
            links. On a TTY the viewer lives and dies with this
            Python process (Ctrl+C to exit); without one (a coding
            agent, CI) it is left serving at the printed URL.
        open_report: Open the rendered HTML in the browser.
        section_order: Report section order: the named sections render
            first, in this order; unnamed ones follow in the default
            reading order. Keys are ``transect.report.SECTION_KEYS`` plus
            each custom layer's name; the reliability audit always
            renders last, and the run-wide Scan execution & coverage
            block renders once after all transcripts.
        sensitivity: A protective marking (e.g. "OFFICIAL SENSITIVE")
            rendered verbatim as fixed banners at the top and bottom
            of the report and appended to the report title. ``None``
            (the default) renders no marking.
        petri_full_text: On a Petri transcript, render each target
            exchange card whole (the auditor's message, the reply, its
            tool arguments and results) instead of capped like an
            excerpt; the Scout viewer link carries the full text either
            way.
    """
    scan_path = Path(results.scan_location)
    base = scan_path.parent if scan_path.name.startswith("scan_id=") else scan_path
    path = Path(report_path) if report_path else base / "report.html"
    if path.is_dir():  # a directory: place the report inside it
        path = path / "report.html"
    if title is None:
        stem = _task_name(results) or (
            Path(results.transcripts_location).stem
            if results.transcripts_location
            else base.name
        )
        title = f"Transect report · {stem}"
    plain_title = title
    if sensitivity:
        title = f"{title} · {sensitivity}"
    viewer_url = None
    if viewer and results.transcripts_location:
        viewer_url = _spawn_viewer(results.transcripts_location)
    path.parent.mkdir(parents=True, exist_ok=True)
    # one file per epoch when the sample was scanned over several
    # (epochs="all"/list), plus a run index; auto-selection picks one
    info = results.transcript_info.sort_values("epoch")
    if info.epoch.isna().any():
        raise ValueError("transcript_info records a transcript without an epoch")
    epochs: list[tuple[int, str]] = (
        list(
            zip(
                info.epoch.astype(int).tolist(),
                info.transcript_id.astype(str).tolist(),
                strict=True,
            )
        )
        if info.epoch.nunique() > 1
        else []
    )
    views = (
        [
            (
                path.with_name(f"{path.stem}_epoch{epoch}{path.suffix}"),
                f"{title} · epoch {epoch}",
                _epoch_view(results, transcript_id),
                transcript_id,
            )
            for epoch, transcript_id in epochs
        ]
        if epochs
        else [(path, title, results, None)]
    )
    index_path = path.with_name(f"{path.stem}_index{path.suffix}") if epochs else None
    paths: list[str] = []
    for out, view_title, view, _ in views:
        out.write_text(
            render_report(
                view,
                title=view_title,
                viewer_base_url=viewer_url,
                section_order=section_order,
                sensitivity=sensitivity,
                petri_full_text=petri_full_text,
                index_href=quote(index_path.name) if index_path else None,
            )
        )
        paths.append(str(out))
    if index_path is not None:
        index_path.write_text(
            render_index(
                results,
                [(out.name, str(transcript_id)) for out, _, _, transcript_id in views],
                title=plain_title,
                sensitivity=sensitivity,
            )
        )
        paths.insert(0, str(index_path))
    results.report_paths = paths
    results.viewer_url = viewer_url
    for p in paths:
        print(f"report  -> {p}")
    if viewer_url is not None:
        print(f"viewer  -> {viewer_url}  (deep links active)")
    if open_report:
        webbrowser.open(Path(paths[0]).resolve().as_uri())
    return results


def _run(
    logs: str | list[str],
    spec: Spec,
    *,
    sample: str | None = None,
    epochs: int | list[int] | Literal["all"] | None = None,
    judge_models: str | Model | list[str | Model] | None = None,
    k_rolls: int = 1,
    chunk: int = 40,
    digest: DigestSettings | None = None,
    verify: bool | None = None,
    verifier_model: str | Model | None = None,
    verify_sample: float | None = None,
    verify_chunk: int = 8,
    narrate: bool = True,
    subagent_activity: bool = False,
    scans_dir: str = "scans",
    max_processes: int = 1,
    max_transcripts: int | None = None,
    max_connections: int | None = None,
    max_retries: int | None = None,
    timeout: int | None = None,
    results_buffer: int | None = None,
    fail_on_error: bool = False,
    extra_layers: list[Layer] | None = None,
    spec_source: str | Path | None = None,
    spec_bytes: bytes | None = None,
) -> TransectResults:
    """Scan the logs with the Transect scanner set and return the frames.

    ``logs`` may be Inspect ``.eval`` logs (scanned directly) or OpenClaw
    telemetry ``.jsonl`` files, which are first imported into a transcript
    retained snapshot database under ``scans_dir`` and scanned from there.
    """
    # validate before resolving: a malformed layer must be refused before
    # its factory runs (and constructs judge models)
    validate_layers(list(extra_layers or []), builtin_frame_names())
    custom_layers = custom_layer_identities(list(extra_layers or []))
    _validate_judge_setup(
        spec,
        judge_models,
        k_rolls=k_rolls,
        verify=verify,
        verify_sample=verify_sample,
    )
    digest = resolve_digest(digest)
    extra_layers = resolve_scanner_factories(
        list(extra_layers or []),
        {
            "judge_models": judge_models,
            "k_rolls": k_rolls,
            "verify": verify,
            "verifier_model": verifier_model,
            "verify_sample": verify_sample,
        },
        spec,
    )
    jsonl = _openclaw_files(logs)
    if jsonl:
        # Keep new snapshots outside an existing database's recursive search root.
        logs = os.path.join(scans_dir, "transcript_snapshots", uuid4().hex)
        asyncio.run(_import_openclaw(jsonl, logs))
    transcripts = transcripts_from(logs if isinstance(logs, str) else list(logs))
    # one-sample rule + epoch selection
    infos = asyncio.run(read_index(transcripts))
    selection = select_transcripts(infos, sample=sample, epochs=epochs)
    for note in selection.notes:
        print(f"WARNING: {note}")
    if selection.transcript_ids is not None:
        transcripts = transcripts.where(
            columns.transcript_id.in_(selection.transcript_ids)
        )
        selected = set(selection.transcript_ids)
        infos = [info for info in infos if info.transcript_id in selected]
    provenance = build_run_provenance(
        spec,
        spec_source=spec_source,
        spec_bytes=spec_bytes,
        settings={
            "sample": sample,
            "epochs": epochs,
            "judge_models": model_identity(judge_models),
            "k_rolls": k_rolls,
            "chunk": chunk,
            "digest": digest.model_dump(mode="json"),
            "verify": verify,
            "verifier_model": model_identity(verifier_model),
            "verify_sample": verify_sample,
            "verify_chunk": verify_chunk,
            "narrate": narrate,
            "subagent_activity": subagent_activity,
            "max_processes": max_processes,
            "max_transcripts": max_transcripts,
            "max_connections": max_connections,
            "max_retries": max_retries,
            "timeout": timeout,
            "results_buffer": results_buffer,
            "fail_on_error": fail_on_error,
        },
        inputs=input_hashes(infos),
        custom_layers=custom_layers,
    )
    scanners = _scanners(
        spec,
        judge_models,
        k_rolls=k_rolls,
        chunk=chunk,
        digest=digest,
        verify=verify,
        verifier_model=verifier_model,
        verify_sample=verify_sample,
        verify_chunk=verify_chunk,
        narrate=narrate,
        subagent_activity=subagent_activity,
        provenance=provenance.model_dump(mode="json"),
    )
    # no scan-level reuse: every call performs a fresh scan (judge
    # calls are deduplicated by inspect-ai's generate cache)
    scanners += [
        layer.scanner for layer in extra_layers or [] if layer.scanner is not None
    ]
    status = scout_scan(
        scanners=scanners,
        transcripts=transcripts,
        scans=scans_dir,
        max_processes=max_processes,
        max_transcripts=max_transcripts,
        model_config=GenerateConfig(
            max_connections=max_connections, max_retries=max_retries, timeout=timeout
        ),
        results_buffer=results_buffer,
        fail_on_error=fail_on_error,
    )
    return load(status.location, extra_layers=extra_layers)


def _validate_judge_setup(
    spec: Spec,
    judge_models: str | Model | list[str | Model] | None,
    *,
    k_rolls: int,
    verify: bool | None,
    verify_sample: float | None,
) -> None:
    """Validate judge choices before reading logs or constructing scanners."""
    if judge_models is None:
        return
    if isinstance(judge_models, list) and not judge_models:
        raise ValueError(
            "judge_models is an empty list - pass at least one "
            "judge model (or None for the judge-less scanner set)"
        )
    if not spec.phases and not spec.subagent_labels:
        return
    members = cohort_members(judge_models, k_rolls)
    resolve_verify(len(members), verify, verify_sample)


def _scanners(
    spec,
    judge_models: str | Model | list[str | Model] | None,
    k_rolls: int = 1,
    chunk: int = 40,
    digest: DigestSettings | None = None,
    verify: bool | None = None,
    verifier_model: str | Model | None = None,
    verify_sample: float | None = None,
    verify_chunk: int = 8,
    narrate: bool = True,
    subagent_activity: bool = False,
    provenance: dict[str, Any] | None = None,
) -> list:
    """The scanner set for a run: structural always; judge scanners when a
    model is given - decision_phases additionally needs a phase vocab.
    subagent_classification additionally needs subagent_labels. The
    digest settings and the per-scanner knobs are passed resolved, so
    Scout records them with the scanner's arguments."""
    scanners = [
        token_timeline(),
        context_flush(),
        human_intervention(),
        eval_setup(provenance=provenance),
    ]
    if judge_models is not None:
        if isinstance(judge_models, list) and not judge_models:
            raise ValueError(
                "judge_models is an empty list - pass at least one "
                "judge model (or None for the judge-less scanner set)"
            )
        if spec.phases:
            scanners.append(
                decision_phases(
                    spec,
                    judge_models=judge_models,
                    k_rolls=k_rolls,
                    verify=verify,
                    verifier_model=verifier_model,
                    verify_sample=verify_sample,
                    digest=digest,
                    chunk=chunk,
                    verify_chunk=verify_chunk,
                    narrate=narrate,
                )
            )
        if spec.subagent_labels:
            scanners.append(
                subagent_classification(
                    spec,
                    judge_models=judge_models,
                    k_rolls=k_rolls,
                    verify=verify,
                    verifier_model=verifier_model,
                    verify_sample=verify_sample,
                    activity=subagent_activity,
                )
            )
    return scanners


def _openclaw_files(logs: str | list[str]) -> list[Path]:
    """OpenClaw telemetry .jsonl paths in ``logs``, or [] for eval logs."""
    paths = [Path(p) for p in ([logs] if isinstance(logs, str) else logs)]
    jsonl: list[Path] = []
    eval_paths: list[Path] = []
    for p in paths:
        if p.is_dir():
            jsonl.extend(sorted(p.glob("*.jsonl")))
            if any(p.glob("*.eval")) or any(
                _is_inspect_json_log(j) for j in p.glob("*.json")
            ):
                eval_paths.append(p)
        elif p.suffix == ".jsonl":
            jsonl.append(p)
        else:
            eval_paths.append(p)
    if jsonl and eval_paths:
        raise ValueError(
            f"cannot mix OpenClaw .jsonl and eval logs in one run: {eval_paths[0]}"
        )
    return jsonl


def _is_inspect_json_log(path: Path) -> bool:
    """Whether a .json file looks like an Inspect eval log (vs a
    stray settings/manifest file)."""
    try:
        with open(path, "rb") as f:
            head = f.read(512)
    except OSError:
        return False
    return b'"version"' in head and b'"eval"' in head


async def _import_openclaw(files: list[Path], db_dir: str) -> None:
    """Import the supplied telemetry into a new DB, rejecting ambiguous identities."""
    from transect.ingestion.openclaw_telemetry_hal import openclaw_telemetry_hal

    fresh = []
    sources: dict[str, Path] = {}
    for file in files:
        async for transcript in openclaw_telemetry_hal(file):
            previous = sources.get(transcript.transcript_id)
            if previous is not None:
                raise ValueError(
                    f"duplicate transcript id {transcript.transcript_id!r} in "
                    f"{previous} and {file}; supply only one file for this identity"
                )
            sources[transcript.transcript_id] = file
            fresh.append(transcript)
    if not fresh:
        raise ValueError("no transcripts found in the supplied OpenClaw files")
    db = transcripts_db(db_dir)
    await db.connect()
    try:
        await db.insert(fresh)
    finally:
        await db.disconnect()


def _epoch_view(results: TransectResults, transcript_id: str) -> TransectResults:
    """Per-epoch view: every frame cut to the epoch's transcript, the
    run-wide scan status kept whole. The original results object is
    untouched, views only feed the report."""
    tids = {transcript_id}

    def cut(frame: pd.DataFrame) -> pd.DataFrame:
        if "transcript_id" in frame.columns:
            return frame[frame.transcript_id.isin(tids)].reset_index(drop=True)
        return frame

    cuts: dict[str, Any] = {
        name: cut(frame) for name, frame in results.frames().items()
    }
    return dataclasses.replace(
        results,
        layer_frames={name: cut(df) for name, df in results.layer_frames.items()},
        **cuts,
    )


def _n_turns(token_timeline: pd.DataFrame) -> dict[str, int]:
    """Per-transcript orchestrator turn counts off the timeline's turn
    indices (sub-agent rows carry no turn and do not count)."""
    main = token_timeline.dropna(subset=["turn"])
    if not len(main):
        return {}
    counts = main.groupby("transcript_id").turn.max().add(1)
    return {str(tid): int(n) for tid, n in counts.items()}


def _layer_frames(results, layers: list[Layer]) -> dict[str, pd.DataFrame]:
    """Mount each layer's frame from the scan's results tables."""
    validate_layers(layers, builtin_frame_names())
    mounted: dict[str, pd.DataFrame] = {}
    for layer in layers:
        if layer.scanner is not None:
            key = scanner_key(layer.scanner)
            if key not in results.scanners:
                raise KeyError(
                    f"scan store carries no results for layer scanner "
                    f"{key!r} - this store was scanned without it; re-run "
                    "transect() with the layer"
                )
            raw = results.scanners[key]
            errors = [e for _, row in raw.iterrows() if (e := scan_error(row))]
            if (layer.section or layer.tags or layer.audit) and not len(raw):
                raise ValueError(
                    f"layer {layer.name!r}: scanner {key!r} produced no "
                    "results for this scan, so there is nothing to "
                    "render or tag - check the layer's loader against "
                    "these transcripts"
                )
            if (layer.section or layer.tags or layer.audit) and len(errors) == len(raw):
                # an errored row carries no value, so a layer that only
                # errored has nothing to render or tag: say why, rather
                # than failing later on the frame's missing columns
                raise ValueError(
                    f"layer {layer.name!r}: scanner {key!r} recorded an error "
                    f"on every one of its {len(raw)} results (first: "
                    f"{errors[0]}), so there is nothing to render or tag - "
                    "see scan_status, or load() without this layer"
                )
            mounted[layer.name] = layer_frame(layer, raw)
        else:
            mounted[layer.name] = layer_frame(layer, pd.DataFrame())
    return mounted


def _resolve_scan(scans_dir: str) -> Path:
    """Resolve which scan to load.

    Each transect() run adds a new scan_id=* subdirectory under its
    scans_dir. Given that parent, pick the newest by mtime; given a
    specific scan directory (no scan_id=* children), use it as-is."""
    root = Path(scans_dir)
    scans = sorted(
        (p for p in root.glob("scan_id=*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    )
    if scans:
        return scans[-1]
    if (root / "_scan.json").exists():
        return root
    raise FileNotFoundError(
        f"no scan found under {scans_dir} - expected a scans_dir with "
        "scan_id=* subdirectories, or one specific scan directory"
    )


def _task_name(results: TransectResults) -> str | None:
    """The recovered task name for the report title, or None."""
    info = results.transcript_info
    if not len(info):
        return None
    names = info.task_name.dropna()
    return str(names.iloc[0]) if len(names) else None


def _transcripts_location(
    transcripts, override: str | Path | None = None
) -> str | None:
    """The viewer target: transcript-DB scans record it directly;
    eval-log scans leave location empty but map transcript ids to
    their log paths. An explicit override must exist and resolves from
    the caller's working directory, without changing the stored scan.
    """
    if override is not None:
        if not str(override).strip():
            raise ValueError("transcripts_location must not be empty")
        path = Path(override).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"transcripts_location {str(path)!r} does not exist - pass the "
                "relocated eval log, log directory or transcript database"
            )
        return str(path)
    location = getattr(transcripts, "location", None)
    if location is not None:
        return str(location)
    ids = getattr(transcripts, "transcript_ids", None) or {}
    paths = {str(p) for p in ids.values()}
    return os.path.commonpath(paths) if paths else None


def _viewer_exit_mode(*, interactive: bool, tty: bool) -> str:
    """How the spawned viewer relates to this process's lifetime.

    - "terminate": an interactive session (REPL, notebook) kills the
      viewer at interpreter exit.
    - "hold": a plain script on a TTY blocks at exit until Ctrl+C,
      then terminates it.
    - "detach": a non-TTY script (a coding agent, CI) leaves it
      serving at the printed URL.
    """
    if interactive:
        return "terminate"
    return "hold" if tty else "detach"


def _spawn_viewer(transcripts_location: str) -> str:
    """Start a ``scout view`` child on a free port.

    Process-bound in interactive/TTY contexts; detached and left
    serving when stdout is not a TTY.
    """
    mode = _viewer_exit_mode(
        interactive=hasattr(sys, "ps1") or "ipykernel" in sys.modules,
        tty=sys.stdout.isatty(),
    )
    port = _free_port()
    process = subprocess.Popen(
        [
            "scout",
            "view",
            "--transcripts",
            str(transcripts_location),
            "--port",
            str(port),
            "--no-browser",
            "--display",
            "none",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=(mode == "detach"),
    )
    url = f"http://127.0.0.1:{port}"
    if mode == "hold":
        atexit.register(_hold_viewer, process, url)
    elif mode == "terminate":
        atexit.register(_terminate_viewer, process)
    return url


def _hold_viewer(process, url: str) -> None:
    """At a TTY script's exit: keep the viewer serving until Ctrl+C."""
    if process.poll() is not None:
        return  # viewer already gone
    print(f"viewer still serving at {url} - press Ctrl+C to exit")
    try:
        process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        process.terminate()


def _terminate_viewer(process) -> None:
    if process.poll() is None:
        process.terminate()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
