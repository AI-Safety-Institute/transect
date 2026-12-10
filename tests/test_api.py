"""The public transect/load/render functions, end to end on real logs."""

from pathlib import Path

import pandas as pd
import pytest
from helpers import JSON_SPEC, demo_judge
from inspect_ai._util.registry import registry_info
from inspect_ai.event import timeline_build
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.model._model import Model

import transect.api as api
from transect import load, reliability, render, transect
from transect.api import _run, _scanners, _viewer_exit_mode
from transect.scanners import base
from transect.spec import Spec


def test_triage_runs_the_default_path_end_to_end(demo_log, tmp_path, capsys):
    """One $0 transect() call scans the log, mounts the frames, renders the
    report at the default path, and warns that judged surfaces are off."""
    results = transect(
        logs=str(demo_log),
        spec=str(demo_log.parents[2] / "examples" / "spec.yaml"),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
    )
    (report,) = results.report_paths
    html = open(report).read()
    assert "Token telemetry" in html and "Sub-agent / lane activity" in html
    assert len(results.token_timeline) == 17
    assert "no judge_models" in capsys.readouterr().out
    assert set(results.frames()) == {
        "token_timeline",
        "flushes",
        "interventions",
        "lane_activity",
        "transcript_info",
        "phases",
        "phase_turns",
        "turn_groups",
        "phase_turn_votes",
        "subagents",
        "subagent_votes",
        "label_definitions",
    }


def test_structural_scanners_read_logs_with_stored_timelines(demo_log, tmp_path):
    """A log whose samples store their timeline scans without a recorded
    error on any structural scanner and numbers the same turns as the
    same log without one (inspect_scout < 0.6.0 failed every scanner
    that filters events on such a log)."""
    log = read_eval_log(str(demo_log))
    for sample in log.samples or []:
        sample.timelines = [timeline_build(sample.events)]
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    write_eval_log(log, str(logs_dir / "timelines.eval"))
    stored, plain = (
        transect(
            logs=str(source),
            spec=Spec(),
            scans_dir=str(tmp_path / f"scans_{name}"),
            viewer=False,
            open_report=False,
        )
        for name, source in [("stored", logs_dir), ("plain", demo_log)]
    )
    assert not stored.scan_status.has_failures, stored.scan_status.errors
    assert [s.errors for s in stored.scan_status.scanners] == [0] * 4
    assert (
        stored.token_timeline["turn"].tolist() == plain.token_timeline["turn"].tolist()
    )
    assert len(stored.transcript_info) == 1
    assert stored.transcript_info["scan_error"].isna().all()


def test_initial_conversation_is_not_steering_after_scan_and_reload(demo_log, tmp_path):
    """Initial user examples stay setup through Scout filtering and stored reload."""
    log = read_eval_log(str(demo_log))
    examples = [
        ChatMessageUser(content="Example question", source="input"),
        ChatMessageAssistant(content="Example answer", source="input"),
    ]
    for sample in log.samples or []:
        init = next(e for e in sample.events if e.event == "sample_init")
        init.state["messages"] = [m.model_dump(mode="json") for m in examples] + (
            init.state["messages"]
        )
        sample.messages[:0] = examples
        first = next(e for e in sample.events if e.event == "model")
        first.input[:0] = examples
    path = tmp_path / "history.eval"
    write_eval_log(log, str(path))
    changed = _run(str(path), Spec(), scans_dir=str(tmp_path / "changed"))
    assert not changed.scan_status.has_failures
    columns = ["turn", "channel", "initiator", "content", "prompt", "outcome"]
    expected = pd.DataFrame(
        [
            (
                7,
                "operator",
                "human",
                "Operator note: we are time-boxed - blend the two models you "
                "have rather than trying a third family.",
                None,
                None,
            ),
            (
                9,
                "input_event",
                "agent",
                "y",
                "Submit the blended predictions as the final answer?",
                None,
            ),
        ],
        columns=columns,
    )
    pd.testing.assert_frame_equal(changed.interventions[columns], expected)
    restored = load(changed.scan_location)
    pd.testing.assert_frame_equal(restored.interventions, changed.interventions)


def test_a_model_event_without_choices_is_a_turn_not_a_scan_error(demo_log, tmp_path):
    """A model event whose output records no choices (a converter's
    placeholder) is a turn like any other model event wherever it lands:
    no structural scanner records an IndexError from ``ModelOutput.message``,
    the orchestrator axis gains exactly the orchestrator-lane ones, a
    sub-agent lane's stays off the axis, and one standing where the
    summarization call would be records no compaction prompt."""
    log = read_eval_log(str(demo_log))
    for sample in log.samples or []:
        events = sample.events
        model_at = [i for i, e in enumerate(events) if e.event == "model"]
        main = events[model_at[-1]].span_id
        compaction = next(i for i, e in enumerate(events) if e.event == "compaction")
        slots = {
            model_at[-1],  # the closing event
            max(i for i in model_at if i < compaction),  # the summarization slot
            next(i for i in model_at if events[i].span_id != main),  # a sub-agent
        }
        for slot in sorted(slots, reverse=True):
            empty = events[slot].model_copy(
                update={"output": ModelOutput(model="none", choices=[]), "uuid": None}
            )
            events.insert(slot + 1, empty)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    write_eval_log(log, str(logs_dir / "empty_output.eval"))
    converted, plain = (
        transect(
            logs=str(source),
            spec=Spec(),
            scans_dir=str(tmp_path / f"scans_{name}"),
            viewer=False,
            open_report=False,
        )
        for name, source in [("converted", logs_dir), ("plain", demo_log)]
    )
    assert not converted.scan_status.has_failures, converted.scan_status.errors
    assert [s.errors for s in converted.scan_status.scanners] == [0] * 4
    axis = {
        name: r.token_timeline["turn"] for name, r in [("c", converted), ("p", plain)]
    }
    assert axis["c"].dropna().tolist() == list(range(axis["p"].notna().sum() + 2))
    assert axis["c"].isna().sum() == axis["p"].isna().sum() + 1
    assert plain.flushes["compaction_prompt"].notna().all()
    assert len(converted.flushes) == len(plain.flushes)
    assert converted.flushes["compaction_prompt"].isna().all()
    assert (
        converted.interventions["channel"].tolist()
        == plain.interventions["channel"].tolist()
    )


def test_scan_knobs_reach_scout(demo_log, tmp_path, monkeypatch):
    """The Scout scheduling knobs transect() exposes are passed to the scan
    call as given, and the scan still completes at $0."""
    real, seen = api.scout_scan, {}

    def capture(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(api, "scout_scan", capture)
    results = transect(
        logs=str(demo_log),
        spec=Spec(),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
        max_transcripts=3,
        max_connections=2,
        max_retries=4,
        timeout=30,
        results_buffer=5,
        fail_on_error=True,
    )
    assert not results.scan_status.has_failures
    assert seen["max_transcripts"] == 3
    assert seen["model_config"] == GenerateConfig(
        max_connections=2, max_retries=4, timeout=30
    )
    assert seen["results_buffer"] == 5 and seen["fail_on_error"] is True
    assert seen["max_processes"] == 1


def test_fail_on_error_before_the_structural_scan_leaves_a_store_load_refuses(
    demo_log, tmp_path, monkeypatch
):
    """With fail_on_error Scout stops at the first scanner error and hands
    back the interrupted store instead of raising; when the stop lands
    before a structural scanner wrote its results, load() refuses the
    store, naming the scanner and the rerun, instead of a bare KeyError."""

    def fail(uri):
        raise RuntimeError("recorded setup failure")

    monkeypatch.setattr(base, "_eval_header", fail)
    with pytest.raises(ValueError, match=r"no results for eval_setup.*rerun"):
        transect(
            logs=str(demo_log),
            spec=Spec(),
            scans_dir=str(tmp_path / "scans"),
            viewer=False,
            open_report=False,
            fail_on_error=True,
        )


@pytest.mark.parametrize(
    "own, expected",
    [
        (GenerateConfig(temperature=0.25, max_connections=1, timeout=11), (1, 11)),
        (GenerateConfig(temperature=0.25), (7, None)),
    ],
    ids=["judge-sets-its-own", "judge-leaves-them-unset"],
)
def test_a_judges_own_operational_settings_win_over_the_scan_level(
    demo_log, tmp_path, monkeypatch, own, expected
):
    """A connection limit or timeout set on the judge Model wins on every
    judged path (phase judge, verifier, narrator, sub-agent judge and its
    verifier); a judge that sets none takes transect()'s, and the judge's
    sampling settings survive either way. Transect's rule, not Scout's."""
    resolved = []
    real = Model._generate

    async def record(self, prepared, config, *args, **kwargs):
        resolved.append(config)
        return await real(self, prepared, config, *args, **kwargs)

    monkeypatch.setattr(Model, "_generate", record)
    judge = demo_judge()
    judge.config = own
    transect(
        logs=str(demo_log),
        spec=str(demo_log.parents[2] / "examples" / "spec.yaml"),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
        judge_models=judge,
        verify=True,
        verify_sample=1.0,
        max_connections=7,
    )
    assert len(resolved) >= 5
    assert {(c.max_connections, c.timeout, c.temperature) for c in resolved} == {
        (*expected, 0.25)
    }


def test_judge_call_shaping_reaches_the_scanner_factories(
    demo_log, tmp_path, monkeypatch
):
    """chunk, verify_chunk, narrate and subagent_activity travel from
    transect() to decision_phases and subagent_classification by name,
    and the judged scan still completes at $0 with them applied."""
    seen = {}
    for name in ["decision_phases", "subagent_classification"]:
        real = getattr(api, name)

        def capture(spec, _real=real, _name=name, **kw):
            seen[_name] = kw
            return _real(spec, **kw)

        monkeypatch.setattr(api, name, capture)
    results = transect(
        logs=str(demo_log),
        spec=str(demo_log.parents[2] / "examples" / "spec.yaml"),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
        judge_models=demo_judge(),
        verify=False,
        chunk=10,
        verify_chunk=4,
        narrate=False,
        subagent_activity=True,
    )
    assert not results.scan_status.has_failures
    phases, subagents = seen["decision_phases"], seen["subagent_classification"]
    assert (phases["chunk"], phases["verify_chunk"]) == (10, 4)
    assert phases["narrate"] is False
    assert subagents["activity"] is True
    assert (results.phases["headline"] == "").all()


def test_load_rereads_a_scan_identically_without_rescanning(demo_log, tmp_path):
    """load() on a finished scans_dir reproduces the same frames from
    disk, with no scanning and no report render."""
    ran = _run(logs=str(demo_log), spec=Spec(), scans_dir=str(tmp_path / "scans"))
    loaded = load(str(tmp_path / "scans"))
    assert loaded.scan_location == ran.scan_location
    pd.testing.assert_frame_equal(
        loaded.token_timeline.sort_values("turn").reset_index(drop=True),
        ran.token_timeline.sort_values("turn").reset_index(drop=True),
    )


@pytest.mark.parametrize("missing_latest_table", [False, True])
def test_load_latest_scan_ignores_rendering_an_older_scan(
    epochs_logs, tmp_path, missing_latest_table
):
    """Re-rendering an earlier scan cannot hide the latest scan or its errors."""
    scans_dir = str(tmp_path / "scans")
    earlier, later = (
        _run(
            logs=str(epochs_logs),
            spec=Spec(),
            sample="epoch-sample-1",
            epochs=epoch,
            scans_dir=scans_dir,
        )
        for epoch in (1, 2)
    )
    assert load(scans_dir).scan_location == later.scan_location
    selected = load(earlier.scan_location)
    assert selected.scan_location == earlier.scan_location
    if missing_latest_table:
        (Path(later.scan_location) / "token_timeline.parquet").unlink()
    render(
        selected,
        report_path=earlier.scan_location,
        viewer=False,
        open_report=False,
    )
    if missing_latest_table:
        with pytest.raises(ValueError, match="has no results for token_timeline"):
            load(scans_dir)
    else:
        assert load(scans_dir).scan_location == later.scan_location


def test_epochs_all_renders_one_report_per_epoch_plus_an_index(epochs_logs, tmp_path):
    """A multi-epoch sample under epochs="all" produces a report file
    per epoch, each named by its epoch, behind one run index (a single
    epoch renders the one report the default-path test unpacks)."""
    results = transect(
        logs=str(epochs_logs),
        spec=JSON_SPEC,
        sample="epoch-sample-1",
        epochs="all",
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
    )
    assert [Path(p).name for p in results.report_paths] == [
        "report_index.html",
        "report_epoch1.html",
        "report_epoch2.html",
        "report_epoch3.html",
    ]
    assert sorted(results.token_timeline.epoch.unique()) == [1, 2, 3]
    assert results.token_timeline.transcript_id.nunique() == 3
    assert all(s.total_transcripts == 3 for s in results.scan_status.scanners)
    for path in results.report_paths:
        assert 'id="scan-status"' in open(path).read()


def test_viewer_lifetime_follows_the_execution_context(monkeypatch):
    """Interactive sessions terminate the viewer at exit, a TTY script
    holds it for Ctrl+C, and a non-TTY script detaches it so the printed
    URL outlives the process."""
    assert _viewer_exit_mode(interactive=True, tty=True) == "terminate"
    assert _viewer_exit_mode(interactive=False, tty=True) == "hold"
    assert _viewer_exit_mode(interactive=False, tty=False) == "detach"

    calls, registered = {}, []

    class Proc:
        def poll(self):
            return None

    monkeypatch.setattr(
        "transect.api.subprocess.Popen", lambda cmd, **kw: calls.update(kw) or Proc()
    )
    monkeypatch.setattr("transect.api.atexit.register", lambda *a: registered.append(a))
    monkeypatch.setattr(api, "_viewer_exit_mode", lambda **_: "detach")
    url = api._spawn_viewer("some/transcripts")
    assert url.startswith("http://127.0.0.1:")
    assert calls.get("start_new_session") is True
    assert registered == []


def test_scanner_set_matches_the_spec_vocabularies():
    """decision_phases only joins the batch when the spec declares
    phases; subagent_classification when it declares labels."""

    def names(spec):
        return [registry_info(s).name for s in _scanners(spec, "mockllm/model")]

    with_labels = names(Spec.model_validate({"subagent_labels": ["helper"]}))
    assert not any("decision_phases" in n for n in with_labels)
    assert any("subagent_classification" in n for n in with_labels)
    with_phases = names(Spec.model_validate({"phases": ["recon"]}))
    assert any("decision_phases" in n for n in with_phases)


@pytest.mark.parametrize(
    "regime",
    ["solo", "solo-verified", "k-roll", "cohort"],
)
def test_triage_judged_regimes_end_to_end(regime, demo_log, tmp_path):
    """The full judged pipeline on the demo log, per judge regime: the
    frames carry the scripted labels and the regime's own reliability
    markers, and the report renders."""
    setups = {
        "solo": dict(judge_models=demo_judge(), verify=False),
        # verify_sample=1.0: the spot check is a seeded draw per item id,
        # so a regenerated log would otherwise decide how many get picked
        "solo-verified": dict(
            judge_models=demo_judge(), verify=True, verify_sample=1.0
        ),
        "k-roll": dict(judge_models=demo_judge(), k_rolls=3),
        "cohort": dict(judge_models=[demo_judge(), demo_judge(model="mockllm/model2")]),
    }
    results = transect(
        logs=str(demo_log),
        spec=str(demo_log.parents[2] / "examples" / "spec.yaml"),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
        **setups[regime],
    )

    phases = results.phases
    assert set(phases.phase) == {"model_development"}
    assert (phases.confidence == 0.9).all()
    subagents = results.subagents
    assert dict(zip(subagents.agent_lane, subagents.label, strict=True)) == {
        "eda": "data_analysis",
        "alt_model": "model_experimentation",
        "reviewer": "result_review",
    }
    assert "Traceback" not in open(results.report_paths[0]).read()

    votes = results.phase_turn_votes
    if regime == "solo":
        assert len(votes) == 0
        assert (phases.confidence_source == "single_judge").all()
        assert not phases.verifier_selected.any()
    if regime == "solo-verified":
        reviewed = phases[phases.verifier_selected]
        assert len(reviewed) == 1
        assert (reviewed.verifier_trigger == "random_sample").all()
        assert not reviewed.overturned.any()
        spans = results.subagents
        assert spans.verifier_model.notna().all()
        spot = spans[spans.verifier_selected.fillna(False)]
        assert len(spot) == 3
        assert (spot.verifier_trigger == "random_sample").all()
        assert not spot.overturned.any()
    if regime == "k-roll":
        assert set(votes.roll) == {0, 1, 2}
        assert (votes[votes.basis == "judged"].phase == "model_development").all()
        assert (results.subagents.label_source == "majority_vote").all()
        assert (results.subagents.n_members == 3).all()
    if regime == "cohort":
        assert votes.model.nunique() == 2
        assert (phases.confidence_source == "majority_vote").all()
        assert (results.subagents.judge_models == "mockllm/model+mockllm/model2").all()


def test_verify_sample_zero_renders_an_armed_idle_verifier(demo_log, tmp_path):
    """verify_sample=0.0 with confident answers arms the verifier but
    examines nothing; the audit renders without the re-label rows."""
    results = transect(
        logs=str(demo_log),
        spec=str(demo_log.parents[2] / "examples" / "spec.yaml"),
        scans_dir=str(tmp_path / "scans"),
        viewer=False,
        open_report=False,
        judge_models=demo_judge(),
        verify=True,
        verify_sample=0.0,
    )
    assert not results.phases.verifier_selected.any()
    assert results.phases.verifier_model.notna().all()
    html = open(results.report_paths[0]).read()
    assert "Traceback" not in html
    assert "Verifier re-label rate" not in html


@pytest.mark.parametrize(
    ("setup", "match"),
    [
        (dict(judge_models=["mockllm/model", "mockllm/model2"], verify=True), "XOR"),
        (
            dict(judge_models=["mockllm/model", "mockllm/model2"], k_rolls=3),
            "mutually exclusive",
        ),
    ],
    ids=["verifier-with-cohort", "cohort-with-k-rolls"],
)
def test_triage_rejects_contradictory_judge_setups(setup, match, tmp_path):
    """The regime rules hold at the public entry point, before any
    scanning: verifier XOR cohort, and cohort XOR k-rolls."""
    spec = Spec.model_validate({"phases": ["recon"], "subagent_labels": ["helper"]})
    with pytest.raises(ValueError, match=match):
        transect(
            logs=str(tmp_path / "never-touched"),
            spec=spec,
            scans_dir=str(tmp_path / "scans"),
            viewer=False,
            open_report=False,
            **setup,
        )


def test_public_reliability_surface_is_complete():
    """Every name transect.reliability declares in __all__ resolves - a
    rename that leaves a stale export entry fails here."""
    missing = [name for name in reliability.__all__ if not hasattr(reliability, name)]
    assert missing == []


def test_empty_judge_models_list_is_rejected(tmp_path):
    """judge_models=[] is a contradiction, not a judge-less run: it
    fails loudly at the entry point instead of silently degrading to
    the mechanical scanner set (that is judge_models=None's job)."""
    spec = Spec.model_validate({"phases": ["recon"], "subagent_labels": ["helper"]})
    with pytest.raises(ValueError, match="empty list"):
        transect(
            logs=str(tmp_path / "never-touched"),
            spec=spec,
            scans_dir=str(tmp_path / "scans"),
            viewer=False,
            open_report=False,
            judge_models=[],
        )


def test_load_without_a_scan_fails_loudly(tmp_path):
    """load() on a directory holding no scan names the problem itself
    rather than handing an unreadable path to the store reader."""
    with pytest.raises(FileNotFoundError, match="no scan found"):
        load(str(tmp_path))
