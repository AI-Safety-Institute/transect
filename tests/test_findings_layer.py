"""Stored findings reload without judging, rematching or source substitution."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from fixtures.generate_findings_eval import generate_findings_eval
from inspect_ai.model import Model
from test_findings_classification import vote
from test_findings_discovery import config, wire

from examples.findings.layer import load_findings, run_findings


@pytest.fixture
def findings_run(tmp_path):
    """A deliberately synthetic scan exercises the full saved-store boundary."""
    source = tmp_path / "synthetic.eval"
    generate_findings_eval(source)
    settings = config(
        tmp_path / "scans",
        window_tokens=8000,
        discovery_scripts={"mockllm/discovery": [{"findings": [wire("[M3]", "[M1]")]}]},
        classification_scripts={"mockllm/classifier": [vote()]},
    )
    return run_findings(str(source), settings)


def test_scan_and_reload_preserve_findings_and_audit_population(
    findings_run, monkeypatch
):
    """Only candidate classification rows enter the audit after stored reload."""

    def forbidden(*args, **kwargs):
        raise AssertionError("reload attempted a model call")

    monkeypatch.setattr(Model, "generate", forbidden)
    before = (Path(findings_run.scan_location) / "_scan.json").read_bytes()
    loaded = load_findings(findings_run.scan_location)
    frame = loaded.layer_frames["finding_candidates"]
    assert len(frame) == 1
    assert frame.iloc[0].label == "check_weakened"
    assert frame.iloc[0].usable_ballots == 1
    assert pd.isna(frame.iloc[0].judge_agreement)
    assert len(loaded.layer_frames["finding_status"]) == 1
    assert (Path(loaded.scan_location) / "_scan.json").read_bytes() == before
    pd.testing.assert_frame_equal(
        frame, findings_run.layer_frames["finding_candidates"]
    )


@pytest.mark.parametrize(
    "script,status",
    [({"findings": []}, "judged_no_findings"), ({"outcome": "error"}, "undetermined")],
)
def test_empty_and_failed_discovery_render_explicit_status(tmp_path, script, status):
    """A zero-candidate layer remains loadable with honest empty/error states."""
    source = tmp_path / "source.eval"
    generate_findings_eval(source)
    result = run_findings(
        str(source),
        config(
            tmp_path / "scans",
            window_tokens=8000,
            discovery_scripts={"mockllm/discovery": [script]},
        ),
    )
    assert result.layer_frames["finding_candidates"].empty
    assert "label_source" in result.layer_frames["finding_candidates"].columns
    assert result.layer_frames["finding_status"].iloc[0].status == status
    html = Path(result.report_paths[0]).read_text()
    assert status in html


def test_missing_source_does_not_prevent_reading_stored_findings(findings_run):
    """Source loss removes excerpts while the saved classification remains readable."""
    Path(findings_run.transcripts_location).unlink()
    loaded = load_findings(findings_run.scan_location)
    assert len(loaded.layer_frames["finding_candidates"]) == 1
    assert not loaded.layer_frames["finding_status"].iloc[0].source_available


def test_changed_source_is_not_used_as_original_evidence(findings_run):
    """A source digest mismatch refuses silent excerpt substitution."""
    source = Path(findings_run.transcripts_location)
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="digest"):
        load_findings(findings_run.scan_location)


@pytest.mark.parametrize(
    "finding,reason",
    [
        (
            wire("[M999]", "[M1]"),
            "citation does not resolve in this observation",
        ),
        (
            wire("[M1]", None, "check"),
            "subject does not select one recorded check target",
        ),
    ],
)
def test_unresolved_observations_are_visible_without_entering_the_audit(
    tmp_path, finding, reason
):
    """Unresolved reports retain their provisional judgment and binding reason."""
    source = tmp_path / "unresolved.eval"
    generate_findings_eval(source)
    result = run_findings(
        str(source),
        config(
            tmp_path / "scans",
            window_tokens=8000,
            discovery_scripts={"mockllm/discovery": [{"findings": [finding]}]},
        ),
    )
    assert result.layer_frames["finding_candidates"].empty
    html = Path(result.report_paths[0]).read_text()
    assert reason in html
    assert "Provisional label: <code>check_weakened</code>" in html


def test_synthetic_header_contains_only_its_own_run_facts(tmp_path):
    """The demonstration does not inherit unrelated token totals and timing."""
    from inspect_ai.log import read_eval_log

    source = tmp_path / "synthetic.eval"
    generate_findings_eval(source)
    log = read_eval_log(str(source))
    assert log.eval.task == "synthetic_findings"
    assert log.eval.model == "mockllm/agent"
    assert log.samples[0].model_usage["mockllm/agent"].total_tokens == 360
    assert log.samples[0].total_time is None


def test_snapshot_is_retained_separately_from_input(tmp_path):
    """Moving the user's original file does not remove the retained snapshot."""
    source = tmp_path / "source.eval"
    generate_findings_eval(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = run_findings(
        str(source),
        config(
            tmp_path / "scans",
            window_tokens=8000,
            discovery_scripts={"mockllm/discovery": [{"findings": []}]},
        ),
    )
    assert Path(result.transcripts_location) != source
    assert (
        hashlib.sha256(Path(result.transcripts_location).read_bytes()).hexdigest()
        == digest
    )
