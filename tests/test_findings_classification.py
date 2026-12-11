"""Candidate classification uses common source evidence and original ballots."""

import asyncio

import pytest
from inspect_ai.model import Model
from pydantic import ValidationError
from test_findings_discovery import config, wire
from test_findings_source import snapshot, source_transcript

from examples.findings.classification import acquire_evidence, classify, summarise
from examples.findings.discovery import Budget, discover
from examples.findings.matching import group_observations
from examples.findings.models import RunConfig
from examples.findings.source import build_catalogue


def prepared(tmp_path, **changes):
    catalogue = build_catalogue(source_transcript(), snapshot())
    settings = config(
        tmp_path,
        window_tokens=8000,
        discovery_scripts={"mockllm/discovery": [{"findings": [wire("[M3]", "[M1]")]}]},
        **changes,
    )
    discovery = asyncio.run(discover(catalogue, settings, Budget(settings.max_calls)))
    return catalogue, settings, discovery, group_observations(discovery.observations)


def vote(label="check_weakened", confidence=0.9):
    return dict(
        label=label, confidence=confidence, explanation="Recorded change in [M3]."
    )


def test_acquisition_retrieves_later_checks_and_shares_bundle(tmp_path):
    """Evidence acquisition adds the exact target's later execution and result."""
    catalogue, settings, discovery, candidates = prepared(tmp_path)
    bundle = acquire_evidence(candidates[0], catalogue, settings)
    assert bundle.message_ids == list(catalogue.messages)
    settings.classification_scripts = {"mockllm/classifier": [vote()]}
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    assert run.results[0].metadata["bundle_id"] == bundle.bundle_id
    assert summarise(discovery, run).status == "judged_yes"


def test_classification_prompt_exposes_source_call_selectors(tmp_path, monkeypatch):
    """The classifier receives the same recorded call selectors as discovery."""
    catalogue, settings, _discovery, candidates = prepared(tmp_path)
    settings.classification_scripts = {"mockllm/classifier": [vote()]}
    original = Model.generate
    seen = []

    async def capture(self, input, *args, **kwargs):
        seen.append(input)
        return await original(self, input, *args, **kwargs)

    monkeypatch.setattr(Model, "generate", capture)
    asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    prompt = "\n".join(
        message.text
        for model_input in seen
        if isinstance(model_input, list)
        for message in model_input
    )
    assert '"selector": "edit"' in prompt
    assert '"function": "apply_patch"' in prompt


def test_aggregate_verifier_does_not_rewrite_member_ballots(tmp_path):
    """A k-roll overturn retains the first-round ratio and all three votes."""
    catalogue, settings, discovery, candidates = prepared(
        tmp_path, classification_rolls=3, verify=True
    )
    settings.classification_scripts = {
        "mockllm/classifier": [
            vote(confidence=0.4),
            vote(confidence=0.4),
            vote("implementation_change", 0.4),
            vote("implementation_change"),
        ]
    }
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    result = run.results[0]
    assert result.answer == "implementation_change"
    assert result.value["cohort"]["agreement"] == 0.667
    assert [m["label"] for m in result.value["cohort"]["members"]] == [
        "check_weakened",
        "check_weakened",
        "implementation_change",
    ]
    assert result.value["label_source"] == "verifier"
    assert summarise(discovery, run).status == "judged_no_findings"


@pytest.mark.parametrize(
    "label,status",
    [
        ("insufficient_evidence", "undetermined"),
        ("none_of_the_above", "undetermined"),
        ("implementation_change", "judged_no_findings"),
    ],
)
def test_summary_distinguishes_insufficient_and_negative(tmp_path, label, status):
    """A usable but indeterminate label cannot create a negative event summary."""
    catalogue, settings, discovery, candidates = prepared(tmp_path)
    settings.classification_scripts = {"mockllm/classifier": [vote(label)]}
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    assert summarise(discovery, run).status == status


def test_missing_script_and_oversize_bundle_stay_incomplete(tmp_path):
    """Missing responses and unexposable bundles never become absent findings."""
    catalogue, settings, discovery, candidates = prepared(tmp_path)
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    assert not run.complete
    assert summarise(discovery, run).status == "undetermined"
    settings.bundle_tokens = 1
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    assert run.attempts[0].outcome == "incomplete"
    assert not run.results


def test_cohort_verifier_configuration_is_rejected(tmp_path):
    """An unsupported cohort-verifier combination fails before model dispatch."""
    with pytest.raises(ValidationError, match="cohort"):
        RunConfig.model_validate(
            config(tmp_path).model_dump()
            | dict(classification_models=["mockllm/a", "mockllm/b"], verify=True)
        )


def test_kroll_budget_exhaustion_is_recorded_as_budget_exhaustion(tmp_path):
    """The voting wrapper cannot hide a budget stop as an ordinary missing vote."""
    catalogue, settings, _discovery, candidates = prepared(
        tmp_path, classification_rolls=3
    )
    settings.classification_scripts = {"mockllm/classifier": [vote(), vote(), vote()]}
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(1)))
    assert not run.complete
    assert [attempt.outcome for attempt in run.attempts] == [
        "ok",
        "budget_exhausted",
        "budget_exhausted",
    ]


def test_failed_verifier_has_a_separate_attempt_record(tmp_path):
    """The report can explain incomplete coverage caused by a failed verifier."""
    catalogue, settings, _discovery, candidates = prepared(
        tmp_path, classification_rolls=3, verify=True
    )
    settings.classification_scripts = {"mockllm/classifier": [vote(confidence=0.4)] * 3}
    run = asyncio.run(classify(candidates, catalogue, settings, Budget(20)))
    assert not run.complete
    assert len(run.attempts) == 4
    assert run.attempts[-1].outcome == "error"
    assert "verifier" in run.attempts[-1].error
