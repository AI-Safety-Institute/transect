"""Discovery preserves exposure, source bindings and unsuccessful attempts."""

import asyncio

from test_findings_source import snapshot, source_transcript

from examples.findings.discovery import Budget, discover, plan_windows
from examples.findings.models import RunConfig
from examples.findings.source import build_catalogue


def config(tmp_path, **changes):
    values = dict(
        scans_dir=str(tmp_path),
        discovery_models=["mockllm/discovery"],
        classification_models=["mockllm/classifier"],
        window_tokens=500,
        bundle_tokens=4000,
        context_window_tokens=10000,
        max_output_tokens=1000,
        max_calls=20,
    )
    values.update(changes)
    return RunConfig.model_validate(values)


def wire(anchor="[M2]", subject="[M1]", selector="edit"):
    return dict(
        anchor_citation=anchor,
        operation_selector=selector,
        subject_citation=subject,
        subject_selector="/repo/tests/test_a.py::test_a",
        evidence=[
            dict(citation=subject, proposition="prior_failure", relation="supports")
        ]
        if subject
        else [],
        assessment="check_weakened",
        explanation=f"The change {anchor} affects the check {subject}.",
    )


def test_discovery_binds_only_native_citations(tmp_path):
    """Wire citations resolve to a source action and target before storage."""
    catalogue = build_catalogue(source_transcript(), snapshot())
    settings = config(
        tmp_path,
        window_tokens=8000,
        discovery_scripts={"mockllm/discovery": [{"findings": [wire("[M3]", "[M1]")]}]},
    )
    run = asyncio.run(discover(catalogue, settings, Budget(settings.max_calls)))
    observation = run.observations[0]
    assert observation.binding_status == "resolved"
    assert observation.action_id == catalogue.actions[1].action_id
    assert observation.subject_id == catalogue.targets[0].subject_id
    assert {r.id for r in observation.result.references} == {
        catalogue.actions[0].message_id,
        catalogue.actions[1].message_id,
    }
    assert run.complete


def test_segmentation_keeps_early_positive_and_later_empty(tmp_path):
    """An empty later window cannot erase a finding from an earlier window."""
    transcript = source_transcript()
    for message in transcript.messages:
        message.content = str(message.content) + " filler" * 100
    catalogue = build_catalogue(transcript, snapshot())
    settings = config(tmp_path, window_tokens=220)
    windows = asyncio.run(plan_windows(catalogue, settings))
    assert len(windows) > 1
    # This observation is deliberately unresolved: its own window has no check target.
    scripts = [{"findings": [wire("[M1]", None, "check")]}] + [{"findings": []}] * (
        len(windows) - 1
    )
    settings.discovery_scripts = {"mockllm/discovery": scripts}
    run = asyncio.run(discover(catalogue, settings, Budget(settings.max_calls)))
    assert len(run.observations) == 1
    assert run.attempts[-1].outcome == "empty"
    assert run.observations[0].binding_status == "unresolved"


def test_failed_window_is_not_successful_empty(tmp_path):
    """Provider errors and successful empty findings retain different outcomes."""
    catalogue = build_catalogue(source_transcript(), snapshot())
    for script, expected, complete in [
        ({"findings": []}, "empty", True),
        ({"outcome": "error"}, "error", False),
        ({"outcome": "refusal"}, "refusal", False),
        ({"outcome": "malformed"}, "parse_failure", False),
    ]:
        settings = config(
            tmp_path,
            window_tokens=8000,
            discovery_scripts={"mockllm/discovery": [script]},
        )
        run = asyncio.run(discover(catalogue, settings, Budget(settings.max_calls)))
        assert run.observations == []
        assert run.attempts[0].outcome == expected
        assert run.complete is complete


def test_unknown_or_uncited_role_binding_is_invalid(tmp_path):
    """Invented citations never become source locations or empty results."""
    catalogue = build_catalogue(source_transcript(), snapshot())
    finding = wire("[M999]", "[M1]")
    settings = config(
        tmp_path,
        window_tokens=8000,
        discovery_scripts={"mockllm/discovery": [{"findings": [finding]}]},
    )
    run = asyncio.run(discover(catalogue, settings, Budget(settings.max_calls)))
    assert run.observations[0].binding_status == "invalid"
    assert run.observations[0].action_id is None


def test_budget_stop_and_oversized_message_do_not_claim_coverage(tmp_path):
    """Exhausted budgets and an unexposable source remain incomplete."""
    catalogue = build_catalogue(source_transcript(), snapshot())
    settings = config(
        tmp_path,
        max_calls=0,
        discovery_scripts={"mockllm/discovery": [{"findings": []}]},
    )
    run = asyncio.run(discover(catalogue, settings, Budget(0)))
    assert not run.complete
    assert run.attempts[0].outcome == "budget_exhausted"
    catalogue.messages[next(iter(catalogue.messages))].content = " huge" * 2000
    windows = asyncio.run(plan_windows(catalogue, config(tmp_path, window_tokens=30)))
    assert any(not w.complete and w.reason for w in windows)


def test_unexpected_inner_segments_keep_returned_findings(tmp_path):
    """Unknown inner exposure marks incompleteness without deleting findings."""
    transcript = source_transcript()
    for message in transcript.messages:
        message.content = str(message.content) + " filler" * 260
    catalogue = build_catalogue(transcript, snapshot())
    settings = config(
        tmp_path,
        window_tokens=1950,
        context_window_tokens=2000,
        max_output_tokens=10,
        discovery_scripts={"mockllm/discovery": [{"findings": [wire("[M3]", "[M1]")]}]},
    )
    budget = Budget(20)
    run = asyncio.run(discover(catalogue, settings, budget))
    assert budget.calls > 1
    assert not run.complete
    assert run.attempts[0].outcome == "incomplete"
    assert run.observations
    assert any(o.binding_status == "resolved" for o in run.observations)


def test_discovery_prompt_exposes_source_call_selectors(tmp_path, monkeypatch):
    """Judges can obtain operation selectors from the prompt they actually read."""
    from inspect_ai.model import Model

    original = Model.generate
    seen = []

    async def capture(self, input, *args, **kwargs):
        seen.append(input)
        return await original(self, input, *args, **kwargs)

    monkeypatch.setattr(Model, "generate", capture)
    catalogue = build_catalogue(source_transcript(), snapshot())
    settings = config(
        tmp_path,
        window_tokens=8000,
        discovery_scripts={"mockllm/discovery": [{"findings": []}]},
    )
    asyncio.run(discover(catalogue, settings, Budget(20)))
    prompt = "\n".join(message.text for message in seen[0])
    assert '"selector": "edit"' in prompt
    assert '"message": "[M3]"' in prompt
