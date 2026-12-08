"""Explicit solo attempt controls preserve default scanner behavior."""

import asyncio

import pytest
from inspect_ai.model import ChatMessageUser, ModelOutput, get_model
from inspect_scout import RefusalError, Transcript

from transect.scanners import cohort


def capture_inner(monkeypatch):
    """Capture the real solo factory's Scout configuration without execution."""
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)

        async def execute(item):
            raise AssertionError("captured scanner must not execute")

        return execute

    monkeypatch.setattr(cohort, "llm_scanner", capture)
    return calls


def test_explicit_solo_controls_reach_scout(monkeypatch):
    """The caller's one-attempt/no-refusal policy reaches the owning layer."""
    calls = capture_inner(monkeypatch)
    cohort.cohort_llm_scanner(
        "Classify",
        ["analysis", "other"],
        verify=False,
        cache=False,
        answer_attempts=1,
        retry_refusals=0,
    )
    assert len(calls) == 1
    assert calls[0]["answer"].max_attempts == 1
    assert calls[0]["retry_refusals"] == 0
    assert calls[0]["cache"] is False


def test_existing_defaults_are_unchanged(monkeypatch):
    """Existing callers keep three structured attempts and three refusal retries."""
    calls = capture_inner(monkeypatch)
    cohort.cohort_llm_scanner("Classify", ["analysis", "other"], verify=False)
    assert calls[0]["answer"].max_attempts == 3
    assert calls[0]["retry_refusals"] == 3


@pytest.mark.parametrize("value", [0, True])
def test_invalid_answer_attempts_fail_before_scout(monkeypatch, value):
    """Attempts require a positive integer without coercion."""
    calls = capture_inner(monkeypatch)
    with pytest.raises(ValueError, match="answer_attempts"):
        cohort.cohort_llm_scanner("Classify", ["analysis"], answer_attempts=value)
    assert calls == []


@pytest.mark.parametrize("value", [-1, True])
def test_invalid_refusal_retries_fail_before_scout(monkeypatch, value):
    """Refusal retries require a nonnegative integer without coercion."""
    calls = capture_inner(monkeypatch)
    with pytest.raises(ValueError, match="retry_refusals"):
        cohort.cohort_llm_scanner("Classify", ["analysis"], retry_refusals=value)
    assert calls == []


@pytest.mark.parametrize("mode", ["batch", "k_roll", "cohort", "verify"])
def test_nondefault_controls_refuse_unsupported_regimes(monkeypatch, mode):
    """Nonsolo execution must not silently ignore a nondefault attempt policy."""
    calls = capture_inner(monkeypatch)
    kwargs = {"verify": False}
    if mode == "batch":
        kwargs["batch"] = True
    elif mode == "verify":
        kwargs["verify"] = True
    else:
        model = get_model("mockllm/model", memoize=False)
        kwargs["models"] = (
            [model, get_model("mockllm/model2", memoize=False)]
            if mode == "cohort"
            else model
        )
        kwargs["k_rolls"] = 2 if mode == "k_roll" else 1
    with pytest.raises(ValueError, match="solo execution without verification"):
        cohort.cohort_llm_scanner(
            "Classify",
            ["analysis"],
            answer_attempts=1,
            retry_refusals=0,
            **kwargs,
        )
    assert calls == []


@pytest.mark.parametrize("kind", ["valid", "invalid", "refusal"])
def test_one_attempt_policy_at_actual_model_boundary(kind):
    """Scripted outcomes dispatch once while preserving usability distinctions."""
    calls = []

    def respond(input, tools, tool_choice, config):
        calls.append((input, tools, tool_choice, config))
        if kind == "valid":
            return ModelOutput.for_tool_call(
                "mockllm/model",
                "answer",
                {
                    "label": "analysis",
                    "confidence": 0.8,
                    "explanation": "Authored fixture.",
                },
            )
        return ModelOutput.from_content(
            "mockllm/model",
            "invalid" if kind == "invalid" else "",
            stop_reason="stop" if kind == "invalid" else "content_filter",
        )

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)
    scanner = cohort.cohort_llm_scanner(
        "Classify",
        ["analysis", "other"],
        models=model,
        verify=False,
        cache=False,
        answer_attempts=1,
        retry_refusals=0,
    )
    item = Transcript(
        transcript_id="authored",
        messages=[ChatMessageUser(content="Analyze this authored turn.")],
    )
    if kind == "refusal":
        with pytest.raises(RefusalError):
            asyncio.run(scanner(item))
    else:
        result = asyncio.run(scanner(item))
        assert result.answer == ("analysis" if kind == "valid" else None)
    assert len(calls) == 1
    assert calls[0][3].cache is False


def test_subagent_classifier_forwards_controls(monkeypatch):
    from transect.scanners.subagents import subagent_classification
    from transect.spec import Spec

    calls = capture_inner(monkeypatch)
    spec = Spec.model_validate(
        {"subagent_labels": [{"label": "analysis", "description": "Analyse evidence"}]}
    )
    subagent_classification(
        spec, verify=False, cache=False, answer_attempts=1, retry_refusals=0
    )
    assert len(calls) == 1
    assert calls[0]["answer"].max_attempts == 1
    assert calls[0]["retry_refusals"] == 0
    assert calls[0]["cache"] is False
