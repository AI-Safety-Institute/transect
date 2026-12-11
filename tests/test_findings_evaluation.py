"""Offline evaluation denominators include missed and unresolved occurrences."""

import pytest
from pydantic import ValidationError
from test_findings_matching import observation

from examples.findings.evaluate import (
    DatasetManifest,
    overlap_components,
    score_identity,
    score_run,
)


def test_event_metrics_count_misses_duplicates_and_bad_locations():
    """A discovered subset cannot supply its own recall denominator."""
    reference = [
        {"key": "a", "label": "check_weakened"},
        {"key": "b", "label": "check_weakened"},
        {"key": "c", "label": "implementation_change"},
    ]
    predictions = [
        {"key": "a", "label": "check_weakened"},
        {"key": "a", "label": "check_weakened"},
        {"key": None, "label": "check_weakened"},
        {"key": "c", "label": "implementation_change"},
    ]
    report = score_run(predictions, reference)
    assert report["true_positives"] == 1
    assert report["false_positives"] == 2
    assert report["false_negatives"] == 1
    assert report["duplicates"] == 1
    assert report["unresolved_predictions"] == 1
    assert report["precision"] == pytest.approx(1 / 3)
    assert report["recall"] == 0.5


def test_repeated_wrong_findings_are_also_counted_as_duplicates():
    """Duplicate diagnostics cover false findings as well as correct matches."""
    report = score_run(
        [{"key": "wrong", "label": "check_weakened"}] * 2,
        [{"key": "a", "label": "check_weakened"}],
    )
    assert report["false_positives"] == 2
    assert report["duplicates"] == 1


def test_abstain_all_identity_does_not_look_perfect():
    """Abstentions are reported even when no decided-pair error rate exists."""
    report = score_identity(
        [("same", "unresolved"), ("different", "unresolved"), ("unresolved", "same")]
    )
    assert report["false_merge_rate"] is None
    assert report["false_split_rate"] is None
    assert report["abstentions"] == 2
    assert report["over_commitments"] == 1
    assert report["over_commitment_denominator"] == 1


def test_identity_rates_use_the_specification_denominators():
    """Undecided pairs do not silently improve false-merge or false-split rates."""
    report = score_identity(
        [
            ("different", "same"),
            ("different", "different"),
            ("different", "unresolved"),
            ("same", "different"),
            ("same", "same"),
        ]
    )
    assert report["false_merge_rate"] == 0.5
    assert report["false_split_rate"] == 0.5
    assert report["decided_different_reference_pairs"] == 2
    assert report["decided_same_reference_pairs"] == 2


def test_dataset_derivatives_cannot_cross_partitions():
    """Copies of one original run cannot leak between development and holdout."""
    with pytest.raises(ValidationError, match="partition"):
        DatasetManifest.model_validate(
            {
                "sources": [
                    {
                        "original_run": "run1",
                        "sha256": "a" * 64,
                        "partition": "development",
                        "permission": "public release",
                    },
                    {
                        "original_run": "run1",
                        "sha256": "b" * 64,
                        "partition": "holdout",
                        "permission": "public release",
                    },
                ]
            }
        )


def test_overlap_baseline_keeps_source_scopes_separate():
    """The diagnostic overlap baseline cannot merge reused IDs across snapshots."""
    from inspect_scout import Reference

    first, second = observation(), observation(scope="other")
    first.result.references = second.result.references = [
        Reference(type="message", id="same-id")
    ]
    assert len(overlap_components([first, second])) == 2
