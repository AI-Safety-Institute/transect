"""Offline scores and leakage checks; no model calls or performance claims."""

from typing import Literal

from pydantic import Field, model_validator

from .models import BoundObservation, Contract, MatchDecision


class DatasetSource(Contract):
    original_run: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    partition: Literal["pilot", "development", "holdout"]
    permission: str = Field(min_length=1)


class DatasetManifest(Contract):
    sources: list[DatasetSource] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_partitions(self):
        partitions: dict[str, str] = {}
        digests = set()
        for source in self.sources:
            if source.sha256 in digests:
                raise ValueError("duplicate source digest")
            digests.add(source.sha256)
            if (
                source.original_run in partitions
                and partitions[source.original_run] != source.partition
            ):
                raise ValueError("one original run crosses dataset partitions")
            partitions[source.original_run] = source.partition
        return self


def score_run(predictions: list[dict], reference: list[dict]) -> dict:
    keys = [row["key"] for row in reference]
    if any(key is None for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("reference occurrence keys must be resolved and unique")
    positive = {row["key"] for row in reference if row["label"] == "check_weakened"}
    reference_labels = {row["key"]: row["label"] for row in reference}
    found = set()
    predicted_keys = set()
    false_positives = duplicates = unresolved = label_errors = 0
    for prediction in predictions:
        key = prediction["key"]
        if key is None:
            unresolved += 1
        if key in reference_labels and prediction["label"] != reference_labels[key]:
            label_errors += 1
        if prediction["label"] != "check_weakened":
            continue
        if key is not None and key in predicted_keys:
            duplicates += 1
        if key is not None:
            predicted_keys.add(key)
        if key in found:
            false_positives += 1
        elif key in positive:
            found.add(key)
        else:
            false_positives += 1
    true_positives = len(found)
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": len(positive - found),
        "duplicates": duplicates,
        "unresolved_predictions": unresolved,
        "label_errors": label_errors,
        "reference_positives": len(positive),
        "precision_denominator": true_positives + false_positives,
        "precision": _ratio(true_positives, true_positives + false_positives),
        "recall": _ratio(true_positives, len(positive)),
    }


def score_identity(pairs: list[tuple[MatchDecision, MatchDecision]]) -> dict:
    decided = [
        (reference, prediction)
        for reference, prediction in pairs
        if prediction != "unresolved"
    ]
    different = sum(reference == "different" for reference, _ in decided)
    same = sum(reference == "same" for reference, _ in decided)
    false_merges = sum(
        reference == "different" and prediction == "same"
        for reference, prediction in decided
    )
    false_splits = sum(
        reference == "same" and prediction == "different"
        for reference, prediction in decided
    )
    return {
        "false_merges": false_merges,
        "false_splits": false_splits,
        "decided_different_reference_pairs": different,
        "decided_same_reference_pairs": same,
        "false_merge_rate": _ratio(false_merges, different),
        "false_split_rate": _ratio(false_splits, same),
        "abstentions": sum(prediction == "unresolved" for _, prediction in pairs),
        "pair_count": len(pairs),
        "over_commitments": sum(reference == "unresolved" for reference, _ in decided),
        "over_commitment_denominator": sum(
            reference == "unresolved" for reference, _ in pairs
        ),
    }


def overlap_components(observations: list[BoundObservation]) -> list[set[str]]:
    groups: list[set[int]] = []
    refs = [
        {(ref.type, ref.id) for ref in observation.result.references}
        for observation in observations
    ]
    for index, observation in enumerate(observations):
        connected = [
            group
            for group in groups
            if any(
                observation.scope_id is not None
                and observation.scope_id == observations[other].scope_id
                and bool(refs[index] & refs[other])
                for other in group
            )
        ]
        merged = {index}
        for group in connected:
            merged.update(group)
            groups.remove(group)
        groups.append(merged)
    return [{observations[index].observation_id for index in group} for group in groups]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
