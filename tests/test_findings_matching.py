"""Exact occurrence identity stays independent of citations and judge labels."""

from itertools import permutations

import pytest
from inspect_scout import Result

from examples.findings.matching import group_observations, match_pair
from examples.findings.models import BoundObservation


def observation(
    key="a",
    target="check",
    model="mockllm/a",
    roll=0,
    status="resolved",
    scope="snapshot",
    **kwargs,
):
    return BoundObservation(
        observation_id=f"{model}:{roll}:{key}:{kwargs}",
        scope_id=scope,
        model=model,
        roll=roll,
        window_id="window",
        action_id=key,
        subject_id=target,
        binding_status=status,
        result=Result(value={}, references=[]),
        **kwargs,
    )


@pytest.mark.parametrize(
    "changes,want",
    [
        ({}, "same"),
        ({"action_id": "b"}, "different"),
        ({"subject_id": "other"}, "different"),
        ({"scope_id": None}, "unresolved"),
        ({"subject_id": None}, "unresolved"),
        ({"scope_id": "other"}, "different"),
        ({"binding_status": "invalid"}, "unresolved"),
    ],
)
def test_matching_uses_only_resolved_keys(changes, want):
    """Labels, overlapping text and result UUIDs never determine identity."""
    first = observation()
    second = first.model_copy(update=changes)
    assert match_pair(first, second) == want


def test_grouping_is_order_independent_and_rolls_do_not_inflate_support():
    """Overlapping copies and repeated rolls count as one discovery model."""
    observations = [
        observation(),
        observation(roll=1),
        observation(model="mockllm/b"),
        observation("b"),
        observation(status="unresolved", target=None),
    ]
    expected = None
    for order in permutations(observations):
        candidates = group_observations(list(order))
        current = [(c.candidate_id, c.discovery_model_support) for c in candidates]
        expected = current if expected is None else expected
        assert current == expected
        assert sorted(c.discovery_model_support for c in candidates) == [1, 2]


def test_unresolved_bridge_cannot_merge_distinct_actions():
    """A broad observation spanning two actions never joins their groups."""
    candidates = group_observations(
        [observation("a"), observation("b"), observation(None, status="unresolved")]
    )
    assert len(candidates) == 2
    assert {c.action_id for c in candidates} == {"a", "b"}
