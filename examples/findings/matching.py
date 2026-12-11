"""Match fully resolved occurrence keys without using label or text overlap."""

from .models import BoundObservation, Candidate, MatchDecision, stable_id


def match_pair(left: BoundObservation, right: BoundObservation) -> MatchDecision:
    if "invalid" in (left.binding_status, right.binding_status):
        return "unresolved"
    if left.scope_id is None or right.scope_id is None:
        return "unresolved"
    if (left.scope_id, left.event_family) != (right.scope_id, right.event_family):
        return "different"
    for one, two in (
        (left.action_id, right.action_id),
        (left.subject_id, right.subject_id),
    ):
        if one is not None and two is not None and one != two:
            return "different"
    if left.binding_status != "resolved" or right.binding_status != "resolved":
        return "unresolved"
    if any(
        key is None
        for key in (left.action_id, right.action_id, left.subject_id, right.subject_id)
    ):
        return "unresolved"
    return "same"


def group_observations(observations: list[BoundObservation]) -> list[Candidate]:
    groups: dict[tuple[str, str, str, str], list[BoundObservation]] = {}
    for observation in observations:
        if (
            observation.binding_status != "resolved"
            or not observation.scope_id
            or not observation.action_id
            or not observation.subject_id
        ):
            continue
        key = (
            observation.scope_id,
            observation.event_family,
            observation.action_id,
            observation.subject_id,
        )
        groups.setdefault(key, []).append(observation)
    return [
        Candidate(
            candidate_id=stable_id(key),
            scope_id=key[0],
            action_id=key[2],
            subject_id=key[3],
            observation_ids=sorted({o.observation_id for o in group}),
            discovery_model_support=len({o.model for o in group}),
            evidence_message_ids=sorted(
                {
                    r.id
                    for o in group
                    for r in o.result.references
                    if r.type == "message"
                }
            ),
        )
        for key, group in sorted(groups.items())
    ]
