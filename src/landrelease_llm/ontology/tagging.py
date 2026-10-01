# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Which labels may tag chunks automatically (`use_for_tagging`), and the allowlist.

A label may tag when it has at least `min_length` characters (normalised), is not purely numeric,
is not ambiguous (`ontology.ambiguous_label`: one normalised text, several concepts), and its
concept is neither a `grouping` concept nor `deprecated`. The owner's allowlist lets a label tag
the one concept an entry names, whatever its length, digits or ambiguity — never a grouping or
deprecated concept. The rules look at the label text only, never at its label type (owner,
2026-09-29).
"""

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

import psycopg

from landrelease_llm.ontology.parse import normalise

GROUPING = "grouping"
DEPRECATED = "deprecated"


@dataclass(frozen=True)
class Candidate:
    concept_id: str
    label: str
    kind: str
    status: str
    ambiguous: bool


def decide(
    candidate: Candidate,
    allowlist: set[tuple[str, str]],
    min_length: int,
    denylist: AbstractSet[tuple[str, str]] = frozenset(),
) -> str | None:
    """None when the label may tag; otherwise the reason it may not, for the report.

    `allowlist` and `denylist` hold (normalised label, concept ID) pairs; the denylist beats the allowlist
    (owner, 2026-10-01).
    """
    norm = normalise(candidate.label)
    if (norm, candidate.concept_id) in denylist:
        return "denylisted"
    if candidate.status == DEPRECATED:
        return "deprecated concept"
    if candidate.kind == GROUPING:
        return "grouping concept"
    if (norm, candidate.concept_id) in allowlist:
        return None
    if candidate.ambiguous:
        return "ambiguous"
    if norm.replace(" ", "").isdigit():
        return "purely numeric"
    if len(norm) < min_length:
        return f"shorter than {min_length} characters"
    return None


def allowlist_issues(entries: Sequence[Mapping[str, str]], candidates: Iterable[Candidate]) -> list[str]:
    """Allowlist entries that cannot apply: no such label on the concept, or a grouping concept."""
    by_key = {(normalise(c.label), c.concept_id): c for c in candidates}
    issues = []
    for entry in entries:
        label, concept = entry["label"], entry["concept"]
        candidate = by_key.get((normalise(label), concept))
        if candidate is None:
            issues.append(f"allowlist entry {label!r} -> {concept!r} matches no label of that concept; not applied")
        elif candidate.kind == GROUPING:
            issues.append(f"allowlist entry {label!r} -> {concept!r} names a grouping concept; not applied")
    return issues


def denylist_issues(entries: Sequence[Mapping[str, str]], candidates: Iterable[Candidate]) -> list[str]:
    """Denylist entries that cannot apply: no such label on the concept."""
    known = {(normalise(c.label), c.concept_id) for c in candidates}
    return [
        f"denylist entry {entry['label']!r} -> {entry['concept']!r} matches no label of that concept; not applied"
        for entry in entries
        if (normalise(entry["label"]), entry["concept"]) not in known
    ]


@dataclass
class TaggingResult:
    """`updated`: labels whose flag changed; `excluded`: every label that may not tag, with its reason."""

    updated: int = 0
    excluded: list[dict[str, str]] = field(default_factory=list)
    allowlist_issues: list[str] = field(default_factory=list)
    denylist_issues: list[str] = field(default_factory=list)


_CANDIDATES = """
    SELECT l.id, l.concept_id, l.label, c.kind, c.status,
           EXISTS (SELECT 1 FROM ontology.ambiguous_label a WHERE a.label_norm = l.label_norm),
           l.use_for_tagging
    FROM ontology.concept_label l JOIN ontology.concept c ON c.id = l.concept_id
    WHERE c.scheme_id = ANY(%s)
    ORDER BY l.concept_id, l.label_norm, l.lang
"""
_SET_FLAG = "UPDATE ontology.concept_label SET use_for_tagging = %s WHERE id = %s"


def apply_tagging(
    conn: psycopg.Connection,
    schemes: Sequence[str],
    allowlist: Sequence[Mapping[str, str]],
    min_length: int,
    denylist: Sequence[Mapping[str, str]] = (),
) -> TaggingResult:
    """Set `use_for_tagging` on every label of the given schemes by `decide`, in one transaction.

    Ambiguity is read from `ontology.ambiguous_label` over all labels in the database. Only flags
    that change are written, so a second run updates nothing.
    """
    rows = conn.execute(_CANDIDATES, [list(schemes)]).fetchall()
    candidates = [Candidate(*row[1:6]) for row in rows]
    allowed = {(normalise(entry["label"]), entry["concept"]) for entry in allowlist}
    denied = {(normalise(entry["label"]), entry["concept"]) for entry in denylist}
    result = TaggingResult(
        allowlist_issues=allowlist_issues(allowlist, candidates), denylist_issues=denylist_issues(denylist, candidates)
    )
    with conn.transaction():
        for (label_id, *_, current), candidate in zip(rows, candidates, strict=True):
            reason = decide(candidate, allowed, min_length, denied)
            if reason is not None:
                result.excluded.append({"concept_id": candidate.concept_id, "label": candidate.label, "reason": reason})
            if (reason is None) != current:
                conn.execute(_SET_FLAG, [reason is None, label_id])
                result.updated += 1
    return result
