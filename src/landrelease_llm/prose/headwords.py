# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The fingerprint of the owner's reviewed glossary headwords (P3 follow-up, VP.5; owner, 2026-10-07).

VP.5 compares the stored glossary headwords with the list the owner reviewed against the PDF, corrected for G1
(`Foreword` is front matter) and G2 (`victim`, `victim assistance`). The repository holds no glossary text: only the
SHA-256 of the list, one headword per line, each line ending in a newline, and one SHA-256 per headword, so that a
mismatch can name the first differing position. `rules/reviewed_headwords.json` is written once from the owner's
reviewed list; its source is recorded in `PROVENANCE.md`.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(headwords: Sequence[str]) -> dict[str, Any]:
    """The headwords' count, the SHA-256 of the list (one per line), and one SHA-256 per headword."""
    return {
        "count": len(headwords),
        "sha256": _sha256("".join(f"{headword}\n" for headword in headwords)),
        "lines": [_sha256(headword) for headword in headwords],
    }


def first_difference(headwords: Sequence[str], reviewed: Mapping[str, Any]) -> int | None:
    """The first position (from 1) where the headwords differ from the reviewed list; None when they are equal."""
    if fingerprint(headwords)["sha256"] == reviewed["sha256"]:
        return None
    lines = fingerprint(headwords)["lines"]
    for position, (mine, theirs) in enumerate(zip(lines, reviewed["lines"], strict=False), start=1):
        if mine != theirs:
            return position
    return min(len(lines), len(reviewed["lines"])) + 1


def load_reviewed_headwords() -> dict[str, Any]:
    """The committed fingerprint of the owner's reviewed headwords."""
    rules = resources.files("landrelease_llm.prose").joinpath("rules")
    return json.loads(rules.joinpath("reviewed_headwords.json").read_text(encoding="utf-8"))
