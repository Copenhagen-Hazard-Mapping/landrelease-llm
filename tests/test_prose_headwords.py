# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The fingerprint of the owner's reviewed glossary headwords (P3 follow-up, VP.5; owner, 2026-10-07): the stored
headwords are compared with the reviewed list without putting glossary text into the repository. No database."""

import hashlib

from landrelease_llm.prose.headwords import fingerprint, first_difference, load_reviewed_headwords

HEADWORDS = ["anti-personnel mine", "area reduction", "victim", "victim assistance"]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_fingerprint_is_the_sha256_of_one_headword_per_line_with_one_hash_per_headword() -> None:
    assert fingerprint(HEADWORDS) == {
        "count": 4,
        "sha256": _sha("anti-personnel mine\narea reduction\nvictim\nvictim assistance\n"),
        "lines": [_sha(h) for h in HEADWORDS],
    }


def test_the_first_differing_position_is_found_from_the_hashes_alone() -> None:
    reviewed = fingerprint(HEADWORDS)

    assert first_difference(HEADWORDS, reviewed) is None
    changed = ["anti-personnel mine", "area reduction", "verification", "victim assistance"]
    assert first_difference(changed, reviewed) == 3
    assert first_difference(HEADWORDS[:3], reviewed) == 4
    assert first_difference([*HEADWORDS, "visitor"], reviewed) == 5


def test_the_committed_fingerprint_holds_the_359_reviewed_headwords_as_hashes_only() -> None:
    reviewed = load_reviewed_headwords()

    assert reviewed["count"] == 359 == len(reviewed["lines"])
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in [reviewed["sha256"], *reviewed["lines"]])
