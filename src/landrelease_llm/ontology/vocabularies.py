# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's vocabularies — event class, outcome, document type — and the concept roles.

The values live in `rules/vocabularies.json`, the owner's own content, provisional until CHM
confirms the event modelling (owner, 2026-09-29). Each value becomes a concept `scheme:value` with
the value, underscores read as spaces, as its pref label; each list is a scheme recording the
file's name and SHA-256, like the workbooks. The concepts are written by `importer.import_ontology`
and never tag automatically: `apply_tagging` is not run on these schemes. Roles are inserted or
updated, never deleted — extractions may reference them.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any

import psycopg

from landrelease_llm.ontology.importer import Ontology, Scheme
from landrelease_llm.ontology.parse import PREF, Concept, Label, Parsed, normalise

RULES_PACKAGE = "landrelease_llm.ontology"
VOCABULARY_FILE = "vocabularies.json"


def load_vocabularies() -> tuple[dict[str, Any], str, str]:
    """The committed vocabulary file: its content, its file name and the SHA-256 of its bytes."""
    raw = resources.files(RULES_PACKAGE).joinpath("rules", VOCABULARY_FILE).read_bytes()
    return json.loads(raw.decode("utf-8")), VOCABULARY_FILE, hashlib.sha256(raw).hexdigest()


def _scheme_concepts(scheme: Mapping[str, Any], provisional: bool, lang: str) -> Parsed:
    seen: set[str] = set()
    concepts, labels = [], []
    for value in scheme["values"]:
        if value in seen:
            raise ValueError(f"value {value!r} is listed twice in {scheme['scheme']!r}")
        seen.add(value)
        label = value.replace("_", " ")
        concept = Concept(
            f"{scheme['scheme']}:{value}",
            scheme["scheme"],
            scheme["kind"],
            label,
            (label,),
            None,
            attrs={"provisional": provisional},
        )
        concepts.append(concept)
        labels.append(Label(concept.id, label, normalise(label), lang, PREF))
    return Parsed(concepts, labels)


def build_vocabularies(data: Mapping[str, Any], file_name: str, sha256: str, lang: str) -> Ontology:
    """The vocabularies as an `Ontology`: one scheme and one set of concepts per list."""
    provisional = bool(data["provisional"])
    schemes = [Scheme(s["scheme"], s["title"], file_name, sha256) for s in data["schemes"]]
    return Ontology(schemes, [_scheme_concepts(s, provisional, lang) for s in data["schemes"]])


def import_roles(conn: psycopg.Connection, roles: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Insert new roles and update changed descriptions, in one transaction; never delete."""
    inserted = updated = 0
    with conn.transaction():
        existing = dict(conn.execute("SELECT id, description FROM rag.concept_role").fetchall())
        for role in roles:
            if role["id"] not in existing:
                conn.execute(
                    "INSERT INTO rag.concept_role (id, description) VALUES (%s, %s)", [role["id"], role["description"]]
                )
                inserted += 1
            elif existing[role["id"]] != role["description"]:
                conn.execute(
                    "UPDATE rag.concept_role SET description = %s WHERE id = %s", [role["description"], role["id"]]
                )
                updated += 1
    return {"roles_inserted": inserted, "roles_updated": updated}
