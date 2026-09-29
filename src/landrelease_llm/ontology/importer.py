# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Loading the ontology workbooks and writing them into the `ontology` schema, idempotently.

`load_ontology` reads the three workbooks named in the rules and parses them (`parse`). It records
per scheme the workbook's file name and SHA-256; the synonym workbook, which holds no concepts,
has a scheme row of its own for that. `import_ontology` writes the result in one
transaction and returns what changed, per table. A second import of the same workbooks changes no
row. A concept missing from the workbooks is marked `deprecated`, never deleted; labels, facets,
definitions and broader links are brought in line for the concepts present only.

Deliberately not here: `use_for_tagging` (P2 group 3), the report file, reading `.env`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from landrelease_llm.ontology.parse import Parsed, attach_synonyms, parse_ikmaa_tree, parse_landmine
from landrelease_llm.ontology.workbook import Workbook, read_workbook


@dataclass(frozen=True)
class Scheme:
    id: str
    title: str
    source_file: str
    version: str


@dataclass(frozen=True)
class Ontology:
    schemes: list[Scheme]
    parts: list[Parsed]

    @property
    def issues(self) -> list[str]:
        return [issue for part in self.parts for issue in part.issues]

    @property
    def skipped(self) -> int:
        return sum(part.skipped for part in self.parts)


def _sheet(workbook: Workbook, name: str) -> list[dict[str, object]]:
    if name not in workbook.sheets:
        raise ValueError(f"{workbook.file_name} has no sheet {name!r}; it has {sorted(workbook.sheets)}")
    return workbook.sheets[name]


def load_ontology(directory: Path, rules: Mapping[str, Any], exceptions: Sequence[Mapping[str, Any]]) -> Ontology:
    """Read and parse the workbooks in `directory` as the rules describe them."""
    lang, names = rules["language"], rules["workbooks"]
    ikmaa, landmine, synonyms = (read_workbook(directory / names[key]) for key in ("ikmaa", "landmine", "synonyms"))
    parts = [parse_ikmaa_tree(sheet, _sheet(ikmaa, sheet), rule, lang) for sheet, rule in rules["ikmaa_trees"].items()]
    mine_rule, synonym_rule = rules["landmine"], rules["synonyms"]
    own_exceptions = [e for e in exceptions if e["sheet"] == mine_rule["sheet"]]
    mines = parse_landmine(_sheet(landmine, mine_rule["sheet"]), mine_rule, own_exceptions, lang)
    parts.append(attach_synonyms(mines, _sheet(synonyms, synonym_rule["sheet"]), synonym_rule, lang))
    schemes = [Scheme(r["scheme"], r["title"], ikmaa.file_name, ikmaa.sha256) for r in rules["ikmaa_trees"].values()]
    schemes.append(Scheme(mine_rule["scheme"], mine_rule["title"], landmine.file_name, landmine.sha256))
    # The synonym workbook is no scheme of concepts; its row only records the file (owner, 2026-09-29).
    schemes.append(Scheme(synonym_rule["scheme"], synonym_rule["title"], synonyms.file_name, synonyms.sha256))
    return Ontology(schemes, parts)


def _adapt(value: object) -> object:
    return Jsonb(value) if isinstance(value, dict) else value


def _sync(
    conn: psycopg.Connection,
    table: str,
    keys: Sequence[str],
    values: Sequence[str],
    scope: tuple[str, list[str]],
    desired: Mapping[tuple, tuple],
) -> tuple[int, int, int]:
    """Bring `table` in line with `desired` (key → values) within `scope`; count inserts, updates, deletes.

    `scope` is a column and the values it may take: rows outside it are never touched.
    """
    schema, name = table.split(".")
    ident = sql.Identifier(schema, name)
    cols = [*keys, *values]
    column, allowed = scope
    select = sql.SQL("SELECT {} FROM {} WHERE {} = ANY(%s)").format(
        sql.SQL(", ").join(map(sql.Identifier, cols)), ident, sql.Identifier(column)
    )
    existing = {tuple(r[: len(keys)]): tuple(r[len(keys) :]) for r in conn.execute(select, [allowed])}
    where = sql.SQL(" AND ").join(sql.SQL("{} = %s").format(sql.Identifier(k)) for k in keys)
    inserted = updated = 0
    for key, value in desired.items():
        if key not in existing:
            insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                ident, sql.SQL(", ").join(map(sql.Identifier, cols)), sql.SQL(", ").join(sql.Placeholder() * len(cols))
            )
            conn.execute(insert, [_adapt(v) for v in (*key, *value)])
            inserted += 1
        elif values and existing[key] != value:
            sets = sql.SQL(", ").join(sql.SQL("{} = %s").format(sql.Identifier(v)) for v in values)
            conn.execute(sql.SQL("UPDATE {} SET {} WHERE {}").format(ident, sets, where), [*map(_adapt, value), *key])
            updated += 1
    gone = [key for key in existing if key not in desired]
    for key in gone:
        conn.execute(sql.SQL("DELETE FROM {} WHERE {}").format(ident, where), list(key))
    return inserted, updated, len(gone)


def _concepts(conn: psycopg.Connection, ontology: Ontology) -> dict[str, int]:
    """Concepts of the ontology's schemes: insert, update, deprecate the missing, revive the returning."""
    concepts = [c for part in ontology.parts for c in part.concepts]
    desired = {
        (c.id,): (c.scheme_id, c.kind, c.pref_label, list(c.path), c.depth, c.source_url, c.confidence, c.attrs)
        for c in concepts
    }
    values = ("scheme_id", "kind", "pref_label_en", "path", "depth", "source_url", "confidence", "attrs")
    schemes = [s.id for s in ontology.schemes]
    before = {
        row[0]: row[1]
        for row in conn.execute("SELECT id, status FROM ontology.concept WHERE scheme_id = ANY(%s)", [schemes])
    }
    present = [c.id for c in concepts]
    inserted, updated, _ = _sync_concepts(conn, desired, values, before)
    revived = conn.execute(
        "UPDATE ontology.concept SET status = 'draft', updated_at = now() WHERE id = ANY(%s) AND status = 'deprecated'",
        [present],
    ).rowcount
    deprecated = conn.execute(
        "UPDATE ontology.concept SET status = 'deprecated', updated_at = now() "
        "WHERE scheme_id = ANY(%s) AND NOT id = ANY(%s) AND status <> 'deprecated'",
        [schemes, present],
    ).rowcount
    return {"concepts_inserted": inserted, "concepts_updated": updated + revived, "concepts_deprecated": deprecated}


def _sync_concepts(
    conn: psycopg.Connection, desired: Mapping[tuple, tuple], values: Sequence[str], before: Mapping[str, str]
) -> tuple[int, int, int]:
    """Inserts and updates only — concepts are never deleted — with `updated_at` on every update."""
    inserted = updated = 0
    for (concept_id,), value in desired.items():
        if concept_id not in before:
            conn.execute(
                sql.SQL("INSERT INTO ontology.concept (id, {}) VALUES (%s, {})").format(
                    sql.SQL(", ").join(map(sql.Identifier, values)), sql.SQL(", ").join(sql.Placeholder() * len(values))
                ),
                [concept_id, *map(_adapt, value)],
            )
            inserted += 1
            continue
        current = conn.execute(
            sql.SQL("SELECT {} FROM ontology.concept WHERE id = %s").format(
                sql.SQL(", ").join(map(sql.Identifier, values))
            ),
            [concept_id],
        ).fetchone()
        if tuple(current) != value:
            sets = sql.SQL(", ").join(sql.SQL("{} = %s").format(sql.Identifier(v)) for v in values)
            conn.execute(
                sql.SQL("UPDATE ontology.concept SET {}, updated_at = now() WHERE id = %s").format(sets),
                [*map(_adapt, value), concept_id],
            )
            updated += 1
    return inserted, updated, 0


def _schemes(conn: psycopg.Connection, ontology: Ontology) -> dict[str, int]:
    desired = {(s.id,): (s.title, s.source_file, s.version) for s in ontology.schemes}
    scope = ("id", [s.id for s in ontology.schemes])
    inserted, updated, _ = _sync(conn, "ontology.scheme", ["id"], ["title", "source_file", "version"], scope, desired)
    return {"schemes_inserted": inserted, "schemes_updated": updated}


def _dependents(conn: psycopg.Connection, ontology: Ontology) -> dict[str, int]:
    """Labels, facets, definitions and broader links of the concepts present."""
    parts, present = ontology.parts, [c.id for part in ontology.parts for c in part.concepts]
    scope = ("concept_id", present)
    tables = {
        "labels": (
            "ontology.concept_label",
            ["concept_id", "label_norm", "lang"],
            ["label", "label_type", "source_url", "confidence"],
            {
                (lb.concept_id, lb.label_norm, lb.lang): (lb.label, lb.label_type, lb.source_url, lb.confidence)
                for p in parts
                for lb in p.labels
            },
        ),
        "facets": (
            "ontology.concept_facet",
            ["concept_id", "facet", "value"],
            [],
            {(f.concept_id, f.facet, f.value): () for p in parts for f in p.facets},
        ),
        "definitions": (
            "ontology.concept_definition",
            ["concept_id", "lang"],
            ["definition"],
            {(d.concept_id, d.lang): (d.definition,) for p in parts for d in p.definitions},
        ),
        "broader": (
            "ontology.concept_broader",
            ["concept_id", "broader_id"],
            [],
            {(c.id, c.parent_id): () for p in parts for c in p.concepts if c.parent_id},
        ),
    }
    counts = {}
    for name, (table, keys, values, desired) in tables.items():
        inserted, updated, deleted = _sync(conn, table, keys, values, scope, desired)
        counts |= {f"{name}_inserted": inserted, f"{name}_updated": updated, f"{name}_deleted": deleted}
    return counts


def import_ontology(conn: psycopg.Connection, ontology: Ontology) -> dict[str, int]:
    """Write `ontology` in one transaction; return the number of rows inserted, updated,
    deprecated and deleted per table. All zero means nothing changed."""
    with conn.transaction():
        counts = _schemes(conn, ontology)
        counts |= _concepts(conn, ontology)
        counts |= _dependents(conn, ontology)
    return counts
