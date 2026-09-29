# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A catalog snapshot of a database, for comparing schema states before and after a migration.

Covers extensions, schemas, and — in every schema except `public`, the system schemas and
`information_schema` — relations, columns with types, nullability and defaults, constraints,
indexes and functions. Column order is ignored. `public` is left out beyond its name because it
holds only the objects of extensions (PostGIS, pgvector), which the extension list already names.
Every part is a sorted list of tuples, so two snapshots compare with `==` and diff readably.
"""

import psycopg

# Schemas whose contents are snapshotted: not system, not information_schema, not public.
_OWN_SCHEMAS = "n.nspname NOT LIKE 'pg\\_%' AND n.nspname NOT IN ('information_schema', 'public')"

_QUERIES = {
    "extensions": "SELECT extname FROM pg_extension",
    "schemas": "SELECT nspname FROM pg_namespace n WHERE n.nspname NOT LIKE 'pg\\_%' "
    "AND n.nspname <> 'information_schema'",
    "relations": "SELECT n.nspname, c.relname, c.relkind::text FROM pg_class c "
    "JOIN pg_namespace n ON n.oid = c.relnamespace "
    f"WHERE c.relkind <> 'i' AND {_OWN_SCHEMAS}",
    "columns": "SELECT n.nspname, c.relname, a.attname, format_type(a.atttypid, a.atttypmod), "
    "a.attnotnull::text, a.attidentity::text, coalesce(pg_get_expr(d.adbin, d.adrelid), '') "
    "FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
    "JOIN pg_namespace n ON n.oid = c.relnamespace "
    "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
    f"WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'v') AND {_OWN_SCHEMAS}",
    "constraints": "SELECT n.nspname, c.relname, k.conname, pg_get_constraintdef(k.oid) "
    "FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid "
    f"JOIN pg_namespace n ON n.oid = c.relnamespace WHERE {_OWN_SCHEMAS}",
    "indexes": "SELECT n.nspname, i.indexname, i.indexdef FROM pg_indexes i "
    f"JOIN pg_namespace n ON n.nspname = i.schemaname WHERE {_OWN_SCHEMAS}",
    "functions": "SELECT n.nspname, p.proname, pg_get_function_identity_arguments(p.oid) "
    f"FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace WHERE {_OWN_SCHEMAS}",
}


def snapshot(conn: psycopg.Connection) -> dict[str, list[tuple[str, ...]]]:
    """Return the catalog of `conn`'s database as sorted lists of tuples, one list per part."""
    return {part: sorted(tuple(row) for row in conn.execute(query)) for part, query in _QUERIES.items()}
