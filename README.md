# landrelease-llm

Retrieval-augmented generation (RAG) for Copenhagen Hazard Mapping (CHM).
Bilingual (English/Arabic) hybrid retrieval over mine-action documents,
backed by PostgreSQL.

## Stack

- PostgreSQL 18 with PostGIS 3.6
- pgvector (tested with 0.8.6) (dense retrieval, HNSW)
- pg_textsearch 1.4 (tested with 1.4.0) (BM25 keyword retrieval, one index per language)
- Reciprocal rank fusion of dense, BM25 and concept-based results
- Python 3.14 (`.python-version`), the same version as LandRelease. `pyproject.toml` allows
  Python >= 3.11, but the tests have run on 3.14 only so far; the 3.11 floor is not yet tested.

## Repository layout

```
pyproject.toml      packaging (uv); uv.lock pins versions, .python-version the interpreter
alembic.ini         Alembic configuration (no database URL in it)
migrations/         Alembic environment and revisions 0001-0003
src/landrelease_llm/  the package
tests/              pytest; tests marked `db` need the local test database
scripts/            tools run by the owner, e.g. check_production_baseline.py
deploy/db/          Docker image and compose file for the database
  Dockerfile        PostGIS 18-3.6 + pgvector + pg_textsearch
  docker-compose.yml
  initdb/           scripts run once on an empty data volume
db/
  rag_schema.sql    schemas `rag` and `ontology`; the baseline of revision 0001
  migrations/       002_multilingual.sql, the source of revision 0002
  smoke_test.sql    run by the test suite against the local test database
```

## Database setup

On the server, from `deploy/db/`:

```bash
# .env with POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB (not in the repo)
sudo docker compose up -d
sudo docker compose exec -T postgis \
  sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' \
  < ../../db/rag_schema.sql
```

The database listens on `127.0.0.1:5432` only. Access from a workstation
goes through an SSH tunnel.

To test schema changes, use a throwaway container without a volume and run
`db/smoke_test.sql` there. Never run the smoke test against the production
database.

## Data policy

This repository contains code and configuration only. Documents, vocabularies,
database dumps, credentials and model weights are never committed
(see `.gitignore`). Import scripts read source data from paths outside the
repository.

## Authors and license

Created by **Copenhagen Hazard Mapping** and **GeoLambda GmbH**.

Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH.

Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

To cite this software, see [`CITATION.cff`](CITATION.cff).
