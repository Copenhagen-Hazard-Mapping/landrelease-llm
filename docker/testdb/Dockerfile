# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

FROM postgis/postgis:18-3.6

ARG PGTS_VERSION=v1.4.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      postgresql-18-pgvector \
      build-essential git ca-certificates postgresql-server-dev-18 \
 && git clone --depth 1 --branch ${PGTS_VERSION} \
      https://github.com/timescale/pg_textsearch /tmp/pgts \
 && make -C /tmp/pgts with_llvm=no \
 && make -C /tmp/pgts with_llvm=no install \
 && rm -rf /tmp/pgts \
 && apt-get purge -y --auto-remove build-essential git postgresql-server-dev-18 \
 && rm -rf /var/lib/apt/lists/*
