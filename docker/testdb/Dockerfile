# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

# Pinned by digest and commit (M-16): a tag can move. Update both together: the digest from
# `docker inspect --format '{{index .RepoDigests 0}}' <image>`, the commit from `git ls-remote <repository> <tag>`.
FROM postgis/postgis:18-3.6@sha256:4a43e3c3e5d55b9208240fc71db543b79c638766280c625a425bd0a2390989c4

ARG PGTS_VERSION=v1.4.0
ARG PGTS_COMMIT=7a932505b537d50ad8d2d068a053cd1dd7b646ea

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      postgresql-18-pgvector \
      build-essential git ca-certificates postgresql-server-dev-18 \
 && git clone --depth 1 --branch ${PGTS_VERSION} \
      https://github.com/timescale/pg_textsearch /tmp/pgts \
 && git -C /tmp/pgts checkout --detach "${PGTS_COMMIT}" \
 && test "$(git -C /tmp/pgts rev-parse HEAD)" = "${PGTS_COMMIT}" \
 && make -C /tmp/pgts with_llvm=no \
 && make -C /tmp/pgts with_llvm=no install \
 && rm -rf /tmp/pgts \
 && apt-get purge -y --auto-remove build-essential git postgresql-server-dev-18 \
 && rm -rf /var/lib/apt/lists/*
