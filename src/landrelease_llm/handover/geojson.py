# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The layer writer: GeoJSON (RFC 7946) as text, each file written under a temporary name and renamed into place
once every layer is written, so a failure leaves neither a partial layer nor a temporary file.
"""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger("landrelease_llm.handover.geojson")

SUFFIX = ".geojson"
PARTIAL = ".partial"


def dumps(collection: Mapping[str, Any]) -> str:
    """The collection as text, keys in the order given; floats as Python writes them, which read back exactly."""
    return json.dumps(collection, ensure_ascii=False, allow_nan=False) + "\n"


def write_layers(directory: Path, layers: Mapping[str, Mapping[str, Any]]) -> list[Path]:
    """Write each layer as `<name>.geojson` into `directory`; all are renamed into place only after all are written."""
    directory.mkdir(parents=True, exist_ok=True)
    partials = {name: directory / f"{name}{SUFFIX}{PARTIAL}" for name in layers}
    try:
        for name, collection in layers.items():
            partials[name].write_text(dumps(collection), encoding="utf-8")
    except BaseException:
        for partial in partials.values():
            partial.unlink(missing_ok=True)
        raise
    written = []
    for name, partial in partials.items():
        written.append(partial.replace(directory / f"{name}{SUFFIX}"))
        logger.info("wrote %s", written[-1].name)
    return written
