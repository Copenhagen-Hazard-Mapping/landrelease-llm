# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading CHM's ontology workbooks: where they are, and each sheet as rows keyed by its header.

The directory comes from `.env` (`ONTOLOGY_DIR`), never from code. A workbook is read once, into
memory; its checksum is taken over the same bytes that are parsed. Nothing is written, copied or
printed. Row 1 of every sheet is its header; rows with no filled cell are dropped.
"""

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import openpyxl

from landrelease_llm import limits
from landrelease_llm.database import ConfigError

ONTOLOGY_DIR_KEY = "ONTOLOGY_DIR"


@dataclass(frozen=True)
class Workbook:
    file_name: str
    sha256: str
    sheets: dict[str, list[dict[str, object]]]


def ontology_dir(env: Mapping[str, str]) -> Path:
    """The directory of the ontology workbooks, from `.env`; refused if the key is absent."""
    value = env.get(ONTOLOGY_DIR_KEY)
    if not value:
        raise ConfigError(f"{ONTOLOGY_DIR_KEY} is not set in .env; name the directory of the ontology workbooks")
    return Path(value).expanduser()


def _rows(sheet: object) -> list[dict[str, object]]:
    rows = sheet.iter_rows(values_only=True)
    header = [str(cell).strip() if cell is not None else None for cell in next(rows, ())]
    result = []
    for values in rows:
        if any(v is not None and str(v).strip() != "" for v in values):
            result.append({name: value for name, value in zip(header, values, strict=False) if name})
    return result


def read_workbook(path: Path) -> Workbook:
    """Every sheet of the workbook at `path`, with the file's name and SHA-256."""
    limits.refuse_large_workbook(path)
    data = path.read_bytes()
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        sheets = {sheet.title: _rows(sheet) for sheet in book.worksheets}
    finally:
        book.close()
    return Workbook(path.name, hashlib.sha256(data).hexdigest(), sheets)
