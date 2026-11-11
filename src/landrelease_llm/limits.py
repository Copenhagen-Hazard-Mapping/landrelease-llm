# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Size caps on the input files a reader loads whole (M-09; owner, D12, 2026-11-10): the files an operator supplies,
and their hashes. The files a run writes into its own run directory are not capped (owner, Phase 5 review).

The caps are fixed and generous, far above the owner's own files: they stop a file that would exhaust memory, not a
large report. A reader calls `refuse_large` (or, for a workbook, `refuse_large_workbook`) before it reads the file.
An XLSX file is a zip archive, so its declared uncompressed size is checked as well, before openpyxl unpacks it: a
small archive can declare members of many gigabytes. MB and GB are decimal (10**6 and 10**9 bytes).

What this module does not do: it does not parse or validate a file, and it does not bound the work a reader does on
text within the caps (M-25 is fixed in the reader itself).
"""

import zipfile
from pathlib import Path

MB, GB = 10**6, 10**9
PDF_MAX_BYTES = 200 * MB
XLSX_MAX_BYTES = 50 * MB
XLSX_MAX_UNCOMPRESSED_BYTES = 500 * MB
GEOJSON_MAX_BYTES = 2 * GB
JSON_MAX_BYTES = 100 * MB
JSONL_MAX_BYTES = 1 * GB


class InputTooLarge(ValueError):
    """An input file over its cap; the message names the file, not its directory, and the cap."""


def refuse_large(path: Path, cap: int) -> None:
    """Refuse the file at `path` when it holds more than `cap` bytes."""
    size = path.stat().st_size
    if size > cap:
        raise InputTooLarge(f"{path.name}: {size} bytes, over the cap of {cap} bytes")


def refuse_large_workbook(path: Path) -> None:
    """Refuse an XLSX file over `XLSX_MAX_BYTES`, or whose members declare more than `XLSX_MAX_UNCOMPRESSED_BYTES` in
    all. A file that is no zip archive raises `zipfile.BadZipFile`, as openpyxl would."""
    refuse_large(path, XLSX_MAX_BYTES)
    with zipfile.ZipFile(path) as archive:
        declared = sum(member.file_size for member in archive.infolist())
    if declared > XLSX_MAX_UNCOMPRESSED_BYTES:
        cap = XLSX_MAX_UNCOMPRESSED_BYTES
        raise InputTooLarge(f"{path.name}: {declared} bytes uncompressed, over the cap of {cap} bytes")
