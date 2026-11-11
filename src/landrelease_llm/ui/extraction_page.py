# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The Extraction page (P5b, Gate 1 package D, owner, 2026-10-15), the second page of `ui/entry.py`, started with
`scripts/run_app.sh`.

For a run chosen among those in `EXTRACT_OUTPUT_DIR`, pilot passes included, newest first: the manifest's summary,
the database status, the figures, the headline table and the records table with four filters. What it shows comes
from `extraction_view.py`; files are read with `st.cache_data`, keyed by path and modification time. The page never
runs, resumes, evaluates, loads or ingests, never calls a model, and writes no file and no row. A run that is old or
partial shows what it has and says what it lacks; it never gives a traceback. The page uses the wide layout, its
tables the container width, and the headline table shows every row without scrolling; the figures are in tabs, one
per PNG, at a fixed width (owner, 2026-10-15); `entry.py` sets the centered layout back for Ask. The width is the
container's and the image stretches inside it, so Streamlit's fullscreen view fills the screen (owner, 2026-10-16).
Under the title, before anything that can fail, the owner's introduction (2026-10-16), in every state of the page.
"""

import csv
from pathlib import Path
from typing import Any

import streamlit as st

from landrelease_llm.database import ConfigError, read_env_file
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.outputs import EXTRACTION, MANIFEST
from landrelease_llm.ui import extraction_view as view

TITLE = "Extraction"
INTRODUCTION = (  # the owner's text, 2026-10-16: exactly as approved; the country dropped (owner, 2026-11-11, M-22)
    "This page shows how a language model turns free-text incident reports into structured data coded to our "
    "ontology. These reports come from the Action on Armed Violence (AOAV) explosive violence "
    "dataset. For each report, the model returns the weapon type, the activation, the target, the perpetrator, the "
    "place and the casualty counts, and states whether legacy ordnance was involved. Each value comes with a "
    "confidence level, and a field is left unresolved where the text does not support an answer. Evaluated runs are "
    "compared with AOAV’s own coding of each report, translated through our crosswalk where needed; this coding is a "
    "reference, not ground truth, so a disagreement is not necessarily a model error."
    "\n\n"
    "These results were produced by a local model, Google’s Gemma 4 26B A4B, run with Ollama. The model receives each "
    "report’s description and the ontology’s concept lists, but not AOAV’s own coding. The extraction sends no data "
    "to an external service. A single command, `ingest`, checks the input, runs the extraction, evaluates the "
    "results, draws the figures and loads the records into the database. Next, we plan to turn this into a pipeline "
    "that takes in new reports automatically and updates the page as they arrive."
)
FIGURE_WIDTH_PX = 900  # owner, 2026-10-15; the figure's container, capped by Streamlit at its parent's width


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def _json(path: str, mtime: float) -> dict[str, Any] | None:
    return view.read_json(Path(path))


@st.cache_data
def _csv(path: str, mtime: float) -> tuple[list[str], list[dict[str, str]]] | None:
    return view.read_records(Path(path))


def _read_json(path: Path) -> dict[str, Any] | None:
    return _json(str(path), _mtime(path))


def _runs(output_dir: Path) -> list[view.Run]:
    found = [view.Run(path, _read_json(path / MANIFEST) or {}) for path in view.run_dirs(output_dir)]
    return view.newest_first(found)


def _summary(run: view.Run) -> None:
    st.subheader(run.run_id)
    st.markdown("  \n".join(f"**{label}:** {value}" for label, value in view.summary(run.manifest)))


def _figures(run: view.Run, stratum: str | None) -> None:
    st.subheader("Figures")
    files = [path for path in view.figure_files(run.path) if view.stratum_of(path) in ("", stratum)]
    if not files:
        st.info(view.NO_FIGURES)
        return
    for tab, path in zip(st.tabs([view.figure_label(path) for path in files]), files, strict=True):
        with tab, st.container(width=FIGURE_WIDTH_PX):  # a stretched image fills the fullscreen view
            st.image(str(path), caption=path.name, width="stretch")


def _headline(metrics: dict[str, Any] | None, stratum: str | None) -> None:
    st.subheader("Headline figures")
    rows = view.headline(metrics, stratum)
    if isinstance(rows, str):
        st.info(rows)
        return
    st.dataframe(rows, hide_index=True, width="stretch", height="content")


def _records(run: view.Run) -> None:
    st.subheader("Records")
    path = run.path / EXTRACTION
    try:
        found = _csv(str(path), _mtime(path))
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"extraction.csv could not be read: {type(error).__name__}")
        return
    if found is None:
        st.info(view.NO_CSV)
        return
    columns, rows = found
    missing = view.missing_columns(columns)
    if missing:
        st.warning(view.older_columns(missing))
        return
    options = view.filter_options(rows)
    chosen = {label: st.multiselect(f"{label} (empty: all)", values) for label, values in options.items()}
    shown = view.filtered(rows, chosen)
    st.caption(f"{len(shown):,} of {len(rows):,} records · {view.source_line(run.manifest)}")
    st.dataframe(shown, hide_index=True, width="stretch")


def _stratum(metrics: dict[str, Any] | None) -> str | None:
    names = view.strata(metrics)
    if len(names) > 1:
        return st.selectbox("Stratum", names)
    return names[0] if names else None


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    st.title(TITLE)
    st.markdown(INTRODUCTION)
    try:
        env = read_env_file()
        output_dir = paths.output_dir(env)
    except ConfigError as error:
        st.error(f"Not shown: {error}")
        st.stop()
    runs = _runs(output_dir)
    if not runs:
        st.info(f"No runs in {paths.OUTPUT_DIR_KEY}")
        st.stop()
    index = st.selectbox("Run", range(len(runs)), format_func=lambda i: view.run_label(runs[i], output_dir))
    run = runs[index]
    metrics = _read_json(run.path / view.METRICS)
    _summary(run)
    st.caption(view.database_status(env, run.run_id))
    stratum = _stratum(metrics)
    _figures(run, stratum)
    _headline(metrics, stratum)
    _records(run)


if __name__ == "__main__":  # `streamlit run` and `st.navigation` execute the page as `__main__`
    main()
