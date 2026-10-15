# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`figures RUN_DIR` (P5b, Gate 1 package B2, owner, 2026-10-15): one evaluated run's PNG files in `RUN_DIR/figures/`,
also written by `evaluate` right after `metrics.json`.

- **The files:** `f0_delivered.png` from `extraction.csv`; `f1_outcomes`, `f2_confidence`, `f3_weapon_confusion` and
  `f5_killed_suicide` from `metrics.json`, for stratum `all` or `pilot`, and for a sample once per stratum with the
  suffix `_<stratum>`. No f4: it stays an owner figure.
- **Style:** the owner's reference script's colours, sizes, margins, legends, titles and 200 dpi, drawn on
  `matplotlib.figure.Figure` with the Agg canvas (no `pyplot`) and its rcParams in an `rc_context`. Every footer
  holds the run ID, the source line and `n`.
- **Missing inputs:** no `metrics.json` refuses (`NotEvaluated`) and writes nothing; no `extraction.csv` skips f0; an
  older `metrics.json` skips f5 or f2's uxo sentence; each is logged. Files of the known names not written this time
  are removed, so `figures/` never mixes two evaluations.
- Counts, shares and labels only; the numbers and labels come from `figure_data.py`.
"""

import csv
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from landrelease_llm.extraction import figure_data as data
from landrelease_llm.extraction.outputs import EXTRACTION, MANIFEST

logger = logging.getLogger("landrelease_llm.extraction.figures")

METRICS, FIGURES = "metrics.json", "figures"
DELIVERED, OUTCOMES, CONFIDENCE, CONFUSION, SUICIDE = (
    "f0_delivered",
    "f1_outcomes",
    "f2_confidence",
    "f3_weapon_confusion",
    "f5_killed_suicide",
)
STEMS = (DELIVERED, OUTCOMES, CONFIDENCE, CONFUSION, SUICIDE)
DPI = 200
SURF, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, YELLOW, RED, GREY, ORANGE, VIOLET = "#2a78d6", "#eda100", "#e34948", "#c3c2b7", "#eb6834", "#6250d6"
LIGHT_BLUE, WHITE = "#86b6ef", "w"
LEVEL_COLOURS = {"high": "#1c5cab", "medium": "#3987e5", "low": LIGHT_BLUE}
LEVEL_NAMES = {"high": "High confidence", "medium": "Medium", "low": "Low"}
RAMP = ("#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
RC = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK,
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
}
OUTCOME_SEGMENTS = (
    ("Correct", BLUE, WHITE),
    ("More general", YELLOW, INK),
    ("Wrong", RED, WHITE),
    ("No answer", GREY, INK),
)
SUICIDE_SEGMENTS = (
    ("Same as the reference", BLUE, WHITE),
    ("Exactly one fewer", ORANGE, WHITE),
    ("More than one fewer", VIOLET, WHITE),
    ("More", GREY, INK),
)
TICKS = (0, 0.25, 0.5, 0.75, 1)
TICK_LABELS = ("0%", "25%", "50%", "75%", "100%")
CROSSWALK_NOTE = "reference: values via CHM's crosswalk plus owner extensions"


class NotEvaluated(Exception):
    """The run directory has no `metrics.json`: evaluate it first."""


def _figure(size: tuple[float, float], **margins: float) -> Figure:
    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    figure.subplots_adjust(**margins)
    return figure


def _chrome(ax: Axes, grid_axis: str = "x") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _texts(figure: Figure, title: str, subtitle: str, footer: str) -> None:
    figure.text(0.01, 0.97, title, fontsize=13, weight="bold", ha="left", va="top")
    figure.text(0.01, 0.915, subtitle, fontsize=9.5, color=INK2, ha="left", va="top")
    figure.text(0.01, 0.01, footer, fontsize=7.5, color=MUTED, ha="left", va="bottom")


def _legend(figure: Figure, entries: Sequence[tuple[str, str]], anchor: tuple[float, float]) -> None:
    handles = [Rectangle((0, 0), 1, 1, color=colour) for _, colour in entries]
    labels = [label for label, _ in entries]
    figure.legend(
        handles, labels, loc="upper left", bbox_to_anchor=anchor, ncol=len(entries), frameon=False, fontsize=9.5
    )


def _share_axis(ax: Axes, limit: float) -> None:
    ax.set_xlim(0, limit)
    ax.set_xticks(TICKS)
    ax.set_xticklabels(TICK_LABELS)


def _stacked(
    ax: Axes, y: float, counts: Sequence[int], segments: Sequence[tuple[str, str, str]], height: float, shown: float
) -> None:
    """One bar of shares; a share of at least `shown` is written on it."""
    n, left = sum(counts), 0.0
    for (_, colour, text_colour), count in zip(segments, counts, strict=True):
        share = count / n
        ax.barh(y, share, left=left, height=height, color=colour, edgecolor=SURF, linewidth=2)
        if share >= shown:
            ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=8.5, color=text_colour)
        left += share


def draw_outcomes(bars: Sequence[data.Outcome], title: str, footer: str) -> Figure:
    figure = _figure((11, 6.2), left=0.24, right=0.97, top=0.80, bottom=0.18)
    ax = figure.add_subplot()
    y = np.arange(len(bars))[::-1]
    for yi, bar in zip(y, bars, strict=True):
        _stacked(ax, yi, bar.counts(), OUTCOME_SEGMENTS, 0.62, 0.07)
        ax.text(1.005, yi, f"n = {bar.n:,}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([bar.name for bar in bars])
    _share_axis(ax, 1.09)
    _chrome(ax)
    _legend(figure, [(label, colour) for label, colour, _ in OUTCOME_SEGMENTS], (0.24, 0.875))
    subtitle = (
        "Share of records that have a reference value for the field; 'More general' = a parent node of the reference"
    )
    _texts(figure, title, subtitle, footer)
    return figure


def draw_confidence(rows: Sequence[tuple[str, Sequence[data.Level | None]]], title: str, footer: str) -> Figure:
    figure = _figure((11, 5.6), left=0.07, right=0.98, top=0.78, bottom=0.2)
    ax = figure.add_subplot()
    width = 0.24
    offsets = (-width, 0, width)
    bars = [
        (xi + offset, level)
        for xi, (_, levels) in enumerate(rows)
        for offset, level in zip(offsets, levels, strict=True)
        if level is not None
    ]
    for x, level in bars:
        accuracy = level.accuracy
        ax.bar(x, accuracy, width=width - 0.03, color=LEVEL_COLOURS[level.level], edgecolor=SURF, linewidth=1)
        ax.text(x, accuracy + 0.055, f"{accuracy:.0%}", ha="center", fontsize=8.5, color=INK)
        ax.text(x, accuracy + 0.015, f"n={level.n:,}", ha="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([name for name, _ in rows])
    ax.tick_params(axis="x", pad=6)
    ax.set_ylim(0, 1.13)
    ax.set_yticks(TICKS)
    ax.set_yticklabels(TICK_LABELS)
    _chrome(ax, "y")
    _legend(figure, [(LEVEL_NAMES[level], LEVEL_COLOURS[level]) for level in data.LEVELS], (0.07, 0.86))
    subtitle = (
        "Correct answers among scored records, per confidence level; "
        f"levels with fewer than {data.MIN_LEVEL_N} records omitted"
    )
    _texts(figure, title, subtitle, footer)
    return figure


def _cell_texts(ax: Axes, counts: np.ndarray, shares: np.ndarray) -> None:
    for (i, j), count in np.ndenumerate(counts):
        if count:
            colour = WHITE if shares[i, j] > 0.45 else INK
            ax.text(j, i, f"{int(count)}", ha="center", va="center", fontsize=8, color=colour)


def draw_confusion(matrix: data.Matrix, title: str, footer: str) -> Figure:
    figure = _figure((12, 9.2), left=0.24, right=0.98, top=0.86, bottom=0.29)
    ax = figure.add_subplot()
    counts = np.array(matrix.counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("ramp", RAMP), vmin=0, vmax=1, aspect="auto")
    _cell_texts(ax, counts, shares)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([data.label_of(column) for column in matrix.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.rows)))
    ax.set_yticklabels([f"{data.label_of(row)}  (n={matrix.row_n(i)})" for i, row in enumerate(matrix.rows)])
    ax.set_xlabel("Model answer")
    ax.set_ylabel("Reference value (via CHM's crosswalk)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(matrix.columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix.rows)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2)
    ax.tick_params(which="both", length=0)
    subtitle = (
        "Counts per cell; shading = share of the row. A child of the reference value counts as correct, "
        "a parent as more general"
    )
    _texts(figure, title, subtitle, footer)
    return figure


def draw_suicide(rows: Sequence[tuple[str, Sequence[int]]], title: str, subtitle: str, footer: str) -> Figure:
    figure = _figure((11, 3.9), left=0.17, right=0.95, top=0.68, bottom=0.24)
    ax = figure.add_subplot()
    y = np.arange(len(rows))[::-1]
    for yi, (_, counts) in zip(y, rows, strict=True):
        _stacked(ax, yi, counts, SUICIDE_SEGMENTS, 0.55, 0.06)
        ax.text(1.01, yi, f"n = {sum(counts):,}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([name for name, _ in rows])
    _share_axis(ax, 1.08)
    _chrome(ax)
    _legend(figure, [(label, colour) for label, colour, _ in SUICIDE_SEGMENTS], (0.17, 0.80))
    _texts(figure, title, subtitle, footer)
    return figure


def _panel(ax: Axes, name: str, bars: Sequence[tuple[str, int, str]], n: int) -> None:
    y = np.arange(len(bars))[::-1]
    for yi, (_, count, colour) in zip(y, bars, strict=True):
        ax.barh(yi, count, height=0.55, color=colour)
        ax.text(count + n * 0.01, yi, f"{count:,} ({count / n:.0%})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _, _ in bars])
    ax.set_xlim(0, n * 1.25)
    ax.set_title(name, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _chrome(ax)


def draw_delivered(delivered: data.Delivered, title: str, footer: str) -> Figure:
    figure = _figure((11, 3.6), left=0.15, right=0.97, top=0.72, bottom=0.27, wspace=0.6)
    classes, levels = delivered.event_class, delivered.area_level
    panels = (
        (
            "Event class",
            (
                ("Victim-activated", classes.get("victim_activated", 0), BLUE),
                ("Use at the time", classes.get("use", 0), LIGHT_BLUE),
                ("No class", classes.get("", 0), GREY),
            ),
        ),
        (
            "Place found in the text",
            (
                ("District (ADM2)", levels.get("ADM2", 0), BLUE),
                ("Province (ADM1)", levels.get("ADM1", 0), LIGHT_BLUE),
                ("No place in the text", levels.get("", 0), GREY),
            ),
        ),
    )
    axes = figure.subplots(1, 2, sharex=True)
    for ax, (name, bars) in zip(axes, panels, strict=True):
        _panel(ax, name, bars, max(delivered.n, 1))
    _texts(figure, title, "One row per incident in extraction.csv, with ontology IDs and confidence per field", footer)
    return figure


def _crosswalk_note(metrics: Mapping[str, Any], model: str) -> str:
    layout = metrics["reference"]["chm_crosswalk"]
    return (
        f"{model}, local | reference: values via CHM's crosswalk ({Path(layout['file']).stem}, {layout['sheet']}) "
        "plus owner extensions; 'CHM mapping only' without them"
    )


def _f1(metrics: Mapping[str, Any], model: str, stratum: str) -> Figure | None:
    figures = metrics["strata"][stratum]
    bars = data.outcomes(figures)
    if not bars:
        logger.warning("stratum %s: no field with a reference, f1 left out", stratum)
        return None
    killed, injured = (data.not_stated_at_zero(figures, field) for field in ("killed_total", "injured_total"))
    zero = (
        "Killed/injured 'no answer' includes records where the reference is 0 and the text gives no number "
        f"(killed {killed}, injured {injured})"
    )
    footer = data.footer(metrics, figures["n"], _crosswalk_note(metrics, model), zero)
    return draw_outcomes(bars, f"Extraction compared with the reference, {data.scope(stratum, figures['n'])}", footer)


def _f2(metrics: Mapping[str, Any], stratum: str) -> Figure | None:
    figures = metrics["strata"][stratum]
    rows = data.confidence(figures)
    if not rows:
        return None
    notes = [note for note in (CROSSWALK_NOTE, data.uxo_sentence(metrics, figures)) if note]
    title = f"Accuracy by the model's own confidence, {data.scope(stratum, figures['n'])}"
    return draw_confidence(rows, title, data.footer(metrics, figures["n"], *notes))


def _f3(metrics: Mapping[str, Any], stratum: str) -> Figure | None:
    figures = metrics["strata"][stratum]
    matrix = data.weapon_matrix(figures)
    if not matrix.rows:
        logger.warning("stratum %s: no weapon type with a reference, f3 left out", stratum)
        return None
    note = (
        f"{figures['fields']['weapon_type']['scored']:,} scored records plus model 'no answer' | "
        f"{data.compound_excluded(figures)} compound reference values excluded"
    )
    title = f"Weapon type: where the model agrees and where it differs, {data.scope(stratum, figures['n'])}"
    return draw_confusion(matrix, title, data.footer(metrics, matrix.n, note))


def _f5(metrics: Mapping[str, Any], stratum: str, names: Mapping[str, str]) -> Figure | None:
    figures = metrics["strata"][stratum]
    rows = data.suicide_rows(figures, names)
    if not rows:
        return None
    split = figures["casualties_by_suicide_attack"]
    summed = " + ".join(metrics["reference"]["fields"][data.SUICIDE_COUNT])
    subtitle = f"Model total killed against the reference ({summed}) by the reference's '{split['field']}'"
    n = sum(sum(counts) for _, counts in rows)
    footer = data.footer(metrics, n, "n = records where both have a number | metric casualties_by_suicide_attack")
    return draw_suicide(rows, f"Killed: model against reference, {data.scope(stratum, figures['n'])}", subtitle, footer)


def _f0(run_dir: Path, metrics: Mapping[str, Any]) -> Figure | None:
    path = run_dir / EXTRACTION
    if not path.exists():
        logger.warning("%s: no %s, f0 left out", run_dir.name, EXTRACTION)
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        delivered = data.delivered(list(csv.DictReader(handle)))
    title = f"What the pipeline delivers: {delivered.n:,} records coded to the ontology"
    return draw_delivered(delivered, title, data.footer(metrics, delivered.n, "'no class' = no event class"))


def _drawn(run_dir: Path, metrics: Mapping[str, Any], model: str, names: Mapping[str, str]) -> dict[str, Figure | None]:
    """Every figure by file stem; None for one left out."""
    drawn = {DELIVERED: _f0(run_dir, metrics)}
    for stratum, suffix in data.figure_strata(metrics):
        drawn[f"{OUTCOMES}{suffix}"] = _f1(metrics, model, stratum)
        drawn[f"{CONFIDENCE}{suffix}"] = _f2(metrics, stratum)
        drawn[f"{CONFUSION}{suffix}"] = _f3(metrics, stratum)
        drawn[f"{SUICIDE}{suffix}"] = _f5(metrics, stratum, names)
    return drawn


def known(name: str) -> bool:
    """A file name this command writes: a stem, or a stem with a stratum suffix, as PNG."""
    stem = name.removesuffix(".png")
    return name.endswith(".png") and any(stem == base or stem.startswith(f"{base}_") for base in STEMS)


def _remove_stale(directory: Path, written: Sequence[Path]) -> None:
    for path in sorted(directory.iterdir()):
        if known(path.name) and path not in written:
            path.unlink()
            logger.info("  removed %s, not written by this evaluation", path.name)


def write_figures(run_dir: Path, rules: Mapping[str, Any]) -> list[Path]:
    """The run's figures into `RUN_DIR/figures/`; refused (`NotEvaluated`) without `metrics.json`."""
    if not (run_dir / METRICS).exists():
        raise NotEvaluated(f"{run_dir.name}: no {METRICS}; evaluate first")
    metrics = json.loads((run_dir / METRICS).read_text(encoding="utf-8"))
    model = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))["model"]["name"]
    names = rules["evaluation"]["suicide_attack"].get("values") or {}
    directory = run_dir / FIGURES
    directory.mkdir(exist_ok=True)
    written = []
    with rc_context(RC):
        drawn = [(stem, figure) for stem, figure in _drawn(run_dir, metrics, model, names).items() if figure]
        for stem, figure in drawn:
            figure.savefig(directory / f"{stem}.png", dpi=DPI)
            written.append(directory / f"{stem}.png")
    _remove_stale(directory, written)
    logger.info("figures of %s: %d written into %s/", metrics["run_id"], len(written), FIGURES)
    return written
