# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What stops a run (P5b): a problem names its kind, what it concerns and why — node IDs, labels, AOAV values and
counts, never a description. The check command lists every problem; a run refuses on the first list that is not
empty. This module decides nothing itself.
"""

from collections.abc import Iterable
from dataclasses import dataclass

SHOWN = 5  # problems named in the exception's message; the check command lists them all


@dataclass(frozen=True)
class Problem:
    kind: str
    subject: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.subject}: {self.detail}"


class RunRefused(ValueError):
    """The problems that stop a run, all of them in `problems`."""

    def __init__(self, problems: Iterable[Problem]) -> None:
        self.problems = tuple(problems)
        shown = "; ".join(str(problem) for problem in self.problems[:SHOWN])
        more = f"; and {len(self.problems) - SHOWN} more" if len(self.problems) > SHOWN else ""
        super().__init__(f"{len(self.problems)} problem(s) stop the run: {shown}{more}; run the check command")


def refuse_if_any(problems: Iterable[Problem]) -> None:
    """Raise `RunRefused` when `problems` holds any."""
    found = tuple(problems)
    if found:
        raise RunRefused(found)
