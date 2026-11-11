# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Text from documents, models and reference data, made safe for two places it is shown.

- `csv_safe`: a cell of the owner's review CSVs (M-23). A spreadsheet runs a cell that starts with `=`, `+`, `-`, `@`,
  a tab or a carriage return as a formula; a leading `'` makes it text, which still reads as written.
- `terminal_safe`: a line for the terminal or a log (M-24). Every character `str.isprintable()` rejects - ESC, BEL, a
  bidi override - is written as its `repr` escape, so text cannot clear the screen, set the clipboard (OSC 52) or
  reorder a line. Line breaks and tabs are kept, so multi-line output keeps its layout; every script, Arabic
  included, is printable and stays as it is.

What this module does not do: it rejects nothing, and it never changes a number: an `int` or `float` cell, negative
ones included, stays a number in the CSV. `extraction.csv` does not use `csv_safe`: it holds no model text, and code
reads it back.
"""

#: The first characters that make a spreadsheet read a cell as a formula.
FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")
#: The unprintable characters `terminal_safe` keeps: the layout of multi-line output.
LAYOUT = frozenset("\n\t")


def csv_safe(value: object) -> object:
    """`value` with a leading `'` when it is a `str` starting with a formula lead; any other value as it is."""
    if isinstance(value, str) and value.startswith(FORMULA_LEADS):
        return f"'{value}"
    return value


def terminal_safe(text: str) -> str:
    """`text` with every unprintable character but a line break or tab written as its `repr` escape (`\\x1b`)."""
    return "".join(char if char.isprintable() or char in LAYOUT else repr(char)[1:-1] for char in text)
