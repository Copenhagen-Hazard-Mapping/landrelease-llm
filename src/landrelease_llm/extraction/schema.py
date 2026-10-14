# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The reply the model must give (P5b, owner, 2026-10-13), as a Pydantic model built from the concept lists each run;
its JSON schema goes to Ollama as `format` (`client.OllamaChatModel.chat`), and its SHA-256 into the manifest.

Every field is an object of `value`, `evidence` (the exact words that support it, or null) and `confidence` (the
model's own: high, medium, low). A concept field's `value` is a stable ID of its list or `unresolved`, as an `enum`;
`legacy_ordnance` is yes, no or unclear; a count is a whole number from 0, or null; a place is text, or null. Every
field is required and nothing else is allowed. The checks of the values come later, in the extraction.
"""

import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from landrelease_llm.extraction.concepts import ConceptList

UNRESOLVED = "unresolved"
CONCEPT_FIELDS = ("weapon_type", "activation", "target", "perpetrator")
COUNT_FIELDS = (
    "civilians_killed",
    "civilians_injured",
    "armed_killed",
    "armed_injured",
    "killed_total",
    "injured_total",
)
TEXT_FIELDS = ("place_as_written", "province_as_written")
YES_NO_UNCLEAR = ("yes", "no", "unclear")
CONFIDENCE = Literal["high", "medium", "low"]
STRICT = ConfigDict(extra="forbid")
COUNT = Annotated[int, Field(ge=0)] | None


def _answer(name: str, value: Any) -> type[BaseModel]:
    """An answer object: the value, its evidence and the model's confidence."""
    return create_model(
        name, __config__=STRICT, value=(value, ...), evidence=(str | None, ...), confidence=(CONFIDENCE, ...)
    )


def _choice(values: tuple[str, ...]) -> Any:
    return Literal.__getitem__(values)


def _camel(field: str) -> str:
    return "".join(part.capitalize() for part in field.split("_"))


def reply_model(lists: Mapping[str, ConceptList]) -> type[BaseModel]:
    """The reply model for `lists` (field name -> list); a concept field without a list is refused."""
    missing = [field for field in CONCEPT_FIELDS if field not in lists or not lists[field].stable_ids]
    if missing:
        raise ValueError(f"no concept list with stable IDs for {', '.join(missing)}; check the concepts file")
    fields: dict[str, Any] = {}
    for field in CONCEPT_FIELDS:
        fields[field] = (_answer(_camel(field), _choice((*lists[field].stable_ids, UNRESOLVED))), ...)
    fields["legacy_ordnance"] = (_answer("LegacyOrdnance", _choice(YES_NO_UNCLEAR)), ...)
    count, text = _answer("Count", COUNT), _answer("Text", str | None)
    fields |= {field: (count, ...) for field in COUNT_FIELDS}
    fields |= {field: (text, ...) for field in TEXT_FIELDS}
    return create_model("ExtractionReply", __config__=STRICT, **fields)


def schema_sha256(model: type[BaseModel]) -> str:
    """The SHA-256 of the model's JSON schema, keys sorted."""
    text = json.dumps(model.model_json_schema(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
