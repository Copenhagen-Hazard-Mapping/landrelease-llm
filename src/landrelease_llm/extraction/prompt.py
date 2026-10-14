# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction prompt (P5b, owner, 2026-10-13): two messages, the fixed part and the record's description.

- **The fixed part first:** the instructions and the concept lists, built from the run's lists only, so it is
  byte-identical across the records of a run and Ollama can reuse its processed prefix. **The description last**, the
  user message, alone: no reference field and nothing else of the record.
- **The lists:** each entry its stable ID, label and short description. A list serving several fields is given once
  and named by each (the actor list, for target and perpetrator).
- **Activation for IEDs only:** the instructions name the activation scope's node; for any other weapon type the
  model is told to give `unresolved`. A bomb planted, placed, hidden or detonated on the ground or in a vehicle is
  that node or below it, never `unresolved` (owner, 2026-10-14, after the pilot).
- **Evidence for an absence** (owner, 2026-10-14): `legacy_ordnance` `no` is answered with the words that show use at
  the time, `yes` with those that show ordnance left from earlier, `unclear` only when the text says neither. The
  perpetrator is given when the text names it or a force that identifies it, never inferred from the kind of attack.
  The examples stay generic, since country is a parameter.

The model is not told AOAV's coding rule that casualties are civilian unless stated otherwise. `PROMPT_VERSION`
changes with every change to the instructions. Pure functions: no model call, no check of the reply.
"""

from collections.abc import Mapping, Sequence

from landrelease_llm.answer.llm import Message
from landrelease_llm.extraction.concepts import ConceptList, Node
from landrelease_llm.extraction.schema import CONCEPT_FIELDS

PROMPT_VERSION = "2026-10-14.2"
INSTRUCTIONS = """\
You read one short description of an explosive-violence incident and fill in a JSON object. Use only what the \
description says; add nothing from your own knowledge.

Every field is an object with three keys:
- value: as described below for each field.
- evidence: the exact words of the description that support the value, copied character for character; null when \
the value is "unresolved", "unclear" or null.
- confidence: "high", "medium" or "low": how sure you are of the value.

Concept fields: weapon_type, activation, target and perpetrator. The value is a stable ID from the field's list \
below, or "unresolved".
- Give the most specific concept in the list that the description supports.
- When the description names something more specific than the list holds, give its broader concept from the list, \
never a sibling.
- When the description says no more than a general kind, such as "an explosive device", give the broader concept.
- Give "unresolved" only when no concept in the list fits.
- A bomb or explosive device planted, placed, hidden or detonated on the ground or in a vehicle, such as a car bomb \
or a roadside bomb, is {scope_id} ({scope_label}) or a concept below it, never "unresolved".
- activation applies only when weapon_type is {scope_id} ({scope_label}) or a concept below it; for any other weapon \
type give "unresolved".
- target is who or what the attack was aimed at; perpetrator is who carried it out.
- perpetrator: give it when the description names the actor, or a force that identifies it: a strike the \
description attributes to a named country gives that country's military; fighters of a named group give that group. \
Quote those words as evidence. Never infer the perpetrator from the kind of attack alone.

legacy_ordnance: did ordnance left from earlier cause the harm?
- "no" when the description describes something used at the time, such as an attack, a bombing, an air strike, \
shelling, a suicide attack, or a device planted or detonated; quote those words as evidence.
- "yes" when it describes ordnance left from earlier, such as a landmine, UXO, unexploded, abandoned or old \
ordnance, or a device found that then went off; quote those words as evidence.
- "unclear" only when the description says neither.

Casualties:
- civilians_killed, civilians_injured, armed_killed and armed_injured: numbers the description gives for civilians, \
or for armed people such as soldiers, police officers or fighters.
- killed_total and injured_total: numbers the description gives without saying whether the people were civilians \
or armed. Do not guess a group.
- When the description gives a total and part of the split, fill both: "killing five people, two of them soldiers" \
gives killed_total 5 and armed_killed 2, with civilians_killed null.
- Give null when the description gives no number. Vague quantities such as "dozens" or "several" give null.

place_as_written: where the incident happened, as the description writes it (a town, a district or a province), or \
null. province_as_written: the province as the description writes it, or null.
"""


def _entry(node: Node) -> str:
    return f"- {node.stable_id}: {node.label}" + (f". {node.description}" if node.description else "")


def _fields_of(lists: Mapping[str, ConceptList]) -> dict[str, list[str]]:
    """List name -> the concept fields it serves, in the fields' order."""
    served: dict[str, list[str]] = {}
    for field in CONCEPT_FIELDS:
        served.setdefault(lists[field].name, []).append(field)
    return served


def fixed_part(lists: Mapping[str, ConceptList], scope: Node) -> str:
    """The instructions and every list once; `scope` is the activation scope's node."""
    parts = [INSTRUCTIONS.format(scope_id=scope.stable_id, scope_label=scope.label)]
    by_name = {concepts.name: concepts for concepts in lists.values()}
    for name, fields in _fields_of(lists).items():
        entries = "\n".join(_entry(node) for node in by_name[name].nodes)
        parts.append(f"List {name}, for {' and '.join(fields)}:\n{entries}\n")
    return "\n".join(parts)


def prompt_messages(fixed: str, description: str) -> Sequence[Message]:
    """The fixed part as the system message, the description alone as the user message."""
    return [Message("system", fixed), Message("user", description)]
