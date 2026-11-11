# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The prompt: instructions, numbered sources, the question; citations and the flags of an answer (Q4, Q10, Q12).

No database, no network: sources built by hand.
"""

import pytest

from landrelease_llm.answer import prompt
from landrelease_llm.answer.llm import Message, Reply
from landrelease_llm.answer.prompt import Assessment, Source
from landrelease_llm.retrieval.grade import ChunkView

RULES = {
    "sources_k": 10,
    "external_sensitivity": ["public"],
    "languages": {
        "en": {"name": "English", "not_in_sources": "Not in the sources."},
        "ar": {"name": "Arabic", "not_in_sources": "ليس في المصادر."},
    },
}
NOT_IN_SOURCES = "Not in the sources."


def _source(
    n: int, content: str, pages: tuple[int | None, int | None] = (3, 3), headings: tuple = ("A", "B")
) -> Source:
    view = ChunkView(100 + n, f"Document {n}", headings, pages[0], pages[1], content)
    return Source(n=n, score=0.5, view=view, sensitivity="public")


SOURCES = [
    _source(1, "Cancellation applies to land where no evidence [38] was found.", pages=(40, 41)),
    _source(2, "A non-technical survey collects information.", pages=(None, None), headings=()),
]


def test_the_committed_rules_name_a_sentence_and_a_name_for_each_language() -> None:
    rules = prompt.load_answer_rules()
    assert rules["sources_k"] == 10
    assert rules["external_sensitivity"] == ["public"]
    for entry in rules["languages"].values():
        assert entry["name"] and entry["not_in_sources"]


def test_the_messages_are_exactly_the_instructions_and_the_numbered_sources_with_the_question() -> None:
    messages = prompt.build_messages("What is cancellation?", "en", SOURCES, RULES)
    assert messages == [
        Message(
            "system",
            "You answer questions about mine action from the numbered sources given with the question, and from "
            "nothing else; add nothing from your own knowledge.\n"
            "Cite the source of every statement with its number in square brackets, such as [2], or [1][3] for "
            "several. Cite only the numbers of the sources given.\n"
            "If the question asks for something the sources do not cover, answer the rest and say in one sentence "
            "which part they do not cover. Do not otherwise comment on what the sources do not say.\n"
            "If the sources do not contain the answer at all, reply with exactly this sentence and nothing else:\n"
            "Not in the sources.\n"
            "Write the whole answer in English, translating the wording of the sources where it is in another "
            "language; write no words of another language, except that a defined term may be followed once by the "
            "source's own term in parentheses. Names stay as the source writes them: places and people, "
            "abbreviations and acronyms (such as IMAS, NMAA, SHA, CHA, EO), device designations (such as PMN, VS-50, "
            "Valmara 69) and document titles; masked names such as [PERSON-20] stay exactly as they are.",
        ),
        Message(
            "user",
            "Sources:\n\n"
            "[1] Document 1 | A > B | pages 40–41\n"
            "Cancellation applies to land where no evidence was found.\n\n"
            "[2] Document 2 | no heading | pages unknown\n"
            "A non-technical survey collects information.\n\n"
            "Question: What is cancellation?",
        ),
    ]


def test_note_markers_are_removed_from_the_text_sent() -> None:
    messages = prompt.build_messages("Q?", "en", SOURCES, RULES)
    assert "[38]" not in messages[1].content


def test_the_answer_language_and_its_sentence_follow_the_question_language() -> None:
    system = prompt.build_messages("ما هو الإلغاء؟", "ar", SOURCES, RULES)[0].content
    assert system.endswith(
        "ليس في المصادر.\nWrite the whole answer in Arabic, translating the wording of the sources where it is in "
        "another language; write no words of another language, except that a defined term may be followed once by "
        "the source's own term in parentheses. Names stay as the source writes them: places and people, "
        "abbreviations and acronyms (such as IMAS, NMAA, SHA, CHA, EO), device designations (such as PMN, VS-50, "
        "Valmara 69) and document titles; masked names such as [PERSON-20] stay exactly as they are."
    )


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_the_instruction_line_stands_directly_before_the_fixed_sentence_in_every_committed_language(lang: str) -> None:
    """Owner, 2026-10-12: the fixed sentence never stands on its own in the system message."""
    rules = prompt.load_answer_rules()
    lines = prompt.build_messages("Q?", lang, [], rules)[0].content.split("\n")
    sentence = rules["languages"][lang]["not_in_sources"]
    assert lines[lines.index(sentence) - 1] == (
        "If the sources do not contain the answer at all, reply with exactly this sentence and nothing else:"
    )


def test_the_prompt_version_names_the_instructions_of_2026_10_12() -> None:
    """Owner, 2026-10-12: 5b (the whole answer in the question's language; list marks readable), then 5c (no
    comment on what the sources leave open unless the question asks for it)."""
    assert prompt.PROMPT_VERSION == "2026-10-12.2"


def test_the_instructions_ask_for_no_comment_on_what_the_sources_leave_open_unless_the_question_asks_for_it() -> None:
    """Owner, 2026-10-12 (5c, answers 15-31): the earlier partial-answer line drew a sentence on what the sources leave
    open under fully answered questions, some of them wrong; the line that replaced it says when to say so, and no
    more."""
    lines = prompt.build_messages("Q?", "en", [], RULES)[0].content.split("\n")
    assert lines[2:4] == [
        (
            "If the question asks for something the sources do not cover, answer the rest and say in one sentence "
            "which part they do not cover. Do not otherwise comment on what the sources do not say."
        ),
        "If the sources do not contain the answer at all, reply with exactly this sentence and nothing else:",
    ]
    assert "leave open" not in prompt.INSTRUCTIONS


def test_symbol_font_list_marks_are_sent_as_bullets_and_other_private_use_characters_unchanged() -> None:
    """U+F02D and U+F0B7: list marks of a symbol font in the PDF (IMAS 07.11), shown as empty boxes otherwise."""
    assert prompt.SYMBOL_MARKS == {"\uf02d": "•", "\uf0b7": "•"}
    source = _source(1, "Steps:\n\uf02d survey\n\uf0b7 clearance\n\ue000 other")
    user = prompt.build_messages("Q?", "en", [source], RULES)[1].content
    assert "Steps:\n• survey\n• clearance\n\ue000 other" in user
    assert source.view.content == "Steps:\n\uf02d survey\n\uf0b7 clearance\n\ue000 other"


def test_a_language_without_rules_is_refused_naming_it_and_the_known_ones() -> None:
    with pytest.raises(ValueError) as excinfo:
        prompt.build_messages("Q?", "fr", SOURCES, RULES)
    assert "'fr'" in str(excinfo.value)
    assert "'ar', 'en'" in str(excinfo.value)


def test_no_sources_are_said_to_be_none() -> None:
    user = prompt.build_messages("Q?", "en", [], RULES)[1].content
    assert user == "Sources:\n\n(none found)\n\nQuestion: Q?"


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("Cancellation [1] needs evidence [2].", (1, 2)),
        ("Both [1][3], again [1].", (1, 3)),
        ("Listed [2, 4] and [5; 6].", (2, 4, 5, 6)),
        ("الإلغاء [١]، والمسح [٢، ٣].", (1, 2, 3)),
        ("Names stay masked: [PERSON-2].", ()),
        ("No citation at all.", ()),
    ],
)
def test_citations_are_found_in_order_without_repeats(text: str, numbers: tuple[int, ...]) -> None:
    assert prompt.cited_numbers(text) == numbers


def _reply(text: str, finish: str | None = "stop") -> Reply:
    return Reply(text, "m-2506", 10, 5, finish)


def test_an_answer_citing_inside_the_set_has_no_flag() -> None:
    assert prompt.assess(_reply("Cancellation [1] [2]."), 2, NOT_IN_SOURCES) == Assessment(
        cited=(1, 2), outside=(), not_in_sources=False, flags=()
    )


def test_a_citation_outside_the_set_is_flagged_and_named() -> None:
    assessment = prompt.assess(_reply("Cancellation [1] [3] [0]."), 2, NOT_IN_SOURCES)
    assert assessment.outside == (3, 0)
    assert assessment.flags == ("citation_outside_set",)


def test_an_answer_without_citation_is_flagged() -> None:
    assert prompt.assess(_reply("Cancellation is a release."), 2, NOT_IN_SOURCES).flags == ("no_citation",)


@pytest.mark.parametrize("text", ["Not in the sources.", "  Not in the sources.\n"])
def test_the_fixed_sentence_alone_is_the_not_in_sources_state_not_a_flag(text: str) -> None:
    assert prompt.assess(_reply(text), 2, NOT_IN_SOURCES) == Assessment(
        cited=(), outside=(), not_in_sources=True, flags=()
    )


def test_the_fixed_sentence_with_more_text_is_not_the_state() -> None:
    assessment = prompt.assess(_reply("Not in the sources. But perhaps X."), 2, NOT_IN_SOURCES)
    assert (assessment.not_in_sources, assessment.flags) == (False, ("no_citation",))


def test_an_answer_cut_by_the_token_limit_is_flagged_with_its_other_flags() -> None:
    assessment = prompt.assess(_reply("Cancellation [4] is", finish="length"), 2, NOT_IN_SOURCES)
    assert assessment.flags == ("citation_outside_set", "truncated")


def test_a_citation_too_long_to_read_as_a_number_is_skipped_and_the_others_are_kept() -> None:
    """M-18: `int()` refuses more than 4,300 digits; such a number is no source number."""
    long = "1" * 5000
    assert prompt.cited_numbers(f"See [{long}] and [2].") == (2,)
    assert prompt.assess(_reply(f"See [{long}]."), 2, NOT_IN_SOURCES).flags == ("no_citation",)
