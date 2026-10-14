# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The number forms (P5b, group 3): one case per row of the requirements' table and per vague form, the longest form
winning, vague forms matched first, ordinals and parts of words giving no number. Made-up phrases only."""

import pytest

from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.extraction.numbers import NumberReading, NumberRules, read_numbers

RULES = NumberRules.from_rules(load_extraction_rules())


def _numbers(text: str) -> tuple[int, ...]:
    return read_numbers(text, RULES).numbers


@pytest.mark.parametrize(("text", "number"), [("7 people", 7), ("12 people", 12), ("1,200 people", 1200)])
def test_digits_with_or_without_thousands_commas_give_their_value(text: str, number: int) -> None:
    assert _numbers(text) == (number,)


@pytest.mark.parametrize("text", ["no casualties", "none were hurt", "nobody was hurt", "no one was hurt"])
def test_the_zero_forms_give_0(text: str) -> None:
    assert _numbers(text) == (0,)


@pytest.mark.parametrize("text", ["a soldier", "an officer", "one man", "the single survivor", "the lone guard"])
def test_the_one_forms_give_1(text: str) -> None:
    assert _numbers(text) == (1,)


def test_both_gives_2() -> None:
    assert _numbers("both drivers") == (2,)


@pytest.mark.parametrize(
    ("word", "number"),
    [
        ("two", 2),
        ("three", 3),
        ("four", 4),
        ("five", 5),
        ("six", 6),
        ("seven", 7),
        ("eight", 8),
        ("nine", 9),
        ("ten", 10),
        ("eleven", 11),
        ("twelve", 12),
        ("thirteen", 13),
        ("fourteen", 14),
        ("fifteen", 15),
        ("sixteen", 16),
        ("seventeen", 17),
        ("eighteen", 18),
        ("nineteen", 19),
    ],
)
def test_two_to_nineteen_give_their_value(word: str, number: int) -> None:
    assert _numbers(f"killing {word} people") == (number,)


@pytest.mark.parametrize(
    ("text", "number"),
    [("twenty people", 20), ("ninety people", 90), ("twenty-one people", 21), ("forty five people", 45)],
)
def test_the_tens_and_their_compounds_with_a_hyphen_or_a_space(text: str, number: int) -> None:
    assert _numbers(text) == (number,)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("a hundred people", 100),
        ("one hundred people", 100),
        ("three hundred people", 300),
        ("one hundred and twenty people", 120),
        ("two hundred and five people", 205),
    ],
)
def test_the_hundreds(text: str, number: int) -> None:
    assert _numbers(text) == (number,)


@pytest.mark.parametrize(
    ("text", "number"),
    [("a dozen people", 12), ("one dozen people", 12), ("two dozen people", 24), ("half a dozen people", 6)],
)
def test_the_dozens(text: str, number: int) -> None:
    assert _numbers(text) == (number,)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("at least 5 people", 5),
        ("around ten people", 10),
        ("about 20 people", 20),
        ("some 30 people", 30),
        ("more than forty people", 40),
        ("over 50 people", 50),
        ("up to sixty people", 60),
    ],
)
def test_a_qualifier_before_a_number_gives_the_number_that_follows(text: str, number: int) -> None:
    assert read_numbers(text, RULES) == NumberReading((number,), vague=False)


@pytest.mark.parametrize(
    "text",
    [
        "a number of people",
        "a few people",
        "a couple of people",
        "a handful of people",
        "many people",
        "scores of people",
        "scores were hurt",
        "dozens of people",
        "hundreds of people",
        "thousands of people",
        "several people",
        "numerous people",
        "multiple people",
        "few survived",
        "some people",
    ],
)
def test_every_vague_form_gives_no_number(text: str) -> None:
    assert read_numbers(text, RULES) == NumberReading((), vague=True)


def test_the_a_inside_a_vague_form_never_counts_as_1_but_a_lone_a_still_does() -> None:
    assert read_numbers("a few soldiers and a policeman", RULES) == NumberReading((1,), vague=True)


def test_the_longest_form_wins() -> None:
    assert _numbers("a dozen soldiers") == (12,)
    assert _numbers("one hundred and twenty people") == (120,)
    assert _numbers("twenty-one people") == (21,)


def test_ordinals_give_no_number() -> None:
    assert _numbers("the third blast and the 2nd attack") == ()


def test_only_whole_words_count() -> None:
    assert _numbers("anyone, someone, nonetheless, tone, bonee") == ()


def test_several_numbers_in_one_text_are_all_found_in_order() -> None:
    assert _numbers("killing 3 soldiers and two civilians, injuring 1,005") == (3, 2, 1005)


def test_case_does_not_matter() -> None:
    assert _numbers("Twenty-One people, A Dozen more") == (21, 12)


def test_a_language_without_number_forms_is_refused() -> None:
    rules = {**load_extraction_rules(), "lang": "xx"}
    with pytest.raises(ValueError, match="no number forms for language 'xx'"):
        NumberRules.from_rules(rules)


def test_a_hundreds_compound_takes_no_word_after_it() -> None:
    assert _numbers("one hundred and twenty 7 more") == (120, 7)
