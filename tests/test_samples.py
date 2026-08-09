"""Sample-expansion tests."""

import pytest

from mdta.loading import MODELS, SAMPLE_DATA_DIR, TEMPERATURES, load_domain
from mdta.samples import (
    AI,
    HUMAN,
    adversarial_samples,
    build_samples,
    human_samples,
    is_compliant,
    standard_samples,
)


@pytest.fixture(scope="module")
def rows():
    return load_domain("open_qa", SAMPLE_DATA_DIR)


def test_human_samples_are_labelled_human(rows):
    samples = human_samples(rows)
    expected = sum(len(r["human_answers"]) for r in rows)
    assert len(samples) == expected
    assert all(s.label == HUMAN for s in samples)
    assert all(s.model is None for s in samples)


def test_standard_samples_cover_every_model_and_temperature(rows):
    samples = standard_samples(rows)
    assert len(samples) == len(rows) * len(MODELS) * len(TEMPERATURES)
    assert all(s.label == AI for s in samples)
    assert {s.model for s in samples} == set(MODELS)
    assert {s.variant for s in samples} == set(TEMPERATURES)


def test_adv_plain_is_never_filtered(rows):
    """adv_plain carries no letter constraint, so compliance cannot drop it."""
    strict = adversarial_samples(rows, "adv_plain", compliant_only=True)
    loose = adversarial_samples(rows, "adv_plain", compliant_only=False)
    assert len(strict) == len(loose) == len(rows) * len(MODELS)
    assert all(s.compliant for s in loose)


@pytest.mark.parametrize(
    "condition", ["adv_no_letter_x", "adv_no_letters_xy"]
)
def test_compliance_filter_only_removes_violations(rows, condition):
    loose = adversarial_samples(rows, condition, compliant_only=False)
    strict = adversarial_samples(rows, condition, compliant_only=True)

    assert len(strict) <= len(loose)
    assert all(s.compliant for s in strict)
    # The card notes models often ignore the constraint; if nothing were ever
    # dropped the filter would be silently inert.
    assert len(loose) > 0


def test_compliance_is_checked_against_the_rows_own_letters(rows):
    """A kept rewrite must actually avoid the letters that row recorded."""
    kept = adversarial_samples(rows, "adv_no_letters_xy", compliant_only=True)
    by_key = {
        (r["question_index"], m): r["adv_responses"][m]["adv_letters_xy"]
        for r in rows
        for m in MODELS
    }
    for sample in kept:
        letters = by_key[(sample.question_index, sample.model)]
        assert is_compliant(sample.text, letters)


def test_is_compliant_is_case_insensitive():
    assert not is_compliant("Quick brown fox", ["q"])
    assert not is_compliant("quick brown fox", ["Q"])
    assert is_compliant("brown fox", ["q", "z"])
    assert is_compliant("anything", [])


def test_build_samples_standard_track(rows):
    humans, ai = build_samples(rows, "standard")
    assert all(s.label == HUMAN for s in humans)
    assert all(s.label == AI for s in ai)
    assert {s.variant for s in ai} == set(TEMPERATURES)


def test_build_samples_adversarial_requires_condition(rows):
    with pytest.raises(ValueError, match="requires a condition"):
        build_samples(rows, "adversarial")


def test_build_samples_rejects_unknown_track(rows):
    with pytest.raises(ValueError, match="unknown track"):
        build_samples(rows, "nonsense")


def test_unknown_adversarial_condition_is_rejected(rows):
    with pytest.raises(ValueError, match="unknown condition"):
        adversarial_samples(rows, "adv_no_vowels")


def test_blank_and_missing_texts_are_skipped():
    row = {
        "question_index": 0,
        "human_answers": ["real answer", "   ", None],
        "model_responses": {m: {t: "" for t in TEMPERATURES} for m in MODELS},
        "adv_responses": {},
    }
    assert len(human_samples([row])) == 1
    assert standard_samples([row]) == []
    assert adversarial_samples([row], "adv_plain") == []
