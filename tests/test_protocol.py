"""Tests for the seed-based split protocol."""

import pytest

from mdta.protocol import (
    DEFAULT_SEEDS,
    TRAIN_SIZES,
    aggregate,
    iter_splits,
    make_split,
)
from mdta.samples import AI, HUMAN, Sample


def _pool(n, label):
    return [Sample(text=f"{label}-{i}", label=label, question_index=i) for i in range(n)]


@pytest.fixture
def pools():
    return _pool(400, HUMAN), _pool(600, AI)


def test_train_set_is_balanced_and_the_right_size(pools):
    humans, ai = pools
    split = make_split(humans, ai, seed=0, train_size=100)

    assert len(split.train) == 100
    assert sum(1 for s in split.train if s.label == HUMAN) == 50
    assert sum(1 for s in split.train if s.label == AI) == 50


def test_test_set_is_everything_else(pools):
    humans, ai = pools
    split = make_split(humans, ai, seed=0, train_size=100)

    assert len(split.train) + len(split.test) == len(humans) + len(ai)
    train_texts = {s.text for s in split.train}
    test_texts = {s.text for s in split.test}
    assert train_texts.isdisjoint(test_texts)


def test_same_seed_is_reproducible(pools):
    humans, ai = pools
    a = make_split(humans, ai, seed=7, train_size=250)
    b = make_split(humans, ai, seed=7, train_size=250)
    assert a.train_texts == b.train_texts
    assert a.test_texts == b.test_texts


def test_different_seeds_give_different_splits(pools):
    humans, ai = pools
    a = make_split(humans, ai, seed=0, train_size=100)
    b = make_split(humans, ai, seed=1, train_size=100)
    assert a.train_texts != b.train_texts


def test_human_ordering_does_not_depend_on_the_ai_pool(pools):
    """Track 1 and Track 2 have different AI pool sizes; the human
    calibration set must still be identical for a given seed."""
    humans, ai = pools
    track1 = make_split(humans, ai, seed=3, train_size=100)
    track2 = make_split(humans, ai[:200], seed=3, train_size=100)

    h1 = [s.text for s in track1.train if s.label == HUMAN]
    h2 = [s.text for s in track2.train if s.label == HUMAN]
    assert h1 == h2


def test_odd_train_size_is_rejected(pools):
    humans, ai = pools
    with pytest.raises(ValueError, match="must be even"):
        make_split(humans, ai, seed=0, train_size=101)


def test_insufficient_samples_raises(pools):
    humans, ai = pools
    with pytest.raises(ValueError, match="not enough samples"):
        make_split(humans[:10], ai, seed=0, train_size=100)


def test_iter_splits_skips_sizes_the_pool_cannot_support():
    humans, ai = _pool(60, HUMAN), _pool(60, AI)
    splits = list(iter_splits(humans, ai))
    # Only T=100 fits (50 per class); 250/500/1000 need more.
    assert {s.train_size for s in splits} == {100}
    assert len(splits) == len(DEFAULT_SEEDS)


def test_iter_splits_covers_the_full_grid(pools):
    humans, ai = pools
    splits = list(iter_splits(humans, ai))
    sizes = [t for t in TRAIN_SIZES if t // 2 <= 400]
    assert len(splits) == len(DEFAULT_SEEDS) * len(sizes)


def test_split_accessors_line_up(pools):
    humans, ai = pools
    split = make_split(humans, ai, seed=0, train_size=100)
    assert len(split.train_texts) == len(split.train_labels)
    assert len(split.test_texts) == len(split.test_labels)
    assert set(split.train_labels) == {HUMAN, AI}


def test_aggregate_reports_mean_and_std():
    stats = aggregate([0.9, 0.8, 1.0])
    assert stats["mean"] == pytest.approx(0.9)
    assert stats["std"] == pytest.approx(0.1)
    assert stats["n"] == 3


def test_aggregate_handles_a_single_seed():
    assert aggregate([0.95] * 1) == {"mean": 0.95, "std": 0.0, "n": 1}


def test_aggregate_handles_no_scores():
    stats = aggregate([])
    assert stats["n"] == 0
