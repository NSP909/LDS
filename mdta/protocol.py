"""The MDTA seed-based evaluation protocol.

MDTA ships no fixed train/test split. Evaluation uses a small-calibration /
large-evaluation regime that matches how training-free detectors are deployed:

1. Shuffle human samples and AI samples independently with a fixed seed.
2. Take the first ``T / 2`` of each class as the balanced train (calibration)
   set.
3. Everything else in the domain is the test set.

Results are reported as mean and standard deviation over five fixed seeds.
Standard 80/10/10 supervised splits saturate detector AUROC on this dataset
and are deliberately not used.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

from mdta.samples import Sample

#: Any fixed list works; these are the defaults so runs are comparable
#: out of the box. Whatever you use must be disclosed for reproducibility.
DEFAULT_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)

TRAIN_SIZES: Tuple[int, ...] = (100, 250, 500, 1000)


@dataclass(frozen=True)
class Split:
    """One seed's calibration/evaluation split for one train size."""

    seed: int
    train_size: int
    train: List[Sample]
    test: List[Sample]

    @property
    def train_texts(self) -> List[str]:
        return [s.text for s in self.train]

    @property
    def train_labels(self) -> List[int]:
        return [s.label for s in self.train]

    @property
    def test_texts(self) -> List[str]:
        return [s.text for s in self.test]

    @property
    def test_labels(self) -> List[int]:
        return [s.label for s in self.test]


def make_split(
    humans: Sequence[Sample],
    ai: Sequence[Sample],
    seed: int,
    train_size: int,
) -> Split:
    """Build one balanced calibration split; the rest becomes the test set.

    ``train_size`` is the total across both classes, so each class contributes
    ``train_size // 2`` samples.
    """
    if train_size % 2 != 0:
        raise ValueError(f"train_size must be even, got {train_size}")
    per_class = train_size // 2

    if len(humans) < per_class or len(ai) < per_class:
        raise ValueError(
            f"not enough samples for train_size={train_size}: need {per_class} "
            f"per class, have {len(humans)} human and {len(ai)} AI"
        )

    shuffled_humans = list(humans)
    shuffled_ai = list(ai)
    # Independent generators so the human ordering does not depend on how many
    # AI samples the track happens to produce.
    random.Random(seed).shuffle(shuffled_humans)
    random.Random(seed).shuffle(shuffled_ai)

    train = shuffled_humans[:per_class] + shuffled_ai[:per_class]
    test = shuffled_humans[per_class:] + shuffled_ai[per_class:]

    return Split(seed=seed, train_size=train_size, train=train, test=test)


def iter_splits(
    humans: Sequence[Sample],
    ai: Sequence[Sample],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    train_sizes: Sequence[int] = TRAIN_SIZES,
) -> Iterator[Split]:
    """Yield every ``(seed, train_size)`` split, skipping sizes that overflow.

    A domain with few samples cannot support ``T = 1000``; those combinations
    are skipped rather than raising, so a sweep over all sizes just reports
    what the domain can support.
    """
    for train_size in train_sizes:
        per_class = train_size // 2
        if len(humans) < per_class or len(ai) < per_class:
            continue
        for seed in seeds:
            yield make_split(humans, ai, seed, train_size)


def aggregate(scores: Sequence[float]) -> Dict[str, float]:
    """Mean and standard deviation over seeds, as the benchmark reports them."""
    values = list(scores)
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }
