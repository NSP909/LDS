#!/usr/bin/env python3
"""End-to-end walkthrough of the MDTA evaluation protocol.

Plugs a trivial stand-in detector (response length) into the real split
contract, so the wiring is visible without needing a surrogate LM. Swap
``score_texts`` for DNA-DetectLLM, Binoculars, FastDetectGPT, or LD-Score and
the rest of the loop is unchanged.

    python examples/run_protocol.py --domain open_qa
    python examples/run_protocol.py --domain finance --track adversarial \
        --condition adv_no_letters_xy

Without ``--data-dir`` this runs on the committed 20-row excerpts, which is
enough to exercise the code path but far too small for meaningful numbers.
Run ``scripts/download_data.py`` first for real results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mdta.loading import ADV_CONDITIONS, DOMAINS, load_domain  # noqa: E402
from mdta.protocol import DEFAULT_SEEDS, aggregate, make_split  # noqa: E402
from mdta.samples import build_samples  # noqa: E402


def score_texts(texts: Sequence[str]) -> List[float]:
    """Stand-in detector: higher score = more likely AI.

    Length is a genuinely weak signal. It is here to make the plumbing
    runnable, not to be a baseline.
    """
    return [-float(len(t)) for t in texts]


def evaluate(train_scores, train_labels, test_scores, test_labels):
    """Calibrate a threshold on train, then report AUROC and F1 on test."""
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.svm import SVC
    import numpy as np

    clf = SVC(kernel="rbf")
    clf.fit(np.asarray(train_scores).reshape(-1, 1), train_labels)
    predictions = clf.predict(np.asarray(test_scores).reshape(-1, 1))

    return {
        "auroc": roc_auc_score(test_labels, test_scores),
        "f1": f1_score(test_labels, predictions),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DOMAINS, default="open_qa")
    parser.add_argument(
        "--track", choices=["standard", "adversarial"], default="standard"
    )
    parser.add_argument("--condition", choices=ADV_CONDITIONS, default="adv_plain")
    parser.add_argument("--train-size", type=int, default=100)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="directory holding the full domain JSONL files",
    )
    args = parser.parse_args()

    try:
        import sklearn  # noqa: F401
    except ImportError:
        print(
            "This example needs scikit-learn. Install it with:\n"
            "    pip install -e '.[metrics]'",
            file=sys.stderr,
        )
        return 1

    rows = load_domain(args.domain, args.data_dir)
    humans, ai = build_samples(
        rows,
        args.track,
        condition=args.condition if args.track == "adversarial" else None,
    )

    label = args.condition if args.track == "adversarial" else "clean"
    print(f"domain={args.domain}  track={args.track} ({label})")
    print(f"  {len(rows)} rows -> {len(humans)} human / {len(ai)} AI samples")

    per_class = args.train_size // 2
    if len(humans) < per_class or len(ai) < per_class:
        print(
            f"\nNot enough samples for T={args.train_size} "
            f"(need {per_class} per class). Download the full domain first:\n"
            f"    python scripts/download_data.py --domain {args.domain}",
            file=sys.stderr,
        )
        return 1

    aurocs, f1s = [], []
    for seed in DEFAULT_SEEDS:
        split = make_split(humans, ai, seed, args.train_size)
        metrics = evaluate(
            score_texts(split.train_texts),
            split.train_labels,
            score_texts(split.test_texts),
            split.test_labels,
        )
        aurocs.append(metrics["auroc"])
        f1s.append(metrics["f1"])
        print(
            f"  seed={seed}  train={len(split.train)}  test={len(split.test)}  "
            f"AUROC={metrics['auroc']:.3f}  F1={metrics['f1']:.3f}"
        )

    auroc, f1 = aggregate(aurocs), aggregate(f1s)
    print(f"\nT={args.train_size}, {len(DEFAULT_SEEDS)} seeds")
    print(f"  AUROC {auroc['mean']:.3f} +/- {auroc['std']:.3f}")
    print(f"  F1    {f1['mean']:.3f} +/- {f1['std']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
