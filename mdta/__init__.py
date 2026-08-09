"""MDTA: Models, Domains, Temperatures, and Adversaries.

Reference utilities for the MDTA benchmark for AI-generated text detection.
The dataset itself lives on the Hugging Face Hub at ``nsp909/MDTA``; this
package provides loading, sample expansion, and the seed-based evaluation
protocol described in the dataset card.
"""

from mdta.loading import (
    DOMAINS,
    MODELS,
    TEMPERATURES,
    ADV_CONDITIONS,
    HF_REPO_ID,
    iter_rows,
    load_domain,
    resolve_domain_path,
)
from mdta.samples import (
    HUMAN,
    AI,
    Sample,
    adversarial_samples,
    human_samples,
    is_compliant,
    standard_samples,
    build_samples,
)
from mdta.protocol import (
    DEFAULT_SEEDS,
    TRAIN_SIZES,
    Split,
    aggregate,
    make_split,
    iter_splits,
)

__version__ = "0.1.0"

__all__ = [
    "DOMAINS",
    "MODELS",
    "TEMPERATURES",
    "ADV_CONDITIONS",
    "HF_REPO_ID",
    "iter_rows",
    "load_domain",
    "resolve_domain_path",
    "HUMAN",
    "AI",
    "Sample",
    "adversarial_samples",
    "human_samples",
    "is_compliant",
    "standard_samples",
    "build_samples",
    "DEFAULT_SEEDS",
    "TRAIN_SIZES",
    "Split",
    "aggregate",
    "make_split",
    "iter_splits",
    "__version__",
]
