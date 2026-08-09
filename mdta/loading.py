"""Loading MDTA domain files.

Each MDTA domain is a single JSONL file where one line is one question with
every associated answer (human, clean model, adversarial). See the row schema
in the README.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

HF_REPO_ID = "nsp909/MDTA"

DOMAINS = ("finance", "medicine", "open_qa", "reddit_eli5", "wiki_csai")

MODELS = ("llama-3.1-8b", "gemma-3-12b", "qwen2.5-vl-7b", "ministral-8b")

TEMPERATURES = ("temp_0.2", "temp_0.5", "temp_0.8")

#: Adversarial conditions evaluated in Track 2. The other two keys under
#: ``adv_responses[model]`` (``adv_letter_x``, ``adv_letters_xy``) record which
#: letters the rewrite was asked to avoid; they are metadata, not text samples.
ADV_CONDITIONS = ("adv_plain", "adv_no_letter_x", "adv_no_letters_xy")

Row = Dict[str, Any]

#: Where ``scripts/download_data.py`` puts full domain files by default.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

#: Committed 20-row excerpts, used by the tests and the examples.
SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def _check_domain(domain: str) -> None:
    if domain not in DOMAINS:
        raise ValueError(
            f"unknown domain {domain!r}; expected one of {', '.join(DOMAINS)}"
        )


def resolve_domain_path(
    domain: str,
    data_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    allow_sample: bool = True,
) -> Path:
    """Return the JSONL path for ``domain``.

    Resolution order: an explicit ``data_dir``, then the ``MDTA_DATA_DIR``
    environment variable, then ``data/raw/`` (populated by
    ``scripts/download_data.py``), then the committed excerpts in
    ``data/samples/`` when ``allow_sample`` is true.
    """
    _check_domain(domain)
    filename = f"{domain}.jsonl"

    candidates: List[Path] = []
    if data_dir is not None:
        candidates.append(Path(data_dir))
    env_dir = os.environ.get("MDTA_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(DEFAULT_DATA_DIR)
    if allow_sample:
        candidates.append(SAMPLE_DATA_DIR)

    for directory in candidates:
        path = directory / filename
        if path.is_file():
            return path

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"could not find {filename}. Searched:\n  {searched}\n"
        f"Run `python scripts/download_data.py --domain {domain}` to fetch it "
        f"from https://huggingface.co/datasets/{HF_REPO_ID}"
    )


def iter_rows(
    domain: str,
    data_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    allow_sample: bool = True,
    limit: Optional[int] = None,
) -> Iterator[Row]:
    """Stream rows of a domain without holding the whole file in memory.

    ``reddit_eli5.jsonl`` is 437 MB, so prefer this over :func:`load_domain`
    when a single pass is enough.
    """
    path = resolve_domain_path(domain, data_dir, allow_sample=allow_sample)
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                return
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_domain(
    domain: str,
    data_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    allow_sample: bool = True,
    limit: Optional[int] = None,
) -> List[Row]:
    """Read a whole domain into a list of rows."""
    return list(
        iter_rows(domain, data_dir, allow_sample=allow_sample, limit=limit)
    )
