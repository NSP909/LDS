#!/usr/bin/env python3
"""Download MDTA domain files from the Hugging Face Hub into ``data/raw/``.

    python scripts/download_data.py                    # all five domains
    python scripts/download_data.py --domain finance   # just one
    python scripts/download_data.py --list             # sizes, no download

The full dataset is ~606 MB; ``reddit_eli5.jsonl`` alone is 437 MB.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mdta.loading import DEFAULT_DATA_DIR, DOMAINS, HF_REPO_ID  # noqa: E402

# Approximate on-disk sizes, for the --list output and the download preamble.
APPROX_MB = {
    "finance": 98,
    "medicine": 42,
    "open_qa": 11,
    "reddit_eli5": 437,
    "wiki_csai": 18,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        action="append",
        choices=DOMAINS,
        help="domain to download (repeatable); defaults to all five",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"output directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the available domains and their sizes, then exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if the file is already present",
    )
    args = parser.parse_args()

    if args.list:
        print(f"{HF_REPO_ID} domains:")
        for domain in DOMAINS:
            print(f"  {domain:<14} ~{APPROX_MB[domain]:>4} MB")
        print(f"  {'total':<14} ~{sum(APPROX_MB.values()):>4} MB")
        return 0

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is required. Install it with:\n"
            "    pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    domains = args.domain or list(DOMAINS)
    args.out.mkdir(parents=True, exist_ok=True)

    total_mb = sum(APPROX_MB[d] for d in domains)
    print(f"Downloading {len(domains)} domain(s), ~{total_mb} MB -> {args.out}")

    for domain in domains:
        filename = f"{domain}.jsonl"
        target = args.out / filename

        if target.exists() and not args.force:
            size_mb = target.stat().st_size / 1e6
            print(f"  {domain:<14} already present ({size_mb:.0f} MB), skipping")
            continue

        print(f"  {domain:<14} fetching ~{APPROX_MB[domain]} MB ...")
        cached = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="dataset",
        )
        # Replace rather than symlink, so the file survives a hub cache purge.
        if target.exists() or target.is_symlink():
            target.unlink()
        target.write_bytes(Path(cached).read_bytes())
        print(f"  {domain:<14} -> {target}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
