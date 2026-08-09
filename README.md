# MDTA — Models, Domains, Temperatures, and Adversaries

Companion code for **MDTA**, a benchmark for AI-generated text detection, and for the paper *Beyond Perplexity: Character Distribution Signatures and the MDTA Benchmark for AI Text Detection*.

**Dataset:** [huggingface.co/datasets/nsp909/MDTA](https://huggingface.co/datasets/nsp909/MDTA) · **Paper:** [arXiv:2605.01647](https://arxiv.org/abs/2605.01647)

MDTA pairs human-written and LLM-generated answers across five domains, four open-weights models, and three sampling temperatures, and augments each LLM response with three adversarial paraphrases (including constrained letter-avoidance rewrites). It spans **24,322 prompt-aligned questions**, about **642,000 text samples** in total.

This repository holds the loading utilities, the evaluation protocol, and small sample files. The data itself stays on the Hugging Face Hub — it is 606 MB, too large to be worth mirroring in git.

## Install

```bash
git clone https://github.com/NSP909/LDS
cd LDS
pip install -e ".[download,metrics]"
```

## Get the data

```bash
python scripts/download_data.py              # all five domains, ~606 MB
python scripts/download_data.py --domain finance
python scripts/download_data.py --list       # sizes only
```

Files land in `data/raw/`. You can also point `MDTA_DATA_DIR` at an existing copy, or pass `data_dir=` to the loaders. With no data downloaded, the loaders fall back to the 20-row excerpts in `data/samples/` so everything is runnable out of the box.

Or skip this repo's downloader entirely and use `datasets`:

```python
from datasets import load_dataset
finance = load_dataset("nsp909/MDTA", "finance", split="train")
```

## Quick start

```python
from mdta import load_domain, build_samples, make_split, aggregate

rows = load_domain("finance")                     # 3,933 questions
humans, ai = build_samples(rows, "standard")      # -> (text, label) samples

split = make_split(humans, ai, seed=0, train_size=100)
split.train_texts, split.train_labels             # 100 balanced calibration samples
split.test_texts,  split.test_labels              # everything else
```

`reddit_eli5` is 437 MB; use `iter_rows` instead of `load_domain` to stream it.

A full worked example, including AUROC/F1 over five seeds:

```bash
python examples/run_protocol.py --domain open_qa
python examples/run_protocol.py --domain finance --track adversarial --condition adv_no_letters_xy
```

## Domains

| Config | Source | Questions | Size |
|---|---|---|---|
| `finance` | finance Q&A | 3,933 | 98 MB |
| `medicine` | medical Q&A | 1,248 | 42 MB |
| `open_qa` | open-domain Q&A | 1,187 | 11 MB |
| `reddit_eli5` | Reddit ELI5 | 17,112 | 437 MB |
| `wiki_csai` | Wikipedia (CS / AI) | 842 | 18 MB |

Questions and human answers come from [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3). Models covered: `llama-3.1-8b`, `gemma-3-12b`, `qwen2.5-vl-7b`, `ministral-8b`, each at temperatures 0.2 / 0.5 / 0.8.

## Row schema

One JSONL line is one question with every associated answer:

```json
{
  "question_index": 0,
  "question": "...",
  "human_answers": ["..."],
  "model_responses": {
    "llama-3.1-8b": {"temp_0.2": "...", "temp_0.5": "...", "temp_0.8": "..."}
  },
  "adv_responses": {
    "llama-3.1-8b": {
      "adv_letter_x": "Q",
      "adv_letters_xy": ["Q", "L"],
      "adv_plain": "...",
      "adv_no_letter_x": "...",
      "adv_no_letters_xy": "..."
    }
  }
}
```

`adv_letter_x` and `adv_letters_xy` record which letters the rewrite was told to avoid; they are metadata, not text samples.

## Evaluation protocol

MDTA ships no fixed train/test split. Evaluation uses a small-calibration / large-evaluation regime matching how training-free detectors are deployed — standard 80/10/10 splits saturate AUROC on this dataset:

1. Shuffle human and AI samples independently with a fixed seed.
2. Take the first `T/2` of each class as the balanced calibration set, `T ∈ {100, 250, 500, 1000}`.
3. Everything else in the domain is the test set.
4. Report mean ± std over 5 fixed seeds.

`mdta.protocol` implements this. `make_split` builds one split; `iter_splits` sweeps the whole seed × train-size grid, skipping sizes a domain is too small to support.

**Track 1 — standard detection.** AI samples from `model_responses` (4 models × 3 temperatures).

**Track 2 — adversarial robustness.** AI samples from `adv_responses`, with each of `adv_plain`, `adv_no_letter_x`, `adv_no_letters_xy` evaluated separately.

### A note on letter compliance

Models often ignore the letter-avoidance instruction, and the dataset is released as-is so results reflect realistic adversarial conditions. `adversarial_samples(...)` therefore keeps every non-empty rewrite by default, and each `Sample` carries a `compliant` flag you can partition on.

Passing `compliant_only=True` applies a strict lipogram check. Be aware it is much harsher than the published protocol — it drops ~90% of `adv_no_letter_x` and ~97% of `adv_no_letters_xy` samples, partly because a model's preamble ("here are a few paraphrases avoiding the letter *w*") contains the forbidden letter even when the paraphrase itself complies. The paper's `source_valid` flag means *non-error response*, not *letter-compliant*, and lives in score CSVs that are not part of the released JSONL. Use `compliant_only=True` only when you specifically need lipogrammatic text, not to reproduce published numbers.

## Baselines

From the paper (T=100, mean over 5 runs), Track 1 AUROC averaged across domains:

| Method | Avg AUROC |
|---|---|
| DNA-DetectLLM | 0.946 |
| Binoculars | 0.943 |
| FastDetectGPT | 0.898 |
| **LD-DNA** | **0.960** |
| LD-Bino | 0.959 |
| LD-FDGPT | 0.909 |

Per-domain tables, F1, the unbalanced regime, and full Track 2 results are in the [dataset card](https://huggingface.co/datasets/nsp909/MDTA).

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests run against the committed excerpts in `data/samples/`, so they need no download.

## Layout

```
mdta/
  loading.py    domain files -> rows
  samples.py    rows -> (text, label) samples per track
  protocol.py   seed-based calibration/evaluation splits
scripts/download_data.py
examples/run_protocol.py
data/samples/   20-row excerpt per domain, committed
tests/
```

## License

Code is MIT (`LICENSE`). The **dataset** is CC-BY-SA-4.0 (`LICENSE-DATA`), matching upstream HC3 — redistribution or derivative work must stay under CC-BY-SA-4.0 and attribute both MDTA and HC3.

## Citation

```bibtex
@misc{narayanasamy2026perplexitycharacterdistributionsignatures,
  title={Beyond Perplexity: Character Distribution Signatures and the MDTA Benchmark for AI Text Detection},
  author={Narayanasamy, Priyadarshan and Agrawal, Swastik and Faber, Klint and Alam, Fardina Fathmiul},
  year={2026},
  eprint={2605.01647},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2605.01647}
}
```

MDTA builds on HC3:

> Guo, Biyang, et al. *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection.* arXiv:2301.07597, 2023.
