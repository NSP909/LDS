"""Loading and schema tests, run against the committed sample excerpts."""

import pytest

from mdta.loading import (
    ADV_CONDITIONS,
    DOMAINS,
    MODELS,
    SAMPLE_DATA_DIR,
    TEMPERATURES,
    iter_rows,
    load_domain,
    resolve_domain_path,
)


@pytest.mark.parametrize("domain", DOMAINS)
def test_sample_file_exists(domain):
    assert (SAMPLE_DATA_DIR / f"{domain}.jsonl").is_file()


@pytest.mark.parametrize("domain", DOMAINS)
def test_rows_match_documented_schema(domain):
    rows = load_domain(domain, SAMPLE_DATA_DIR)
    assert rows, f"{domain} sample file is empty"

    for row in rows:
        assert isinstance(row["question_index"], int)
        assert isinstance(row["question"], str)
        assert isinstance(row["human_answers"], list)
        assert all(isinstance(a, str) for a in row["human_answers"])

        for model in MODELS:
            per_model = row["model_responses"][model]
            for temp in TEMPERATURES:
                assert isinstance(per_model[temp], str)

            adv = row["adv_responses"][model]
            assert isinstance(adv["adv_letter_x"], str)
            assert isinstance(adv["adv_letters_xy"], list)
            assert len(adv["adv_letters_xy"]) == 2
            for condition in ADV_CONDITIONS:
                assert isinstance(adv[condition], str)


def test_question_indices_are_unique_within_a_domain():
    rows = load_domain("open_qa", SAMPLE_DATA_DIR)
    indices = [r["question_index"] for r in rows]
    assert len(indices) == len(set(indices))


def test_iter_rows_respects_limit():
    rows = list(iter_rows("finance", SAMPLE_DATA_DIR, limit=3))
    assert len(rows) == 3


def test_unknown_domain_is_rejected():
    with pytest.raises(ValueError, match="unknown domain"):
        resolve_domain_path("not_a_domain")


def test_missing_file_error_names_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        resolve_domain_path("finance", tmp_path, allow_sample=False)


def test_explicit_data_dir_wins_over_samples(tmp_path):
    target = tmp_path / "finance.jsonl"
    target.write_text('{"question_index": 0}\n', encoding="utf-8")
    assert resolve_domain_path("finance", tmp_path) == target
