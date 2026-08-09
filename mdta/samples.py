"""Expanding MDTA rows into ``(text, label)`` samples.

One MDTA row holds many texts. The benchmark flattens each row into labelled
samples, following the "Sample construction" section of the dataset card:

* every entry of ``human_answers``            -> label 0 (human)
* every ``(model, temperature)`` response     -> label 1 (AI), Track 1
* every ``(model, adversarial condition)``    -> label 1 (AI), Track 2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from mdta.loading import ADV_CONDITIONS, MODELS, TEMPERATURES, Row

HUMAN = 0
AI = 1


@dataclass(frozen=True)
class Sample:
    """A single labelled text with enough provenance to slice results."""

    text: str
    label: int
    question_index: int
    #: ``None`` for human samples.
    model: Optional[str] = None
    #: Temperature key for Track 1 samples, adversarial condition for Track 2.
    variant: Optional[str] = None
    #: Whether the rewrite actually respected its letter constraint. Always
    #: ``True`` for human, clean-model, and ``adv_plain`` samples.
    compliant: bool = True


def _is_usable(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip())


def is_compliant(text: str, letters: Iterable[str]) -> bool:
    """True if ``text`` avoids every letter in ``letters`` (case-insensitive).

    This is a strict lipogram check over the whole response, and it is *not*
    the benchmark's Track 2 filter. Two things to know before using it:

    * It is stricter than the dataset card's ``source_valid``, which marks
      rows where the model produced a non-error response, not rows where the
      model honoured the letter constraint. Those precomputed flags live in
      the authors' score CSVs and are not part of the released JSONL.
    * It counts preamble against the model. A rewrite that itself complies is
      still rejected when wrapped in meta-text like ``Okay, here are a few
      paraphrases, avoiding the letter "w"`` -- the preamble contains the
      forbidden letter even though the paraphrase does not.

    On the committed excerpts this drops roughly 90% of ``adv_no_letter_x``
    and ~97% of ``adv_no_letters_xy`` samples, so it is opt-in only. Use it
    when you specifically need strictly lipogrammatic text; do not use it to
    reproduce the published Track 2 numbers.
    """
    lowered = text.lower()
    return not any(letter.lower() in lowered for letter in letters if letter)


def _forbidden_letters(adv: Dict[str, Any], condition: str) -> List[str]:
    if condition == "adv_no_letter_x":
        letter = adv.get("adv_letter_x")
        return [letter] if isinstance(letter, str) else []
    if condition == "adv_no_letters_xy":
        letters = adv.get("adv_letters_xy")
        if isinstance(letters, (list, tuple)):
            return [l for l in letters if isinstance(l, str)]
        return []
    return []


def human_samples(rows: Iterable[Row]) -> List[Sample]:
    """One sample per entry of ``human_answers``, labelled 0."""
    out: List[Sample] = []
    for row in rows:
        qi = row.get("question_index", -1)
        for answer in row.get("human_answers") or []:
            if _is_usable(answer):
                out.append(Sample(text=answer, label=HUMAN, question_index=qi))
    return out


def standard_samples(
    rows: Iterable[Row],
    models: Sequence[str] = MODELS,
    temperatures: Sequence[str] = TEMPERATURES,
) -> List[Sample]:
    """Track 1 AI samples: clean model output, labelled 1."""
    out: List[Sample] = []
    for row in rows:
        qi = row.get("question_index", -1)
        responses = row.get("model_responses") or {}
        for model in models:
            per_model = responses.get(model) or {}
            for temp in temperatures:
                text = per_model.get(temp)
                if _is_usable(text):
                    out.append(
                        Sample(
                            text=text,
                            label=AI,
                            question_index=qi,
                            model=model,
                            variant=temp,
                        )
                    )
    return out


def adversarial_samples(
    rows: Iterable[Row],
    condition: str,
    models: Sequence[str] = MODELS,
    *,
    compliant_only: bool = False,
) -> List[Sample]:
    """Track 2 AI samples for one adversarial ``condition``, labelled 1.

    Defaults to keeping every non-empty rewrite, which is what the benchmark
    evaluates: the data is released as-is so detector numbers reflect
    realistic adversarial conditions rather than a curated subset.

    ``compliant_only=True`` additionally drops rewrites that still contain a
    forbidden letter. That is a much stricter filter than the published
    protocol uses -- see :func:`is_compliant`. Every returned sample carries a
    ``compliant`` flag either way, so you can partition after the fact instead
    of filtering here.
    """
    if condition not in ADV_CONDITIONS:
        raise ValueError(
            f"unknown condition {condition!r}; expected one of "
            f"{', '.join(ADV_CONDITIONS)}"
        )

    out: List[Sample] = []
    for row in rows:
        qi = row.get("question_index", -1)
        responses = row.get("adv_responses") or {}
        for model in models:
            adv = responses.get(model) or {}
            text = adv.get(condition)
            if not _is_usable(text):
                continue
            letters = _forbidden_letters(adv, condition)
            compliant = is_compliant(text, letters) if letters else True
            if compliant_only and not compliant:
                continue
            out.append(
                Sample(
                    text=text,
                    label=AI,
                    question_index=qi,
                    model=model,
                    variant=condition,
                    compliant=compliant,
                )
            )
    return out


def build_samples(
    rows: Iterable[Row],
    track: str = "standard",
    *,
    condition: Optional[str] = None,
    models: Sequence[str] = MODELS,
    temperatures: Sequence[str] = TEMPERATURES,
    compliant_only: bool = False,
) -> tuple[List[Sample], List[Sample]]:
    """Return ``(human_samples, ai_samples)`` for one evaluation track.

    ``track="standard"`` draws AI samples from ``model_responses``;
    ``track="adversarial"`` draws them from ``adv_responses[...][condition]``
    and requires ``condition``.
    """
    rows = list(rows)
    humans = human_samples(rows)

    if track == "standard":
        ai = standard_samples(rows, models=models, temperatures=temperatures)
    elif track == "adversarial":
        if condition is None:
            raise ValueError("track='adversarial' requires a condition")
        ai = adversarial_samples(
            rows, condition, models=models, compliant_only=compliant_only
        )
    else:
        raise ValueError(
            f"unknown track {track!r}; expected 'standard' or 'adversarial'"
        )

    return humans, ai
