from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.hmm.train_hmm import (
    UNK,
    build_model,
    load_model,
    map_to_training_vocabulary,
    save_model,
    transform_training_sentences,
)

SAMPLE = [
    (["ሰላም", "ነው", "።"], ["N", "V", "PUNC"]),
    (["ሰላም", "በጣም", "ጥሩ", "።"], ["N", "ADV", "ADJ", "PUNC"]),
    (["በጣም", "ጥሩ", "ነው", "።"], ["ADV", "ADJ", "V", "PUNC"]),
    (["አንድነጠላ", "።"], ["N", "PUNC"]),
]


def test_rare_words_mapped_and_vocab_excludes_unk():
    mapped, freqs, vocab = transform_training_sentences(SAMPLE, k=1)
    assert "<UNK>" in {w for words, _ in mapped for w in words}
    assert UNK not in vocab
    assert all(len(w) == len(t) for w, t in mapped)


def test_initial_probabilities_sum_to_one():
    model = build_model(SAMPLE, alpha=0.1, k=1)
    assert math.isclose(sum(model.pi.values()), 1.0, rel_tol=1e-12)


def test_transition_rows_sum_to_one():
    model = build_model(SAMPLE, alpha=0.1, k=1)
    for row in model.transition.values():
        assert math.isclose(sum(row.values()), 1.0, rel_tol=1e-12)


def test_emission_probabilities_sum_to_one_per_tag():
    model = build_model(SAMPLE, alpha=0.1, k=1)
    outcomes = [*model.vocabulary, UNK]
    for tag in model.tags:
        total = sum(model.emission_probability(tag, word) for word in outcomes)
        assert math.isclose(total, 1.0, rel_tol=1e-10, abs_tol=1e-10)


def test_unseen_emission_and_transition_are_positive():
    model = build_model(SAMPLE, alpha=0.01, k=1)
    assert model.emission_probability(model.tags[0], "not-in-vocab") > 0
    assert all(p > 0 for row in model.transition.values() for p in row.values())


def test_transition_counts_never_cross_sentences():
    model = build_model(SAMPLE, alpha=0.1, k=1)
    # No sentence-final PUNC -> sentence-initial N transition is introduced
    # except if that pair genuinely occurs inside a sentence.
    assert model.transition_counts["PUNC"].get("N", 0) == 0


def test_validation_oov_mapping():
    _, _, vocab = transform_training_sentences(SAMPLE, k=1)
    mapped = map_to_training_vocabulary([(["newword", "ሰላም"], ["N", "N"])], vocab)
    assert mapped[0][0][0] == UNK
    assert mapped[0][0][1] == "ሰላም"


def test_model_json_roundtrip(tmp_path: Path):
    model = build_model(SAMPLE, alpha=0.1, k=1)
    path = tmp_path / "model.json"
    save_model(model, path)
    loaded = load_model(path)
    assert loaded.tags == model.tags
    assert loaded.vocabulary == model.vocabulary
    assert loaded.pi == model.pi
    assert loaded.transition == model.transition
    assert math.isclose(
        loaded.emission_probability("N", "ሰላም"),
        model.emission_probability("N", "ሰላም"),
    )


def test_mismatched_word_tag_sequences_rejected():
    with pytest.raises(ValueError):
        build_model([(["word"], ["N", "V"])], alpha=0.1, k=1)
