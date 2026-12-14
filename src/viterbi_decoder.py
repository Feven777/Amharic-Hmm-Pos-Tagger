"""From-scratch first-order HMM Viterbi decoder in log space.

NumPy is used only for the dynamic-programming arrays and argmax operations;
all HMM probabilities and the Viterbi recurrence are implemented here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.hmm.train_hmm import HMMModel


@dataclass
class ViterbiTrace:
    """Full trace retained for the required hand-worked example."""
    words: List[str]
    tags: List[str]
    best_path: List[str]
    best_score: float
    viterbi_table: List[List[Tuple[str, float]]]
    backpointer_table: List[List[Tuple[str, str | None]]]


class ViterbiDecoder:
    """Decode a word sequence with a first-order HMM using log probabilities."""

    def __init__(self, model: HMMModel):
        self.model = model
        self.tags = list(model.tags)
        if not self.tags:
            raise ValueError("The HMM model has an empty tag inventory.")
        self._tag_to_index = {tag: index for index, tag in enumerate(self.tags)}
        self.vocabulary = set(model.vocabulary)
        self.unk_token = "<UNK>"

        self.log_pi = {tag: math.log(prob) for tag, prob in model.pi.items()}
        self.log_transition = {
            previous: {
                current: math.log(prob)
                for current, prob in transitions.items()
            }
            for previous, transitions in model.transition.items()
        }
        # Matrix row = previous tag, column = current tag.
        self._log_transition_matrix = np.asarray(
            [
                [self.log_transition[previous][current] for current in self.tags]
                for previous in self.tags
            ],
            dtype=np.float64,
        )
        self._log_pi_vector = np.asarray(
            [self.log_pi[tag] for tag in self.tags], dtype=np.float64
        )

    def _map_word_to_vocabulary(self, word: str) -> str:
        return word if word in self.vocabulary else self.unk_token

    def map_words(self, words: List[str]) -> Tuple[List[str], List[bool]]:
        mapped = [self._map_word_to_vocabulary(word) for word in words]
        unknown_flags = [word not in self.vocabulary for word in words]
        return mapped, unknown_flags

    def _emission_log_vector(self, mapped_word: str) -> np.ndarray:
        return np.asarray(
            [self.model.emission_log_probability(tag, mapped_word) for tag in self.tags],
            dtype=np.float64,
        )

    def decode(self, words: List[str], trace: bool = False) -> List[str] | ViterbiTrace:
        """Return the maximum-joint-probability tag sequence.

        Time complexity is O(n * |T|^2); DP and backpointer memory are
        O(n * |T|). NumPy vectorizes each transition step without using an HMM
        or POS-tagging library.
        """
        if not words:
            if not trace:
                return []
            return ViterbiTrace([], self.tags, [], -math.inf, [], [])

        mapped_words, _ = self.map_words(words)
        n_steps = len(mapped_words)
        n_tags = len(self.tags)

        # V[i, t] stores the best log score for a path ending in tag t at i.
        viterbi = np.full((n_steps, n_tags), -np.inf, dtype=np.float64)
        backpointers = np.zeros((n_steps, n_tags), dtype=np.int32)

        # Initialization: log(pi[t]) + log(B[t, w_1]).
        viterbi[0] = self._log_pi_vector + self._emission_log_vector(mapped_words[0])

        trace_viterbi: list[list[tuple[str, float]]] = []
        trace_backpointers: list[list[tuple[str, str | None]]] = []
        if trace:
            trace_viterbi.append(
                [(tag, float(viterbi[0, i])) for i, tag in enumerate(self.tags)]
            )
            trace_backpointers.append([(tag, None) for tag in self.tags])

        # Recursion: max over previous states, then add current emission.
        tag_indices = np.arange(n_tags)
        for position in range(1, n_steps):
            transition_scores = viterbi[position - 1, :, np.newaxis] + self._log_transition_matrix
            best_previous = np.argmax(transition_scores, axis=0)
            best_transition_scores = transition_scores[best_previous, tag_indices]
            emission_scores = self._emission_log_vector(mapped_words[position])
            viterbi[position] = best_transition_scores + emission_scores
            backpointers[position] = best_previous

            if trace:
                trace_viterbi.append(
                    [(tag, float(viterbi[position, i])) for i, tag in enumerate(self.tags)]
                )
                trace_backpointers.append(
                    [
                        (tag, self.tags[int(backpointers[position, i])])
                        for i, tag in enumerate(self.tags)
                    ]
                )

        # Termination and backtracking.
        final_index = int(np.argmax(viterbi[-1]))
        best_score = float(viterbi[-1, final_index])
        best_indices = [0] * n_steps
        best_indices[-1] = final_index
        for position in range(n_steps - 1, 0, -1):
            best_indices[position - 1] = int(
                backpointers[position, best_indices[position]]
            )
        best_tags = [self.tags[index] for index in best_indices]

        if trace:
            return ViterbiTrace(
                words=list(words),
                tags=self.tags,
                best_path=best_tags,
                best_score=best_score,
                viterbi_table=trace_viterbi,
                backpointer_table=trace_backpointers,
            )
        return best_tags

    def decode_with_scores(self, words: List[str]) -> Tuple[List[str], float]:
        if not words:
            return [], -math.inf
        result = self.decode(words, trace=True)
        assert isinstance(result, ViterbiTrace)
        return result.best_path, result.best_score


def demonstrate_underflow_problem(
    decoder: ViterbiDecoder, long_sentence: List[str]
) -> dict:
    """Compare raw probability and log score for the actual Viterbi-best path."""
    if len(long_sentence) < 10:
        raise ValueError("Demonstration requires a sentence with at least 10 words.")

    mapped_words, _ = decoder.map_words(long_sentence)
    best_tags, best_log_score = decoder.decode_with_scores(long_sentence)

    raw_probability = decoder.model.pi[best_tags[0]] * decoder.model.emission_probability(
        best_tags[0], mapped_words[0]
    )
    raw_probabilities = [raw_probability]

    for index in range(1, len(mapped_words)):
        previous_tag = best_tags[index - 1]
        current_tag = best_tags[index]
        raw_probability *= (
            decoder.model.transition[previous_tag][current_tag]
            * decoder.model.emission_probability(current_tag, mapped_words[index])
        )
        raw_probabilities.append(raw_probability)

    log_probabilities = []
    running_log_probability = decoder.log_pi[best_tags[0]] + decoder.model.emission_log_probability(
        best_tags[0], mapped_words[0]
    )
    log_probabilities.append(running_log_probability)
    for index in range(1, len(mapped_words)):
        previous_tag = best_tags[index - 1]
        current_tag = best_tags[index]
        running_log_probability += (
            decoder.log_transition[previous_tag][current_tag]
            + decoder.model.emission_log_probability(current_tag, mapped_words[index])
        )
        log_probabilities.append(running_log_probability)

    underflow_position = next(
        (index for index, probability in enumerate(raw_probabilities) if probability == 0.0),
        None,
    )
    return {
        "sentence_length": len(long_sentence),
        "best_tags": best_tags,
        "raw_probabilities": raw_probabilities,
        "standard_probabilities": raw_probabilities,
        "log_probabilities": log_probabilities,
        "underflow_position": underflow_position,
        "final_raw_probability": raw_probabilities[-1],
        "final_standard_prob": raw_probabilities[-1],
        "final_log_probability": best_log_score,
        "final_log_prob": best_log_score,
        "underflow_occurred": raw_probabilities[-1] == 0.0,
        "message": (
            f"Raw Viterbi-path probability={raw_probabilities[-1]:.2e}; "
            f"log score={best_log_score:.6f}; "
            f"raw underflow={'yes' if raw_probabilities[-1] == 0.0 else 'no'}."
        ),
    }
