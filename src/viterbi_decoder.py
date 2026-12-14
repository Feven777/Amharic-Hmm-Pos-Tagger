"""Viterbi algorithm for HMM-based POS tagging.

This module implements the Viterbi decoding algorithm for first-order Hidden Markov Models.
Log probabilities are used throughout to prevent numerical underflow on longer sequences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from src.hmm.train_hmm import HMMModel


@dataclass
class ViterbiTrace:
    """Stores complete Viterbi computation trace including intermediate values."""
    words: List[str]
    tags: List[str]
    best_path: List[str]
    best_score: float
    viterbi_table: List[List[Tuple[str, float]]]
    backpointer_table: List[List[Tuple[str, str]]]
    

class ViterbiDecoder:
    """Decodes word sequences to POS tags using the Viterbi algorithm.
    
    The algorithm finds the most likely tag sequence in five steps:
    1. Initialize probabilities for the first word
    2. Recursively compute best paths for each subsequent word
    3. Track which previous tag led to each optimal state
    4. Find the best final tag
    5. Backtrack through saved pointers to recover the full sequence
    
    Uses log probabilities to avoid underflow on long sentences.
    """
    
    def __init__(self, model: HMMModel):
        """Initialize the decoder with a trained HMM model.
        
        Args:
            model: Trained HMM with initial, transition, and emission probabilities
        """
        self.model = model
        self.tags = model.tags
        self.vocabulary = set(model.vocabulary)
        self.unk_token = "<UNK>"
        
        # Precompute log probabilities for better performance
        self.log_pi = {tag: math.log(prob) for tag, prob in model.pi.items()}
        self.log_transition = {
            prev: {curr: math.log(prob) for curr, prob in transitions.items()}
            for prev, transitions in model.transition.items()
        }
    
    def _map_word_to_vocabulary(self, word: str) -> str:
        """Return the word if known, otherwise map to <UNK> token."""
        return word if word in self.vocabulary else self.unk_token

    def map_words(self, words: List[str]) -> Tuple[List[str], List[bool]]:
    
            mapped_words = [
                self._map_word_to_vocabulary(word) for word in words
            ]

            unknown_flags = [
                word not in self.vocabulary for word in words
            ]

            return mapped_words, unknown_flags
    
    def decode(self, words: List[str], trace: bool = False) -> List[str] | ViterbiTrace:
        """Find the most likely POS tag sequence for the given words.
        
        Args:
            words: Sentence as a list of words
            trace: If True, return detailed computation trace instead of just tags
            
        Returns:
            List of POS tags, or ViterbiTrace with all intermediate values if trace=True
        """
        if not words:
            return [] if not trace else ViterbiTrace([], [], [], -math.inf, [], [])
        
        # Map unknown words to <UNK>
        mapped_words = [self._map_word_to_vocabulary(w) for w in words]
        n_steps = len(mapped_words)
        n_tags = len(self.tags)
        
        # Initialize dynamic programming tables
        # viterbi[t][tag_idx] = best log probability of reaching this tag at time t
        viterbi = [[float('-inf')] * n_tags for _ in range(n_steps)]
        
        # backpointer[t][tag_idx] = previous tag index that led to best path
        backpointer = [[0] * n_tags for _ in range(n_steps)]
        
        # Optional trace storage for detailed analysis
        viterbi_trace = [] if trace else None
        backpointer_trace = [] if trace else None
        
        # Step 1: Initialize first time step
        # Probability = P(tag) * P(first_word | tag)
        word_0 = mapped_words[0]
        init_step = []
        for i, tag in enumerate(self.tags):
            log_prob = (
                self.log_pi[tag] + 
                self.model.emission_log_probability(tag, word_0)
            )
            viterbi[0][i] = log_prob
            if trace:
                init_step.append((tag, log_prob))
        
        if trace:
            viterbi_trace.append(init_step)
            backpointer_trace.append([(tag, None) for tag in self.tags])
        
        # Steps 2-3: For each remaining word, find the best previous tag
        # that leads to each current tag
        for t in range(1, n_steps):
            word_t = mapped_words[t]
            recursion_step = []
            back_step = []
            
            for j, curr_tag in enumerate(self.tags):
                # Emission probability for current word
                log_emission = self.model.emission_log_probability(curr_tag, word_t)
                
                # Find which previous tag gives the best path
                max_log_prob = float('-inf')
                best_prev_idx = 0
                
                for i, prev_tag in enumerate(self.tags):
                    # Total probability = previous_path * transition * emission
                    # In log space: add instead of multiply
                    log_prob = (
                        viterbi[t-1][i] + 
                        self.log_transition[prev_tag][curr_tag] + 
                        log_emission
                    )
                    
                    if log_prob > max_log_prob:
                        max_log_prob = log_prob
                        best_prev_idx = i
                
                viterbi[t][j] = max_log_prob
                backpointer[t][j] = best_prev_idx
                
                if trace:
                    recursion_step.append((curr_tag, max_log_prob))
                    back_step.append((curr_tag, self.tags[best_prev_idx]))
            
            if trace:
                viterbi_trace.append(recursion_step)
                backpointer_trace.append(back_step)
        
        # Step 4: Find the best tag at the end of the sentence
        final_scores = viterbi[n_steps - 1]
        best_final_idx = max(range(n_tags), key=lambda i: final_scores[i])
        best_score = final_scores[best_final_idx]
        
        # Step 5: Follow backpointers to reconstruct the best path
        best_path = [0] * n_steps
        best_path[n_steps - 1] = best_final_idx
        
        for t in range(n_steps - 1, 0, -1):
            best_path[t - 1] = backpointer[t][best_path[t]]
        
        # Convert tag indices back to tag names
        best_tags = [self.tags[idx] for idx in best_path]
        
        if trace:
            return ViterbiTrace(
                words=words,
                tags=self.tags,
                best_path=best_tags,
                best_score=best_score,
                viterbi_table=viterbi_trace,
                backpointer_table=backpointer_trace
            )
        
        return best_tags
    
    def decode_with_scores(self, words: List[str]) -> Tuple[List[str], float]:
        """Decode words and return both the tag sequence and its log probability.
        
        Args:
            words: Sentence as a list of words
            
        Returns:
            Tuple of (best_tag_sequence, log_probability)
        """
        if not words:
            return [], float('-inf')
        
        trace = self.decode(words, trace=True)
        return trace.best_path, trace.best_score


def demonstrate_underflow_problem(decoder: ViterbiDecoder, long_sentence: List[str]) -> dict:
    """Show why standard probabilities fail on long sequences but log probabilities work.
    
    Computes the same path using both standard multiplication and log addition
    to demonstrate that standard probabilities underflow to zero while log
    probabilities remain numerically stable.
    
    Args:
        decoder: Viterbi decoder instance
        long_sentence: Sentence with at least 10 words
        
    Returns:
        Dictionary with comparison results showing underflow position
    """
    if len(long_sentence) < 10:
        raise ValueError("Demonstration requires a sentence with at least 10 words")
    
    model = decoder.model
    mapped_words = [decoder._map_word_to_vocabulary(w) for w in long_sentence]
    
    # Compute using standard probabilities (will underflow)
    standard_probs = []
    # Use first tag as example for simplicity
    first_word = mapped_words[0]
    example_tag = model.tags[0]
    
    standard_prob = model.pi[example_tag] * model.emission_probability(example_tag, first_word)
    standard_probs.append(standard_prob)
    
    # Keep multiplying for each word
    prev_tag = example_tag
    for i in range(1, len(mapped_words)):
        word = mapped_words[i]
        curr_tag = example_tag
        
        trans_prob = model.transition[prev_tag][curr_tag]
        emit_prob = model.emission_probability(curr_tag, word)
        standard_prob *= trans_prob * emit_prob
        standard_probs.append(standard_prob)
        
        prev_tag = curr_tag
    
    # Compute using log probabilities (stays stable)
    log_probs = []
    log_prob = (
        decoder.log_pi[example_tag] + 
        model.emission_log_probability(example_tag, first_word)
    )
    log_probs.append(log_prob)
    
    prev_tag = example_tag
    for i in range(1, len(mapped_words)):
        word = mapped_words[i]
        curr_tag = example_tag
        
        log_trans = decoder.log_transition[prev_tag][curr_tag]
        log_emit = model.emission_log_probability(curr_tag, word)
        log_prob += log_trans + log_emit
        log_probs.append(log_prob)
        
        prev_tag = curr_tag
    
    # Find where standard probability becomes zero or infinity
    underflow_position = None
    for i, prob in enumerate(standard_probs):
        if prob == 0.0 or not math.isfinite(prob):
            underflow_position = i
            break
    
    return {
        "sentence_length": len(long_sentence),
        "standard_probabilities": standard_probs,
        "log_probabilities": log_probs,
        "underflow_position": underflow_position,
        "final_standard_prob": standard_probs[-1],
        "final_log_prob": log_probs[-1],
        "underflow_occurred": standard_probs[-1] == 0.0 or not math.isfinite(standard_probs[-1]),
        "message": (
            f"Standard probability underflowed to {standard_probs[-1]:.2e} "
            f"while log probability remained stable at {log_probs[-1]:.4f}"
        )
    }
