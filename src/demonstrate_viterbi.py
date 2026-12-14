"""Comprehensive demonstration of the Viterbi decoder.

This script shows the decoder in action with various test cases including
basic decoding, unknown word handling, log probability benefits, and
numerical underflow comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.hmm.train_hmm import load_model
from src.preprocessing import load_tsv_sentences
from src.viterbi_decoder import ViterbiDecoder, demonstrate_underflow_problem
from src.viterbi_worked_example import generate_worked_example_report


def print_section(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 70)
    print(title.center(70))
    print("=" * 70 + "\n")


def demonstrate_basic_decoding(decoder: ViterbiDecoder) -> None:
    """Demonstrate basic Viterbi decoding on simple sentences."""
    print_section("1. BASIC VITERBI DECODING")
    
    test_sentences = [
        ["ሀገር", "ውስጥ"],
        ["እኔ", "በትምህርት", "ቤት"],
        ["ተማሪዎች", "መጽሐፍ", "ያነባሉ", "።"]
    ]
    
    for i, words in enumerate(test_sentences, 1):
        tags, score = decoder.decode_with_scores(words)
        print(f"Example {i}:")
        print(f"  Words: {' '.join(words)}")
        print(f"  Tags:  {' '.join(tags)}")
        print(f"  Log probability: {score:.6f}")
        print()


def demonstrate_oov_handling(decoder: ViterbiDecoder) -> None:
    """Show how the decoder handles unknown words."""
    print_section("2. OUT-OF-VOCABULARY WORD HANDLING")
    
    print("The decoder maps unknown words to <UNK> token.\n")
    
    # Test with various combinations of known and unknown words
    test_cases = [
        (["ሀገር", "ውስጥ"], "All known words"),
        (["UNKNOWN_WORD_123", "ውስጥ"], "First word unknown"),
        (["ሀገር", "FAKE_WORD_XYZ"], "Second word unknown"),
        (["XXX", "YYY", "ZZZ"], "All unknown words")
    ]
    
    for words, description in test_cases:
        tags = decoder.decode(words)
        mapped = [decoder._map_word_to_vocabulary(w) for w in words]
        print(f"{description}:")
        print(f"  Original: {' '.join(words)}")
        print(f"  Mapped:   {' '.join(mapped)}")
        print(f"  Tags:     {' '.join(tags)}")
        print()


def demonstrate_log_probabilities(decoder: ViterbiDecoder) -> None:
    """Show why we use log probabilities instead of standard multiplication."""
    print_section("3. LOG PROBABILITIES VS STANDARD PROBABILITIES")
    
    # Show probability comparison for a simple case
    model = decoder.model
    example_tag = model.tags[0]
    example_word = model.vocabulary[0] if model.vocabulary else "<UNK>"
    
    standard_prob = model.pi[example_tag] * model.emission_probability(example_tag, example_word)
    log_prob = decoder.log_pi[example_tag] + model.emission_log_probability(example_tag, example_word)
    
    print(f"Example: Initial probability for tag '{example_tag}' and word '{example_word}'")
    print(f"\nStandard probability (multiply):")
    print(f"  P(tag) × P(word|tag) = {model.pi[example_tag]:.6f} × {model.emission_probability(example_tag, example_word):.6f}")
    print(f"  = {standard_prob:.10f}")
    print(f"\nLog probability (add):")
    print(f"  log(P(tag)) + log(P(word|tag)) = {decoder.log_pi[example_tag]:.6f} + {model.emission_log_probability(example_tag, example_word):.6f}")
    print(f"  = {log_prob:.6f}")
    print(f"\nNote: log_prob = log(standard_prob) = log({standard_prob:.10f}) = {log_prob:.6f} ✓")


def demonstrate_underflow(decoder: ViterbiDecoder, test_sentences: List[List[str]]) -> None:
    """Show how standard probabilities fail on long sentences."""
    print_section("4. NUMERICAL UNDERFLOW DEMONSTRATION")
    
    # Try to find a long sentence from test data
    long_sentence = None
    for words, _ in test_sentences:
        if len(words) >= 15:
            long_sentence = words
            break
    
    if long_sentence is None:
        # Create artificial example if needed
        print("No 15+ word sentence found in test data. Creating artificial example...")
        base_words = ["እኔ", "በትምህርት", "ቤት", "ውስጥ", "ተማሪዎች"]
        long_sentence = base_words * 3
    
    print(f"Testing on sentence with {len(long_sentence)} words:")
    print(f"Words: {' '.join(long_sentence[:5])} ... {' '.join(long_sentence[-3:])}")
    print()
    
    result = demonstrate_underflow_problem(decoder, long_sentence)
    
    print("RESULTS:")
    print(f"  Sentence length: {result['sentence_length']} words")
    print(f"\n  Standard probability: {result['final_standard_prob']:.2e}")
    print(f"  Log probability: {result['final_log_prob']:.6f}")
    print(f"\n  Underflow occurred: {result['underflow_occurred']}")
    
    if result['underflow_position'] is not None:
        print(f"  Underflow at word: {result['underflow_position']}")
    
    print(f"\n  {result['message']}")
    
    # Show how probabilities progress
    print("\n  Standard probability progression (first 5 steps):")
    for i, prob in enumerate(result['standard_probabilities'][:5]):
        print(f"    Step {i}: {prob:.2e}")
    
    print("\n  Log probability progression (first 5 steps):")
    for i, log_prob in enumerate(result['log_probabilities'][:5]):
        print(f"    Step {i}: {log_prob:.6f}")
    
    print("\n  Standard probability progression (last 3 steps):")
    for i in range(max(0, len(result['standard_probabilities']) - 3), len(result['standard_probabilities'])):
        prob = result['standard_probabilities'][i]
        print(f"    Step {i}: {prob:.2e}")
    
    print("\n  Log probability progression (last 3 steps):")
    for i in range(max(0, len(result['log_probabilities']) - 3), len(result['log_probabilities'])):
        log_prob = result['log_probabilities'][i]
        print(f"    Step {i}: {log_prob:.6f}")
    
    print("\n  CONCLUSION:")
    print("  Standard probabilities underflow to 0 on long sequences,")
    print("  while log probabilities remain stable!")


def demonstrate_viterbi_phases(decoder: ViterbiDecoder) -> None:
    """Walk through the five steps of the Viterbi algorithm."""
    print_section("5. VITERBI ALGORITHM FIVE PHASES")
    
    words = ["ሀገር", "ውስጥ"]
    print(f"Input sentence: {' '.join(words)}\n")
    
    trace = decoder.decode(words, trace=True)
    
    print("PHASE 1: INITIALIZATION")
    print("  Compute initial probabilities at time 0")
    print(f"  viterbi[0][tag] = log(π[tag]) + log(P('{words[0]}' | tag))")
    print("\n  Results:")
    for tag, score in trace.viterbi_table[0]:
        print(f"    {tag}: {score:.6f}")
    
    print("\nPHASES 2 & 3: RECURSION AND BACKPOINTERS")
    for t in range(1, len(words)):
        print(f"\n  Time {t}, word: '{words[t]}'")
        print(f"  For each tag, find best previous tag:")
        print(f"    viterbi[{t}][curr] = max over prev of [")
        print(f"      viterbi[{t-1}][prev] + log(A[prev][curr]) + log(P('{words[t]}' | curr))")
        print(f"    ]")
        print("\n  Results:")
        for tag, score in trace.viterbi_table[t]:
            # Find its backpointer
            prev_tag = None
            for t_tag, t_prev in trace.backpointer_table[t]:
                if t_tag == tag:
                    prev_tag = t_prev
                    break
            print(f"    {tag}: {score:.6f} (from {prev_tag})")
    
    print("\nPHASE 4: TERMINATION")
    print("  Find tag with maximum probability at final time step")
    final_scores = {tag: score for tag, score in trace.viterbi_table[-1]}
    best_tag = max(final_scores, key=final_scores.get)
    print(f"  Best final tag: {best_tag} with score {final_scores[best_tag]:.6f}")
    
    print("\nPHASE 5: BACKTRACKING")
    print("  Follow backpointers to reconstruct path:")
    for t in range(len(words) - 1, -1, -1):
        explanation = "Start here" if t == len(words) - 1 else f"← from {trace.best_path[t+1]}"
        print(f"    t={t}: {trace.best_path[t]:6s} {explanation}")
    
    print(f"\n  Final tag sequence: {' '.join(trace.best_path)}")
    print(f"  Total log probability: {trace.best_score:.6f}")


def generate_worked_example(model_path: Path, output_dir: Path) -> None:
    """Generate detailed worked example for a short sentence."""
    print_section("6. GENERATING WORKED EXAMPLE")
    
    example_words = ["ሀገር", "ውስጥ", "ተማሪዎች"]
    
    print(f"Generating example for: {' '.join(example_words)}")
    print(f"Output: {output_dir}\n")
    
    generate_worked_example_report(model_path, example_words, output_dir)
    
    print("\nWorked example includes:")
    print("  ✓ Complete probability tables for all phases")
    print("  ✓ Step-by-step computation traces")
    print("  ✓ Initialization with π and emission probabilities")
    print("  ✓ Recursion with transition probabilities")
    print("  ✓ Backpointer tracking")
    print("  ✓ Termination and backtracking")
    print("  ✓ Both JSON and Markdown formats")


def test_on_dataset(decoder: ViterbiDecoder, test_path: Path, n_examples: int = 5) -> None:
    """Test on actual dataset sentences."""
    print_section("7. TESTING ON DATASET")
    
    if not test_path.exists():
        print(f"Test dataset not found at {test_path}")
        print("Skipping dataset testing.")
        return
    
    print(f"Loading test sentences from: {test_path}")
    test_sentences = load_tsv_sentences(test_path)
    print(f"Loaded {len(test_sentences)} test sentences")
    print(f"\nShowing first {n_examples} examples:\n")
    
    for i, (words, gold_tags) in enumerate(test_sentences[:n_examples], 1):
        predicted_tags, score = decoder.decode_with_scores(words)
        
        # Calculate accuracy for this sentence
        correct = sum(1 for pred, gold in zip(predicted_tags, gold_tags) if pred == gold)
        accuracy = correct / len(words) * 100
        
        print(f"Example {i}:")
        print(f"  Words:     {' '.join(words)}")
        print(f"  Gold tags: {' '.join(gold_tags)}")
        print(f"  Predicted: {' '.join(predicted_tags)}")
        print(f"  Accuracy:  {accuracy:.1f}% ({correct}/{len(words)} correct)")
        print(f"  Log prob:  {score:.6f}")
        print()


def main():
    """Run all demonstrations."""
    print("\n")
    print("*" * 70)
    print("VITERBI DECODER DEMONSTRATION".center(70))
    print("*" * 70)
    
    model_path = Path("models/hmm_model.json")
    if not model_path.exists():
        print(f"\nError: Model not found at {model_path}")
        print("Please run HMM training first:")
        print("  python -m src.hmm.train_hmm")
        return
    
    print(f"\nLoading HMM model from: {model_path}")
    model = load_model(model_path)
    decoder = ViterbiDecoder(model)
    
    print(f"Model loaded!")
    print(f"  Tags: {len(model.tags)}")
    print(f"  Vocabulary: {len(model.vocabulary):,}")
    print(f"  Smoothing: α={model.alpha}, k={model.rare_word_threshold}")
    
    demonstrate_basic_decoding(decoder)
    demonstrate_oov_handling(decoder)
    demonstrate_log_probabilities(decoder)
    demonstrate_viterbi_phases(decoder)
    
    test_path = Path("data/processed/test.tsv")
    if test_path.exists():
        test_sentences = load_tsv_sentences(test_path)
        demonstrate_underflow(decoder, test_sentences)
    else:
        print_section("4. NUMERICAL UNDERFLOW DEMONSTRATION")
        long_sentence = ["እኔ", "በትምህርት", "ቤት", "ውስጥ", "ተማሪዎች"] * 3
        result = demonstrate_underflow_problem(decoder, long_sentence)
        print(f"Sentence: {result['sentence_length']} words")
        print(f"Standard prob: {result['final_standard_prob']:.2e}")
        print(f"Log prob: {result['final_log_prob']:.6f}")
        print(f"{result['message']}")
    
    output_dir = Path("reports/viterbi")
    generate_worked_example(model_path, output_dir)
    
    if test_path.exists():
        test_on_dataset(decoder, test_path, n_examples=5)
    
    print_section("COMPLETE")
    print("Deliverables:")
    print("  ✓ Viterbi implementation (5 phases)")
    print("  ✓ Log probabilities (numerical stability)")
    print("  ✓ Unknown word handling")
    print("  ✓ Worked example")
    print("  ✓ Underflow demonstration")
    print(f"\nReports: {output_dir}")
    print("Tests: python -m tests.test_viterbi\n")


if __name__ == "__main__":
    main()
