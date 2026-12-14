"""Create detailed worked examples of Viterbi algorithm execution.

This module generates step-by-step traces showing all probability computations
for short sentences, useful for understanding and verifying the algorithm.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

from src.hmm.train_hmm import HMMModel, load_model
from src.viterbi_decoder import ViterbiDecoder


def create_worked_example(
    model: HMMModel, 
    words: List[str],
    output_path: str | Path
) -> dict:
    """Generate a complete step-by-step trace of Viterbi decoding.
    
    Args:
        model: Trained HMM model
        words: Short sentence (3-4 words) for the example
        output_path: Where to save the JSON output
        
    Returns:
        Dictionary with all computation steps and intermediate values
    """
    if len(words) < 3 or len(words) > 4:
        raise ValueError("Worked example requires exactly 3-4 words")
    
    decoder = ViterbiDecoder(model)
    
    # Handle out-of-vocabulary words
    mapped_words = [decoder._map_word_to_vocabulary(w) for w in words]
    
    # Get complete computation trace
    trace = decoder.decode(words, trace=True)
    
    # Build detailed walkthrough with all probabilities
    example = {
        "title": "Viterbi Algorithm Worked Example",
        "description": "Complete step-by-step trace of Viterbi decoding",
        "sentence": {
            "original_words": words,
            "mapped_words": mapped_words,
            "length": len(words)
        },
        "model_parameters": {
            "num_tags": len(model.tags),
            "tags": model.tags,
            "alpha": model.alpha,
            "k": model.rare_word_threshold
        },
        "best_result": {
            "predicted_tags": trace.best_path,
            "log_probability": trace.best_score,
            "probability": math.exp(trace.best_score) if trace.best_score > -100 else 0.0
        },
        "phase_1_initialization": {},
        "phase_2_3_recursion_and_backpointers": [],
        "phase_4_termination": {},
        "phase_5_backtracking": {}
    }
    
    # Step 1: Initialization
    word_0 = mapped_words[0]
    init_details = {
        "time_step": 0,
        "word": word_0,
        "computation": f"viterbi[0][tag] = log(π[tag]) + log(P('{word_0}' | tag))",
        "probabilities": {}
    }
    
    for tag in model.tags:
        log_pi = math.log(model.pi[tag])
        log_emission = model.emission_log_probability(tag, word_0)
        log_total = log_pi + log_emission
        
        init_details["probabilities"][tag] = {
            "pi": model.pi[tag],
            "log_pi": log_pi,
            "emission_prob": model.emission_probability(tag, word_0),
            "log_emission": log_emission,
            "viterbi_value": log_total,
            "formula": f"log({model.pi[tag]:.6f}) + log({model.emission_probability(tag, word_0):.6f}) = {log_total:.4f}"
        }
    
    example["phase_1_initialization"] = init_details
    
    # Steps 2-3: Recursion and backpointer tracking
    for t in range(1, len(mapped_words)):
        word_t = mapped_words[t]
        step_details = {
            "time_step": t,
            "word": word_t,
            "computation": f"viterbi[{t}][curr_tag] = max over prev_tag of [viterbi[{t-1}][prev_tag] + log(A[prev_tag][curr_tag]) + log(P('{word_t}' | curr_tag))]",
            "tag_computations": {}
        }
        
        for curr_tag in model.tags:
            log_emission = model.emission_log_probability(curr_tag, word_t)
            emission_prob = model.emission_probability(curr_tag, word_t)
            
            # Try each possible previous tag
            best_prev_tag = None
            best_log_prob = float('-inf')
            all_prev_computations = []
            
            for prev_tag in model.tags:
                prev_viterbi = None
                for tag, score in trace.viterbi_table[t-1]:
                    if tag == prev_tag:
                        prev_viterbi = score
                        break
                
                log_trans = decoder.log_transition[prev_tag][curr_tag]
                trans_prob = model.transition[prev_tag][curr_tag]
                log_total = prev_viterbi + log_trans + log_emission
                
                all_prev_computations.append({
                    "prev_tag": prev_tag,
                    "prev_viterbi": prev_viterbi,
                    "transition_prob": trans_prob,
                    "log_transition": log_trans,
                    "total_log_prob": log_total,
                    "formula": f"{prev_viterbi:.4f} + {log_trans:.4f} + {log_emission:.4f} = {log_total:.4f}"
                })
                
                if log_total > best_log_prob:
                    best_log_prob = log_total
                    best_prev_tag = prev_tag
            
            # Retrieve saved backpointer
            backpointer_tag = None
            for tag, prev in trace.backpointer_table[t]:
                if tag == curr_tag:
                    backpointer_tag = prev
                    break
            
            step_details["tag_computations"][curr_tag] = {
                "emission_prob": emission_prob,
                "log_emission": log_emission,
                "previous_tag_scores": all_prev_computations,
                "best_previous_tag": best_prev_tag,
                "backpointer": backpointer_tag,
                "max_viterbi_value": best_log_prob
            }
        
        example["phase_2_3_recursion_and_backpointers"].append(step_details)
    
    # Step 4: Find best final tag
    final_scores = {}
    for tag, score in trace.viterbi_table[-1]:
        final_scores[tag] = score
    
    best_final_tag = max(final_scores, key=final_scores.get)
    
    example["phase_4_termination"] = {
        "time_step": len(mapped_words) - 1,
        "word": mapped_words[-1],
        "final_scores": final_scores,
        "best_tag": best_final_tag,
        "best_score": final_scores[best_final_tag],
        "computation": f"best_tag = argmax(viterbi[{len(mapped_words)-1}][tag]) = {best_final_tag}"
    }
    
    # Step 5: Backtrack through saved pointers
    backtrack_steps = []
    for t in range(len(mapped_words) - 1, -1, -1):
        backtrack_steps.insert(0, {
            "time_step": t,
            "word": mapped_words[t],
            "predicted_tag": trace.best_path[t],
            "explanation": (
                f"Final tag at position {t}" if t == len(mapped_words) - 1
                else f"Follow backpointer from {trace.best_path[t+1]} at position {t+1}"
            )
        })
    
    example["phase_5_backtracking"] = {
        "steps": backtrack_steps,
        "final_sequence": trace.best_path
    }
    
    # Complete tables for reference
    example["complete_viterbi_table"] = {
        f"t={t}_{word}": {
            tag: score for tag, score in step
        }
        for t, (word, step) in enumerate(zip(mapped_words, trace.viterbi_table))
    }
    
    example["complete_backpointer_table"] = {
        f"t={t}_{word}": {
            tag: prev_tag for tag, prev_tag in step
        }
        for t, (word, step) in enumerate(zip(mapped_words, trace.backpointer_table))
    }
    
    # Save results to file
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open('w', encoding='utf-8') as f:
        json.dump(example, f, ensure_ascii=False, indent=2)
    
    return example


def format_worked_example_markdown(example: dict) -> str:
    """Convert worked example to human-readable Markdown format.
    
    Args:
        example: Dictionary from create_worked_example()
        
    Returns:
        Formatted Markdown string
    """
    md = []
    md.append("# Viterbi Algorithm Worked Example")
    md.append("\n## Problem Setup\n")
    md.append(f"**Sentence:** {' '.join(example['sentence']['original_words'])}")
    md.append(f"\n**Mapped words:** {' '.join(example['sentence']['mapped_words'])}")
    md.append(f"\n**Number of tags:** {example['model_parameters']['num_tags']}")
    md.append(f"\n**Tags:** {', '.join(example['model_parameters']['tags'])}")
    md.append(f"\n**Smoothing:** α = {example['model_parameters']['alpha']}, k = {example['model_parameters']['k']}")
    
    md.append("\n## Best Result\n")
    md.append(f"**Predicted tags:** {' '.join(example['best_result']['predicted_tags'])}")
    md.append(f"\n**Log probability:** {example['best_result']['log_probability']:.6f}")
    md.append(f"\n**Probability:** {example['best_result']['probability']:.2e}")
    
    # Initialization phase
    md.append("\n## Phase 1: Initialization\n")
    init = example['phase_1_initialization']
    md.append(f"**Time step:** {init['time_step']}")
    md.append(f"\n**Word:** {init['word']}")
    md.append(f"\n**Computation:** `{init['computation']}`\n")
    md.append("\n| Tag | π | log(π) | P(w|tag) | log(P(w|tag)) | Viterbi | Formula |")
    md.append("|-----|---|--------|----------|---------------|---------|---------|")
    
    for tag, probs in init['probabilities'].items():
        md.append(
            f"| {tag} | {probs['pi']:.6f} | {probs['log_pi']:.4f} | "
            f"{probs['emission_prob']:.6f} | {probs['log_emission']:.4f} | "
            f"{probs['viterbi_value']:.4f} | {probs['formula']} |"
        )
    
    # Recursion and backpointers phase
    md.append("\n## Phases 2 & 3: Recursion and Backpointers\n")
    for step in example['phase_2_3_recursion_and_backpointers']:
        md.append(f"\n### Time Step {step['time_step']}: {step['word']}\n")
        md.append(f"**Computation:** `{step['computation']}`\n")
        
        for curr_tag, details in step['tag_computations'].items():
            md.append(f"\n#### Current Tag: {curr_tag}")
            md.append(f"\n- **Emission P({step['word']}|{curr_tag}):** {details['emission_prob']:.6f}")
            md.append(f"- **Log emission:** {details['log_emission']:.4f}\n")
            md.append("\n**Previous tag scores:**\n")
            md.append("| Prev Tag | Prev Viterbi | P(curr|prev) | log(trans) | Total | Formula |")
            md.append("|----------|--------------|--------------|------------|-------|---------|")
            
            for prev_comp in details['previous_tag_scores']:
                md.append(
                    f"| {prev_comp['prev_tag']} | {prev_comp['prev_viterbi']:.4f} | "
                    f"{prev_comp['transition_prob']:.6f} | {prev_comp['log_transition']:.4f} | "
                    f"{prev_comp['total_log_prob']:.4f} | {prev_comp['formula']} |"
                )
            
            md.append(f"\n**Best previous tag:** {details['best_previous_tag']}")
            md.append(f"\n**Backpointer:** {details['backpointer']}")
            md.append(f"\n**Max Viterbi value:** {details['max_viterbi_value']:.4f}\n")
    
    # Termination phase
    md.append("\n## Phase 4: Termination\n")
    term = example['phase_4_termination']
    md.append(f"**Time step:** {term['time_step']}")
    md.append(f"\n**Word:** {term['word']}")
    md.append(f"\n**Computation:** `{term['computation']}`\n")
    md.append("\n| Tag | Final Score |")
    md.append("|-----|-------------|")
    for tag, score in term['final_scores'].items():
        marker = " ← BEST" if tag == term['best_tag'] else ""
        md.append(f"| {tag} | {score:.4f}{marker} |")
    
    # Backtracking phase
    md.append("\n## Phase 5: Backtracking\n")
    bt = example['phase_5_backtracking']
    md.append("\n| Time | Word | Tag | Explanation |")
    md.append("|------|------|-----|-------------|")
    for step in bt['steps']:
        md.append(
            f"| {step['time_step']} | {step['word']} | {step['predicted_tag']} | "
            f"{step['explanation']} |"
        )
    
    md.append(f"\n**Final tag sequence:** {' '.join(bt['final_sequence'])}")
    
    return '\n'.join(md)


def generate_worked_example_report(
    model_path: str | Path,
    example_words: List[str],
    output_dir: str | Path
) -> None:
    """Create worked example report with JSON and Markdown outputs.
    
    Args:
        model_path: Path to trained HMM model JSON
        example_words: 3-4 words for the example
        output_dir: Directory to save reports
    """
    model = load_model(model_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate JSON example
    json_path = output_path / "viterbi_worked_example.json"
    example = create_worked_example(model, example_words, json_path)
    print(f"✓ Saved worked example JSON: {json_path}")
    
    # Generate Markdown report
    markdown = format_worked_example_markdown(example)
    md_path = output_path / "viterbi_worked_example.md"
    md_path.write_text(markdown, encoding='utf-8')
    print(f"✓ Saved worked example Markdown: {md_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("VITERBI WORKED EXAMPLE SUMMARY")
    print("="*60)
    print(f"Sentence: {' '.join(example['sentence']['original_words'])}")
    print(f"Predicted: {' '.join(example['best_result']['predicted_tags'])}")
    print(f"Log probability: {example['best_result']['log_probability']:.6f}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate Viterbi algorithm worked example"
    )
    parser.add_argument(
        "--model",
        default="models/hmm_model.json",
        help="Path to trained HMM model"
    )
    parser.add_argument(
        "--words",
        nargs="+",
        required=True,
        help="3-4 words for the example sentence"
    )
    parser.add_argument(
        "--output",
        default="reports/viterbi",
        help="Output directory for reports"
    )
    
    args = parser.parse_args()
    
    if len(args.words) < 3 or len(args.words) > 4:
        print("Error: Please provide exactly 3-4 words")
        exit(1)
    
    generate_worked_example_report(args.model, args.words, args.output)
