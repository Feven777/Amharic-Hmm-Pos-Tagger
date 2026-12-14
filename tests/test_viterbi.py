"""Test suite for Viterbi decoder implementation."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from src.hmm.train_hmm import HMMModel, load_model
from src.viterbi_decoder import ViterbiDecoder, demonstrate_underflow_problem


class TestViterbiDecoder(unittest.TestCase):
    """Tests for Viterbi decoder functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Load trained model once for all tests."""
        model_path = Path("models/hmm_model.json")
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run training first."
            )
        cls.model = load_model(model_path)
        cls.decoder = ViterbiDecoder(cls.model)
    
    def test_decoder_initialization(self):
        """Test decoder initializes correctly."""
        self.assertEqual(self.decoder.tags, self.model.tags)
        self.assertEqual(len(self.decoder.vocabulary), len(self.model.vocabulary))
        self.assertIsNotNone(self.decoder.log_pi)
        self.assertIsNotNone(self.decoder.log_transition)
    
    def test_empty_sequence(self):
        """Test decoding empty sequence."""
        result = self.decoder.decode([])
        self.assertEqual(result, [])
    
    def test_single_word(self):
        """Test decoding single word."""
        if self.model.vocabulary:
            word = self.model.vocabulary[0]
            result = self.decoder.decode([word])
            self.assertEqual(len(result), 1)
            self.assertIn(result[0], self.model.tags)
    
    def test_output_length_matches_input(self):
        """Test output has same length as input."""
        test_sentences = [
            ["ሀገር", "ውስጥ"],
            ["እኔ", "በትምህርት", "ቤት"],
            ["ተማሪዎች", "መጽሐፍ", "ያነባሉ", "።"]
        ]
        
        for words in test_sentences:
            tags = self.decoder.decode(words)
            self.assertEqual(len(tags), len(words),
                           f"Tag count mismatch for {words}")
    
    def test_all_tags_are_valid(self):
        """Test all output tags are from model tagset."""
        words = ["ሀገር", "ውስጥ", "ተማሪዎች", "አሉ"]
        tags = self.decoder.decode(words)
        
        for tag in tags:
            self.assertIn(tag, self.model.tags,
                         f"Invalid tag {tag} not in model tagset")
    
    def test_oov_word_handling(self):
        """Test unknown words map to <UNK>."""
        oov_words = ["XYZABC123", "QWERTY999", "FOOBAR777"]
        tags = self.decoder.decode(oov_words)
        
        # Should not crash and should return valid tags
        self.assertEqual(len(tags), len(oov_words))
        for tag in tags:
            self.assertIn(tag, self.model.tags)
    
    def test_decode_with_scores(self):
        """Test decoding with probability scores."""
        words = ["ሀገር", "ውስጥ"]
        tags, score = self.decoder.decode_with_scores(words)
        
        self.assertEqual(len(tags), len(words))
        self.assertIsInstance(score, float)
        # Log probability should be negative (since log of prob < 1)
        self.assertLess(score, 0)
        self.assertTrue(math.isfinite(score))
    
    def test_trace_mode(self):
        """Test decoding with full trace."""
        words = ["ሀገር", "ውስጥ", "ተማሪዎች"]
        trace = self.decoder.decode(words, trace=True)
        
        self.assertEqual(trace.words, words)
        self.assertEqual(len(trace.best_path), len(words))
        self.assertEqual(len(trace.viterbi_table), len(words))
        self.assertEqual(len(trace.backpointer_table), len(words))
        
        # Check that each time step has entries for all tags
        for step in trace.viterbi_table:
            self.assertEqual(len(step), len(self.model.tags))
        
        for step in trace.backpointer_table:
            self.assertEqual(len(step), len(self.model.tags))
    
    def test_log_probabilities_are_negative(self):
        """Test that log probabilities are negative (since P < 1)."""
        words = ["ሀገር", "ውስጥ"]
        trace = self.decoder.decode(words, trace=True)
        
        # All viterbi scores should be negative
        for time_step in trace.viterbi_table:
            for tag, score in time_step:
                self.assertLess(score, 0,
                              f"Log probability should be negative, got {score}")
    
    def test_deterministic_decoding(self):
        """Test that decoding is deterministic."""
        words = ["ሀገር", "ውስጥ", "ተማሪዎች"]
        
        result1 = self.decoder.decode(words)
        result2 = self.decoder.decode(words)
        
        self.assertEqual(result1, result2,
                        "Decoding should be deterministic")
    
    def test_longer_sequence(self):
        """Test decoding longer sequence without underflow."""
        # Create a longer sentence (10+ words)
        words = ["እኔ", "በትምህርት", "ቤት", "ውስጥ", "ተማሪዎች",
                "መጽሐፍ", "ያነባሉ", "እና", "ጽሑፍ", "ይጽፋሉ"]
        
        tags, score = self.decoder.decode_with_scores(words)
        
        self.assertEqual(len(tags), len(words))
        self.assertTrue(math.isfinite(score),
                       "Log probability should not underflow to -inf")


class TestUnderflowDemonstration(unittest.TestCase):
    """Test underflow demonstration functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Load model for underflow tests."""
        model_path = Path("models/hmm_model.json")
        if model_path.exists():
            cls.model = load_model(model_path)
            cls.decoder = ViterbiDecoder(cls.model)
        else:
            cls.model = None
            cls.decoder = None
    
    def test_underflow_demonstration(self):
        """Test that underflow demonstration runs successfully."""
        if self.decoder is None:
            self.skipTest("No trained model available")
        
        # Create a long sentence (15+ words)
        base_sentence = [
            "እኔ", "በትምህርት", "ቤት", "ውስጥ", "ተማሪዎች",
            "መጽሐፍ", "ያነባሉ", "እና", "ጽሑፍ", "ይጽፋሉ",
            "በየቀኑ", "በጣም", "በደንብ", "እና", "በትጋት"
        ]
        long_sentence = base_sentence * 15  # 225 observations; deliberate numeric stress test.
        
        result = demonstrate_underflow_problem(self.decoder, long_sentence)
        
        # Check result structure
        self.assertIn('standard_probabilities', result)
        self.assertIn('log_probabilities', result)
        self.assertIn('underflow_occurred', result)
        self.assertIn('final_standard_prob', result)
        self.assertIn('final_log_prob', result)
        
        # Log probability should remain finite
        self.assertTrue(math.isfinite(result['final_log_prob']))
        
        # Standard probability should underflow
        # (may be 0 or very close to 0)
        self.assertLessEqual(result['final_standard_prob'], 1e-50)
    
    def test_underflow_requires_long_sentence(self):
        """Test that underflow demo requires at least 10 words."""
        if self.decoder is None:
            self.skipTest("No trained model available")
        
        short_sentence = ["እኔ", "በትምህርት", "ቤት"]
        
        with self.assertRaises(ValueError):
            demonstrate_underflow_problem(self.decoder, short_sentence)


class TestViterbiComponents(unittest.TestCase):
    """Test individual Viterbi algorithm components."""
    
    @classmethod
    def setUpClass(cls):
        """Load model for component tests."""
        model_path = Path("models/hmm_model.json")
        if model_path.exists():
            cls.model = load_model(model_path)
            cls.decoder = ViterbiDecoder(cls.model)
        else:
            cls.model = None
            cls.decoder = None
    
    def test_word_mapping_to_vocabulary(self):
        """Test OOV word mapping to <UNK>."""
        if self.decoder is None:
            self.skipTest("No trained model available")
        
        # Known word should map to itself
        if self.model.vocabulary:
            known_word = self.model.vocabulary[0]
            mapped = self.decoder._map_word_to_vocabulary(known_word)
            self.assertEqual(mapped, known_word)
        
        # Unknown word should map to <UNK>
        unknown_word = "NONEXISTENT_WORD_12345"
        mapped = self.decoder._map_word_to_vocabulary(unknown_word)
        self.assertEqual(mapped, "<UNK>")
    
    def test_log_probabilities_precomputed(self):
        """Test that log probabilities are precomputed correctly."""
        if self.decoder is None:
            self.skipTest("No trained model available")
        
        # Check log_pi
        for tag in self.model.tags:
            self.assertIn(tag, self.decoder.log_pi)
            expected = math.log(self.model.pi[tag])
            self.assertAlmostEqual(self.decoder.log_pi[tag], expected, places=10)
        
        # Check log_transition
        for prev_tag in self.model.tags:
            self.assertIn(prev_tag, self.decoder.log_transition)
            for curr_tag in self.model.tags:
                self.assertIn(curr_tag, self.decoder.log_transition[prev_tag])
                expected = math.log(self.model.transition[prev_tag][curr_tag])
                actual = self.decoder.log_transition[prev_tag][curr_tag]
                self.assertAlmostEqual(actual, expected, places=10)


def run_viterbi_tests():
    """Run all Viterbi tests and print results."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestViterbiDecoder))
    suite.addTests(loader.loadTestsFromTestCase(TestUnderflowDemonstration))
    suite.addTests(loader.loadTestsFromTestCase(TestViterbiComponents))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    success = run_viterbi_tests()
    sys.exit(0 if success else 1)
