"""Tests for ARPA format I/O"""

import tempfile
from io import StringIO

import pytest

from arpabo import ArpaBoLM


class TestArpaWrite:
    """Test ARPA format writing"""

    def test_write_file(self):
        lm = ArpaBoLM(verbose=False)
        lm.read_corpus(StringIO("the quick brown fox"))
        lm.compute()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".arpa", delete=False) as f:
            arpa_path = f.name

        success = lm.write_file(arpa_path)
        assert success

        # Verify file exists and has content
        with open(arpa_path) as f:
            content = f.read()
            assert "\\data\\" in content
            assert "\\1-grams:" in content
            assert "\\2-grams:" in content
            assert "\\end\\" in content

        import os

        os.unlink(arpa_path)

    def test_write_to_handle(self):
        lm = ArpaBoLM(verbose=False)
        lm.read_corpus(StringIO("hello world"))
        lm.compute()

        output = StringIO()
        lm.write(output)
        content = output.getvalue()

        assert "\\data\\" in content
        assert "\\1-grams:" in content
        assert "\\end\\" in content


class TestArpaRead:
    """Test ARPA format reading"""

    def test_read_write_roundtrip(self):
        # Create a model
        lm1 = ArpaBoLM(verbose=False)
        lm1.read_corpus(StringIO("the quick brown fox\nthe lazy dog"))
        lm1.compute()

        # Write it
        with tempfile.NamedTemporaryFile(mode="w", suffix=".arpa", delete=False) as f:
            arpa_path = f.name
        lm1.write_file(arpa_path)

        # Read it back
        lm2 = ArpaBoLM.from_arpa_file(arpa_path, verbose=False)

        # Verify same vocabulary
        assert len(lm2.probs[0]) == len(lm1.probs[0])
        assert set(lm2.probs[0].keys()) == set(lm1.probs[0].keys())

        # Verify same max order
        assert lm2.max_order == lm1.max_order

        import os

        os.unlink(arpa_path)

    def test_roundtrip_preserves_probs_and_backoffs(self, tmp_path):
        """A load->write cycle must reproduce every log-prob AND backoff weight."""
        from tests.arpa_eval import parse_arpa

        lm = ArpaBoLM(max_order=3, verbose=False)
        lm.read_corpus(StringIO("the cat sat on the mat\nthe dog sat\na cat ran\nthe mat\n"))
        lm.compute()

        first = tmp_path / "first.arpa"
        lm.write_file(str(first))

        # Load it back and write again.
        reloaded = ArpaBoLM.from_arpa_file(str(first), verbose=False)
        second = tmp_path / "second.arpa"
        reloaded.write_file(str(second))

        a = parse_arpa(str(first))
        b = parse_arpa(str(second))
        assert a.logprob.keys() == b.logprob.keys()
        for ngram, lp in a.logprob.items():
            assert b.logprob[ngram] == lp
        assert any(-99 < weight != 0 for weight in a.logbow.values())
        assert a.logbow.keys() == b.logbow.keys()
        for ctx, bow in a.logbow.items():
            assert b.logbow[ctx] == bow

    def test_numeric_vocabulary_tokens_not_corrupted(self, tmp_path):
        """Vocabulary tokens that look like numbers must survive load (finding C6)."""
        lm = ArpaBoLM(max_order=2, verbose=False)
        lm.read_corpus(StringIO("in 1998 we met\nwe met in 1998\nin 2001 again\n3 0.5 -1\n"))
        lm.compute()

        arpa = tmp_path / "m.arpa"
        lm.write_file(str(arpa))
        reloaded = ArpaBoLM.from_arpa_file(str(arpa), verbose=False)

        # The numeric tokens are real vocabulary, not backoff weights.
        assert {"3", "0.5", "-1", "1998"} <= reloaded.probs[0].keys()
        assert reloaded.probs[1]["3"]["0.5"] > 0
        assert reloaded.probs[1]["0.5"]["-1"] > 0
        assert "2001" in reloaded.probs[0]
        # The bigram (in, 1998) must survive as a bigram, not be swallowed.
        assert reloaded.probs[1]["in"]["1998"] > 0

    def test_loaded_model_has_no_training_counts(self, tmp_path):
        lm = ArpaBoLM()
        lm.read_corpus_line("hello world")
        lm.compute()
        path = tmp_path / "model.arpa"
        lm.write_file(str(path))
        loaded = ArpaBoLM.from_arpa_file(str(path))
        assert not loaded.grams
        assert loaded.sum_1 is None
        assert loaded.counts == lm.counts
        assert loaded.perplexity(StringIO("hello world"))["perplexity"] > 0
        for operation in (
            loaded.compute,
            lambda: loaded.compute_multiple_orders([1, 2]),
            lambda: loaded.read_corpus(StringIO("more text")),
            lambda: loaded.read_corpus_line("more text"),
            lambda: loaded.read_word_file(str(path)),
            loaded.prune_vocabulary,
            loaded.print_stats,
        ):
            with pytest.raises(ValueError, match="training counts"):
                operation()


class TestArpaFormat:
    """Test ARPA format compliance"""

    def test_required_sections(self):
        lm = ArpaBoLM(verbose=False)
        lm.read_corpus(StringIO("hello world"))
        lm.compute()

        output = StringIO()
        lm.write(output)
        content = output.getvalue()

        # Required ARPA sections
        assert "\\data\\" in content
        assert "\\1-grams:" in content
        assert "\\end\\" in content

    def test_ngram_counts(self):
        lm = ArpaBoLM(max_order=3, verbose=False)
        lm.read_corpus(StringIO("the quick brown fox"))
        lm.compute()

        output = StringIO()
        lm.write(output)
        content = output.getvalue()

        # Should declare ngram counts
        assert "ngram 1=" in content
        assert "ngram 2=" in content
        assert "ngram 3=" in content

    def test_log_probabilities_format(self):
        lm = ArpaBoLM(verbose=False)
        lm.read_corpus(StringIO("hello world"))
        lm.compute()

        output = StringIO()
        lm.write(output)
        content = output.getvalue()

        # Should have log probabilities (negative numbers)
        lines = content.split("\n")
        ngram_lines = [
            line
            for line in lines
            if line and not line.startswith("\\") and not line.startswith("Corpus") and not line.startswith("ngram")
        ]

        # At least some lines should have negative log probs
        has_negative = any("-" in line.split()[0] if line.split() else False for line in ngram_lines if line)
        assert has_negative


def test_loaded_mle_keeps_disabled_backoff(tmp_path):
    lm = ArpaBoLM(max_order=2, smoothing_method="mle")
    lm.read_corpus_line("a b")
    lm.compute()
    path = tmp_path / "mle.arpa"
    lm.write_file(str(path))
    loaded = ArpaBoLM.from_arpa_file(str(path))
    assert loaded.alphas[0]["a"] == 0.0
    assert loaded.perplexity(StringIO("a a"))["perplexity"] == float("inf")


def test_loaded_markerless_model_uses_unk_only_for_input_words(tmp_path):
    lm = ArpaBoLM.create_uniform(["a", "<unk>"], add_start=False)
    path = tmp_path / "uniform.arpa"
    lm.write_file(str(path))
    loaded = ArpaBoLM.from_arpa_file(str(path))
    result = loaded.perplexity(StringIO("a x"))
    assert result["num_words"] == 2
    assert result["num_oov"] == 1
    assert result["oov_rate"] == 0.5
