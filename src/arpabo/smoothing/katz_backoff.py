"""Katz backoff and fixed-mass discounting."""

import math
import random
import sys
from typing import Any, Optional

from arpabo.smoothing.good_turing import GoodTuringSmoother
from arpabo.smoothing.utils import katz_discount_ratios


class KatzBackoffSmoother(GoodTuringSmoother):
    """Katz uses count-dependent discounts above a maximum-likelihood unigram base.

    An explicit discount_mass selects the simpler fixed-mass estimator.
    The auto mode tunes that estimator on held-out sentences.
    """

    def __init__(
        self,
        max_order: int,
        verbose: bool = False,
        discount_mass: Optional[float] = None,
        auto_optimize: bool = False,
        discount_step: float = 0.05,
    ):
        super().__init__(max_order, verbose)
        if discount_mass is not None and not 0 <= discount_mass < 1:
            raise ValueError("Discount mass must be in [0, 1)")
        self.discount_mass = discount_mass
        self.auto_optimize = auto_optimize
        self.discount_step = discount_step
        self.sentences: list[list[str]] = []

    def needs_backoff_weights(self) -> bool:
        return True

    def compute_probabilities(self, grams: list[Any], sum_1: int, probs: list[Any], alphas: list[Any]) -> None:
        if self.auto_optimize and self.max_order > 1 and len(self.sentences) >= 2:
            self.discount_mass = self._optimize_discount_mass()
        super().compute_probabilities(grams, sum_1, probs, alphas)

    def _compute_unigram_probabilities(self, grams_0: Any, sum_1: int, probs_0: Any) -> None:
        for word, count in grams_0.items():
            probs_0[word] = count / sum_1

    def _discount_ratios(self, gram_dict, order):
        if self.discount_mass is not None:
            return lambda count: 1.0 - self.discount_mass
        frequencies = self._compute_frequency_of_frequencies(gram_dict, order)
        return katz_discount_ratios(frequencies, cutoff=5)

    def _optimize_discount_mass(self) -> float:
        """Compare finalized models on the same seeded 20% sentence holdout."""
        from arpabo.lm import ArpaBoLM, _prediction_events

        sentences = self.sentences.copy()
        random.Random(42).shuffle(sentences)
        split = max(1, len(sentences) // 5)
        held_out = sentences[:split]
        training = ArpaBoLM(max_order=self.max_order, smoothing_method="fixed")
        for words in sentences[split:]:
            training._count_sentence(words)

        def likelihood(mass: float) -> float:
            candidate = ArpaBoLM(max_order=self.max_order, smoothing_method="fixed", discount_mass=mass)
            candidate.grams = training.grams
            candidate.compute()
            score = 0.0
            for sentence in held_out:
                words = sentence.copy()
                for i, word, _ in _prediction_events(words, candidate.probs[0]):
                    if word is None:
                        continue
                    prob, _ = candidate._get_ngram_probability(word, words, i)
                    if prob <= 0:
                        return -math.inf
                    score += math.log(prob)
            return score

        candidates = (round(i * self.discount_step, 12) for i in range(1, math.ceil(1 / self.discount_step)))
        best = max(candidates, key=likelihood)
        if self.verbose:
            print(f"Optimal discount mass: {best:.3f}", file=sys.stderr)
        return best
