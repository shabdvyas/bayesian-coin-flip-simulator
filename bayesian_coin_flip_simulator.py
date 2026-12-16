"""Bayesian coin-bias estimation with a Beta prior."""
import math
import random

class CoinBelief:
    """Beta(alpha, beta) belief about P(heads)."""
    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha, self.beta = alpha, beta
        self.heads = self.tails = 0

    def update(self, flip):
        if flip == "H":
            self.alpha += 1; self.heads += 1
        elif flip == "T":
            self.beta += 1; self.tails += 1
        else:
            raise ValueError("flip must be 'H' or 'T'")

    def update_many(self, flips):
        for flip in flips:
            self.update(flip)

    @property
    def mean(self):
        return self.alpha / (self.alpha + self.beta)

    @property
    def mode(self):
        if self.alpha > 1 and self.beta > 1:
            return (self.alpha - 1) / (self.alpha + self.beta - 2)
        return self.mean

    @property
    def variance(self):
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def std(self):
        return math.sqrt(self.variance)

    def credible_interval(self, z=1.96):
        low = max(0.0, self.mean - z * self.std)
        high = min(1.0, self.mean + z * self.std)
        return low, high

    def prob_biased_towards_heads(self):
        """Normal approximation of P(theta > 0.5)."""
        if self.std == 0:
            return 1.0 if self.mean > 0.5 else 0.0
        z = (self.mean - 0.5) / self.std
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    def summary(self):
        low, high = self.credible_interval()
        return (f"H={self.heads} T={self.tails} | mean={self.mean:.3f} "
                f"mode={self.mode:.3f} std={self.std:.3f} "
                f"95% CI=({low:.3f}, {high:.3f}) "
                f"P(biased to heads)={self.prob_biased_towards_heads():.1%}")

def simulate(true_bias=0.7, flips=200, seed=3, checkpoints=(10, 50, 100, 200)):
    rng = random.Random(seed)
    belief = CoinBelief()
    print(f"True bias: {true_bias} (prior: uniform Beta(1,1))")
    for i in range(1, flips + 1):
        belief.update("H" if rng.random() < true_bias else "T")
        if i in checkpoints:
            print(f"After {i:3} flips: {belief.summary()}")
    return belief

def demo():
    simulate()
    print()
    fair = CoinBelief()
    fair.update_many("HT" * 25)
    print("Perfectly fair sequence:", fair.summary())
    strong_prior = CoinBelief(alpha=20, beta=20)
    strong_prior.update_many("H" * 9 + "T")
    print("Strong fair prior + 9H/1T:", strong_prior.summary())
    print("Same data, weak prior:  ", end="")
    weak = CoinBelief(); weak.update_many("H" * 9 + "T")
    print(weak.summary())

if __name__ == "__main__":
    demo()
