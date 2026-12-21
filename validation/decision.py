"""Familywise sign intervals for paired pool-level BER differences. Integer errors avoid false ties."""
from itertools import combinations
from math import comb
from statistics import mean, median, variance

METHODS = ("W1", "W2", "S1", "dom_cy|dom|consts x2.0", "SAMbin", "A1", "Walsh")
PAIRS = comb(len(METHODS), 2)
N_POOLS, SIZE = 24, 512
DENOMINATOR = 32 * 5 * 5


def interval_rank(n):
    """Largest one-indexed lower order statistic at two-sided 0.05 / 21."""
    return max([0] + [j for j in range(1, n // 2 + 1)
                      if 2 * 20 * PAIRS * sum(comb(n, k) for k in range(j)) <= 2**n])


def precision(n, size):
    j = interval_rank(n)
    required = n - j + 1
    def power(p):
        return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(required, n+1))
    return {"pools": n, "size": size, "images": n * size, "lower_order": j or None,
            "strict_wins_required": required if j else None,
            "pair_detection_if_win_probability_0.8": power(.8),
            "pair_detection_if_win_probability_0.9": power(.9)}


def decide(errors):
    """Rows are disjoint pools. Lower loss is better. Preserve all comparisons."""
    if len(errors) != N_POOLS or any(set(row) != set(METHODS) for row in errors):
        raise ValueError("Incomplete design")
    if any(type(v) is not int or not 0 <= v <= DENOMINATOR for row in errors for v in row.values()):
        raise ValueError("Expected integer errors per 800 requested bits")
    rank = interval_rank(N_POOLS)
    comparisons, defeated, summary = [], set(), {}
    for a in METHODS:
        x = [r[a] / DENOMINATOR for r in errors]
        summary[a] = {"mean_ber": mean(x), "median_ber": median(x), "pool_variance": variance(x)}
    for a, b in combinations(METHODS, 2):
        d = sorted((row[a] - row[b]) / DENOMINATOR for row in errors)
        lo, hi = (d[rank-1], d[-rank]) if rank else (-1., 1.)
        better = a if hi < 0 else b if lo > 0 else None
        if better:
            defeated.add(b if better == a else a)
        comparisons.append({"left": a, "right": b, "mean_left_minus_right": mean(d),
                            "median_left_minus_right": median(d), "simultaneous_interval": [lo, hi],
                            "wins_ties_losses": [sum(x < 0 for x in d), d.count(0), sum(x > 0 for x in d)],
                            "superior": better})
    leaders = [a for a in METHODS if sum(p["superior"] == a for p in comparisons) == len(METHODS)-1]
    return {"recommendation": leaders[0] if leaders else "Inconclusive",
            "practical_equivalence": "Unknown", "not_defeated": sorted(set(METHODS) - defeated),
            "summary": summary, "paired": comparisons}


if __name__ == "__main__":
    import json
    print(json.dumps([precision(*pair) for pair in [(4, 3289), (6, 2000), (12, 1000), (18, 700),
                                                    (N_POOLS, SIZE), (30, 400)]], indent=2))
