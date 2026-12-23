"""
Measure the market parameters Avellaneda-Stoikov needs:
  sigma - std of the mid change per agent decision (ticks)
  kappa - decay of fill rate with quote distance: rate(d) = A * exp(-kappa * d)

Run from the repo root:  python rl/measure_params.py
"""
import numpy as np

from mm_env import MarketMakingEnv, MIN_DIST, MAX_DIST, MOVE_SCALE, N_DECISIONS

SEEDS = range(200, 210)  # separate from evaluation seeds (100-149)


def action_for(dist):
    """Inverse of to_distances: the action that quotes `dist` ticks on both sides."""
    a = (dist - MIN_DIST) / (MAX_DIST - MIN_DIST) * 2 - 1
    return np.array([a, a], dtype=np.float32)


def run(env, dist, seed):
    """One episode quoting a fixed distance. Returns (mid changes, number of fills)."""
    obs, _ = env.reset(seed=seed)
    changes, done = [], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(action_for(dist))
        changes.append(obs[3] * MOVE_SCALE)
        done = terminated or truncated
    return changes, len(env.mm.fills)


def main():
    env = MarketMakingEnv()

    # sigma: from 2-tick episodes
    changes = [c for s in SEEDS for c in run(env, 2, s)[0]]
    sigma = np.std(changes)
    print(f"sigma = {sigma:.3f} ticks per decision  ({len(changes)} decisions)\n")

    # kappa: fill rate per side per decision at each distance
    print(" dist   fills/side/decision   ln(rate)")
    dists, rates = [], []
    for d in range(MIN_DIST, MAX_DIST + 1):
        fills = sum(run(env, d, s)[1] for s in SEEDS)
        rate = fills / (len(SEEDS) * N_DECISIONS * 2)
        print(f"  {d}     {rate:.4f}               {np.log(rate) if rate else float('-inf'):.2f}")
        if rate > 0:  # log(0) is -inf, can't fit it
            dists.append(d)
            rates.append(rate)

    slope, intercept = np.polyfit(dists, np.log(rates), 1)
    kappa = -slope
    print(f"\nfit: ln(rate) = {intercept:.2f} - {kappa:.3f} * dist  ->  kappa = {kappa:.3f}")
    print("fit check (measured vs fitted rate):")
    for d, r in zip(dists, rates):
        print(f"  {d}: {r:.4f} vs {np.exp(intercept + slope * d):.4f}")


if __name__ == "__main__":
    main()
