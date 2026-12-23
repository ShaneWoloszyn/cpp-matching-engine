"""
Avellaneda-Stoikov (2008) quoting policy for MarketMakingEnv.

  reservation price  r = mid - q * gamma * sigma^2 * (T - t)
  total spread         = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / kappa)
  quotes               = r -/+ spread / 2

Run from the repo root:  python rl/avellaneda_stoikov.py   (tunes gamma)
"""
import math

import numpy as np

from mm_env import MarketMakingEnv, run_episode, INV_SCALE, N_DECISIONS, MIN_DIST, MAX_DIST
from measure_params import action_for, SEEDS

SIGMA = 1.166   # ticks per decision, from measure_params.py
KAPPA = 1.729   # fill-rate decay per tick, from measure_params.py
GAMMAS = [0.0001, 0.0003, 0.001, 0.003, 0.01]
BEST_GAMMA = 0.001  # winner of main() on the measurement seeds


def as_distances(q, time_left, gamma):
    """A-S bid and ask distances from mid, in ticks, before clipping."""
    var_t = gamma * SIGMA**2 * time_left
    shift = q * var_t                                   # mid - reservation price
    spread = var_t + (2 / gamma) * math.log(1 + gamma / KAPPA)
    return shift + spread / 2, spread / 2 - shift


def as_policy(gamma):
    """Return a policy obs -> action that quotes A-S with this gamma."""
    def policy(obs):
        q = obs[0] * INV_SCALE
        time_left = obs[1] * N_DECISIONS
        bid, ask = (np.clip(d, MIN_DIST, MAX_DIST) for d in as_distances(q, time_left, gamma))
        return np.array([action_for(bid)[0], action_for(ask)[0]], dtype=np.float32)
    return policy


def main():
    env = MarketMakingEnv()
    print(f"tuning gamma on seeds {SEEDS.start}-{SEEDS.stop - 1}\n")
    print(f"{'gamma':>8s} {'reward':>8s} {'worst':>8s}")
    results = {}
    for g in GAMMAS:
        rewards = [run_episode(env, as_policy(g), s)[0] for s in SEEDS]
        results[g] = np.mean(rewards)
        print(f"{g:8.4f} {np.mean(rewards):8.1f} {min(rewards):8.1f}")
    print(f"\nbest gamma = {max(results, key=results.get)}")


if __name__ == "__main__":
    main()
