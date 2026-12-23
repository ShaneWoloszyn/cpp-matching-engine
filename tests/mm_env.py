"""
Gymnasium env: an agent picks its bid and ask distances from mid every
STEPS_PER_ACTION market steps, on top of the random-trader market.

Run from the repo root:  python tests/mm_env.py   (runs env checks + baselines)
"""
import random

import gymnasium as gym
import numpy as np

import orderbook as ob
from random_market import START_PRICE, get_mid, seed_book, make_order, maybe_cancel, track_traders
from fixed_spread_mm import Quoter

STEPS_PER_ACTION = 100
N_DECISIONS = 200        # 200 x 100 = 20,000 market steps per episode
K = 0.003                # inventory penalty: reward -= K * inventory**2
MIN_DIST, MAX_DIST = 1, 5
INV_SCALE = 50           # observation scaling, to keep values around [-1, 1]
SPREAD_SCALE = 10
MOVE_SCALE = 10


def to_distances(action):
    """Map an action in [-1, 1]^2 to (bid_dist, ask_dist) in [MIN_DIST, MAX_DIST] ticks."""
    a = np.clip(action, -1, 1)
    return MIN_DIST + (a + 1) / 2 * (MAX_DIST - MIN_DIST)


class MarketMakingEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # [inventory, time left, spread, mid change], scaled to roughly [-1, 1]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = random.Random(int(self.np_random.integers(2**31)))
        self.engine = ob.Engine()
        self.resting = {}
        self.counts = {k: 0 for k in ("Ack", "Fill", "Cancel", "Reject")}
        self.mm = Quoter()
        self.next_id, self.t = seed_book(self.engine, self.rng, self.resting, 1, 0)
        self.last_mid = START_PRICE
        self.decision = 0
        self.prev_pnl = 0.0
        return self._obs(mid_change=0.0), {}

    def step(self, action):
        bid_dist, ask_dist = to_distances(action)
        mid_before = self._mid()

        # 1. replace our quotes
        self.t += 1
        evts = self.mm.requote(self.engine, mid_before, self.t, bid_dist, ask_dist)
        track_traders(evts, self.resting, self.counts)

        # 2. let the market run
        for _ in range(STEPS_PER_ACTION):
            self.t += 1
            evts = self.engine.submit(make_order(self.rng, self._mid(), self.next_id, self.t))
            self.next_id += 1
            self.mm.on_events(evts)
            track_traders(evts, self.resting, self.counts)
            maybe_cancel(self.engine, self.rng, self.resting, self.t)

        # 3. score it
        mid = self._mid()
        pnl = self.mm.pnl(mid)
        reward = (pnl - self.prev_pnl) - K * self.mm.inventory ** 2
        self.prev_pnl = pnl
        self.decision += 1

        # fixed horizon, and time left is in the observation -> a true terminal state
        terminated = self.decision >= N_DECISIONS
        info = {"pnl": pnl, "inventory": self.mm.inventory, "mid": mid,
                "bid_dist": bid_dist, "ask_dist": ask_dist}
        return self._obs(mid - mid_before), float(reward), terminated, False, info

    def _mid(self):
        """Current mid, falling back to the last known one if the book is one-sided."""
        mid = get_mid(self.engine)
        if mid is not None:
            self.last_mid = mid
        return self.last_mid

    def _obs(self, mid_change):
        bid, ask = self.engine.best_bid(), self.engine.best_ask()
        spread = ask.price - bid.price if bid and ask else 0
        return np.array([
            self.mm.inventory / INV_SCALE,
            1 - self.decision / N_DECISIONS,
            spread / SPREAD_SCALE,
            mid_change / MOVE_SCALE,
        ], dtype=np.float32)


def run_episode(env, policy, seed):
    """Play one episode with policy(obs) -> action. Returns (total reward, final info)."""
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(policy(obs))
        total += r
        done = terminated or truncated
    return total, info


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = MarketMakingEnv()
    check_env(env)
    print("check_env passed")

    # baselines: the action that means "2 ticks each side", and random actions
    two_ticks = np.full(2, (2 - MIN_DIST) / (MAX_DIST - MIN_DIST) * 2 - 1, dtype=np.float32)
    assert np.allclose(to_distances(two_ticks), 2)
    for name, policy in [("fixed 2 ticks", lambda obs: two_ticks),
                         ("random", lambda obs: env.action_space.sample())]:
        for seed in range(3):
            total, info = run_episode(env, policy, seed)
            print(f"{name:13s} seed {seed}: reward {total:8.1f}  "
                  f"PnL {info['pnl']:7.1f}  final inventory {info['inventory']}")
