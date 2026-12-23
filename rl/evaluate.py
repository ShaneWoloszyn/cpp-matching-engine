"""
Compare the trained PPO agent against fixed-spread and random baselines
on the same unseen seeds, with exploration turned off.

Run from the repo root:  python rl/evaluate.py
"""
import numpy as np
from stable_baselines3 import PPO

from mm_env import MarketMakingEnv, INV_SCALE
from train_ppo import MODEL_PATH
from avellaneda_stoikov import as_policy, BEST_GAMMA

SEEDS = range(100, 150)  # training started at seed 0; these markets are new to the agent


def play(env, policy, seed):
    """One episode. Returns total reward, final info, max |inventory|, and
    (inventory, bid_dist, ask_dist) for every decision."""
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)  # makes the random baseline repeatable
    total, max_inv, decisions, done = 0.0, 0, [], False
    while not done:
        inv = round(obs[0] * INV_SCALE)  # inventory the policy saw when choosing
        obs, r, terminated, truncated, info = env.step(policy(obs))
        total += r
        max_inv = max(max_inv, abs(info["inventory"]))
        decisions.append((inv, info["bid_dist"], info["ask_dist"]))
        done = terminated or truncated
    return total, info, max_inv, decisions


def main():
    env = MarketMakingEnv()
    model = PPO.load(MODEL_PATH)
    policies = {
        "PPO":           lambda obs: model.predict(obs, deterministic=True)[0],
        "A-S":           as_policy(BEST_GAMMA),
        "fixed 1 tick":  lambda obs: np.array([-1.0, -1.0], dtype=np.float32),
        "fixed 2 ticks": lambda obs: np.array([-0.5, -0.5], dtype=np.float32),
        "random":        lambda obs: env.action_space.sample(),
    }

    print(f"{len(SEEDS)} episodes per policy, seeds {SEEDS.start}-{SEEDS.stop - 1}\n")
    print(f"{'policy':14s} {'reward':>8s} {'std':>7s} {'worst':>8s} {'PnL':>7s} "
          f"{'|inv| end':>9s} {'|inv| max':>9s}")
    ppo_decisions = []
    for name, policy in policies.items():
        runs = [play(env, policy, s) for s in SEEDS]
        rewards = np.array([r for r, _, _, _ in runs])
        print(f"{name:14s} {rewards.mean():8.1f} {rewards.std():7.1f} {rewards.min():8.1f} "
              f"{np.mean([i['pnl'] for _, i, _, _ in runs]):7.1f} "
              f"{np.mean([abs(i['inventory']) for _, i, _, _ in runs]):9.1f} "
              f"{np.mean([m for _, _, m, _ in runs]):9.1f}")
        if name == "PPO":
            ppo_decisions = [d for _, _, _, ds in runs for d in ds]

    # what did PPO learn? skew = ask_dist - bid_dist (negative = keener to sell)
    d = np.array(ppo_decisions)
    print("\nPPO quoting behaviour (distances in ticks):")
    for label, mask in [("short (inv < -10)", d[:, 0] < -10),
                        ("flat  (|inv| <= 10)", np.abs(d[:, 0]) <= 10),
                        ("long  (inv > 10)", d[:, 0] > 10)]:
        if mask.any():
            bid, ask = d[mask, 1].mean(), d[mask, 2].mean()
            print(f"  {label:20s} bid {bid:.2f}  ask {ask:.2f}  skew {ask - bid:+.2f}  "
                  f"({mask.sum()} decisions)")


if __name__ == "__main__":
    main()
