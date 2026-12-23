"""
Train a PPO market maker on MarketMakingEnv and save it.

Run from the repo root:  python rl/train_ppo.py [timesteps]
One timestep = one agent decision; 200 timesteps = one episode.
"""
import sys
from pathlib import Path

from stable_baselines3 import PPO

from mm_env import MarketMakingEnv

TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
MODEL_PATH = Path(__file__).parent / "models" / "ppo_mm"


def main():
    env = MarketMakingEnv()
    model = PPO("MlpPolicy", env, seed=0, verbose=1)
    model.learn(total_timesteps=TIMESTEPS)
    model.save(MODEL_PATH)
    print(f"saved to {MODEL_PATH}.zip")


if __name__ == "__main__":
    main()
