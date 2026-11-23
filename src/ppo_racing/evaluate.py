import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .env import ENV_ID, make_vector_env


def play_episode(seed, model, *, render_mode=None, video_dir=None):
    env = make_vector_env(1, render_mode=render_mode, video_dir=video_dir)
    try:
        env.seed(seed)
        observation = env.reset()
        random = np.random.default_rng(seed)
        while True:
            if model is None:
                space = env.action_space
                action = random.uniform(space.low, space.high).astype(space.dtype)[None, :]
            else:
                action, _ = model.predict(observation, deterministic=True)
            observation, _, done, infos = env.step(action)
            if done[0]:
                episode = infos[0]["episode"]
                return {"seed": seed, "reward": episode["r"], "steps": episode["l"]}
    finally:
        env.close()


def summarize(episodes):
    rewards = [episode["reward"] for episode in episodes]
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "episodes": episodes,
    }


def evaluate(args):
    model_path = args.model
    if not model_path.is_file() and model_path.suffix != ".zip":
        model_path = Path(str(model_path) + ".zip")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")

    torch.set_num_threads(args.threads)
    model = PPO.load(model_path, device=args.device)
    if args.record is not None:
        args.record.mkdir(parents=True, exist_ok=False)

    seeds = range(args.seed, args.seed + args.episodes)
    policy_episodes = [
        play_episode(
            seed,
            model,
            render_mode="human" if args.watch else "rgb_array" if args.record else None,
            video_dir=args.record / f"seed-{seed}" if args.record else None,
        )
        for seed in seeds
    ]
    baseline_episodes = [play_episode(seed, None) for seed in seeds]
    report = {
        "environment": ENV_ID,
        "checkpoint": str(model_path),
        "ppo": summarize(policy_episodes),
        "random_baseline": summarize(baseline_episodes),
    }
    result = json.dumps(report, indent=2)
    print(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
