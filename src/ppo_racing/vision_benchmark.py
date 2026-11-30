import json

import torch
from stable_baselines3 import PPO

from .env import ENV_ID, TrackOutcome, make_rgb_env, make_vector_env
from .evaluate import summarize
from .vision import VisionDriver


def episode_score(seed, reward, steps, info):
    return {
        "seed": seed, "reward": reward, "steps": steps,
        "track_coverage": info["track_coverage"], "lap_finished": info["lap_finished"],
    }


def vision_episode(seed, max_episode_steps, video_dir=None):
    mode = "rgb_array" if video_dir else None
    env = TrackOutcome(make_rgb_env(
        render_mode=mode, video_dir=video_dir, max_episode_steps=max_episode_steps
    ))
    driver = VisionDriver()
    try:
        observation, _ = env.reset(seed=seed)
        total_reward = 0.0
        steps = 0
        while True:
            observation, reward, terminated, truncated, info = env.step(driver.action(observation))
            steps += 1
            total_reward += reward
            if terminated or truncated:
                return episode_score(seed, round(total_reward, 6), steps, info)
    finally:
        env.close()


def ppo_episodes(model, seeds, max_episode_steps):
    env = make_vector_env(1, measure_track=True, max_episode_steps=max_episode_steps)
    try:
        for seed in seeds:
            env.seed(seed)
            observation = env.reset()
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, done, infos = env.step(action)
                if done[0]:
                    info = infos[0]
                    yield episode_score(seed, info["episode"]["r"], info["episode"]["l"], info)
                    break
    finally:
        env.close()


def summarize_track_outcomes(episodes):
    return {
        **summarize(episodes),
        "completed_laps": sum(episode["lap_finished"] for episode in episodes),
        "mean_track_coverage": sum(episode["track_coverage"] for episode in episodes) / len(episodes),
    }


def benchmark_vision(args):
    if not args.model.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at {args.model}")
    if args.record is not None and args.record.exists():
        raise FileExistsError(f"Replay directory already exists at {args.record}")

    torch.set_num_threads(args.threads)
    model = PPO.load(args.model, device=args.device)
    seeds = range(args.seed, args.seed + args.episodes)
    vision = []
    ppo = []
    for ppo_episode in ppo_episodes(model, seeds, args.max_episode_steps):
        seed = ppo_episode["seed"]
        vision.append(vision_episode(seed, args.max_episode_steps))
        ppo.append(ppo_episode)
        print(f"Seed {seed}: vision {vision[-1]['track_coverage']:.1%}, "
              f"PPO {ppo_episode['track_coverage']:.1%}", flush=True)
    report = {
        "environment": ENV_ID,
        "checkpoint": str(args.model),
        "checkpoint_timesteps": model.num_timesteps,
        "max_episode_steps": args.max_episode_steps,
        "vision": summarize_track_outcomes(vision),
        "ppo": summarize_track_outcomes(ppo),
    }
    if args.record is not None:
        best = max(vision, key=lambda episode: (episode["lap_finished"], episode["track_coverage"]))
        report["vision_replay_seed"] = best["seed"]
        replay = vision_episode(best["seed"], args.max_episode_steps, args.record)
        if replay != best:
            raise RuntimeError("Recorded episode did not reproduce the scored run")
    result = json.dumps(report, indent=2)
    print(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
