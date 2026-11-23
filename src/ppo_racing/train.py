import json

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from .env import ENV_ID, make_vector_env


def train(args):
    rollout_size = args.n_steps * args.envs
    if rollout_size < 64 or rollout_size % 64:
        raise ValueError("--n-steps × --envs must be a positive multiple of 64")

    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    train_env = make_vector_env(args.envs)
    try:
        validation_env = make_vector_env(1)
        try:
            validation_env.seed(args.seed + 10_000)
            evaluation = EvalCallback(
                validation_env,
                best_model_save_path=str(args.output),
                log_path=str(args.output),
                eval_freq=max(1, args.eval_every // args.envs),
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
            )
            model = PPO(
                "CnnPolicy",
                train_env,
                n_steps=args.n_steps,
                batch_size=64,
                n_epochs=args.epochs,
                seed=args.seed,
                device=args.device,
                verbose=1,
            )
            model.learn(total_timesteps=args.steps, callback=evaluation)
            model.save(args.output / "final_model")
            metadata = {
                "environment": ENV_ID,
                "training_seed": args.seed,
                "validation_seed": args.seed + 10_000,
                "requested_timesteps": args.steps,
                "trained_timesteps": model.num_timesteps,
                "environments": args.envs,
                "steps_per_rollout": args.n_steps,
                "epochs": args.epochs,
                "evaluation_interval": evaluation.eval_freq * args.envs,
                "evaluation_episodes": args.eval_episodes,
            }
            (args.output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
        finally:
            validation_env.close()
    finally:
        train_env.close()
