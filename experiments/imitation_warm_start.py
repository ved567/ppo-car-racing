"""Train a PPO checkpoint from camera-driver examples and score it on held-out tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.nn import functional as F

from ppo_racing.env import TrackOutcome, make_rgb_env, make_vector_env, policy_pixels
from ppo_racing.vision import VisionDriver
from ppo_racing.vision_benchmark import ppo_episodes, summarize_track_outcomes

DEMO_SEEDS = range(51_000, 51_012)
VALIDATION_SEEDS = range(52_000, 52_004)
TEST_SEEDS = range(53_000, 53_010)
DEMO_LIMIT = 1_100
TEST_LIMIT = 1_000


def demos():
    env = TrackOutcome(make_rgb_env(max_episode_steps=DEMO_LIMIT))
    frames = np.empty((len(DEMO_SEEDS) * (DEMO_LIMIT // 2), 4, 84, 84), np.uint8)
    actions = np.empty((len(frames), 2), np.float32)
    size = 0
    try:
        for seed in DEMO_SEEDS:
            pixels, _ = env.reset(seed=seed)
            teacher = VisionDriver()
            stack = np.zeros((4, 84, 84), np.uint8)
            for step in range(DEMO_LIMIT):
                stack[:-1] = stack[1:]
                stack[-1] = policy_pixels(pixels)[..., 0]
                action = teacher.action(pixels)
                if step % 2 == 0:
                    frames[size] = stack
                    actions[size] = action
                    size += 1
                pixels, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    print(f"Demo {seed}: {step + 1} frames, {info['track_coverage']:.1%}", flush=True)
                    break
    finally:
        env.close()
    return frames[:size], actions[:size]


def imitate(model, observations, targets, epochs=6):
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=0.0003)
    rng = np.random.default_rng(45)
    model.policy.set_training_mode(True)
    for epoch in range(epochs):
        order = rng.permutation(len(observations))
        running_loss = 0.0
        for offset in range(0, len(order), 96):
            batch = order[offset:offset + 96]
            images = torch.from_numpy(observations[batch])
            expert_actions = torch.from_numpy(targets[batch])
            predicted = model.policy.get_distribution(images).distribution.mean
            # Weight turning examples to balance the many straight segments.
            steering_weights = 1 + 2 * expert_actions[:, 0].abs()
            losses = F.smooth_l1_loss(predicted, expert_actions, reduction="none", beta=0.2)
            loss = (losses[:, 0] * steering_weights).mean() + 0.7 * losses[:, 1].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach()) * len(batch)
        print(f"Imitation epoch {epoch + 1}/{epochs}: {running_loss / len(order):.5f}", flush=True)


def score(model, seeds, label):
    episodes = []
    for episode in ppo_episodes(model, seeds, TEST_LIMIT):
        episodes.append(episode)
        print(label, episode, flush=True)
    return summarize_track_outcomes(episodes)


def main(source, output):
    torch.set_num_threads(3)
    torch.manual_seed(45)
    output.mkdir(parents=True, exist_ok=False)
    observations, actions = demos()
    print(f"Collected {len(actions):,} demonstration samples.", flush=True)
    np.savez(output / "demonstrations.npz", observations=observations, actions=actions)

    baseline = PPO.load(source, device="cpu")
    model = PPO.load(source, device="cpu")
    imitate(model, observations, actions)
    clone_path = output / "imitation.zip"
    model.save(clone_path)
    clone_validation = score(model, VALIDATION_SEEDS, "imitation validation")

    fine_path = output / "imitation-ppo.zip"
    env = make_vector_env(4)
    try:
        fine_tuned = PPO.load(
            clone_path, env=env, device="cpu", seed=45,
            learning_rate=0.00002, target_kl=0.02, n_epochs=3,
        )
        with torch.no_grad():
            fine_tuned.policy.log_std.fill_(-2.2)
        fine_tuned.learn(total_timesteps=4_096, reset_num_timesteps=False)
        fine_tuned.save(fine_path)
    finally:
        env.close()
    fine_validation = score(fine_tuned, VALIDATION_SEEDS, "PPO fine-tune validation")

    def rank(results):
        return results["completed_laps"], results["mean_track_coverage"], results["mean_reward"]

    selected_name, selected, path = (
        ("imitation_ppo", fine_tuned, fine_path)
        if rank(fine_validation) > rank(clone_validation)
        else ("imitation_only", model, clone_path)
    )
    print(f"Selected {selected_name} on validation. Starting fresh benchmark.", flush=True)
    result = {
        "source_checkpoint": str(source),
        "selected_checkpoint": path.name,
        "initialization": selected_name,
        "demonstration_seeds": list(DEMO_SEEDS),
        "demonstration_samples": len(actions),
        "validation_seeds": list(VALIDATION_SEEDS),
        "max_episode_steps": TEST_LIMIT,
        "imitation_validation": clone_validation,
        "fine_tuned_validation": fine_validation,
        "baseline": score(baseline, TEST_SEEDS, "original test"),
        "candidate": score(selected, TEST_SEEDS, "new test"),
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
