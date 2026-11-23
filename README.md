# PPO Car Racing

Train a reinforcement learning agent to drive from pixels in Gymnasium
`CarRacing-v3`. A convolutional PPO policy sees four consecutive 84 × 84
grayscale frames. It outputs steering and a signed pedal signal that maps to
throttle or braking.

## Install

Use Python 3.11–3.13. These commands use macOS or Linux shell syntax.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video]'
```

## Train

```sh
ppo-racing train --output runs/seed-42 --seed 42 --steps 1000000
```

The run directory contains `final_model.zip`, training settings in
`training.json`, and periodic validation scores in `evaluations.npz`.
`best_model.zip` saves the policy with the highest mean validation reward.
Choose a fresh output directory for each run. PPO trains in full rollouts, so
the actual step count can be slightly higher than requested.

For a quick end-to-end smoke test on a fresh install:

```sh
ppo-racing train --output runs/smoke --steps 64 --envs 1 \
  --n-steps 64 --epochs 1 --eval-every 64 --eval-episodes 1
ppo-racing evaluate runs/smoke/final_model.zip --episodes 1
```

## Evaluate and record

```sh
ppo-racing evaluate runs/seed-42/best_model.zip --seed 20000 --episodes 10 \
  --output runs/seed-42/report.json

ppo-racing evaluate runs/seed-42/best_model.zip --seed 20000 --episodes 1 \
  --record runs/seed-42/replay
```

Evaluation gives PPO and a random driver the same track seeds and reports mean,
standard deviation, and per-track rewards. The default training, validation,
and final evaluation seeds use distinct ranges. Use `--watch` to open a live
simulator window. Set `SDL_VIDEODRIVER=dummy` for headless runs.

## References

- [Gymnasium CarRacing environment](https://gymnasium.farama.org/environments/box2d/car_racing/)
- [Stable Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
